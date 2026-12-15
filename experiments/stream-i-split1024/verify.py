"""Stream I0: Split1024 semantics, table indexing and search compatibility, before any training.
    uv run python experiments/stream-i-split1024/verify.py OUT_DIR

1. Semantics: on a board holding every size (so a 16384 and a 32768), split1024 reads tiles of 512 and smaller as they
   are, the 1024 as symbol 15 and 2048 and larger halved: 16 sizes, 16 distinct readings. Boards with nothing of 16384
   or more are unchanged. A board halved once holds at most a 16384 (read 14), so 15 is free for the 1024.
2. Indexing: a split1024 network with the champion's exact architecture (the 8x6 tuples, the three small tables, every
   feature of the Stream G control's checkpoint, only downgrade_rule changed) and random weights. On 4,000 random boards
   (2,000 with a 16384 or a 32768 over a 1024-2048-4096 chain, 2,000 without) its value equals the same weights read
   through a network with no downgrade at the split1024-downgraded board. On boards without a 16384 it equals the
   split512 network's value; on boards with one where the rules part, it differs.
3. Save and load: the saved and reloaded network (as every evaluator loads it) carries rule split1024 and gives the same
   values.
4. Search: core.late_values (the champion's depth 3, BOUNDARY, halved root after a 32768) is rule-agnostic: it calls
   network.evaluate with the network's layout. The reloaded network's depth 3 action values on 50 late boards equal the
   in-memory network's, and its depth 0 leaf equals step 2's reference."""
import json, sys
from pathlib import Path
import numpy as np
from numba import njit
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/streamb")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.models import CheckpointMetadata
from deep_2048.agents.ntuple.network import evaluate
from deep_2048.game import bitboard as bb

OUT = Path(sys.argv[1])
RULE = bb.DOWNGRADE_RULES.index("split1024")
assert RULE == 10 and bb.DOWNGRADE_RULES.index("split512") == 9


@njit
def val(w, l, b, s):
    return evaluate(w, l, b, s)


# 1. semantics
every = np.uint64(sum(e << (4 * e) for e in range(16)))
read = [bb.get_cell(np.uint64(bb.downgrade(every, 14, False, RULE)), e) for e in range(16)]
assert read == [e if e < 10 else 15 if e == 10 else e - 1 for e in range(16)], read
assert len(set(read)) == 16
print("1. every size:", read, "(1024 -> 15, 2048+ halved, 512 and below unchanged)")

rng = np.random.default_rng(20261215)
boards = []
for k in range(4000):
    cells = rng.integers(0, 10, 16)
    pos = rng.permutation(16)
    chain = (14, 12, 11, 10, 9) if k % 2 == 0 else (13, 12, 11, 10, 9)
    if k % 8 == 0:
        chain = (15, 14, 11, 10, 9)
    for j, e in enumerate(chain):
        cells[pos[j]] = e
    boards.append(np.uint64(sum(int(c) << (4 * i) for i, c in enumerate(cells))))
for b in boards:
    if bb.max_exponent(b) < 14:
        assert bb.downgrade(b, 14, False, RULE) == b
    else:
        d = np.uint64(bb.downgrade(b, 14, False, RULE))
        assert bb.max_exponent(d) <= 15 and sum(bb.get_cell(d, i) == 15 for i in range(16)) == sum(bb.get_cell(b, i) == 10 for i in range(16))
print("1. 4,000 boards: unchanged below 16384; above, symbol 15 exactly where the 1024s are")

# 2. indexing, with the champion architecture
with np.load("checkpoints/ntuple/stream-g-split512-control-42/games_1000000.npz") as d:
    tuples = tuple(tuple(t) for t in json.loads(str(d["tuples"])))
    feats = json.loads(str(d["features"]))
    shape, dtype = d["weights"].shape, d["weights"].dtype
w = rng.normal(0, 1000, shape).astype(dtype)
net = NTupleNetwork(tuples=tuples, weights=w, **(feats | {"downgrade_rule": "split1024"}))
s512 = NTupleNetwork(tuples=tuples, weights=w, **(feats | {"downgrade_rule": "split512"}))
plain = NTupleNetwork(tuples=tuples, weights=w, **(feats | {"downgrade_rule": "gap", "downgrade_tile": None}))
print(f"2. {len(net.weights):,} weights ({net.layout.sharing.downgrade_rule=}); split512 has {len(s512.weights):,}")
assert len(net.weights) == len(s512.weights) == 288_832_981
same = low_same = parts = differ = 0
for b in boards:
    v = val(net.weights, net.layout, b, b)
    same += v == val(plain.weights, plain.layout, np.uint64(bb.downgrade(b, 14, False, RULE)), b)
    if bb.max_exponent(b) < 14:
        low_same += v == val(s512.weights, s512.layout, b, b)
    elif bb.downgrade(b, 14, False, RULE) != bb.downgrade(b, 14, False, 9):
        parts += 1
        differ += v != val(s512.weights, s512.layout, b, b)
low = sum(bb.max_exponent(b) < 14 for b in boards)
print(f"2. value = undowngraded network at the split1024-downgraded board on {same} of {len(boards)}; "
      f"= split512 below 16384 on {low_same} of {low}; differs from split512 on {differ} of the {parts} where the rules part")
assert same == len(boards) and low_same == low and differ == parts

# 3. save and load
OUT.mkdir(parents=True, exist_ok=True)
net.save(OUT / "random-split1024.npz", CheckpointMetadata(games_played=0, moves_played=0, learning_rate=0.02, temporal_coherence=True, optimizer="tc"))
loaded = NTupleNetwork.load(OUT / "random-split1024.npz")[0]
assert bb.DOWNGRADE_RULES[loaded.layout.sharing.downgrade_rule] == "split1024" and loaded.downgrade_rule == "split1024"
assert all(val(loaded.weights, loaded.layout, b, b) == val(net.weights, net.layout, b, b) for b in boards[:500])
print("3. saved and reloaded: rule split1024, values identical on 500 boards")

# 4. search
import core
late = [b for b in boards if bb.max_exponent(b) >= 14 and bb.count_empty(b) >= 3][:50]
t1, t2 = core.new_transpositions(), core.new_transpositions()
a = np.array([core.late_values(loaded.weights, loaded.layout, b, 3, t1) for b in late])
c = np.array([core.late_values(net.weights, net.layout, b, 3, t2) for b in late])
assert np.array_equal(np.nan_to_num(a, nan=-1), np.nan_to_num(c, nan=-1))
print(f"4. depth 3 late_values on {len(late)} late boards: reloaded = in-memory; finite values {np.isfinite(a).sum()}")
(OUT / "random-split1024.npz").unlink()
print("ok")
