"""The from-64 network with its 32 and 64 told apart (the 4 December review's first suggestion). Under from-64 a 64 reads
as a 32 in the 6-cell tables once the board holds a 16384, so a 32 beside a 64 reads as a pair that could merge. Rule
split32 reads the real 32 as 15, which no board halved once holds: the tables are no larger, and every entry holding a 15
starts as a copy of the entry those cells read before (5 for each 15), so the network plays exactly as it did until it
learns. Those entries' coherence sums start at zero, as any entry's do. From the repository root:
    uv run python experiments/search/split32.py RUN GAMES ROUNDS [RULE]
Run RUN starts from the finished from-64 network (7.3M games) and trains ROUNDS times GAMES whole games with that run's
last settings, with pool_mix.py's measure (10,000 whole games) before each round and after the last. RULE is split32, or
from64 for the control (the same network carried on as it is), or both15: the 32 and the 64 both read as 15, which gives
the stage the same entries of its own and leaves the two reading alike.
A third of the 16384 stage's reads hold a real 32 (and 30% a 64), so the rule also gives that stage entries of its own:
a gain would need a third arm, with the 32 and the 64 both read as 15, to say which of the two it came from."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/search")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.config import NTupleSettings
from deep_2048.agents.ntuple.train import train
from pool_mix import SOURCE, measure

FROM64 = Path(f"checkpoints/ntuple/{SOURCE}/latest.npz")


def promoted(target: Path, rule: str) -> Path:
    """Save the from-64 network under `rule` with every entry holding a 15 copied from its entry with 5s there, and
    check it values boards exactly as before."""
    with np.load(FROM64) as data:
        arrays = {k: data[k] for k in data.files}
    index = np.arange(16**6)
    parent = index - sum(np.where((index >> 4 * k) & 15 == 15, 10 << 4 * k, 0) for k in range(6))
    tables = arrays["weights"][:8 * 16**6].reshape(8, -1)  # the eight 6-cell tables come first
    assert not tables[:, parent != index].any() and not arrays["coherence_abs_errors"][:8 * 16**6].reshape(8, -1)[:, parent != index].any(), "symbol 15 is in use"
    tables[:] = tables[:, parent]
    arrays["features"] = json.dumps(json.loads(str(arrays["features"])) | {"downgrade_rule": rule})
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, **arrays)
    del arrays, tables
    old, new = NTupleNetwork.load(FROM64)[0], NTupleNetwork.load(target)[0]
    assert new.downgrade_rule == rule
    games = "experiments/paired-games/games/"
    late = np.load(games + "pool-search-7.3M-d3-1000-from1020000-pool.npy")
    ends = np.load(games + "two-three-from64-7.3M-d3-1000-boards.npy").ravel()  # first 16384s, and last boards with a 32768 or without
    boards = np.concatenate([late, ends[ends != 0]])
    values = np.array([[n.value(np.uint64(b)) for b in boards] for n in (old, new)])
    reads_15 = np.mean([any((int(b) >> 4 * i) & 15 == 5 for i in range(16)) for b in boards])
    assert (values[0] == values[1]).all(), "the promoted network values boards differently"
    print(f"promoted: {(parent != index).sum() * 8:,} entries copied; {len(boards):,} boards valued exactly as before ({reads_15:.0%} of them hold a 32)", flush=True)
    return target


if __name__ == "__main__":
    run, games, rounds, rule = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "split32"
    was = json.loads(Path(f"experiments/{SOURCE}/manifest.json").read_text())["sessions"][-1]["settings"]
    was = {k: v for k, v in was.items() if v is not None}  # unset, and the infinite margin json wrote as null
    settings = NTupleSettings(**was | {"DOWNGRADE_RULE": rule, "CHECKPOINT_EVERY": 10**9, "CHECKPOINT_DIR": f"checkpoints/ntuple/{run}", "OUTPUT_DIR": f"experiments/{run}"})
    own = Path(settings.CHECKPOINT_DIR) / "latest.npz"
    start = FROM64 if rule == "from64" else Path(settings.CHECKPOINT_DIR) / "start.npz"
    if rule != "from64" and not own.exists() and not start.exists():
        promoted(start, rule)
    for _ in range(rounds):
        path = own if own.exists() else start
        measure(path, 10_000)
        train(path, NTupleNetwork.load(path)[1].games_played + games, settings=settings)
    if rounds:
        measure(own, 10_000)
