"""B8.0: replays N saved continuations of a B4 rollout file exactly as rollouts.py made them (forced move, its tile from
the [root, seed, rep, 20261214] generator, then core.play_on) and compares ret, moves and the last board.
    uv run python experiments/stream-b8/replay.py ROOTS.npz ROLLOUTS.npz N"""
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.game import bitboard as bb
from experiments.streamb.core import play_on

R, O, n = np.load(sys.argv[1]), np.load(sys.argv[2]), int(sys.argv[3])
boards, seeds, stage = R["boards"], R["seeds"], R["rows"][:, 1].astype(int)
main = NTupleNetwork.load("checkpoints/ntuple/small-three-nolate/latest.npz")[0]
cont = NTupleNetwork.load(str(O["cont"]))[0]
rows = np.random.default_rng(5).choice(len(O["ret"]), n, replace=False)


def one(k):
    i, a, r = int(O["root"][k]), int(O["action"][k]), int(O["rep"][k])
    after, reward = bb.move(np.uint64(boards[i]), a)
    rng = np.random.default_rng([i, int(seeds[i]), r, 20261214])
    start = np.uint64(bb.spawn_tile_seeded(np.uint64(after), rng))
    pre = stage[i] <= 1
    s, last, moves, ended = play_on(main.weights, main.layout, cont.weights, cont.layout, start, 0, int(O["depth"]), pre, 0, rng)
    ret = reward + s + (float(O["post"]) if pre and bb.max_exponent(np.uint64(last)) >= 15 else 0)
    return ret == O["ret"][k] and moves == O["moves"][k] and np.uint64(last) == O["last"][k]


with ThreadPoolExecutor(8) as pool:
    ok = list(pool.map(one, rows))
print(f"{sys.argv[2]}: {sum(ok)} of {n} replayed continuations identical (ret, moves, last board)")
