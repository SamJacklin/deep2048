"""How much the search should fear a death after 16384. leaf.py's constant is added to the base's value on every board
with a 16384 or more, and a death is worth 0 either way, so the constant alone sets how bad a death looks to the search:
its measured value (what greedy play earns minus the base's value, negative) lowers the conversion. This tries others,
nothing learned: leaf.py's test boards carried on to a 32768 or the game's end at depths 2 and 3, paired with constant 0
(the plain search) board by board. From the repository root:
    uv run python experiments/search/fear.py BASE.npz NAME CONSTANT [CONSTANT ...]"""
import sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path[:0] = [".", "experiments/search"]
from leaf import NETWORKS, CorrectedNetwork, CorrectionMetadata, NTupleNetwork, carry_on, entry, with_repeated_halving

path, name, constants = sys.argv[1], sys.argv[2], [0.0] + [float(c) for c in sys.argv[3:]]
base, meta = NTupleNetwork.load(path)
net = CorrectedNetwork(base, meta, CorrectionMetadata(base_checkpoint=path, base_sha256="", base_games_played=meta.games_played, residual_tuples=[list(t) for t in NETWORKS["8x6"]], residual_rate=0.0, notes="experiments/search/fear.py"))
w, play = net.weights, with_repeated_halving(net.base.layout)
lay, pool, t = net.layout._replace(base=play), ThreadPoolExecutor(8), time.perf_counter()
boards = np.array(list(pool.map(lambda s: entry(w, play, np.random.default_rng(s)), range(2000))), np.uint64)
boards = boards[boards != 0]
se = lambda v: v.std(ddof=1) / len(v) ** .5
print(f"{name} on {path}: {len(boards):,} boards\n\n| Constant | Depth | Makes the 32768 (± 1 se) | Minus constant 0 | Rewards from the board on | Minus constant 0 | Clock |\n|---|---|---|---|---|---|---|", flush=True)
plain = {}
for c in constants:
    w[-1] = c
    for depth in (2, 3):
        r = np.array(list(pool.map(lambda i: carry_on(w, lay, boards[i], depth, np.random.default_rng([7, i])), range(len(boards)))))
        np.save(f"experiments/paired-games/games/fear-{name}-c{c:.0f}-d{depth}.npy", r)
        d = r - plain.setdefault(depth, r)
        print(f"| {c:+,.0f} | {depth} | {r[:, 0].mean():.1%} ± {se(r[:, 0]):.1%} | {100 * d[:, 0].mean():+.1f} ± {100 * se(d[:, 0]):.1f} | {r[:, 1].mean():,.0f} | {d[:, 1].mean():+,.0f} ± {se(d[:, 1]):,.0f} | {time.perf_counter() - t:.0f} s |", flush=True)
