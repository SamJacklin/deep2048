"""At the handover boards of the plain two-network games: how far apart each value puts a board's moves, and how often
its best move is depth 3's. G1 is EARLY at depth 1, S1 and S3 are LATE at depths 1 and 3. From the repository root:
    uv run python experiments/search/spread.py EARLY.npz LATE.npz"""
import sys
import numpy as np
sys.path.insert(0, ".")
from deep_2048.agents.ntuple.network import NTupleNetwork
from deep_2048.agents.ntuple.search import _search, new_transpositions

m, f = (NTupleNetwork.load(p)[0] for p in sys.argv[1:3])
boards = np.load("experiments/paired-games/games/two-three-from64-6M-d3-1000-boards.npy")[:, 0]
boards = boards[boards != 0][:400]
rows = []
for b in boards:
    b = np.uint64(b)
    g1 = _search(m.weights, m.layout, b, 1, 0.0, new_transpositions())
    s1 = _search(f.weights, f.layout, b, 1, 0.0, new_transpositions())
    s3 = _search(f.weights, f.layout, b, 3, 0.0, new_transpositions())
    if np.sum(~np.isnan(s3)) >= 2:
        rows.append((g1, s1, s3))
g1, s1, s3 = (np.array(x) for x in zip(*rows))
best = np.nanargmax(s3, axis=1)
for name, v in [("G1", g1), ("S1", s1), ("S3", s3), ("G1-S1", g1 - s1), ("S3-S1", s3 - s1), ("G1+S3-S1", g1 + s3 - s1)]:
    print(f"{name:9} mean level {np.nanmean(v):10,.0f}  spread across moves {np.mean(np.nanstd(v, axis=1)):9,.0f}  best move is S3's {np.mean(np.nanargmax(v, axis=1) == best):.1%}")
