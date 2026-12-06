"""Seeded games at a search depth, on compare.py's seeds (0, 1, ...), saved beside its cached games. From the repository root:
    uv run python search_games.py CHECKPOINT NAME DEPTH GAMES [CUTOFF]     (a NAME ending in -repeat plays with repeated halving)"""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import with_repeated_halving
from deep_2048.agents.ntuple.search import play_seeded

path, name, depth, games = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
cutoff = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
net = NTupleNetwork.load(path)[0]
w, lay = net.weights, with_repeated_halving(net.layout) if name.endswith("-repeat") else net.layout
out, t, start = [], time.perf_counter(), int(os.environ.get("START", 0))  # START: the first seed
with ThreadPoolExecutor(os.cpu_count()) as pool:
    for r in pool.map(lambda s: play_seeded(w, lay, depth, cutoff, np.random.default_rng(s)), range(start, start + games)):
        out.append(r)
        if r[1] >= 65536:  # the board can't merge two 32768s: the game was stopped there and its score is a lower bound
            print(f"!!! TILE CAP HIT: seed {len(out) - 1} made two 32768 tiles and was cut short at {r[0]:,} ({sum(x[1] >= 65536 for x in out)} of {len(out)} games so far) !!!", flush=True)
        if len(out) % 50 == 0:
            a = np.array(out, float)
            print(f"{name} depth {depth}: {len(out):,} games, avg {a[:, 0].mean():,.0f} ± {a[:, 0].std(ddof=1) / len(a) ** .5:,.0f}, >=16384 {(a[:, 1] >= 16384).mean():.1%}, >=32768 {(a[:, 1] >= 32768).mean():.1%}, two 32768 {(a[:, 1] >= 65536).mean():.1%}, {(time.perf_counter() - t) / 60:.0f} min", flush=True)
np.save(f"experiments/paired-games/games/{name}-d{depth}{'' if cutoff == 0 else f'-c{cutoff:g}'}-{games}{f'-from{start}' if start else ''}.npy", np.array(out, float))
print("DONE", name, depth, flush=True)
