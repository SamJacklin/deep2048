"""search_games.py with the halving decided once at the root (as Guei's tile downgrading is), not leaf by leaf: each move
searches the root board halved (repeatedly, from 16384) and plays the best move on the real board. From the repository root:
    uv run python search_root.py CHECKPOINT NAME DEPTH GAMES"""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.search import _search, has_two_top_tiles, new_transpositions
from deep_2048.game import bitboard as bb


@njit(nogil=True)
def play(weights, layout, depth, rng):
    bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)  # play_seeded's thrown-away first deal
    board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    score, table = 0, new_transpositions()
    while True:
        values = _search(weights, layout, bb.downgrade(board, 14, True), depth, 0.0, table)
        best = -1
        for action in range(bb.NUM_ACTIONS):
            if not np.isnan(values[action]) and (best < 0 or values[action] > values[best]):
                best = action
        if best < 0 or bb.move(board, best)[0] == board:
            return score, 1 << bb.max_exponent(board)
        board, reward = bb.move(board, best)
        score += reward
        board = bb.spawn_tile_seeded(board, rng)
        if has_two_top_tiles(board):
            return score, 1 << (bb.MAX_EXPONENT + 1)


path, name, depth, games = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
net = NTupleNetwork.load(path)[0]
w, lay = net.weights, net.layout
out, t = [], time.perf_counter()
with ThreadPoolExecutor(os.cpu_count()) as pool:
    for r in pool.map(lambda s: play(w, lay, depth, np.random.default_rng(s)), range(games)):
        out.append(r)
        if r[1] >= 65536:  # the board can't merge two 32768s: the game was stopped there and its score is a lower bound
            print(f"!!! TILE CAP HIT: seed {len(out) - 1} made two 32768 tiles and was cut short at {r[0]:,} ({sum(x[1] >= 65536 for x in out)} of {len(out)} games so far) !!!", flush=True)
        if len(out) % 50 == 0:
            a = np.array(out, float)
            print(f"{name} root-halved depth {depth}: {len(out):,} games, avg {a[:, 0].mean():,.0f} ± {a[:, 0].std(ddof=1) / len(a) ** .5:,.0f}, >=16384 {(a[:, 1] >= 16384).mean():.1%}, >=32768 {(a[:, 1] >= 32768).mean():.1%}, two 32768 {(a[:, 1] >= 65536).mean():.1%}, {(time.perf_counter() - t) / 60:.0f} min", flush=True)
np.save(f"experiments/paired-games/games/{name}-root-d{depth}-{games}.npy", np.array(out, float))
print("DONE", name, depth, flush=True)
