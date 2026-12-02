"""search_games.py's games, but a board with a 32768 is searched as the board it mirrors in the 16384 stage: every
tile above the largest missing one is halved at the root (Guei's tile-downgrading), and the move chosen there is played
on the real board. For a network whose own reading after a 32768 is weak. Each seed is also played plainly by the
same weights, so the two are paired (a live checkpoint moves between runs). Same seeds as search_games.py. From the
repository root:
    uv run python experiments/search/root_down.py CHECKPOINT NAME DEPTH GAMES"""
import os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.search import _search, has_two_top_tiles, new_transpositions
from deep_2048.game import bitboard as bb


@njit(nogil=True)
def game(w, lay, depth, down, rng):
    """(score, max tile), as play_seeded returns them."""
    bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)  # play_seeded deals a board and throws it away
    board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    table, score = new_transpositions(), 0
    while True:
        root = board
        if down and bb.max_exponent(board) >= 15:  # no tile of the missing size is on the board, so the same moves are legal
            missing = bb.largest_gap(board)
            for i in range(16):
                if missing > 0 and bb.get_cell(board, i) > missing:
                    root -= np.uint64(1) << np.uint64(4 * i)
        values = _search(w, lay, root, depth, 0.0, table)
        best = -1
        for a in range(4):
            if not np.isnan(values[a]) and (best < 0 or values[a] > values[best]):
                best = a
        if best < 0:
            return score, 1 << bb.max_exponent(board)
        board, reward = bb.move(board, best)
        score += reward
        board = bb.spawn_tile_seeded(board, rng)
        if has_two_top_tiles(board):
            return score, 1 << (bb.MAX_EXPONENT + 1)


path, name, depth, games = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
net = NTupleNetwork.load(path)[0]
with ThreadPoolExecutor(os.cpu_count()) as pool:
    plain, a = (np.array(list(pool.map(lambda s: game(net.weights, net.layout, depth, down, np.random.default_rng(s)), range(games))), float) for down in (False, True))
np.save(f"experiments/paired-games/games/{name}-plain-d{depth}-{games}.npy", plain)
np.save(f"experiments/paired-games/games/{name}-rootdown-d{depth}-{games}.npy", a)
for label, x in (("plain", plain), ("root-downgraded", a)):
    made = x[x[:, 1] >= 32768]
    print(f"{name} {label} depth {depth}: {games:,} games, avg {x[:, 0].mean():,.0f} ± {x[:, 0].std(ddof=1) / games ** .5:,.0f}, >=16384 {(x[:, 1] >= 16384).mean():.1%}, >=32768 {len(made) / games:.1%} (mean {made[:, 0].mean():,.0f}), two 32768 {(x[:, 1] >= 65536).mean():.1%}")
d = a[:, 0] - plain[:, 0]
print(f"root-downgraded minus plain: {d.mean():+,.0f} ± {d.std(ddof=1) / games ** .5:,.0f}")
