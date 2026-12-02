"""Seeded games by two networks: EARLY chooses the moves until the board holds a 16384, LATE from there on, with
root_down.py's halving at the search root once it holds a 32768. Same seeds as search_games.py, so it is EARLY's game
until the first 16384. From the repository root:
    uv run python experiments/search/two_nets.py EARLY.npz LATE.npz NAME DEPTH GAMES"""
import os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.search import _search, has_two_top_tiles, new_transpositions
from deep_2048.game import bitboard as bb


@njit(nogil=True)
def game(w0, lay0, w1, lay1, depth, rng):
    """(score, max tile) as play_seeded returns them, then the first board holding a 16384 (0 if none) and the last board."""
    bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)  # play_seeded deals a board and throws it away
    board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    early, late, score, handover = new_transpositions(), new_transpositions(), 0, np.uint64(0)
    while True:
        top = bb.max_exponent(board)
        if top < 14:
            values = _search(w0, lay0, board, depth, 0.0, early)
        else:
            if handover == 0:
                handover = board
            root = board
            if top >= 15:  # no tile of the missing size is on the board, so the same moves are legal
                missing = bb.largest_gap(board)
                for i in range(16):
                    if missing > 0 and bb.get_cell(board, i) > missing:
                        root -= np.uint64(1) << np.uint64(4 * i)
            values = _search(w1, lay1, root, depth, 0.0, late)
        best = -1
        for a in range(4):
            if not np.isnan(values[a]) and (best < 0 or values[a] > values[best]):
                best = a
        if best < 0:
            return score, 1 << bb.max_exponent(board), handover, board
        board, reward = bb.move(board, best)
        score += reward
        board = bb.spawn_tile_seeded(board, rng)
        if has_two_top_tiles(board):
            return score, 1 << (bb.MAX_EXPONENT + 1), handover, board


name, depth, games = sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
e, l = NTupleNetwork.load(sys.argv[1])[0], NTupleNetwork.load(sys.argv[2])[0]
with ThreadPoolExecutor(os.cpu_count()) as pool:
    played = list(pool.map(lambda s: game(e.weights, e.layout, l.weights, l.layout, depth, np.random.default_rng(s)), range(games)))
x = np.array([g[:2] for g in played], float)
np.save(f"experiments/paired-games/games/{name}-d{depth}-{games}-boards.npy", np.array([g[2:] for g in played], np.uint64))  # handover, last
np.save(f"experiments/paired-games/games/{name}-d{depth}-{games}.npy", x)
made = x[x[:, 1] >= 32768]
print(f"{name} depth {depth}: {games:,} games, avg {x[:, 0].mean():,.0f} ± {x[:, 0].std(ddof=1) / games ** .5:,.0f}, >=16384 {(x[:, 1] >= 16384).mean():.1%}, >=32768 {len(made) / games:.1%} (mean {made[:, 0].mean():,.0f}), 16384->32768 {len(made) / (x[:, 1] >= 16384).sum():.1%}, two 32768 {(x[:, 1] >= 65536).mean():.1%}")
