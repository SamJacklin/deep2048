"""Whole seeded games with leaf.py's correction: the base network's search until the board has a 16384, the corrected
values from there on. On search_games.py's seeds and saved beside its games, so the two are paired, and identical to
its game until the first 16384. With CONSTANT, the correction's constant is replaced: the learned one puts values on
the scale of what is earned, and 0 leaves them about that much too high, which makes the search more afraid of a death
(worth 0). With `last` after the constant, the corrected values are used only in the last stretch of the 16384 stage
(16384 on top with 8192, 4096 and 2048 all on the board), and everywhere else the game is search_fix.py's with the link
correction as adopted, so it is identical to that player's game until the last stretch. With `last32`, they are used after a 32768 as well.
From the repository root:
    uv run python experiments/search/leaf_games.py CORRECTED.npz NAME DEPTH GAMES [CONSTANT] [last | last32]
START in the environment is the first seed (default 0). GAP (default 11) moves where `last` switches the corrected values
on: 11 is the whole last stretch, 10 once the 1024 is built as well (about half way through it), 9 once the 512 is.
DOWN=1 carries `last` on after a 32768 by Guei's tile-downgrading at the root of the search: every tile above the largest
missing one is halved, which turns a board with a 32768 into one of the 16384 stage, and where that board is in the last
stretch the corrected values choose the move from it."""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path[:0] = [".", "experiments/search"]
argv, sys.argv = sys.argv, sys.argv[:1]  # search_fix.py reads its own settings from the command line
import search_fix
sys.argv = argv
search_fix.SCALE = 2.0  # the link correction as adopted (mode 3, doubled); read when numba first compiles after_value
from search_fix import after_value, pattern
from deep_2048.agents.ntuple.network import with_repeated_halving
from deep_2048.agents.ntuple.residual import CorrectedNetwork
from deep_2048.agents.ntuple.search import _search, has_two_top_tiles, new_transpositions, play_from
from deep_2048.game import bitboard as bb


@njit(nogil=True)
def whole(w, play, lay, depth, rng):
    """(score, max tile), as play_seeded returns them."""
    bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)  # play_seeded deals a board and throws it away
    board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    table = new_transpositions()
    score = 0
    while bb.max_exponent(board) < 14:
        values = _search(w, play, board, depth, 0.0, table)
        best = -1
        for a in range(4):
            if not np.isnan(values[a]) and (best < 0 or values[a] > values[best]):
                best = a
        if best < 0:
            return score, 1 << bb.max_exponent(board)
        board, reward = bb.move(board, best)
        score += reward
        board = bb.spawn_tile_seeded(board, rng)
    more, top = play_from(w, lay, board, depth, 0.0, rng)
    return score + more, top


@njit(nogil=True)
def downgraded(board):
    """Every tile above the largest missing one halved. No tile of the missing size is on the board, so the same moves are legal and merge the same cells."""
    missing, out = bb.largest_gap(board), board
    for i in range(16):
        if missing > 0 and bb.get_cell(board, i) > missing:
            out -= np.uint64(1) << np.uint64(4 * i)
    return out


@njit(nogil=True)
def last_only(w, play, lay, depth, after, gap, down, rng):
    """search_fix.py's play() with mode 3, but for a board in the last stretch, where the corrected values choose, and with `after` for every board with a 32768 too."""
    bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    table = new_transpositions()
    score = 0
    while True:
        top = bb.max_exponent(board)
        best, best_value = -1, -np.inf
        seen = downgraded(board) if down and top == 15 else board
        if (bb.max_exponent(seen) == 14 and bb.largest_gap(seen) < gap) or (after and top > 14):
            values = _search(w, lay, seen, depth, 0.0, table)
            for a in range(4):
                if not np.isnan(values[a]) and (best < 0 or values[a] > best_value):
                    best, best_value = a, values[a]
        else:
            k, g1, g2 = pattern(board)
            for a in range(4):
                moved, reward = bb.move(board, a)  # not `after`: that name is the setting above, and an afterstate in it reads as true
                if moved != board:
                    value = reward + after_value(w, play, moved, depth - 1, 3, top, k, g1, g2)
                    if best < 0 or value > best_value:
                        best, best_value = a, value
        if best < 0:
            return score, 1 << bb.max_exponent(board)
        board, reward = bb.move(board, best)
        score += reward
        board = bb.spawn_tile_seeded(board, rng)
        if has_two_top_tiles(board):
            return score, 1 << (bb.MAX_EXPONENT + 1)


if __name__ == "__main__":
    path, name, depth, games = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    net = CorrectedNetwork.load(path)
    w, play = net.weights, with_repeated_halving(net.base.layout)
    lay = net.layout._replace(base=play)
    if len(sys.argv) > 5:
        w[-1] = float(sys.argv[5])
    where = sys.argv[6] if len(sys.argv) > 6 else ""  # last, or last32 for the last stretch and everything after a 32768
    first, gap = int(os.environ.get("START", 0)), int(os.environ.get("GAP", 11))
    t = time.perf_counter()
    with ThreadPoolExecutor(8) as pool:
        a = np.array(list(pool.map(lambda s: last_only(w, play, lay, depth, where == "last32", gap, bool(os.environ.get("DOWN")), np.random.default_rng(s)) if where else whole(w, play, lay, depth, np.random.default_rng(s)), range(first, first + games))), float)
    np.save(f"experiments/paired-games/games/{name}-d{depth}-{games}{f'-from{first}' if first else ''}.npy", a)
    print(f"{name} depth {depth}, constant {w[-1]:+,.0f}: {games:,} games, {a[:, 0].mean():,.0f} ± {a[:, 0].std(ddof=1) / games ** .5:,.0f}, >=16384 {(a[:, 1] >= 16384).mean():.1%}, >=32768 {(a[:, 1] >= 32768).mean():.1%}, "
          f"cut short at two 32768s {(a[:, 1] >= 65536).mean():.1%}, {time.perf_counter() - t:.0f} s", flush=True)
