"""Where in a stage do games die? Games at DEPTH (repeated halving); with 8192 or 16384 on top, the moves spent and the
deaths by the largest missing tile below the top one (the chain of big tiles runs from the top tile down to it).
From the repository root:  uv run python experiments/search/stretch.py CHECKPOINT GAMES [DEPTH]"""
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import with_repeated_halving
from deep_2048.agents.ntuple.search import _search, new_transpositions
from deep_2048.game import bitboard as bb


@njit(nogil=True)
def play(w, lay, rng, depth):
    """One game to its first 32768 or its end: [stage, gap] counts of entries, moves and deaths."""
    out = np.zeros((3, 2, 16), np.int64)
    table = new_transpositions()
    board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    last = -1
    while True:
        top = bb.max_exponent(board)
        if top > 14:
            return out
        values = _search(w, lay, board, depth, 0.0, table)
        a, bv = -1, -np.inf
        for m in range(4):
            if not np.isnan(values[m]) and values[m] > bv:
                a, bv = m, values[m]
        if top >= 13:
            key = (top - 13) * 16 + bb.largest_gap(board)
            out[0, top - 13, key % 16] += key != last
            out[1, top - 13, key % 16] += 1
            out[2, top - 13, key % 16] += a < 0
            last = key
        if a < 0:
            return out
        board = bb.spawn_tile_seeded(bb.move(board, a)[0], rng)


if __name__ == "__main__":
    path, games = sys.argv[1], int(sys.argv[2])
    depth = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    net = NTupleNetwork.load(path)[0]
    w, lay = net.weights, with_repeated_halving(net.layout)
    total = sum(ThreadPoolExecutor(8).map(lambda s: play(w, lay, np.random.default_rng(s), depth), range(games)))
    print(f"{path}: {games} games at depth {depth}\n\n| Top tile | Largest missing tile | Times entered | Moves | Moves an entry | Deaths | Deaths per 10,000 moves | Share of the stage's deaths |\n|---|---|---|---|---|---|---|---|")
    for s in (0, 1):
        for g in range(12 + s, -1, -1):  # 0: no tile is missing
            e, m, d = total[:, s, g]
            if m:
                print(f"| {8192 << s:,} | {(1 << g) * (g > 0):,} | {e:,} | {m:,} | {m / e:,.0f} | {d:,} | {1e4 * d / m:.2f} | {d / max(total[2, s].sum(), 1):.1%} |")
    np.save(f"experiments/paired-games/games/stretch-d{depth}-{games}.npy", total)
