"""Is the last stretch of the 16384 stage lost by the positions or by the values? Greedy games by our network and by
another one (Guei's released 8x6, see guei_weights.py); from each game the first board with 16384, 8192, 4096 and 2048
all on it; then every player carries every board on to a 32768 or the game's end, on the same tile stream for a board.
Ours plays with repeated halving, the other network reads the board as it is. From the repository root:
With TOP 13 the same one stage earlier, as a control: boards with 8192, 4096 and 2048, carried on to a 16384, where our
network reads the board as it is too. From the repository root:
    uv run python experiments/search/cross.py OURS.npz OTHER.npz GAMES [TOP, default 14]"""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path[:0] = [".", "experiments/search"]
import search_fix
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import with_repeated_halving
from deep_2048.agents.ntuple.search import _search, new_transpositions
from deep_2048.game import bitboard as bb

TOP = int(sys.argv[4]) if __name__ == "__main__" and len(sys.argv) > 4 else 14  # the top tile's exponent on the boards
search_fix.SCALE = 2.0  # the link correction as adopted (mode 3, doubled); read when numba first compiles after_value
from search_fix import after_value, pattern


@njit(nogil=True)
def choose(w, lay, board, depth, corrected, table):
    """The player's move on the board, or -1 at the game's end."""
    best, bv = -1, -np.inf
    if corrected:
        k, g1, g2 = pattern(board)
        top = bb.max_exponent(board)
        for a in range(4):
            after, reward = bb.move(board, a)
            if after != board:
                v = reward + after_value(w, lay, after, depth - 1, 3, top, k, g1, g2)
                if v > bv:
                    best, bv = a, v
        return best
    values = _search(w, lay, board, depth, 0.0, table)
    for a in range(4):
        if not np.isnan(values[a]) and values[a] > bv:
            best, bv = a, values[a]
    return best


@njit(nogil=True)
def entry(w, lay, rng):
    """A greedy game's first board with a 16384 on top and nothing missing down to the 2048 (0 if it never gets there)."""
    table = new_transpositions()
    board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    while True:
        top = bb.max_exponent(board)
        if top > TOP:
            return np.uint64(0)
        if top == TOP and bb.largest_gap(board) < 11:
            return board
        a = choose(w, lay, board, 1, False, table)
        if a < 0:
            return np.uint64(0)
        board = bb.spawn_tile_seeded(bb.move(board, a)[0], rng)


@njit(nogil=True)
def carry_on(w, lay, board, depth, corrected, rng):
    """(made the 32768, rewards from the board on, moves)."""
    table = new_transpositions()
    total = moves = 0
    while bb.max_exponent(board) <= TOP:
        a = choose(w, lay, board, depth, corrected, table)
        if a < 0:
            return 0.0, total, moves
        board, reward = bb.move(board, a)
        total += reward
        moves += 1
        board = bb.spawn_tile_seeded(board, rng)
    return 1.0, total, moves


if __name__ == "__main__":
    games = int(sys.argv[3])
    ours, other = NTupleNetwork.load(sys.argv[1])[0], NTupleNetwork.load(sys.argv[2])[0]
    nets = {"ours": (ours.weights, with_repeated_halving(ours.layout)), "other": (other.weights, other.layout)}
    players = [("ours", 1, False), ("ours", 2, TOP == 14), ("ours", 3, False)] + [("ours", 3, True)] * (TOP == 14) + [("other", 1, False), ("other", 2, False), ("other", 3, False)]
    pool, t = ThreadPoolExecutor(8), time.perf_counter()
    se = lambda v: v.std(ddof=1) / len(v) ** .5
    saved = []
    for source in ("ours", "other"):
        w, lay = nets[source]
        boards = np.array(list(pool.map(lambda s: entry(w, lay, np.random.default_rng(s)), range(games))), np.uint64)
        boards = boards[boards != 0]
        print(f"\n{len(boards):,} boards from {games:,} greedy games by {source} ({len(boards) / games:.1%} get there), {time.perf_counter() - t:.0f} s\n", flush=True)
        print(f"| Carried on by | Makes the {1 << (TOP + 1):,} (± 1 se) | Minus the boards' own greedy player | Rewards from the board on | Moves |\n|---|---|---|---|---|", flush=True)
        results = {}
        for name, depth, corrected in [p for p in players if p[0] == source] + [p for p in players if p[0] != source]:
            pw, play = nets[name]
            r = np.array(list(pool.map(lambda i: carry_on(pw, play, boards[i], depth, corrected, np.random.default_rng([7, i])), range(len(boards)))))
            results[name, depth, corrected] = r
            d = r[:, 0] - results[source, 1, False][:, 0]
            label = f"{name}, {'greedy' if depth == 1 else f'depth {depth}'}{', link correction' if corrected else ''}"
            print(f"| {label} | {r[:, 0].mean():.1%} ± {se(r[:, 0]):.1%} | {'—' if (name, depth) == (source, 1) else f'{100 * d.mean():+.1f} ± {100 * se(d):.1f} points'} | {r[:, 1].mean():,.0f} | {r[:, 2].mean():,.0f} |", flush=True)
            saved.append(np.column_stack([np.full(len(boards), source == "other"), np.full(len(boards), name == "other"), np.full(len(boards), depth), np.full(len(boards), corrected), boards.astype(float), r]))
    # rows: boards by the other network?, carried on by the other network?, depth, link correction?, board (rounded), made it, rewards, moves
    np.save(f"experiments/paired-games/games/cross-{os.path.basename(os.path.dirname(sys.argv[2]))}-{games}{'' if TOP == 14 else f'-top{TOP}'}.npy", np.concatenate(saved))
    print(f"\n{time.perf_counter() - t:.0f} s in all")
