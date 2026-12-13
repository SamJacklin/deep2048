"""How far a network's value of an afterstate is from its own one-step backup, for the move greedy chooses and for
the moves it does not (the 12 December review's diagnostic for learning every legal afterstate). From the repository root:
    uv run python experiments/search/value_gap.py NETWORK.npz STARTS.pkl GAMES [OTHER.npz]
STARTS is a prefix, arrivals or post32 file: NETWORK plays greedily on from its boards as the two-network player does
(a 32768 a move makes is read halved, and the root is halved once the 32768 is real). EVERY (default 20) is the gap
in moves between the boards measured, LIMIT (default 0: none) the moves played from each start, THREADS (default 2).
At a measured board, for every legal move with afterstate x:
    V(x)  the player's value of x
    T(x)  the mean, over every tile that can appear on x, of the best next move's reward plus value
    D(x)  T(x) - V(x)
With OTHER, a second network's greedy move at the same boards is compared with NETWORK's."""
import os, pickle, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import evaluate
from deep_2048.agents.ntuple.search import _SPAWN_EXPONENTS, _SPAWN_PROBABILITIES, has_two_top_tiles
from deep_2048.game import bitboard as bb

COLUMNS = 12  # game, stage, rank, legal moves, empty cells of x, V, reward, T, margin behind the chosen move, backup changes the move, its gain, other network agrees


@njit(inline="always")
def _halved_above_gap(board):
    missing, halved = bb.largest_gap(board), board
    for i in range(16):
        if missing > 0 and bb.get_cell(board, i) > missing:
            halved -= np.uint64(1) << np.uint64(4 * i)
    return halved


@njit(inline="always")
def _leaf(w, lay, x, state, corrected):
    if corrected and bb.max_exponent(x) >= 15:
        halved = _halved_above_gap(x)
        return evaluate(w, lay, halved, halved)
    return evaluate(w, lay, x, state)


@njit
def _best_after(w, lay, state, first_lap):
    """The best move's reward plus value from a board as the player will search it."""
    corrected = first_lap
    if bb.max_exponent(state) >= 15:
        state, corrected = _halved_above_gap(state), False
    best = -np.inf
    for action in range(bb.NUM_ACTIONS):
        x, reward = bb.move(state, action)
        if x != state:
            best = max(best, reward + _leaf(w, lay, x, state, corrected))
    return best if best > -np.inf else 0.0


@njit
def _holds(board, exponent):
    for i in range(16):
        if bb.get_cell(board, i) == exponent:
            return True
    return False


@njit(nogil=True)
def walk(w, lay, wo, lo, other, board0, rng, every, limit, game, rows):
    board, n, moves = np.uint64(board0), 0, 0
    while limit == 0 or moves < limit:
        first_lap = bb.max_exponent(board) < 15
        root = board if first_lap else _halved_above_gap(board)
        q, qo, xs, rs = np.full(4, -np.inf), np.full(4, -np.inf), np.zeros(4, np.uint64), np.zeros(4)
        for a in range(4):
            x, reward = bb.move(root, a)
            if x != root:
                xs[a], rs[a], q[a] = x, reward, reward + _leaf(w, lay, x, root, first_lap)
                if other:
                    qo[a] = reward + _leaf(wo, lo, x, root, first_lap)
        best = np.argmax(q)
        if q[best] == -np.inf:
            return n
        if moves % every == 0 and n + 4 <= len(rows):
            stage = 2 if not first_lap else 1 if _holds(board, 14) and _holds(board, 13) and _holds(board, 12) else 0
            t = np.full(4, -np.inf)
            for a in range(4):
                if q[a] == -np.inf:
                    continue
                share, total = 1.0 / bb.count_empty(xs[a]), 0.0
                for i in range(bb.NUM_CELLS):
                    if bb.get_cell(xs[a], i) != 0:
                        continue
                    for exponent, chance in zip(_SPAWN_EXPONENTS, _SPAWN_PROBABILITIES):
                        total += share * chance * _best_after(w, lay, xs[a] | (exponent << np.uint64(4 * i)), first_lap)
                t[a] = total
            backed = np.argmax(rs + t)
            legal = (q > -np.inf).sum()
            for a in range(4):
                if q[a] == -np.inf:
                    continue
                rows[n, 0], rows[n, 1], rows[n, 2], rows[n, 3], rows[n, 4] = game, stage, 1 + (q > q[a]).sum(), legal, bb.count_empty(xs[a])
                rows[n, 5], rows[n, 6], rows[n, 7], rows[n, 8] = q[a] - rs[a], rs[a], t[a], q[best] - q[a]
                rows[n, 9], rows[n, 10] = backed != best, rs[backed] + t[backed] - rs[best] - t[best]
                rows[n, 11] = np.nan if not other else 1.0 if np.argmax(qo) == best else 0.0
                n += 1
        board, _ = bb.move(board, best)
        board = bb.spawn_tile_seeded(board, rng)
        moves += 1
        if has_two_top_tiles(board):
            return n
    return n


def table(title, header, lines):
    print(f"\n{title}\n{header}")
    for line in lines:
        print(line)


if __name__ == "__main__":
    network, _ = NTupleNetwork.load(sys.argv[1])
    starts = pickle.load(open(sys.argv[2], "rb"))["games"]
    boards = [(seed, g[2]) for seed, g in starts.items() if g[2] != 0][: int(sys.argv[3])]
    every, limit, threads = int(os.environ.get("EVERY", 20)), int(os.environ.get("LIMIT", 0)), int(os.environ.get("THREADS", 2))
    other = NTupleNetwork.load(sys.argv[4])[0] if len(sys.argv) > 4 else network

    def play(start):
        seed, board = start
        rows = np.zeros((4 * ((limit or 60_000) // every + 2), COLUMNS))
        n = walk(network.weights, network.layout, other.weights, other.layout, other is not network, np.uint64(board), np.random.default_rng([seed, 7]), every, limit, seed, rows)
        return rows[:n]

    began = time.perf_counter()
    with ThreadPoolExecutor(threads) as pool:
        rows = np.concatenate(list(pool.map(play, boards)))
    stage, rank, v, d, margin = rows[:, 1], rows[:, 2], rows[:, 5], rows[:, 7] - rows[:, 5], rows[:, 8]
    roots = rank == 1
    print(f"{sys.argv[1]}\n{len(boards):,} greedy games from {sys.argv[2]}, a board every {every} moves" + (f" for {limit} moves" if limit else "")
          + f": {roots.sum():,} boards, {len(rows):,} afterstates, {time.perf_counter() - began:,.0f} s")
    names = ("16384, first three quarters", "16384, last quarter", "after the 32768")

    def line(label, keep):
        x = d[keep]
        lo, mid, hi = np.percentile(x, (10, 50, 90))
        return f"{label:<44} {keep.sum():>9,} {v[keep].mean():>9,.0f} {x.mean():>+8,.0f} {np.abs(x).mean():>8,.0f} {(x ** 2).mean() ** .5:>8,.0f} {lo:>+9,.0f} {mid:>+8,.0f} {hi:>+8,.0f}"

    head = f"{'':<44} {'n':>9} {'V':>9} {'mean D':>8} {'mean |D|':>8} {'rms D':>8} {'10%':>9} {'50%':>8} {'90%':>8}"
    table("By stage and by greedy's rank of the move (1 is the move it plays)", head,
          [line(f"{names[s]}, rank {r}", (stage == s) & (rank == r)) for s in range(3) for r in range(1, 5) if ((stage == s) & (rank == r)).any()])
    cuts = ((0, 500), (500, 2_000), (2_000, 10_000), (10_000, np.inf))
    table("The move greedy plays, then the others by how far their value is behind it", head,
          [line("played", rank == 1)] + [line(f"{lo:,} to {hi:,}" if hi < np.inf else f"{lo:,} or more", (rank > 1) & (margin >= lo) & (margin < hi)) for lo, hi in cuts])
    table("By the afterstate's empty cells: the played move, then the others", head,
          [line(f"{lo} to {hi} empty, {'played' if played else 'not played'}", (rows[:, 4] >= lo) & (rows[:, 4] <= hi) & ((rank == 1) == played))
           for lo, hi in ((0, 2), (3, 5), (6, 15)) for played in (True, False)])
    changed, gain = rows[:, 9] == 1, rows[:, 10]
    table("Whether the one-step backup picks another move than greedy", f"{'':<30} {'boards':>9} {'another move':>13} {'its backed-up gain':>19} {'gain a board':>13}" + (f" {'other network agrees':>21}" if other is not network else ""),
          [f"{names[s]:<30} {(roots & (stage == s)).sum():>9,} {changed[roots & (stage == s)].mean():>13.1%} {gain[roots & (stage == s) & changed].mean():>19,.0f} {gain[roots & (stage == s)].mean():>13,.0f}"
           + (f" {rows[roots & (stage == s), 11].mean():>21.1%}" if other is not network else "") for s in range(3) if (roots & (stage == s)).any()])
