"""Greedy play that does not trust the weights its own games rarely read. gaps.py found that where depth 3 disagrees
with greedy at a cost, both moves lead to boards reading weights that greedy games seldom visit (10.5 of about 88
behind the search's move, 6.3 behind greedy's, 0.15 where the two agree), and that greedy has the search's move too
low. This asks whether those weights are low because they are little trained: weights that none of the first GAMES
greedy games read are replaced, when a board is valued, by the mean of the weights of the same kind (8x6 tuples,
small-tile tables) that the board reads and those games did read. No search and nothing learned.
    uv run python experiments/search/familiar.py LATE.npz BOARDS.npy [GAMES marking the weights, default 4000]
BOARDS is a two_nets.py -boards.npy file; the boards after the first GAMES are played on, each way on the same spawns."""
import sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path[:0] = [".", "experiments/search"]
from gaps import visits
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import fill_indices
from deep_2048.game import bitboard as bb


@njit(nogil=True)
def value(w, lay, after, board, idx, seen, mode, split):
    """The afterstate's value. mode 0: as the network reads it. 1: a weight not seen reads as the mean of the seen
    weights of its kind on this board. 2: the same, only where that raises it."""
    k = fill_indices(lay, after, board, idx)
    total, known, n = 0.0, np.zeros(2), np.zeros(2)
    for j in range(k):
        total += w[idx[j]]
        if seen[idx[j]]:
            known[int(idx[j] >= split)] += w[idx[j]]
            n[int(idx[j] >= split)] += 1
    if mode == 0:
        return total
    for j in range(k):
        kind = int(idx[j] >= split)
        if not seen[idx[j]] and n[kind] > 0 and (mode == 1 or w[idx[j]] < known[kind] / n[kind]):
            total += known[kind] / n[kind] - w[idx[j]]
    return total


@njit(nogil=True)
def play(w, lay, board, rng, seen, mode, split):
    """Greedy play to a 32768 or the game's end: (made it, moves)."""
    idx, moves = np.empty(512, np.int64), 0
    while bb.max_exponent(board) == 14:
        best, bv = board, -np.inf
        for a in range(4):
            after, r = bb.move(board, a)
            if after != board:
                v = r + value(w, lay, after, board, idx, seen, mode, split)
                if v > bv:
                    best, bv = after, v
        if bv == -np.inf:
            return 0.0, moves
        board, moves = bb.spawn_tile_seeded(best, rng), moves + 1
    return 1.0, moves


if __name__ == "__main__":
    net, games = NTupleNetwork.load(sys.argv[1])[0], int(sys.argv[3]) if len(sys.argv) > 3 else 4000
    w, lay, pool, t = net.weights, net.layout, ThreadPoolExecutor(8), time.perf_counter()
    boards = np.load(sys.argv[2])[:, 0]
    boards = boards[boards != 0]
    seen, test = np.zeros(w.size, np.uint8), boards[games:]
    list(pool.map(lambda i: visits(w, lay, boards[i], np.random.default_rng([10, i]), seen), range(games)))
    print(f"{games:,} greedy games from the first 16384 read {int(seen.sum()):,} weights; {len(test):,} other boards played on\n\n| Weights those games did not read | Makes the 32768 | Minus as the network reads them | Moves |\n|---|---|---|---|")
    plain = None
    for mode, label in enumerate(("As the network reads them", "Read as the mean of the board's familiar weights", "The same, only where that raises them")):
        r = np.array(list(pool.map(lambda i: play(w, lay, test[i], np.random.default_rng([11, i]), seen, mode, lay.sharing.small_offset), range(len(test)))))
        plain = r if plain is None else plain
        d = r[:, 0] - plain[:, 0]
        print(f"| {label} | {r[:, 0].mean():.1%} ± {r[:, 0].std(ddof=1) / len(r) ** .5:.1%} | {100 * d.mean():+.1f} ± {100 * d.std(ddof=1) / len(d) ** .5:.1f} | {r[:, 1].mean():,.0f} |", flush=True)
    print(f"\n{time.perf_counter() - t:.0f} s")
