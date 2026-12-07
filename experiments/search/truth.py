"""What the costly disagreements of gaps.py are worth in real games. gaps.py's regret is the search's own estimate
(depth 3's value of its move minus its value of greedy's); this plays both moves out. Along depth 3's play from
first-16384 boards, every decision where it values its move at least FLOOR above greedy's is a root. From each root,
after greedy's move and after the search's, ROLLOUTS games to the game's end by two_nets.py's rules for LATE (the root
halved once the board holds a 32768), the same random streams for every arm: greedy from the first decision, or with
depth 3 choosing the next LEAD moves before greedy takes over (can greedy use the position the search steered to, or
only with the search's next moves too?).
    uv run python experiments/search/truth.py LATE.npz BOARDS.npy [GAMES=200] [ROLLOUTS=8] [SMALL=6000]
BOARDS is a two_nets.py -boards.npy file. Every root of 10,000 or more is played out and SMALL random ones below it.
Environment: FLOOR (default 1000), LEAD (default 2), OWN=1 (the roots lie along the greedy player's own games, as in
gaps.py), SKIP=n (start after the first n games of BOARDS; LEAD=0 plays the two greedy arms only). Saves nothing."""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.search import _search, has_two_top_tiles, new_transpositions
from deep_2048.game import bitboard as bb


@njit(nogil=True)
def pick(values):
    best = -1
    for a in range(4):
        if not np.isnan(values[a]) and (best < 0 or values[a] > values[best]):
            best = a
    return best


@njit(nogil=True)
def roots(w, lay, board, rng, floor, own, boards, rows):
    """Depth 3's play through the 16384 stage: the decisions where it values its move `floor` or more above greedy's.
    rows[i] = (the search's move, greedy's, the search's value of each, greedy's value of each)."""
    deep, shallow, n = new_transpositions(), new_transpositions(), 0
    while bb.max_exponent(board) == 14 and n < len(boards):
        values, greedy = _search(w, lay, board, 3, 0.0, deep), _search(w, lay, board, 1, 0.0, shallow)
        t, g = pick(values), pick(greedy)
        if t < 0:
            break
        if t != g and values[t] - values[g] >= floor:
            boards[n] = board
            rows[n, 0], rows[n, 1], rows[n, 2], rows[n, 3], rows[n, 4], rows[n, 5] = t, g, values[t], values[g], greedy[t], greedy[g]
            n += 1
        board = bb.spawn_tile_seeded(bb.move(board, g if own else t)[0], rng)
    return n


@njit(nogil=True)
def arm(w, lay, root, action, lead, rollouts, rng, deep, shallow):
    """Games from the root after the action: (mean points from the root to the game's end, the action's own included;
    share that held a 32768 at the end). The first `lead` decisions after it are depth 3's, the rest greedy's."""
    total, made = 0.0, 0
    for _ in range(rollouts):
        board, score = bb.move(root, action)
        board, n = bb.spawn_tile_seeded(board, rng), 0
        while not has_two_top_tiles(board):
            halved = board
            if bb.max_exponent(board) >= 15:  # two_nets.py: no tile of the missing size is on the board
                missing = bb.largest_gap(board)
                for i in range(16):
                    if missing > 0 and bb.get_cell(board, i) > missing:
                        halved -= np.uint64(1) << np.uint64(4 * i)
            best = pick(_search(w, lay, halved, 3, 0.0, deep) if n < lead else _search(w, lay, halved, 1, 0.0, shallow))
            if best < 0:
                break
            board, reward = bb.move(board, best)
            score, n = score + reward, n + 1
            board = bb.spawn_tile_seeded(board, rng)
        total, made = total + score, made + (bb.max_exponent(board) >= 15)
    return total / rollouts, made / rollouts


if __name__ == "__main__":
    games, rollouts, small = (int(sys.argv[i]) if len(sys.argv) > i else d for i, d in ((3, 200), (4, 8), (5, 6000)))
    floor, lead, own = float(os.environ.get("FLOOR", 1000)), int(os.environ.get("LEAD", 2)), "OWN" in os.environ
    net = NTupleNetwork.load(sys.argv[1])[0]
    w, lay = net.weights, net.layout
    starts = np.load(sys.argv[2])[:, 0]
    skip = int(os.environ.get("SKIP", 0))  # other games than an earlier run's
    starts, t0 = starts[starts != 0][skip:skip + games], time.perf_counter()

    def walk(i):
        boards, rows = np.zeros(4000, np.uint64), np.zeros((4000, 6))
        n = roots(w, lay, starts[i], np.random.default_rng([12, skip + i]), floor, own, boards, rows)
        return boards[:n], rows[:n]
    walked = list(ThreadPoolExecutor(8).map(walk, range(len(starts))))
    boards, rows = np.concatenate([b for b, _ in walked]), np.concatenate([r for _, r in walked])
    regret = rows[:, 2] - rows[:, 3]
    keep = np.flatnonzero(regret >= 10_000)
    rest = np.flatnonzero(regret < 10_000)
    keep = np.concatenate([keep, np.random.default_rng(14).choice(rest, min(small, len(rest)), replace=False)])
    print(f"{len(starts)} games of {'the greedy player' if own else 'depth 3'}: {len(boards):,} roots of {floor:,.0f} or more ({len(boards) / len(starts):.1f} a game), {len(keep):,} played out, {time.perf_counter() - t0:.0f} s", flush=True)
    t0 = time.perf_counter()

    def play(i):
        deep, shallow, out = new_transpositions(), new_transpositions(), np.zeros(8)
        for j, (col, steps) in enumerate(((1, 0), (0, 0), (1, lead), (0, lead))[:4 if lead else 2]):  # greedy's move, the search's; then both with the lead
            out[2 * j:2 * j + 2] = arm(w, lay, boards[i], int(rows[i, col]), steps, rollouts, np.random.default_rng([13, skip, i]), deep, shallow)
        return out
    x, r, v = np.array(list(ThreadPoolExecutor(8).map(play, keep))), regret[keep], rows[keep]
    print(f"{(4 if lead else 2) * rollouts * len(keep):,} games played out, {time.perf_counter() - t0:.0f} s\n")

    def pm(d):
        return f"{d.mean():+,.0f} ± {d.std(ddof=1) / len(d) ** .5:,.0f}"

    def pts(d):
        return f"{100 * d.mean():+.2f} ± {100 * d.std(ddof=1) / len(d) ** .5:.2f}"
    edges = [floor, 10_000, 100_000, np.inf]
    print(f"Points from the root to the game's end, mean of {rollouts} games a root and move; the search's move minus greedy's, paired by root\n")
    print("| The search values its move above greedy's by | Roots | The search's estimate of the difference | Greedy's own estimate | Real, greedy from there | Real, depth 3 for the next "
          f"{lead} moves then greedy |\n|---|---|---|---|---|---|")
    for lo, hi in zip(edges, edges[1:]):
        m = (r >= lo) & (r < hi)
        if m.sum() > 1:
            print(f"| {lo:,.0f} to {hi:,.0f} | {m.sum():,} | {r[m].mean():+,.0f} | {(v[m, 4] - v[m, 5]).mean():+,.0f} | {pm(x[m, 2] - x[m, 0])} | {pm(x[m, 6] - x[m, 4])} |")
    print("\nShare of those games that make the 32768, in points\n")
    print(f"| The search values its move above greedy's by | After greedy's move | After the search's | Difference | With the lead: after greedy's | After the search's | Difference |\n|---|---|---|---|---|---|---|")
    for lo, hi in zip(edges, edges[1:]):
        m = (r >= lo) & (r < hi)
        if m.sum() > 1:
            print(f"| {lo:,.0f} to {hi:,.0f} | {x[m, 1].mean():.1%} | {x[m, 3].mean():.1%} | {pts(x[m, 3] - x[m, 1])} | {x[m, 5].mean():.1%} | {x[m, 7].mean():.1%} | {pts(x[m, 7] - x[m, 5])} |")
    print("\nEach value against the real points that followed (greedy from there): the value minus the real mean\n")
    print("| The search values its move above greedy's by | Greedy's value of its own move | Greedy's value of the search's move | The search's value of greedy's move | The search's value of its own move |\n|---|---|---|---|---|")
    for lo, hi in zip(edges, edges[1:]):
        m = (r >= lo) & (r < hi)
        if m.sum() > 1:
            print(f"| {lo:,.0f} to {hi:,.0f} | {pm(v[m, 5] - x[m, 0])} | {pm(v[m, 4] - x[m, 2])} | {pm(v[m, 3] - x[m, 0])} | {pm(v[m, 2] - x[m, 2])} |")
