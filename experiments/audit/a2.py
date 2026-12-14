"""A2: the optimised composite search against the slow reference (slow.py) and against the original code (dual.py),
on the sampled real roots and on boards made to cross the 32768 at each of the three decisions. From the repository root:
    uv run python experiments/audit/a2.py [SLOW_ROOTS_PER_PART]      default 100"""
import sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from experiments.audit import player, ref, slow
from experiments.audit.roots import load
from deep_2048.agents.ntuple.search import _search, has_two_top_tiles, new_transpositions
from deep_2048.game import bitboard as bb

NAMES = ("before the first 16384", "16384, first three quarters", "16384, last quarter", "after the 32768")


@njit(nogil=True)
def original(w0, lay0, wa, la, board):
    """The move values the original code computes for a real board, set up as dual.py's game() sets them up."""
    root = board
    if bb.max_exponent(board) >= 15:
        missing = bb.largest_gap(board)
        for i in range(16):
            if missing > 0 and bb.get_cell(board, i) > missing:
                root -= np.uint64(1) << np.uint64(4 * i)
    if bb.max_exponent(root) >= 14:
        return ref.dual(wa, la, wa, la, 0.0, 1 if bb.max_exponent(board) == 14 else 0, 1.0, 0.0, root, 3, new_transpositions())
    return _search(w0, lay0, root, 3, 0.0, new_transpositions())


@njit(nogil=True)
def experimental(w0, lay0, wa, la, flags, board):
    return player.decide(w0, lay0, wa, la, flags, 3, board, new_transpositions())


@njit
def potential(board):
    total = 0
    for i in range(16):
        e = bb.get_cell(board, i)
        if e > 0:
            total += (1 << e) * (e - 1)
    return total


@njit(nogil=True)
def accounted_game(w0, lay0, wa, la, rng):
    """A reference game with its rewards checked against the potential: (score, potential gained less 4 a spawned 4,
    moves whose reward is not the potential they add)."""
    bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    table, score, start, fours, wrong = new_transpositions(), 0, potential(board), 0, 0
    while True:
        best = player.first_best(player.decide(w0, lay0, wa, la, 0, 3, board, table))
        if best < 0:
            return score, potential(board) - start - 4 * fours, wrong
        after, reward = bb.move(board, best)
        wrong += reward != potential(after) - potential(board)
        score += reward
        board = bb.spawn_tile_seeded(after, rng)
        fours += potential(board) - potential(after) == 4
        if has_two_top_tiles(board):
            return score, potential(board) - start - 4 * fours, wrong


def close(p, q, tolerance=1e-9):
    """Whether two rows of move values agree: the same moves legal, and values within a relative tolerance."""
    p, q = np.array([np.nan if v is None else v for v in p], float), np.array([np.nan if v is None else v for v in q], float)
    return bool((np.isnan(p) == np.isnan(q)).all() and np.allclose(p[~np.isnan(p)], q[~np.isnan(q)], rtol=tolerance, atol=1e-6))


def crossing(first):
    """A board whose bottom row makes the first 32768 on the first, second or third move to the left."""
    row = {1: [14, 14, 3, 1], 2: [13, 13, 14, 1], 3: [12, 12, 13, 14]}[first]
    return [[1, 3, 0, 2], [5, 2, 6, 0], [7, 9, 4, 3], row]


if __name__ == "__main__":
    each = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    saved = np.load("experiments/audit/data/roots.npz")
    boards, stages = saved["boards"], saved["stages"]
    alive = np.array([not bb.is_game_over(b) for b in boards])
    boards, stages = boards[alive], stages[alive]
    e, a = load()
    w = (e.weights, e.layout, a.weights, a.layout)
    original(*w, boards[0]), experimental(*w, 0, boards[0])

    print(f"== the experimental player (flags 0) against the original code, {len(boards):,} roots")
    with ThreadPoolExecutor() as pool:
        first = np.array(list(pool.map(lambda b: original(*w, b), boards)))
        second = np.array(list(pool.map(lambda b: experimental(*w, 0, b), boards)))
    same = ((first == second) | (np.isnan(first) & np.isnan(second))).all(axis=1)
    print(f"all four move values bit for bit the same at {same.sum():,} of {len(boards):,} roots")

    print("== exact ties and near ties between the best two moves (original code)")
    ordered = np.sort(np.where(np.isnan(first), -np.inf, first), axis=1)
    two = ordered[:, 2] > -np.inf
    gap = (ordered[:, 3] - ordered[:, 2])[two]
    print(f"roots with two or more legal moves {two.sum():,}: exact ties {(gap == 0).sum()}, within 1e-6 {(gap < 1e-6).sum()}, within 1 point {(gap < 1).sum()}, within 100 points {(gap < 100).sum()}; median gap {np.median(gap):,.0f}")

    print("== move values under the board's 8 symmetries (experimental player, flags 0)")
    worst, checked = 0.0, 0
    for s in range(4):
        for board in boards[stages == s][:each]:
            base = np.sort(experimental(*w, 0, board))
            for image in bb.symmetries(board)[1:]:
                other = np.sort(experimental(*w, 0, np.uint64(image)))
                assert (np.isnan(base) == np.isnan(other)).all()
                worst = max(worst, float(np.nanmax(np.abs(base - other) / np.maximum(1, np.abs(base)))))
                checked += 1
    print(f"{checked:,} symmetric images of {4 * each} roots: the sorted move values agree to a relative {worst:.1e}")

    print(f"== the slow reference against the optimised search, {each} roots a part")
    began = time.perf_counter()
    main, late = slow.SlowNetwork(ref.MAIN), slow.SlowNetwork(ref.SPLIT512)
    for s in range(4):
        agree, worst, legal = 0, 0.0, 0
        part = boards[stages == s][:each]
        for board in part:
            reference, fast = slow.values(slow.to_grid(board), main, late), experimental(*w, 0, board)
            agree += close(reference, fast)
            p = np.array([np.nan if v is None else v for v in reference])
            legal += int((np.isnan(p) == np.isnan(fast)).all())
            worst = max(worst, float(np.nanmax(np.abs(p - fast) / np.maximum(1, np.abs(fast)))))
        print(f"{NAMES[s]}: {agree} of {len(part)} roots agree on every move's value (largest relative difference {worst:.1e}), legal moves the same at {legal}; {time.perf_counter() - began:,.0f} s so far", flush=True)

    print("== terminal leaves at 0: the slow reference against the experimental player, at the roots where a1.py found a value changes")
    found = np.load("experiments/audit/data/a1.npz")
    changed = np.flatnonzero(np.nanmin(found["fixed"] - found["reference"], axis=1) < 0)
    agree = sum(close(slow.values(slow.to_grid(b), main, late, terminal=True), experimental(*w, player.TERMINAL, b)) for b in found["boards"][changed])
    print(f"{agree} of {len(changed)} roots agree on every move's value")

    print("== the first 32768 made on the first, second or third move of the search (synthetic boards)")
    for first_move in (1, 2, 3):
        grid = crossing(first_move)
        board = np.uint64(slow.pack(grid))
        reference, fast = slow.values(grid, main, late), experimental(*w, 0, board)
        print(f"32768 on move {first_move}: slow {['-' if v is None else f'{v:,.2f}' for v in reference]}, optimised {[f'{v:,.2f}' for v in fast]}, original code the same as optimised {bool(((original(*w, board) == fast) | np.isnan(fast)).all())}, agree {close(reference, fast)}")

    print("== rewards against the potential, 20 whole reference games (seeds 0 to 19)")
    with ThreadPoolExecutor() as pool:
        games = list(pool.map(lambda seed: accounted_game(*w, np.random.default_rng(seed)), range(20)))
    print(f"score equals the potential gained less 4 a spawned 4 in {sum(g[0] == g[1] for g in games)} of 20 games; moves whose reward is not the potential they add: {sum(g[2] for g in games)}")
