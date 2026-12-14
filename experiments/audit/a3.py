"""A3.1: the halved tree the reference searches after a 32768 beside the real tree, on the sampled real roots. For each
root the two trees are walked together while the halved board is still the real one halved above the root's gap, and
every move where they part is counted. Then the root's moves are valued again by the real tree three ways
(shadow.real_values: B, C, D). From the repository root:
    uv run python experiments/audit/a3.py [ROOTS]      default all 4,000 in data/roots.npz"""
import sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from experiments.audit import player, shadow
from experiments.audit.roots import load
from deep_2048.agents.ntuple.network import evaluate
from deep_2048.agents.ntuple.search import _SPAWN_EXPONENTS, _SPAWN_PROBABILITIES, new_transpositions
from deep_2048.game import bitboard as bb

# acc: moves in the tree where the two boards still match, moves that fill the gap, moves where the trees part (a merge
# on the halved board the real one lacks), of those the moves the real board cannot make at all, leaves still matched,
# matched leaves the player would read otherwise once real (halved above their own gap), merges of two 2**gap tiles
EDGES, FILLS, PARTS, ILLEGAL, LEAVES, REREAD, CROSSINGS, N_ACC = 0, 1, 2, 3, 4, 5, 6, 7


@njit
def halved_state(w, lay, board, depth):
    """The reference's value of a board of the halved tree, by itself: used below a move where the trees part."""
    best = -np.inf
    for action in range(bb.NUM_ACTIONS):
        after, reward = bb.move(board, action)
        if after != board:
            best = max(best, reward + (evaluate(w, lay, after, board) if depth == 1 else halved_chance(w, lay, after, depth - 1)))
    return best if best > -np.inf else 0.0


# Inlined into the function it recurses with, as search.py does: numba can abort at run time on mutual recursion
@njit(inline="always")
def halved_chance(w, lay, afterstate, depth):
    cell_probability = 1.0 / bb.count_empty(afterstate)
    expected = 0.0
    for i in range(bb.NUM_CELLS):
        if bb.get_cell(afterstate, i) != 0:
            continue
        for exponent, spawn_probability in zip(_SPAWN_EXPONENTS, _SPAWN_PROBABILITIES):
            expected += cell_probability * spawn_probability * halved_state(w, lay, afterstate | (exponent << np.uint64(4 * i)), depth)
    return expected


# Inlined, so the recursion is between two functions only: numba aborted at run time on the cycle of three
@njit(inline="always")
def edge(w, lay, gap, real, halved, action, depth, acc):
    """One move from a matched pair of boards: (legal on the halved board, the reference's value of it, and for the
    reference's own line below it the chance it passes a move where the trees part, a move or spawn that fills the gap,
    and a leaf the player would read otherwise)."""
    halved_after, reward = bb.move(halved, action)
    if halved_after == halved:
        return False, 0.0, 0.0, 0.0, 0.0
    real_after, _, _, fills, crossings = shadow.moved(real, action, gap)
    acc[CROSSINGS] += crossings
    if bb.shift_above(real_after, gap, -1) != halved_after:
        acc[PARTS] += 1
        acc[ILLEGAL] += real_after == real
        value = evaluate(w, lay, halved_after, halved) if depth == 1 else halved_chance(w, lay, halved_after, depth - 1)
        return True, reward + value, 1.0, 0.0, 0.0
    acc[EDGES] += 1
    acc[FILLS] += fills > 0
    if depth == 1:
        reread = player.halved_above_gap(real_after) != halved_after
        acc[LEAVES] += 1
        acc[REREAD] += reread
        return True, reward + evaluate(w, lay, halved_after, halved), 0.0, 1.0 if fills > 0 else 0.0, 1.0 if reread else 0.0
    value, parts, filled, reread = matched_chance(w, lay, gap, real_after, halved_after, depth - 1, acc)
    return True, reward + value, parts, 1.0 if fills > 0 else filled, reread


@njit
def matched_state(w, lay, gap, real, halved, depth, acc):
    best, parts, filled, reread = -np.inf, 0.0, 0.0, 0.0
    for action in range(bb.NUM_ACTIONS):
        legal, value, p, f, r = edge(w, lay, gap, real, halved, action, depth, acc)
        if legal and value > best:
            best, parts, filled, reread = value, p, f, r
    if best == -np.inf:
        return 0.0, 0.0, 0.0, 0.0
    return best, parts, filled, reread


# Inlined into the function it recurses with, as search.py does: numba can abort at run time on mutual recursion
@njit(inline="always")
def matched_chance(w, lay, gap, real_after, halved_after, depth, acc):
    cell_probability = 1.0 / bb.count_empty(halved_after)
    value = parts = filled = reread = 0.0
    for i in range(bb.NUM_CELLS):
        if bb.get_cell(halved_after, i) != 0:
            continue
        for exponent, spawn_probability in zip(_SPAWN_EXPONENTS, _SPAWN_PROBABILITIES):
            spawn = exponent << np.uint64(4 * i)
            v, p, f, r = matched_state(w, lay, gap, real_after | spawn, halved_after | spawn, depth, acc)
            chance = cell_probability * spawn_probability
            value += chance * v
            parts += chance * p
            filled += chance * (1.0 if exponent == gap else f)  # a spawned 4 fills a gap at the 4
            reread += chance * r
    return value, parts, filled, reread


@njit(nogil=True)
def walk(w, lay, board):
    """For a real board holding a 32768 whose gap is the 4 or larger: per move, the reference's value and its line's
    chances (see edge); the counts; and each move's value by the real tree as candidates B, C and D."""
    gap, halved = bb.largest_gap(board), player.halved_above_gap(board)
    out, acc = np.full((4, 4), np.nan), np.zeros(N_ACC)
    for action in range(bb.NUM_ACTIONS):
        legal, value, parts, filled, reread = edge(w, lay, gap, board, halved, action, 3, acc)
        if legal:
            out[0, action], out[1, action], out[2, action], out[3, action] = value, parts, filled, reread
    candidates = np.full((3, 4), np.nan)
    for mode in range(3):
        candidates[mode] = shadow.real_values(w, lay, mode, board, 3)
    return out, acc, candidates


if __name__ == "__main__":
    saved = np.load("experiments/audit/data/roots.npz")
    boards = saved["boards"][saved["stages"] == 3]
    boards = boards[: int(sys.argv[1])] if len(sys.argv) > 1 else boards
    boards = np.array([b for b in boards if not bb.is_game_over(b)], np.uint64)
    gaps = np.array([bb.largest_gap(b) for b in boards])
    print(f"{len(boards):,} real roots after the 32768. The root's gap (largest missing tile):")
    print("  " + ", ".join(f"{1 << g if g else 'none'}: {(gaps == g).mean():.1%}" for g in sorted(set(gaps), reverse=True)))
    e, a = load()
    w = (a.weights, a.layout)
    kept = gaps >= 2
    print(f"{(gaps == 0).sum()} roots have no gap (searched unhalved) and {(gaps == 1).sum()} have it at the 2 (every spawned 4 then reads as a 2 on the halved board): left out of the walk below")
    boards, gaps = boards[kept], gaps[kept]
    walk(*w, boards[0])
    began = time.perf_counter()
    with ThreadPoolExecutor() as pool:
        walked = list(pool.map(lambda b: walk(*w, b), boards))
        reference = np.array(list(pool.map(lambda b: player.decide(e.weights, e.layout, a.weights, a.layout, 0, 3, b, new_transpositions()), boards)))
    out, acc, candidates = np.array([x[0] for x in walked]), np.array([x[1] for x in walked]), np.array([x[2] for x in walked])
    value, parts, filled, reread = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
    print(f"{len(boards):,} roots walked in {time.perf_counter() - began:,.0f} s; the walk's reference values are the player's: {bool(np.allclose(np.nan_to_num(value), np.nan_to_num(reference), rtol=1e-12))}")
    rows, best = np.arange(len(boards)), np.nanargmax(value, axis=1)
    fill_root, part_root = acc[:, FILLS] > 0, acc[:, PARTS] > 0
    print(f"\nroots whose tree holds a move that fills the gap: {fill_root.mean():.1%}; a move where the trees part: {part_root.mean():.1%}; of the {int(acc[:, PARTS].sum()):,} such moves the real board cannot make {acc[:, ILLEGAL].sum() / max(acc[:, PARTS].sum(), 1):.1%} at all; merges of two gap-sized tiles in matched trees: {int(acc[:, CROSSINGS].sum())}")
    print(f"matched leaves the player would read otherwise once real: {acc[:, REREAD].sum() / acc[:, LEAVES].sum():.2%} of all, at {(acc[:, REREAD] > 0).mean():.1%} of roots")
    print("\n| Roots | n | Played move's line passes a parting move (mean chance) | Roots where it can | Line fills the gap (mean chance) | Line ends on a leaf read otherwise (mean chance) |\n|---|---:|---:|---:|---:|---:|")
    for label, m in (("all", np.ones(len(boards), bool)), ("tree can fill the gap", fill_root), ("tree holds a parting move", part_root)):
        print(f"| {label} | {m.sum():,} | {parts[rows, best][m].mean():.3%} | {(parts[rows, best][m] > 0).mean():.1%} | {filled[rows, best][m].mean():.2%} | {reread[rows, best][m].mean():.2%} |")
    names = ("B: real moves, leaves halved above the root's gap", "C: real moves, leaves halved above their own gap", "D: C with real rewards (the earlier OWN)")
    print("\n| Candidate | Roots whose best move differs from the reference's | Among roots whose tree can fill the gap | Among roots with a parting move | Reference value the reference gives up by the candidate's move (mean where they differ) | Played move's value, candidate minus reference (mean) |\n|---|---:|---:|---:|---:|---:|")
    for mode in range(3):
        c = candidates[:, mode]
        other = np.nanargmax(c, axis=1)
        differs = other != best
        given_up = (value[rows, best] - value[rows, other])[differs]
        print(f"| {names[mode]} | {differs.sum()} of {len(boards):,} ({differs.mean():.2%}) | {differs[fill_root].mean():.2%} of {fill_root.sum():,} | {differs[part_root].mean():.2%} of {part_root.sum():,} | {given_up.mean() if len(given_up) else 0:,.0f} | {(c[rows, best] - value[rows, best]).mean():+,.1f} |")
    print("\nBy the root's gap: roots, share with a parting move in the tree, share where B's best move differs, share where C's does")
    for g in sorted(set(gaps), reverse=True):
        m = gaps == g
        print(f"  gap {1 << g:>6}: {m.sum():>5,}  {part_root[m].mean():>6.1%}  {(np.nanargmax(candidates[:, 0], axis=1) != best)[m].mean():>6.1%}  {(np.nanargmax(candidates[:, 1], axis=1) != best)[m].mean():>6.1%}")
    np.savez("experiments/audit/data/a3.npz", boards=boards, gaps=gaps, out=out, acc=acc, candidates=candidates)
