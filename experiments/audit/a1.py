"""A1.2: afterstates at the search horizon after which every spawn ends the game, on the sampled real roots. For each
root the whole depth 3 tree is walked without a table, valuing every leaf as the reference does and again with such
leaves at 0. From the repository root:
    uv run python experiments/audit/a1.py [ROOTS_PER_PART]      default all in data/roots.npz (1,250 a part)"""
import sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from experiments.audit import player, ref
from experiments.audit.roots import load
from deep_2048.agents.ntuple.search import _SPAWN_EXPONENTS, _SPAWN_PROBABILITIES, new_transpositions
from deep_2048.game import bitboard as bb

# acc: leaves, terminal leaves, their value summed, their |value| summed, their largest value, leaves where one spawn
# of the two ends the game, their value summed, last decisions in the tree, last decisions whose chosen leaf is terminal
N_ACC = 9


@njit
def _state(w, lay, boundary, board, depth, acc):
    """(reference value, value with terminal leaves at 0, chance that the reference's own choices end on a terminal leaf)"""
    best, best_fixed, mass, chosen_terminal = -np.inf, -np.inf, 0.0, False
    for action in range(bb.NUM_ACTIONS):
        afterstate, reward = bb.move(board, action)
        if afterstate == board:
            continue
        if depth == 1:
            value = player.leaf(w, lay, boundary, 0, afterstate, board)
            deaths, spawns = player.spawn_deaths(afterstate)
            terminal = spawns > 0 and deaths == spawns
            acc[0] += 1
            if terminal:
                acc[1] += 1
                acc[2] += value
                acc[3] += abs(value)
                acc[4] = max(acc[4], value)
            elif deaths > 0:
                acc[5] += 1
                acc[6] += value
            fixed, below = (0.0 if terminal else value), (1.0 if terminal else 0.0)
        else:
            value, fixed, below = _chance(w, lay, boundary, afterstate, depth - 1, acc)
        if reward + value > best:
            best, mass, chosen_terminal = reward + value, below, depth == 1 and below == 1.0
        best_fixed = max(best_fixed, reward + fixed)
    if best == -np.inf:
        return 0.0, 0.0, 0.0
    if depth == 1:
        acc[7] += 1
        acc[8] += chosen_terminal
    return best, best_fixed, mass


@njit
def _chance(w, lay, boundary, afterstate, depth, acc):
    cell_probability = 1.0 / bb.count_empty(afterstate)
    value = fixed = mass = 0.0
    for i in range(bb.NUM_CELLS):
        if bb.get_cell(afterstate, i) != 0:
            continue
        for exponent, spawn_probability in zip(_SPAWN_EXPONENTS, _SPAWN_PROBABILITIES):
            v, f, m = _state(w, lay, boundary, afterstate | (exponent << np.uint64(4 * i)), depth, acc)
            value += cell_probability * spawn_probability * v
            fixed += cell_probability * spawn_probability * f
            mass += cell_probability * spawn_probability * m
    return value, fixed, mass


@njit(nogil=True)
def walk(w0, lay0, wa, la, board):
    """Per move: the reference value, the value with terminal leaves at 0, and the chance the reference's line ends on a
    terminal leaf; then the counts in acc. A move that changes nothing is NaN."""
    root, late, boundary = player.prepare(board)
    out, acc = np.full((3, 4), np.nan), np.zeros(N_ACC)
    for action in range(bb.NUM_ACTIONS):
        afterstate, reward = bb.move(root, action)
        if afterstate != root:
            if late:
                v, f, m = _chance(wa, la, boundary, afterstate, 2, acc)
            else:
                v, f, m = _chance(w0, lay0, False, afterstate, 2, acc)
            out[0, action], out[1, action], out[2, action] = reward + v, reward + f, m
    return out, acc


@njit(nogil=True)
def with_table(w0, lay0, wa, la, flags, board):
    return player.decide(w0, lay0, wa, la, flags, 3, board, new_transpositions())


if __name__ == "__main__":
    saved = np.load("experiments/audit/data/roots.npz")
    boards, stages = saved["boards"], saved["stages"]
    each = int(sys.argv[1]) if len(sys.argv) > 1 else 1250
    keep = np.concatenate([np.flatnonzero(stages == s)[:each] for s in range(4)])
    boards, stages = boards[keep], stages[keep]
    e, a = load()
    walk(e.weights, e.layout, a.weights, a.layout, boards[0]), with_table(e.weights, e.layout, a.weights, a.layout, 0, boards[0])
    began = time.perf_counter()
    with ThreadPoolExecutor() as pool:
        walked = list(pool.map(lambda b: walk(e.weights, e.layout, a.weights, a.layout, b), boards))
        tabled = np.array(list(pool.map(lambda b: with_table(e.weights, e.layout, a.weights, a.layout, 0, b), boards)))
        fixed_tabled = np.array(list(pool.map(lambda b: with_table(e.weights, e.layout, a.weights, a.layout, player.TERMINAL, b), boards)))
    out, acc = np.array([w[0] for w in walked]), np.array([w[1] for w in walked])
    reference, fixed, mass = out[:, 0], out[:, 1], out[:, 2]
    same = lambda p, q: bool(((p == q) | (np.isnan(p) & np.isnan(q))).all())
    print(f"{len(boards):,} roots in {time.perf_counter() - began:,.0f} s. The walk without a table gives the player's values with a table exactly: reference {same(reference, tabled)}, with terminal leaves at 0 {same(fixed, fixed_tabled)}")
    alive = ~np.isnan(reference).all(axis=1)  # the sample includes each game's last board, which has no move
    print(f"{(~alive).sum()} roots are the last board of their game and are left out")
    boards, stages, reference, fixed, mass, acc = boards[alive], stages[alive], reference[alive], fixed[alive], mass[alive], acc[alive]
    best, best_fixed = np.nanargmax(reference, axis=1), np.nanargmax(fixed, axis=1)
    rows = np.arange(len(boards))
    change = fixed - reference
    print(f"largest terminal leaf value {acc[:, 4].max():,.0f}; roots where any move's value changes {(np.nanmin(change, axis=1) < 0).sum()} of {len(boards):,}")
    names = ("before the first 16384", "16384, first three quarters", "16384, last quarter", "after the 32768 (halved root)")
    print("\n| Part of the game | Roots | Leaves a root | Terminal leaves, share of all | Roots with one | Mean value the network gives them | Leaves with one spawn of two ending it, share | Their mean value |\n|---|---:|---:|---:|---:|---:|---:|---:|")
    for s in range(4):
        m = stages == s
        t = acc[m]
        print(f"| {names[s]} | {m.sum():,} | {t[:, 0].mean():,.0f} | {t[:, 1].sum() / t[:, 0].sum():.4%} | {(t[:, 1] > 0).mean():.1%} | {t[:, 2].sum() / max(t[:, 1].sum(), 1):,.0f} | {t[:, 5].sum() / t[:, 0].sum():.4%} | {t[:, 6].sum() / max(t[:, 5].sum(), 1):,.0f} |")
    print("\n| Part of the game | Last decisions whose chosen leaf is terminal, share | Chance the played move's line ends on one (mean) | Roots where it is above 0 | Played move's value, mean change | Largest change of any move | Roots whose best move changes | Reference value given up there (mean) |\n|---|---:|---:|---:|---:|---:|---:|---:|")
    for s in range(4):
        m = stages == s
        t = acc[m]
        played_change = change[rows, best][m]
        moved = m & (best != best_fixed)
        given_up = (reference[rows, best] - reference[rows, best_fixed])[moved]
        print(f"| {names[s]} | {t[:, 8].sum() / t[:, 7].sum():.4%} | {mass[rows, best][m].mean():.5%} | {(mass[rows, best][m] > 0).mean():.1%} | {played_change.mean():+,.1f} | {np.nanmin(change[m]):+,.0f} | {moved.sum()} of {m.sum():,} | {given_up.mean() if len(given_up) else 0:,.0f} |")
    np.savez("experiments/audit/data/a1.npz", boards=boards, stages=stages, reference=reference, fixed=fixed, mass=mass, acc=acc)
