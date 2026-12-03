"""How well does a network's value tell a last-stretch board's moves apart, and the tiles that could spawn after a move?
Predictions against games played out, in aggregate (one played-out game says little: it makes the 32768 or it does not).

Roots: POLICY's greedy games give their first board with 16384, 8192, 4096 and 2048 all on it (as cross.py's entry finds them); POLICY
at depth 3 carries each on to the 32768 or the end, and one of that game's decisions, drawn evenly, is the root. With
OFF=1 in the environment the root is then moved two random legal moves (and spawns) on: a board the search looks at but
play does not reach. For every legal move of a root and every tile that could spawn after it, POLICY plays greedily on
to the 32768 or the end, ROLLOUTS times in each of two batches. A game is worth its rewards plus W for the 32768 (what
POLICY values a new 32768 at). Two batches, so that a product across them is free of the played-out games' noise.

Each NET then predicts the same things: a move's value with no search (q1) and at depth 3 (q3), and each spawned
board's value (its best move's, no search). Printed for each, moves compared within a root and spawns within a move:
the spread it predicts, the true spread, the slope of truth on prediction (1: a predicted point is a real point; below
1: it sees differences that are not there), their correlation, what its chosen move is truly worth above the
root's average move, and how far its best move truly beats its second best against the gap it predicts. A NET other than POLICY predicts its own play's value, not POLICY's: read its slope with that in
mind. From the repository root:
    uv run python experiments/search/calibrate.py POLICY.npz GAMES ROLLOUTS NAME=NET.npz [NAME=NET.npz ...]"""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import evaluate, with_repeated_halving
from deep_2048.agents.ntuple.search import _search, new_transpositions
from deep_2048.game import bitboard as bb

W, SPAWNS = 219_000.0, 30  # 15 empty cells at most after a move, a 2 or a 4 in each


@njit(nogil=True)
def greedy(w, lay, board):
    """(afterstate, reward, reward + value) of the best move with no search; a value of -inf if none is legal."""
    best, best_after, best_reward = -np.inf, board, 0
    for a in range(4):
        after, reward = bb.move(board, a)
        if after != board:
            v = reward + evaluate(w, lay, after, board)
            if v > best:
                best, best_after, best_reward = v, after, reward
    return best_after, best_reward, best


@njit(nogil=True)
def entry(w, lay, rng):
    """A greedy game's first board with a 16384 on top and nothing missing down to the 2048 (0 if it never gets there)."""
    board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    while True:
        top = bb.max_exponent(board)
        if top == 14 and bb.largest_gap(board) < 11:
            return board
        after, _, value = greedy(w, lay, board)
        if top > 14 or value == -np.inf:
            return np.uint64(0)
        board = bb.spawn_tile_seeded(after, rng)


@njit(nogil=True)
def rollout(w, lay, board, rng):
    """Greedy from `board` to the 32768 or the game's end: (made it, rewards)."""
    total = 0
    while True:
        after, reward, value = greedy(w, lay, board)
        if value == -np.inf:
            return 0.0, total
        total += reward
        if bb.max_exponent(after) >= 15:
            return 1.0, total
        board = bb.spawn_tile_seeded(after, rng)


@njit(nogil=True)
def root_of(w, lay, board, off, rng):
    """One of a depth 3 game's decisions from `board` on, drawn evenly; moved two random moves on if `off`. 0 if that ends it."""
    board = np.uint64(board)  # from Python it arrives as an int64
    table, kept, n = new_transpositions(), board, 0
    while bb.max_exponent(board) <= 14:
        values = _search(w, lay, board, 3, 0.0, table)
        best = -1
        for a in range(4):
            if not np.isnan(values[a]) and (best < 0 or values[a] > values[best]):
                best = a
        if best < 0:
            break
        n += 1
        if rng.random() < 1.0 / n:
            kept = board
        board = bb.spawn_tile_seeded(bb.move(board, best)[0], rng)
    for _ in range(2 * off):
        legal = [a for a in range(4) if bb.move(kept, a)[0] != kept]
        if len(legal) == 0 or bb.max_exponent(kept) > 14:
            return np.uint64(0)
        kept = bb.spawn_tile_seeded(bb.move(kept, legal[int(rng.random() * len(legal))])[0], rng)
    return kept if bb.max_exponent(kept) <= 14 and greedy(w, lay, kept)[2] > -np.inf else np.uint64(0)  # a root has a move to make


@njit(nogil=True)
def truth(w, lay, root, rollouts, rng):
    """For each move of `root` (NaN reward if not legal) and each spawn after it (chance 0 for the unused rows): the
    spawned board, its chance, and for each batch the share of its played-out games that make the 32768 and their mean rewards."""
    rewards, states, chance = np.full(4, np.nan), np.zeros((4, SPAWNS), np.uint64), np.zeros((4, SPAWNS))
    made, gained = np.zeros((4, SPAWNS, 2)), np.zeros((4, SPAWNS, 2))
    for a in range(4):
        after, reward = bb.move(root, a)
        if after == root:
            continue
        rewards[a] = reward
        if bb.max_exponent(after) >= 15:  # the move makes the 32768: one certain outcome
            chance[a, 0], made[a, 0, :] = 1.0, 1.0
            continue
        empty, k = bb.count_empty(after), 0
        for i in range(16):
            if bb.get_cell(after, i) != 0:
                continue
            for exponent, p in ((1, 1.0 - bb.SPAWN_FOUR_PROBABILITY), (2, bb.SPAWN_FOUR_PROBABILITY)):
                states[a, k], chance[a, k] = after | (np.uint64(exponent) << np.uint64(4 * i)), p / empty
                for batch in range(2):
                    for _ in range(rollouts):
                        m, g = rollout(w, lay, states[a, k], rng)
                        made[a, k, batch] += m / rollouts
                        gained[a, k, batch] += g / rollouts
                k += 1
    return rewards, states, chance, made, gained


@njit(nogil=True)
def predict(w, lay, root, states):
    """A network's value of each move of `root` with no search and at depth 3, and of each spawned board (0: none, or the game is over there)."""
    q1, q3 = _search(w, lay, root, 1, 0.0, new_transpositions()), _search(w, lay, root, 3, 0.0, new_transpositions())
    u = np.zeros(states.shape)
    for a in range(4):
        for k in range(SPAWNS):
            if states[a, k] != 0:
                value = greedy(w, lay, states[a, k])[2]
                u[a, k] = value if value > -np.inf else 0.0
    return q1, q3, u


def compare(predicted, true, weight, groups):
    """Rows are items; `true` has a column for each batch; items are compared within their group, by `weight`. Returns
    (predicted spread, true spread, slope of truth on prediction, correlation), spreads as weighted standard deviations."""
    total = np.bincount(groups, weight)
    centre = lambda v: v - (np.bincount(groups, weight * v) / total)[groups]
    p, t1, t2 = centre(predicted), centre(true[:, 0]), centre(true[:, 1])
    var_p, var_t, cov = (weight * p * p).sum() / weight.sum(), (weight * t1 * t2).sum() / weight.sum(), (weight * p * (t1 + t2) / 2).sum() / weight.sum()
    return var_p ** .5, max(var_t, 0) ** .5, cov / var_p, cov / (var_p * max(var_t, 1e-9)) ** .5


def with_error(predicted, true, weight, groups, roots, rng):
    """compare(), each number with a standard error from resampling roots (`roots`: every row's root)."""
    rows = [np.flatnonzero(roots == r) for r in np.unique(roots)]
    draws = []
    for _ in range(200):
        pick = [rows[i] for i in rng.integers(len(rows), size=len(rows))]
        idx = np.concatenate(pick)
        regroup = np.concatenate([groups[r] + (groups.max() + 1) * j for j, r in enumerate(pick)])  # a root drawn twice is two roots
        draws.append(compare(predicted[idx], true[idx], weight[idx], np.unique(regroup, return_inverse=True)[1]))
    return " | ".join(f"{v:,.2f} ± {e:,.2f}" if v < 10 else f"{v:,.0f} ± {e:,.0f}" for v, e in zip(compare(predicted, true, weight, groups), np.std(draws, axis=0)))


if __name__ == "__main__":
    games, rollouts, off = int(sys.argv[2]), int(sys.argv[3]), int(os.environ.get("OFF", 0))
    load = lambda path: (lambda net: (net.weights, with_repeated_halving(net.layout) if net.downgrade_tile and net.downgrade_rule == "gap" else net.layout))(NTupleNetwork.load(path)[0])
    w, lay = load(sys.argv[1])
    pool, t, rng = ThreadPoolExecutor(8), time.perf_counter(), np.random.default_rng(5)
    starts = [np.uint64(b) for b in pool.map(lambda s: entry(w, lay, np.random.default_rng(s)), range(games)) if b != 0]
    roots = [np.uint64(b) for b in pool.map(lambda i: root_of(w, lay, starts[i], off, np.random.default_rng([3, i])), range(len(starts))) if b != 0]
    found = list(pool.map(lambda i: truth(w, lay, roots[i], rollouts, np.random.default_rng([9, i])), range(len(roots))))
    rewards, states, chance, made, gained = (np.array(x) for x in zip(*found))
    print(f"{len(roots):,} roots{' two random moves off the game' if off else ''} from {games:,} games, {int((chance > 0).sum()):,} spawned boards, {2 * rollouts} games played out from each, {time.perf_counter() - t:.0f} s\n", flush=True)
    worth = gained + W * made  # root, move, spawn, batch
    legal = ~np.isnan(rewards)
    move_true = rewards[:, :, None] + (chance[:, :, :, None] * worth).sum(2)  # root, move, batch
    move_made = (chance[:, :, :, None] * made).sum(2)
    r_m, a_m = np.nonzero(legal)
    r_s, a_s, k_s = np.nonzero((chance > 0) & (states != 0))
    print(f"Truth: a root's moves differ by {compare(move_true[r_m, a_m, 0], move_true[r_m, a_m], np.ones(len(r_m)), r_m)[1]:,.0f} (sd) in worth and {100 * compare(move_made[r_m, a_m, 0], move_made[r_m, a_m], np.ones(len(r_m)), r_m)[1]:.2f} points in the chance of the 32768; "
          f"{move_made[r_m, a_m].mean():.1%} of the played-out games make it\n")
    header = "| Network | Predicted spread | True spread | Slope of truth on prediction | Correlation |\n|---|---|---|---|---|"
    lines = {"moves, no search": [], "moves, depth 3": [], "spawns after a move": [], "chosen": []}
    saved = {"roots": np.array(roots), "rewards": rewards, "states": states, "chance": chance, "made": made, "gained": gained}
    mean_true = np.array([move_true[r, legal[r]].mean() for r in range(len(roots))])
    for spec in sys.argv[4:]:
        name, path = spec.split("=")
        nw, nlay = load(path)
        q1, q3, u = (np.array(x) for x in zip(*pool.map(lambda i: predict(nw, nlay, roots[i], states[i]), range(len(roots)))))
        saved |= {f"{name}-q1": q1, f"{name}-q3": q3, f"{name}-u": u}
        lines["moves, no search"].append(f"| {name} | {with_error(q1[r_m, a_m], move_true[r_m, a_m], np.ones(len(r_m)), r_m, r_m, rng)} |")
        lines["moves, depth 3"].append(f"| {name} | {with_error(q3[r_m, a_m], move_true[r_m, a_m], np.ones(len(r_m)), r_m, r_m, rng)} |")
        lines["spawns after a move"].append(f"| {name} | {with_error(u[r_s, a_s, k_s], worth[r_s, a_s, k_s], chance[r_s, a_s, k_s], 4 * r_s + a_s, r_s, rng)} |")
        gain = [move_true[np.arange(len(roots)), np.nanargmax(q, axis=1)].mean(1) - mean_true for q in (q1, q3)]
        conv = [move_made[np.arange(len(roots)), np.nanargmax(q, axis=1)].mean(1) for q in (q1, q3)]
        se = lambda v: v.std(ddof=1) / len(v) ** .5
        two = np.flatnonzero(legal.sum(1) >= 2)
        gaps = []  # its best move against its second best, where there are two: the gap it predicts and the true one
        for q in (q1, q3):
            order = np.argsort(np.where(np.isnan(q), -np.inf, q), axis=1)[two]
            real = move_true[two, order[:, -1]].mean(1) - move_true[two, order[:, -2]].mean(1)
            gaps.append(f"{(q[two, order[:, -1]] - q[two, order[:, -2]]).mean():,.0f} | {real.mean():+,.0f} ± {se(real):,.0f}")
        lines["chosen"].append(f"| {name} | {gain[0].mean():+,.0f} ± {se(gain[0]):,.0f} | {gain[1].mean():+,.0f} ± {se(gain[1]):,.0f} | {(gain[1] - gain[0]).mean():+,.0f} ± {se(gain[1] - gain[0]):,.0f} | {conv[0].mean():.2%} | {conv[1].mean():.2%} | {gaps[0]} | {gaps[1]} |")
        del nw
    for title in ("moves, no search", "moves, depth 3", "spawns after a move"):
        print(f"{title}:\n\n{header}\n" + "\n".join(lines[title]) + "\n")
    print("What the chosen move is truly worth above the root's average move, and the chance of the 32768 after it:\n\n| Network | No search | Depth 3 | Depth 3 minus no search | 32768 after its no-search move | after its depth 3 move | Best minus second best, no search: predicted | true | At depth 3: predicted | true |\n|---|---|---|---|---|---|---|---|---|---|\n" + "\n".join(lines["chosen"]))
    np.savez_compressed(f"experiments/paired-games/games/calibrate-{os.path.basename(os.path.dirname(sys.argv[1]))}{'-off' if off else ''}-{games}-{rollouts}.npz", **saved)
    print(f"\n{time.perf_counter() - t:.0f} s")
