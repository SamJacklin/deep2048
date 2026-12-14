"""A4: what each family of weights adds to the value, and whether the value jumps when the small-tile tables switch on
or off. Residuals are r + V(next afterstate) - V(afterstate), each afterstate read as the player reads it at the horizon,
along reference depth 3 games, along greedy games, and on branches of the depth 3 tree at the sampled roots. From the
repository root:
    uv run python experiments/audit/a4.py [GAMES]      default 24 depth 3 games (seeds 0 on) and ten times as many greedy"""
import sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from experiments.audit import player, ref, shadow, slow
from experiments.audit.roots import load
from deep_2048.agents.ntuple.network import AREA_WEIGHTS, _shape_index, _weight_index, evaluate, small_index, weight_indices
from deep_2048.agents.ntuple.search import _SPAWN_EXPONENTS, _SPAWN_PROBABILITIES, has_two_top_tiles, new_transpositions
from deep_2048.game import bitboard as bb

NAMES = ("before the first 16384", "16384, first three quarters", "16384, last quarter", "after the 32768")
# a transition's record: stage, residual, change in tuples', strips' and shapes' sums, change in strips read and shapes
# read, merges making a 128, merges making a 256, whether the reading changed (network, 32768 at the horizon or the
# root's gap), weight, small tables the afterstate before reads, then of the move that made that afterstate: its change
# in small tables read, merges making a 128, merges making a 256, whether its reading changed
FIELDS = 16
# a change of the root's gap after the 32768: old gap, new gap, the new afterstate's value halved above the old gap,
# halved above the new, the halved board's potential under each
GAP_FIELDS = 6


@njit
def families(w, lay, board):
    """(tuples' sum, strips' sum, shapes' sum, strips read, shapes read) of the value of a board as evaluate() reads it."""
    tuple_board = bb.downgrade(board, lay.sharing.downgrade_exponent, lay.sharing.downgrade_repeat, lay.sharing.downgrade_rule)
    tuples = strips = shapes = 0.0
    strips_read = shapes_read = 0
    for s in bb.symmetries(tuple_board):
        for t in range(len(lay.offsets)):
            tuples += w[_weight_index(lay, t, s)]
    small, cells, sizes, limits, offsets = lay.sharing.small_offset, lay.sharing.shape_cells, lay.sharing.shape_sizes, lay.sharing.shape_limits, lay.sharing.shape_offsets
    for s in bb.symmetries(board):
        top, middle = small_index(s, 0, 7), small_index(s >> np.uint64(16), 0, 7)
        if top >= 0:
            strips += w[small + top]
            strips_read += 1
        if middle >= 0:
            strips += w[small + AREA_WEIGHTS + middle]
            strips_read += 1
        for t in range(len(sizes)):
            index = _shape_index(s, cells[t], sizes[t], limits[t])
            if index >= 0:
                shapes += w[small + offsets[t] + index]
                shapes_read += 1
    return tuples, strips, shapes, strips_read, shapes_read


@njit
def components(w, lay, board):
    """The value of a board by table: each six-tuple, the top strip, the middle strip, each nine-cell shape. Returns
    (sums, reads) in that order."""
    tuple_board = bb.downgrade(board, lay.sharing.downgrade_exponent, lay.sharing.downgrade_repeat, lay.sharing.downgrade_rule)
    tuples, shapes = len(lay.offsets), len(lay.sharing.shape_sizes)
    sums, reads = np.zeros(tuples + 2 + shapes), np.zeros(tuples + 2 + shapes, np.int64)
    for s in bb.symmetries(tuple_board):
        for t in range(tuples):
            sums[t] += w[_weight_index(lay, t, s)]
            reads[t] += 1
    small, cells, sizes, limits, offsets = lay.sharing.small_offset, lay.sharing.shape_cells, lay.sharing.shape_sizes, lay.sharing.shape_limits, lay.sharing.shape_offsets
    for s in bb.symmetries(board):
        top, middle = small_index(s, 0, 7), small_index(s >> np.uint64(16), 0, 7)
        if top >= 0:
            sums[tuples] += w[small + top]
            reads[tuples] += 1
        if middle >= 0:
            sums[tuples + 1] += w[small + AREA_WEIGHTS + middle]
            reads[tuples + 1] += 1
        for t in range(shapes):
            index = _shape_index(s, cells[t], sizes[t], limits[t])
            if index >= 0:
                sums[tuples + 2 + t] += w[small + offsets[t] + index]
                reads[tuples + 2 + t] += 1
    return sums, reads


@njit
def as_read(board, action):
    """(the afterstate of a real board's move as the player's evaluator is given it, whether the second network reads it)."""
    root, late, boundary = player.prepare(board)
    after = bb.move(root, action)[0]
    if boundary and bb.max_exponent(after) >= 15:
        after = player.halved_above_gap(after)
    return after, late


@njit
def read(w0, lay0, wa, la, board, action):
    """A real board's move as the player reads it: (legal, reward on the scale searched, the afterstate's families,
    a code for the reading: the network, whether the afterstate was read halved for its 32768, the root's gap after a 32768)."""
    root, late, boundary = player.prepare(board)
    after, reward = bb.move(root, action)
    if after == root:
        return False, 0, (0.0, 0.0, 0.0, 0, 0), 0
    code = 100 * late + (bb.largest_gap(board) if bb.max_exponent(board) >= 15 else 0)
    if boundary and bb.max_exponent(after) >= 15:
        code += bb.largest_gap(after)
        after = player.halved_above_gap(after)
    if late:
        return True, reward, families(wa, la, after), code
    return True, reward, families(w0, lay0, after), code


@njit
def potential(board):
    total = 0
    for i in range(16):
        e = bb.get_cell(board, i)
        if e:
            total += (e - 1) << e
    return total


@njit(nogil=True)
def trajectory(w0, lay0, wa, la, depth, rng, out, gaps):
    """Play a reference game at `depth` and write one record a move after the first into `out`, and one a change of the
    root's gap after the 32768 into `gaps`; return how many of each."""
    bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    table, n, stage, have, changes = new_transpositions(), 0, 0, False, 0
    before, before_code = (0.0, 0.0, 0.0, 0, 0), 0
    last = np.zeros(4)
    while True:
        top = bb.max_exponent(board)
        if top >= 15:
            stage = 3
        elif top == 14:
            stage = 2 if stage == 2 or bb.largest_gap(board) < 12 else 1
        best = player.first_best(player.decide(w0, lay0, wa, la, 0, depth, board, table))
        if best < 0:
            return n, changes
        _, reward, now, code = read(w0, lay0, wa, la, board, best)
        if have and n < len(out):
            out[n, 0], out[n, 1] = stage, reward + now[0] + now[1] + now[2] - (before[0] + before[1] + before[2])
            out[n, 2], out[n, 3], out[n, 4] = now[0] - before[0], now[1] - before[1], now[2] - before[2]
            out[n, 5], out[n, 6] = now[3] - before[3], now[4] - before[4]
            out[n, 7], out[n, 8] = shadow.moved(board, best, 7)[3], shadow.moved(board, best, 8)[3]
            out[n, 9], out[n, 10] = code != before_code, 1.0
            out[n, 11] = before[3] + before[4]
            out[n, 12:16] = last
            last[0], last[1], last[2], last[3] = out[n, 5] + out[n, 6], out[n, 7], out[n, 8], out[n, 9]
            n += 1
            if code != before_code and before_code > 100 and code > 100 and changes < len(gaps):
                old, new = before_code - 100, code - 100
                after = bb.move(board, best)[0]
                fixed, fresh = bb.shift_above(after, old, -1), bb.shift_above(after, new, -1)
                gaps[changes, 0], gaps[changes, 1] = old, new
                gaps[changes, 2], gaps[changes, 3] = evaluate(wa, la, fixed, fixed), evaluate(wa, la, fresh, fresh)
                gaps[changes, 4], gaps[changes, 5] = potential(fixed), potential(fresh)
                changes += 1
        before, before_code, have = now, code, True
        board = bb.spawn_tile_seeded(bb.move(board, best)[0], rng)
        if has_two_top_tiles(board):
            return n, changes


@njit(nogil=True)
def branches(w0, lay0, wa, la, board, stage, out):
    """The depth 3 tree's first two levels at a real root: for each legal move and each spawn after it, the residual to
    the best next move by reward plus value, weighted by the spawn's chance. Returns the records written."""
    root, late, boundary = player.prepare(board)
    n = 0
    for action in range(bb.NUM_ACTIONS):
        after, _ = bb.move(root, action)
        if after == root:
            continue
        before = families(wa, la, after) if late else families(w0, lay0, after)
        cell_probability = 1.0 / bb.count_empty(after)
        for i in range(bb.NUM_CELLS):
            if bb.get_cell(after, i) != 0:
                continue
            for exponent, spawn_probability in zip(_SPAWN_EXPONENTS, _SPAWN_PROBABILITIES):
                spawned = after | (exponent << np.uint64(4 * i))
                best_value, best_action, best_now, best_reward = -np.inf, -1, (0.0, 0.0, 0.0, 0, 0), 0
                for second in range(bb.NUM_ACTIONS):
                    following, reward = bb.move(spawned, second)
                    if following == spawned:
                        continue
                    leaf = player.halved_above_gap(following) if boundary and bb.max_exponent(following) >= 15 else following
                    now = families(wa, la, leaf) if late else families(w0, lay0, leaf)
                    if reward + now[0] + now[1] + now[2] > best_value:
                        best_value, best_action, best_now, best_reward = reward + now[0] + now[1] + now[2], second, now, reward
                if best_action < 0 or n >= len(out):
                    continue
                out[n, 0], out[n, 1] = stage, best_value - (before[0] + before[1] + before[2])
                out[n, 2], out[n, 3], out[n, 4] = best_now[0] - before[0], best_now[1] - before[1], best_now[2] - before[2]
                out[n, 5], out[n, 6] = best_now[3] - before[3], best_now[4] - before[4]
                out[n, 7], out[n, 8] = shadow.moved(spawned, best_action, 7)[3], shadow.moved(spawned, best_action, 8)[3]
                out[n, 9], out[n, 10] = 0, cell_probability * spawn_probability
                out[n, 11] = before[3] + before[4]
                n += 1
    return n


def table(records, title):
    """Residuals by part of the game and by what the move did to the small-tile tables."""
    print(f"\n{title}\n| Part of the game | Transition | n | Mean residual (± 1 se) | Mean \\|residual\\| | Tuples' sum, mean change | Strips' | Shapes' |\n|---|---|---:|---:|---:|---:|---:|---:|")
    reads = records[:, 5] + records[:, 6]
    same, held = records[:, 9] == 0, records[:, 11]
    kinds = (("all", np.ones(len(records), bool)), ("no change in the small tables read", (reads == 0) & same), ("fewer read", (reads < 0) & same), ("more read", (reads > 0) & same),
             ("makes a 128", (records[:, 7] > 0) & same), ("makes a 256", (records[:, 8] > 0) & same), ("the reading changes", ~same),
             ("from an afterstate reading no small table", (held == 0) & same), ("reading 1 to 8", (held >= 1) & (held <= 8) & same), ("reading 9 to 24", (held >= 9) & (held <= 24) & same), ("reading 25 or more", (held >= 25) & same),
             ("the move after one with fewer read", (records[:, 12] < 0) & same), ("the move after one with more read", (records[:, 12] > 0) & same),
             ("the move after one making a 128", (records[:, 13] > 0) & same), ("the move after one making a 256", (records[:, 14] > 0) & same), ("the move after the reading changes", (records[:, 15] > 0) & same))
    for stage in range(4):
        for kind, m in kinds:
            m = m & (records[:, 0] == stage)
            if m.sum() < 30:
                continue
            x, weight = records[m, 1], records[m, 10] / records[m, 10].sum()
            mean = (weight * x).sum()
            se = ((weight ** 2 * (x - mean) ** 2).sum()) ** .5
            print(f"| {NAMES[stage]} | {kind} | {m.sum():,} | {mean:+,.0f} ± {se:,.0f} | {(weight * np.abs(x)).sum():,.0f} | {(weight * records[m, 2]).sum():+,.0f} | {(weight * records[m, 3]).sum():+,.0f} | {(weight * records[m, 4]).sum():+,.0f} |")


if __name__ == "__main__":
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    e, a = load()
    w = (e.weights, e.layout, a.weights, a.layout)
    saved = np.load("experiments/audit/data/roots.npz")
    keep = np.concatenate([np.flatnonzero(saved["stages"] == s)[:1250] for s in range(4)])
    boards, stages = saved["boards"][keep], saved["stages"][keep]

    print("== the families' sums against evaluate() and the slow reference")
    main, late = slow.SlowNetwork(ref.MAIN), slow.SlowNetwork(ref.SPLIT512)
    worst = 0.0
    for board in boards[::125]:
        for weights, layout, network in ((e.weights, e.layout, main), (a.weights, a.layout, late)):
            mine, theirs = families(weights, layout, board), network.parts(slow.to_grid(board))
            assert mine[3:] == theirs[3:]
            worst = max(worst, abs(sum(mine[:3]) - evaluate(weights, layout, board, board)), max(abs(p - q) for p, q in zip(mine[:3], theirs[:3])))
    print(f"{2 * len(boards[::125])} board and network pairs: the three sums agree with the slow reference's and add up to evaluate() within {worst:.1e}; the tables read are the same")

    print("\n== what each family adds, at the sampled roots' afterstates as the player reads them (the move it plays)")
    print("| Part of the game | Value | Tuples | Strips | Shapes | Strips read (of 16) | Shapes read (of 24) | Weights read | Different weights |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in range(4):
        rows = []
        for board in boards[stages == s]:
            if bb.is_game_over(board):
                continue
            best = player.first_best(player.decide(*w, 0, 3, board, new_transpositions()))
            _, _, f, _ = read(*w, board, best)
            root, is_late, _ = player.prepare(board)
            root = np.uint64(root)
            indices = weight_indices(a.layout if is_late else e.layout, np.uint64(bb.move(root, best)[0]), root)
            rows.append((sum(f[:3]), *f, len(indices), len(np.unique(indices))))
        r = np.array(rows)
        print(f"| {NAMES[s]} | {r[:, 0].mean():,.0f} | {r[:, 1].mean():,.0f} | {r[:, 2].mean():,.0f} | {r[:, 3].mean():,.0f} | {r[:, 4].mean():.1f} | {r[:, 5].mean():.1f} | {r[:, 6].mean():.1f} | {r[:, 7].mean():.1f} |")

    labels = [f"six-tuple {t + 1}" for t in range(len(a.layout.offsets))] + ["top strip", "middle strip"] + [f"nine-cell shape {t + 1}" for t in range(len(a.layout.sharing.shape_sizes))]
    by_stage = []
    for s in range(4):
        sums, reads = [], []
        for board in boards[stages == s]:
            if bb.is_game_over(board):
                continue
            after, is_late = as_read(board, player.first_best(player.decide(*w, 0, 3, board, new_transpositions())))
            c = components(a.weights, a.layout, np.uint64(after)) if is_late else components(e.weights, e.layout, np.uint64(after))
            sums.append(c[0]), reads.append(c[1])
        by_stage.append((np.array(sums), np.array(reads)))
    print("\n== the same by table: mean sum over the 8 symmetries (mean number of the 8 read; share of afterstates where the table is read at all)")
    print("| Table | " + " | ".join(NAMES) + " |\n|---|" + "---:|" * 4)
    for k, label in enumerate(labels):
        print(f"| {label} | " + " | ".join(f"{sums[:, k].mean():+,.0f} ({reads[:, k].mean():.1f}; {(reads[:, k] > 0).mean():.0%})" for sums, reads in by_stage) + " |")

    after32 = saved["boards"][saved["stages"] == 3]
    differ = sum(families(a.weights, a.layout, np.uint64(player.halved_above_gap(b)))[1:] != families(a.weights, a.layout, b)[1:] for b in after32)
    smallest = min(int(bb.largest_gap(b)) for b in after32)
    print(f"\n== the small-tile tables after the 32768: read from the halved board they give another sum or count than from the real board at {differ} of {len(after32):,} roots (the smallest gap among them is the {1 << smallest}; a tile is halved only above the gap, and the tables read no cell above 128)")

    began = time.perf_counter()
    def play(job):
        depth, seed = job
        out, gaps = np.zeros((80_000, FIELDS)), np.zeros((200, GAP_FIELDS))
        n, changes = trajectory(*w, depth, np.random.default_rng(seed), out, gaps)
        return out[:n], gaps[:changes]
    trajectory(*w, 1, np.random.default_rng(0), np.zeros((10, FIELDS)), np.zeros((10, GAP_FIELDS)))
    with ThreadPoolExecutor() as pool:
        played = list(pool.map(play, [(3, seed) for seed in range(games)]))
        deep, deep_gaps = np.concatenate([g[0] for g in played]), np.concatenate([g[1] for g in played])
        played = list(pool.map(play, [(1, seed) for seed in range(10 * games)]))
        greedy, greedy_gaps = np.concatenate([g[0] for g in played]), np.concatenate([g[1] for g in played])
        out = np.zeros((len(boards), 200, FIELDS))
        counts = list(pool.map(lambda i: branches(*w, boards[i], stages[i], out[i]), range(len(boards))))
    tree = np.concatenate([out[i, :n] for i, n in enumerate(counts)])
    print(f"\n{games} depth 3 games ({len(deep):,} moves), {10 * games} greedy games ({len(greedy):,} moves) and {len(tree):,} tree branches at {len(boards):,} roots in {time.perf_counter() - began:,.0f} s")
    table(deep, "Along the reference's depth 3 games")
    table(greedy, "Along greedy games of the same two networks")
    table(tree, "On branches of the depth 3 tree: each legal move, each spawn, the best next move by reward plus value")
    print("\n== a change of the root's gap after the 32768: the same real afterstate valued halved above the old gap and above the new")
    print("| Games | Old gap | New gap | n | Value above the old gap | above the new | Difference (± 1 se) | The halved board's potential, difference |\n|---|---:|---:|---:|---:|---:|---:|---:|")
    for label, g in (("depth 3", deep_gaps), ("greedy", greedy_gaps)):
        pairs = sorted({(int(a), int(b)) for a, b in g[:, :2]}, reverse=True)
        for old, new in [(0, 0)] + pairs:
            m = np.ones(len(g), bool) if old == 0 else (g[:, 0] == old) & (g[:, 1] == new)
            if m.sum() < 10:
                continue
            d = g[m, 3] - g[m, 2]
            print(f"| {label} | {'all' if old == 0 else 1 << old} | {'all' if old == 0 else 1 << new} | {m.sum():,} | {g[m, 2].mean():,.0f} | {g[m, 3].mean():,.0f} | {d.mean():+,.0f} ± {d.std(ddof=1) / m.sum() ** .5:,.0f} | {(g[m, 5] - g[m, 4]).mean():+,.0f} |")
    np.savez_compressed("experiments/audit/data/a4.npz", deep_gaps=deep_gaps, greedy_gaps=greedy_gaps)
