"""Stream L's three ways of training the correction to frozen P7 (L3). Each starts from a table of zeros and the
same list of training arrivals (natural.py), touches nothing of P7's, and saves its table at each size with the
facts of the run. From the repository root:
    uv run python experiments/stream-l/train.py A [--sizes 10000 50000 100000]
    uv run python experiments/stream-l/train.py B [--sizes 10000]
    uv run python experiments/stream-l/train.py C [--sizes 1024]
    A  conventional TD on the correction alone: greedy play under the corrected value from an arrival to the first
       32768 or the end, afterstate TD(0) with temporal-coherence steps, 0 at the end of a game and P7's boundary
       reading when the 32768 is made
    B  model-based replay: every spawn and every legal move of the afterstates greedy play visits (and one runner-up
       a decision), swept to a fixed point with P7 valuing whatever lies outside the set; the correction is fitted
       to (swept value - P7)
    C  search-aware preference: the top two depth-3 moves of a root are each forced and P7 continues on the same new
       spawns; the correction is stepped so the better move's depth-3 value leads by a margin
A size is continuations for A and B, labelled roots for C. Tables go to data/residuals/ (not committed), facts to
data/residual-NAME.json."""
import argparse
import os
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

sys.path.insert(0, "experiments/stream-l")
import common  # noqa: E402
import residual as R  # noqa: E402
from deep_2048.agents.ntuple.network import evaluate  # noqa: E402
from deep_2048.agents.ntuple.search import _SPAWN_EXPONENTS, _SPAWN_PROBABILITIES, new_transpositions  # noqa: E402
from deep_2048.game import bitboard as bb  # noqa: E402

RATE = 0.02
PSEUDO, SWEEPS, TOLERANCE, PASSES = 8.0, 48, 1.0, 8
DRAWS, MARGIN, ANCHOR_BELOW, STEP, C_PASSES, MIN_NORM = 8, 500.0, 0.5, 0.25, 16, 1e-4
ERRORS, SQUARES, UPDATES, HITS, ENDS, STEPS = range(6)


def arrivals(block):
    """A block's gate arrivals in seed order: (seed, score, board, generator state)."""
    games = pickle.load(open(common.DATA + f"natural-{block}.pkl", "rb"))["games"]
    return [(s, games[s][0], games[s][1], games[s][3]) for s in sorted(games) if games[s][1] != 0]


# ---------------------------------------------------------------- A: TD on the correction

@njit(inline="always")
def _td_update(wp, lp, table, sums, sizes, rate, afterstate, state, target, stats):
    at = np.empty(R.TABLES, np.int64)
    R.indices(afterstate, at)
    predicted = evaluate(wp, lp, afterstate, state)
    for t in range(R.TABLES):
        predicted += table[t, at[t]]
    error = target - predicted
    for t in range(R.TABLES):
        i = at[t]
        coherence = abs(sums[t, i]) / sizes[t, i] if sizes[t, i] > 0 else 1.0
        table[t, i] += rate / R.TABLES * coherence * error
        sums[t, i] += error
        sizes[t, i] += abs(error)
    stats[ERRORS] += abs(error)
    stats[SQUARES] += error * error
    stats[UPDATES] += 1


@njit(nogil=True)
def td_continuation(wp, lp, table, sums, sizes, rate, board0, rng, stats):
    """One greedy continuation under the corrected value from an eligible board, learning as it goes."""
    board, previous, previous_state = np.uint64(board0), np.uint64(0), np.uint64(0)
    while True:
        best, chosen = -np.inf, np.uint64(0)
        for action in range(bb.NUM_ACTIONS):
            afterstate, reward = bb.move(board, action)
            if afterstate != board:
                worth = reward + R.corrected(wp, lp, table, True, afterstate, board)
                if worth > best:
                    best, chosen = worth, afterstate
        if best == -np.inf:
            if previous != 0:
                _td_update(wp, lp, table, sums, sizes, rate, previous, previous_state, 0.0, stats)
            stats[ENDS] += 1
            return
        if previous != 0:
            _td_update(wp, lp, table, sums, sizes, rate, previous, previous_state, best, stats)
        stats[STEPS] += 1
        if bb.max_exponent(chosen) >= 15:
            stats[HITS] += 1
            return
        previous, previous_state = chosen, board
        board = bb.spawn_tile_seeded(chosen, rng)


def train_a(nets, starts, sizes, name="A"):
    table, sums, magnitudes, stats = R.new_table(), np.zeros((R.TABLES, R.SIZE)), np.zeros((R.TABLES, R.SIZE)), np.zeros(6)
    began, done, curve = time.perf_counter(), 0, []
    for size in sizes:
        while done < size:
            seed, _, board, _ = starts[done % len(starts)]
            td_continuation(nets.p7.weights, nets.p7.layout, table, sums, magnitudes, RATE, np.uint64(board), common.stream(30, seed, done // len(starts)), stats)
            done += 1
            if done % 1000 == 0:
                curve.append({"continuations": done, "mean_abs_td_error": stats[ERRORS] / max(stats[UPDATES], 1), "rms_td_error": float(np.sqrt(stats[SQUARES] / max(stats[UPDATES], 1))), "hit_rate": stats[HITS] / 1000, "moves": stats[STEPS] / 1000})
                print(f"[{name}] {done:,} continuations in {time.perf_counter() - began:,.0f} s: last 1,000 make the 32768 {stats[HITS] / 1000:.1%} under greedy play, mean |TD error| {curve[-1]['mean_abs_td_error']:,.0f}, "
                      f"cells touched {np.count_nonzero(magnitudes):,}, largest correction {np.abs(table).max():,.0f}", flush=True)
                stats[:] = 0
        R.save(f"{name}-{size}", table, {"arm": "A", "continuations": size, "training_arrivals": len(starts), "rate": RATE, "seconds": round(time.perf_counter() - began), "curve": curve, "cells_touched": int(np.count_nonzero(magnitudes)),
                                         "collisions_note": "a cell is shared by every pattern that hashes to it; cells touched of 8,388,608 above"})


# ---------------------------------------------------------------- B: model-based replay

@njit(nogil=True)
def collect_continuation(wp, lp, table, on, board0, rng, out, start):
    """A greedy continuation's afterstates and one runner-up a decision, written from `start`; returns the new end
    and whether the 32768 was made."""
    board, n = np.uint64(board0), start
    while True:
        best, second, chosen, runner = -np.inf, -np.inf, np.uint64(0), np.uint64(0)
        for action in range(bb.NUM_ACTIONS):
            afterstate, reward = bb.move(board, action)
            if afterstate != board:
                worth = reward + R.corrected(wp, lp, table, on, afterstate, board)
                if worth > best:
                    second, runner = best, chosen
                    best, chosen = worth, afterstate
                elif worth > second:
                    second, runner = worth, afterstate
        if best == -np.inf:
            return n, 0
        if second > -np.inf and bb.max_exponent(runner) < 15 and n < len(out):
            out[n] = runner
            n += 1
        if bb.max_exponent(chosen) >= 15:
            return n, 1
        if n < len(out):
            out[n] = chosen
            n += 1
        board = bb.spawn_tile_seeded(chosen, rng)


@njit(inline="always")
def _find(states, board):
    low, high = 0, len(states)
    while low < high:
        middle = (low + high) // 2
        if states[middle] < board:
            low = middle + 1
        else:
            high = middle
    return low if low < len(states) and states[low] == board else -1


@njit(nogil=True)
def count(states, low, high, live):
    """How many spawns of each state from `low` to `high` have a move that stays in the set."""
    for s in range(low, high):
        afterstate, n = states[s], 0
        for i in range(bb.NUM_CELLS):
            if bb.get_cell(afterstate, i) != 0:
                continue
            for exponent in _SPAWN_EXPONENTS:
                spawned = afterstate | (exponent << np.uint64(4 * i))
                for action in range(bb.NUM_ACTIONS):
                    after, _ = bb.move(spawned, action)
                    if after != spawned and bb.max_exponent(after) < 15 and _find(states, after) >= 0:
                        n += 1
                        break
        live[s] = n


@njit(nogil=True)
def build(wp, lp, states, offsets, low, high, probability, fixed, child, reward, base, rest, anchor):
    """For the states from `low` to `high`: P7's value; for each spawn with a move that stays in the set, its
    probability, those moves, and the best move that leaves it (valued by P7, by its boundary reading at a 32768);
    and the expected value of the other spawns, 0 for one with no legal move. One child outside the set is kept a
    state as an anchor."""
    for s in range(low, high):
        afterstate = states[s]
        base[s] = evaluate(wp, lp, afterstate, afterstate)
        cell_probability, j, outside = 1.0 / bb.count_empty(afterstate), offsets[s], 0.0
        for i in range(bb.NUM_CELLS):
            if bb.get_cell(afterstate, i) != 0:
                continue
            for exponent, spawn_probability in zip(_SPAWN_EXPONENTS, _SPAWN_PROBABILITIES):
                spawned = afterstate | (exponent << np.uint64(4 * i))
                best, moves, k = -np.inf, 0, 0
                for action in range(bb.NUM_ACTIONS):
                    after, gained = bb.move(spawned, action)
                    if after == spawned:
                        continue
                    moves += 1
                    if bb.max_exponent(after) >= 15:
                        best = max(best, gained + R.boundary_value(wp, lp, after))
                        continue
                    at = _find(states, after)
                    if at >= 0:
                        child[j, k], reward[j, k] = at, gained
                        k += 1
                    else:
                        best = max(best, gained + evaluate(wp, lp, after, spawned))
                        if anchor[s] == 0:
                            anchor[s] = after
                if moves == 0:
                    best = 0.0
                if k > 0:
                    probability[j], fixed[j] = cell_probability * spawn_probability, best
                    j += 1
                else:
                    outside += cell_probability * spawn_probability * best
        rest[s] = outside


@njit(nogil=True)
def sweep(values, updated, offsets, low, high, probability, fixed, child, reward, rest):
    """One synchronous backup of the states from `low` to `high`; returns the largest change."""
    largest = 0.0
    for s in range(low, high):
        total = rest[s]
        for j in range(offsets[s], offsets[s + 1]):
            best = fixed[j]
            for k in range(4):
                if child[j, k] >= 0:
                    best = max(best, reward[j, k] + values[child[j, k]])
            total += probability[j] * best
        updated[s] = total
        largest = max(largest, abs(total - values[s]))
    return largest


@njit(nogil=True)
def cells_of(boards, low, high, out):
    at = np.empty(R.TABLES, np.int64)
    for s in range(low, high):
        R.indices(boards[s], at)
        for t in range(R.TABLES):
            out[s, t] = at[t]


def spans_of(pool, n):
    edges = np.linspace(0, n, pool._max_workers * 8 + 1).astype(np.int64)
    return list(zip(edges[:-1], edges[1:]))


def replayed(nets, pool, states, log):
    """A sorted set of afterstates swept to a fixed point: (P7's values, swept values, one anchor a state)."""
    n, spans, wp, lp = len(states), spans_of(pool, len(states)), nets.p7.weights, nets.p7.layout
    live = np.zeros(n, np.int64)
    list(pool.map(lambda span: count(states, span[0], span[1], live), spans))
    offsets = np.concatenate([[0], np.cumsum(live)]).astype(np.int64)
    spawns = int(offsets[-1])
    probability, fixed, child, reward = np.zeros(spawns, np.float32), np.zeros(spawns, np.float32), np.full((spawns, 4), -1, np.int32), np.zeros((spawns, 4), np.float32)
    base, rest, anchor = np.zeros(n), np.zeros(n), np.zeros(n, np.uint64)
    list(pool.map(lambda span: build(wp, lp, states, offsets, span[0], span[1], probability, fixed, child, reward, base, rest, anchor), spans))
    values, updated, change = base.copy(), np.zeros(n), np.inf
    for sweeps in range(1, SWEEPS + 1):
        change = max(pool.map(lambda span: sweep(values, updated, offsets, span[0], span[1], probability, fixed, child, reward, rest), spans))
        values, updated = updated, values
        if change < TOLERANCE:
            break
    log.update(states=n, spawns_with_a_move_inside=spawns, moves_inside_the_set=int((child >= 0).sum()), sweeps=sweeps, last_change=float(change), mean_shift=float((values - base).mean()), rms_shift=float(np.sqrt(((values - base) ** 2).mean())))
    return base, values, anchor


def fitted(pool, boards, targets, held_boards, held_targets, log):
    """The correction fitted to `targets` on `boards` by backfitting, each cell its rows' mean shrunk by PSEUDO
    rows, stopped at the pass with the least squared error on the held-out states."""
    cells, held_cells = np.zeros((len(boards), R.TABLES), np.int64), np.zeros((len(held_boards), R.TABLES), np.int64)
    for array, out in ((boards, cells), (held_boards, held_cells)):
        list(pool.map(lambda span: cells_of(array, span[0], span[1], out), spans_of(pool, len(array))))
    table, best, curve, predicted = np.zeros((R.TABLES, R.SIZE)), None, [], np.zeros(len(boards))
    counts = [np.bincount(cells[:, t], minlength=R.SIZE) for t in range(R.TABLES)]
    for passes in range(1, PASSES + 1):
        for t in range(R.TABLES):
            partial = targets - predicted + table[t, cells[:, t]]
            new = np.bincount(cells[:, t], weights=partial, minlength=R.SIZE) / (counts[t] + PSEUDO)
            predicted += new[cells[:, t]] - table[t, cells[:, t]]
            table[t] = new
        held_error = float(np.sqrt(((held_targets - sum(table[t, held_cells[:, t]] for t in range(R.TABLES))) ** 2).mean()))
        curve.append({"pass": passes, "training_rms": float(np.sqrt(((targets - predicted) ** 2).mean())), "held_out_rms": held_error})
        if best is None or held_error < best[0]:
            best = (held_error, passes, table.copy())
        elif passes >= best[1] + 2:
            break
    log.update(fit_curve=curve, passes_kept=best[1], held_out_rms=best[0], held_out_rms_of_zero=float(np.sqrt((held_targets**2).mean())), cells_with_rows=int(sum((c > 0).sum() for c in counts)))
    return best[2].astype(np.float32)


def collected(nets, table, starts, replicates, room):
    """The afterstates of greedy continuations of `starts` under the current correction, one for each (start,
    replicate) in `replicates`: (sorted distinct afterstates, how many made the 32768)."""
    buffer, n, hits = np.zeros(room, np.uint64), 0, 0
    held, on = (table, True) if table is not None else (np.zeros((R.TABLES, 1), np.float32), False)
    for (seed, _, board, _), replicate in replicates:
        n, hit = collect_continuation(nets.p7.weights, nets.p7.layout, held, on, np.uint64(board), common.stream(30, seed, replicate), buffer, n)
        hits += hit
    return np.unique(buffer[:n]), hits


def train_b(nets, starts, held, sizes, name="B", workers=os.cpu_count()):
    """Each size from zeros: two rounds of half the continuations, the second played under the first's correction."""
    with ThreadPoolExecutor(workers) as pool:
        for size in sizes:
            began, table, states, rounds = time.perf_counter(), None, np.zeros(0, np.uint64), []
            for half in range(2):
                log = {"round": half + 1}
                first = half * (size // 2)
                new, hits = collected(nets, table, starts, [(starts[c % len(starts)], c // len(starts)) for c in range(first, first + size // 2)], size // 2 * 1200)
                states = np.union1d(states, new)
                held_states, _ = collected(nets, table, held, [(h, r) for h in held for r in range(4)], len(held) * 4 * 1200)
                base, values, anchor = replayed(nets, pool, states, log)
                held_base, held_values, _ = replayed(nets, pool, held_states, {})
                anchors = np.setdiff1d(np.unique(anchor[anchor != 0]), states)
                table = fitted(pool, np.concatenate([states, anchors]), np.concatenate([values - base, np.zeros(len(anchors))]), held_states, held_values - held_base, log)
                log.update(continuations=size // 2, greedy_hit_rate=hits / (size // 2), anchors=len(anchors), held_out_states=len(held_states), seconds=round(time.perf_counter() - began))
                rounds.append(log)
                print(f"[{name}-{size}] round {log['round']}: {size // 2:,} continuations (greedy play makes the 32768 in {log['greedy_hit_rate']:.1%}), {log['states']:,} afterstates, {log['moves_inside_the_set']:,} moves inside the set, "
                      f"{log['sweeps']} sweeps (last change {log['last_change']:.2f}), swept − P7 mean {log['mean_shift']:+,.0f} rms {log['rms_shift']:,.0f}; fit kept pass {log['passes_kept']}, held-out rms {log['held_out_rms']:,.0f} "
                      f"against {log['held_out_rms_of_zero']:,.0f} for no correction; {log['seconds']:,} s", flush=True)
            R.save(f"{name}-{size}", table, {"arm": "B", "continuations": size, "training_arrivals": len(starts), "held_out_arrivals": len(held), "pseudo_count": PSEUDO, "rounds": rounds, "seconds": round(time.perf_counter() - began)})


# ---------------------------------------------------------------- C: search-aware preference

@njit(nogil=True)
def trace(wp, lp, board0, rng, boards, values):
    """P7's own depth-3 continuation from an eligible board to the first 32768 or the end: every board decided and
    its four move values. Returns how many."""
    board, n, tt, none = np.uint64(board0), 0, new_transpositions(), np.zeros((R.TABLES, 1), np.float32)
    while n < len(boards):
        found = R.search(wp, lp, none, False, 1, board, 3, tt)
        best = R.first_best(found)
        if best < 0:
            return n
        boards[n] = board
        values[n] = found
        n += 1
        board, _ = bb.move(board, best)
        if bb.max_exponent(board) >= 15:
            return n
        board = bb.spawn_tile_seeded(board, rng)
    return n


@njit(nogil=True)
def rollout(wp, lp, board0, action, rng):
    """A root's move forced, then P7 at depth 3 to the first 32768 or the end: the score gained, plus P7's boundary
    reading of the afterstate that holds the 32768 if it is made; and whether it was."""
    board, gained = bb.move(np.uint64(board0), action)
    total, tt, none = float(gained), new_transpositions(), np.zeros((R.TABLES, 1), np.float32)
    while True:
        if bb.max_exponent(board) >= 15:
            return total + R.boundary_value(wp, lp, board), 1
        board = bb.spawn_tile_seeded(board, rng)
        best = R.first_best(R.search(wp, lp, none, False, 1, board, 3, tt))
        if best < 0:
            return total, 0
        board, gained = bb.move(board, best)
        total += gained


@njit(nogil=True)
def gradient(wp, lp, table, board, action, tt, boards, weights, cells, coefficients):
    """A root move's depth-3 value and the table cells it rests on with their weights (cell = table * SIZE + index).
    Returns (value, cells used)."""
    found = R.search(wp, lp, table, True, 1, board, 3, tt)
    k = R.leaves(wp, lp, table, True, board, action, 3, tt, boards, weights)
    at, n = np.empty(R.TABLES, np.int64), 0
    for j in range(k):
        R.indices(boards[j], at)
        for t in range(R.TABLES):
            cells[n], coefficients[n] = t * R.SIZE + at[t], weights[j]
            n += 1
    return found[action], n


def labels(nets, starts, size, pool, name):
    """`size` roots along P7's continuations of the training arrivals, half uniform and half with a top-two gap below
    the median, each with its two best moves' returns on 2 * DRAWS shared new futures."""
    path = common.DATA + f"l3-labels-{name}-{size}.pkl"
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    began = time.perf_counter()

    def continuation(start):
        seed, _, board, state = start
        boards, values = np.zeros(1500, np.uint64), np.zeros((1500, 4))
        n = trace(nets.p7.weights, nets.p7.layout, np.uint64(board), common.restored(state), boards, values)
        return seed, boards[:n], values[:n]

    decisions = []
    for seed, boards, values in pool.map(continuation, starts):
        for move in range(len(boards)):
            ordered = np.sort(values[move][~np.isnan(values[move])])[::-1]
            if len(ordered) >= 2:
                decisions.append((seed, move, int(boards[move]), tuple(values[move]), float(ordered[0] - ordered[1])))
    rng, gaps = common.stream(32), np.array([d[4] for d in decisions])
    uniform = rng.choice(len(decisions), size // 2, replace=False)
    close = np.setdiff1d(np.flatnonzero(gaps < np.median(gaps)), uniform)
    chosen, spread = np.concatenate([uniform, rng.choice(close, size - size // 2, replace=False)]), set(uniform.tolist())

    def label(index):
        seed, move, board, values, gap = decisions[index]
        order = sorted((a for a in range(4) if not np.isnan(values[a])), key=lambda a: (-values[a], a))[:2]
        returns = np.array([[rollout(nets.p7.weights, nets.p7.layout, np.uint64(board), a, common.stream(31, seed, move, future)) for future in range(2 * DRAWS)] for a in order])
        return {"seed": seed, "move": move, "board": board, "values": values, "gap": gap, "moves": order, "returns": returns[:, :, 0], "hits": returns[:, :, 1], "close": index not in spread}

    found = list(pool.map(label, chosen.tolist()))
    data = {"roots": found, "decisions": len(decisions), "median_gap": float(np.median(gaps)), "seconds": round(time.perf_counter() - began)}
    common.write(path, data)
    return data


def train_c(nets, starts, sizes, name="C", workers=os.cpu_count()):
    began = time.perf_counter()
    with ThreadPoolExecutor(workers) as pool:
        for size in sizes:
            data = labels(nets, starts, size, pool, name)
            roots, table, tt = data["roots"], R.new_table(), new_transpositions()
            flat = table.reshape(-1)
            boards, weights, cells, coefficients = np.zeros(4096, np.uint64), np.zeros(4096), np.zeros((2, 4096 * R.TABLES), np.int64), np.zeros((2, 4096 * R.TABLES))
            named, screened, evidence = [], [], []
            for r in roots:
                first, second = r["returns"][:, :DRAWS], r["returns"][:, DRAWS:]
                difference = first[0] - first[1]
                se = difference.std(ddof=1) / np.sqrt(DRAWS)
                better = 0 if difference.mean() >= 0 else 1
                evidence.append(abs(difference.mean()) / se if se > 0 else 0.0)
                named.append(better)
                screened.append(float((second[better] - second[1 - better]).mean()))
            evidence = np.array(evidence)
            log = {"roots": len(roots), "decisions_sampled_from": data["decisions"], "median_gap": data["median_gap"], "label_seconds": data["seconds"], "trained_on": int((evidence >= ANCHOR_BELOW).sum()), "anchors": int((evidence < ANCHOR_BELOW).sum()),
                   "named_second_move": int(sum(named)), "named_move_on_other_draws": float(np.mean(screened)), "named_move_on_other_draws_se": float(np.std(screened, ddof=1) / np.sqrt(len(screened))),
                   "second_move_named_on_other_draws": float(np.mean([s for s, b in zip(screened, named) if b == 1])) if sum(named) else None, "passes": []}
            for passes in range(C_PASSES):
                short, moved, same = 0, 0.0, 0
                for i in np.argsort([r["seed"] * 10_000 + r["move"] for r in roots]):
                    r, better = roots[i], named[i]
                    q, n = np.zeros(2), np.zeros(2, np.int64)
                    for side, action in enumerate((r["moves"][better], r["moves"][1 - better])):
                        q[side], n[side] = gradient(nets.p7.weights, nets.p7.layout, table, np.uint64(r["board"]), action, tt, boards, weights, cells[side], coefficients[side])
                    if evidence[i] >= ANCHOR_BELOW:
                        wanted = min(MARGIN, abs(float((r["returns"][0, :DRAWS] - r["returns"][1, :DRAWS]).mean())))
                        deficit = (wanted - (q[0] - q[1])) * min(1.0, evidence[i])
                        if q[0] - q[1] >= wanted:
                            continue
                        short += 1
                    else:
                        base = (r["values"][r["moves"][better]] - r["values"][r["moves"][1 - better]])
                        deficit = base - (q[0] - q[1])
                    at, inverse = np.unique(np.concatenate([cells[0][: n[0]], cells[1][: n[1]]]), return_inverse=True)
                    direction = np.bincount(inverse, np.concatenate([coefficients[0][: n[0]], -coefficients[1][: n[1]]]))
                    norm = float(direction @ direction)
                    if norm < MIN_NORM:  # the two moves rest on the same leaves: no bounded step parts them
                        same += 1
                        continue
                    change = STEP * deficit / norm * direction
                    change *= min(1.0, MARGIN / np.abs(change).max())
                    flat[at] += change
                    moved += float(np.sqrt(change @ change))
                log["passes"].append({"pass": passes + 1, "roots_short_of_their_margin": short, "roots_with_no_direction": same, "mean_step": moved / len(roots), "largest_correction": float(np.abs(table).max())})
                print(f"[{name}] {size:,} roots, pass {passes + 1}: {short} of {log['trained_on']} trained roots short of their margin, largest correction {np.abs(table).max():,.0f}; {time.perf_counter() - began:,.0f} s", flush=True)
            R.save(f"{name}-{size}", table, {"arm": "C", "roots": size, "training_arrivals": len(starts), "draws": DRAWS, "margin": MARGIN, "anchor_below": ANCHOR_BELOW, "step": STEP, "log": log, "seconds": round(time.perf_counter() - began)})
            print(f"[{name}] {size:,} roots: the move named on {DRAWS} draws is worth {log['named_move_on_other_draws']:+,.0f} ± {log['named_move_on_other_draws_se']:,.0f} over the other on the other {DRAWS}; "
                  f"trained on {log['trained_on']}, {log['anchors']} anchors", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices="ABC")
    parser.add_argument("--sizes", type=int, nargs="+")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    nets = common.load("p7")
    before = common.sha(common.CHECKPOINTS["p7"][0]), R.table_sha(nets.p7.weights)
    starts = arrivals("training")
    if args.arm == "A":
        train_a(nets, starts, args.sizes or [10_000])
    elif args.arm == "B":
        train_b(nets, starts, arrivals("held-out"), args.sizes or [10_000], workers=args.workers)
    else:
        train_c(nets, starts, args.sizes or [1_024], workers=args.workers)
    assert (common.sha(common.CHECKPOINTS["p7"][0]), R.table_sha(nets.p7.weights)) == before, "P7 changed during training"
    print(f"P7's file and arrays are unchanged ({before[0][:12]}, {before[1][:12]})")
