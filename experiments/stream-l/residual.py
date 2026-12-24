"""Stream L's correction to frozen P7 (L3): V(x) = V_P7(x) + R(x) at the leaves of a depth-3 search whose real
root holds a 16384 as its largest tile and has mass at least 31,744. R is eight hashed tables of 2**20 float32
(8,388,608 weights, 32 MiB), kept apart from P7's arrays and read from the real afterstate turned to the largest of
its eight packed symmetries:
    0-2  two neighbouring rows, every rank (rows 0-1, 1-2, 2-3)
    3-4  two neighbouring columns, every rank (columns 0-1, 2-3)
    5    the board with ranks below 512 blanked: where the large tiles sit
    6    the board with ranks from 512 up set to one symbol: the small tiles and the empty cells
    7    which neighbouring pairs are equal, which cells are empty, and the largest equal pair's rank
Each feature's 64-bit pattern is multiplied by its table's odd constant and the top 20 bits index the table. A leaf
that holds a 32768 keeps P7's boundary reading and gets no correction; nothing is corrected after the first 32768.

The search here is dual.py's with BETA=0, SHARE=1 and no GOAL, plus the correction at the leaves; with a table of
zeros it returns dual.py's values exactly. The original stays the parity oracle (test_residual.py)."""
import hashlib
import json
import os
import sys

import numpy as np
from numba import njit

sys.path.insert(0, "experiments/stream-l")
import common  # noqa: E402
from deep_2048.agents.ntuple.network import evaluate  # noqa: E402
from deep_2048.agents.ntuple.search import _HASH_MULTIPLIER, _SPAWN_EXPONENTS, _SPAWN_PROBABILITIES, _TABLE_BITS, _search, has_two_top_tiles, new_transpositions  # noqa: E402
from deep_2048.game import bitboard as bb  # noqa: E402

VERSION = "r8x20-v1"
TABLES, BITS = 8, 20
SIZE = 1 << BITS
WEIGHTS = TABLES * SIZE
P7_LATE_WEIGHTS, SPLIT512_LATE_WEIGHTS = 265_256_590, 288_832_981
MULTIPLIERS = np.array([0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0xD6E8FEB86659FD93, 0xFF51AFD7ED558CCD, 0xC4CEB9FE1A85EC53, 0x94D049BB133111EB, 0xBF58476D1CE4E5B9], np.uint64)
LEFT_COLUMNS, RIGHT_COLUMNS = np.uint64(0x00FF00FF00FF00FF), np.uint64(0xFF00FF00FF00FF00)
OVER, MADE32, TWO32, MOVED = 0, 2, 3, 4
REASONS = {OVER: "no legal move", TWO32: "two 32768s (capped)"}
MOVES, ELIGIBLE = 0, 1
_dual, _halved_above_gap = common.dual, common.halved_above_gap
assert WEIGHTS <= SPLIT512_LATE_WEIGHTS - P7_LATE_WEIGHTS


@njit(inline="always")
def canonical(board):
    """The largest of the board's eight packed symmetries."""
    best = board
    for other in bb.symmetries(board):
        if other > best:
            best = other
    return best


@njit(inline="always")
def patterns(board, out):
    """The eight features' 64-bit patterns of a real afterstate."""
    c = canonical(board)
    large, small, pairs, empties, top_pair = np.uint64(0), np.uint64(0), np.uint64(0), np.uint64(0), 0
    bit = 0
    for i in range(16):
        e = bb.get_cell(c, i)
        shift = np.uint64(4 * i)
        if e >= 9:
            large |= np.uint64(e) << shift
            small |= np.uint64(15) << shift
        else:
            small |= np.uint64(e) << shift
        if e == 0:
            empties |= np.uint64(1) << np.uint64(i)
        if i % 4 < 3:
            if e != 0 and e == bb.get_cell(c, i + 1):
                pairs |= np.uint64(1) << np.uint64(bit)
                top_pair = max(top_pair, e)
            bit += 1
        if i < 12:
            if e != 0 and e == bb.get_cell(c, i + 4):
                pairs |= np.uint64(1) << np.uint64(bit)
                top_pair = max(top_pair, e)
            bit += 1
    out[0] = c & np.uint64(0xFFFFFFFF)
    out[1] = (c >> np.uint64(16)) & np.uint64(0xFFFFFFFF)
    out[2] = c >> np.uint64(32)
    out[3] = c & LEFT_COLUMNS
    out[4] = c & RIGHT_COLUMNS
    out[5] = large
    out[6] = small
    out[7] = pairs | (empties << np.uint64(24)) | (np.uint64(top_pair) << np.uint64(40))


@njit(inline="always")
def indices(board, out):
    """The eight table cells a real afterstate reads."""
    keys = np.empty(TABLES, np.uint64)
    patterns(board, keys)
    for t in range(TABLES):
        out[t] = ((keys[t] + np.uint64(t + 1)) * MULTIPLIERS[t]) >> np.uint64(64 - BITS)


@njit(inline="always")
def value(table, board):
    """R(x): the sum of the eight cells the afterstate reads."""
    at = np.empty(TABLES, np.int64)
    indices(board, at)
    total = 0.0
    for t in range(TABLES):
        total += table[t, at[t]]
    return total


@njit(inline="always")
def boundary_value(wa, la, afterstate):
    """P7's reading of an afterstate that holds a 32768 while the board searched from holds none."""
    halved = _halved_above_gap(afterstate)
    return evaluate(wa, la, halved, halved)


@njit(inline="always")
def corrected(wa, la, table, on, afterstate, state):
    """The corrected value of an afterstate reached from a real board that holds no 32768."""
    if bb.max_exponent(afterstate) >= 15:
        return boundary_value(wa, la, afterstate)
    total = evaluate(wa, la, afterstate, state)
    if on:
        total += value(table, afterstate)
    return total


@njit
def _state_r(wa, la, table, on, boundary, board, depth, tt):
    best = -np.inf
    for action in range(bb.NUM_ACTIONS):
        afterstate, reward = bb.move(board, action)
        if afterstate != board:
            best = max(best, reward + _afterstate_r(wa, la, table, on, boundary, afterstate, board, depth - 1, tt))
    return best if best > -np.inf else 0.0


@njit(inline="always")
def _afterstate_r(wa, la, table, on, boundary, afterstate, state, depth, tt):
    """dual.py's _afterstate with BETA=0, SHARE=1 and no GOAL, plus the correction at an eligible leaf."""
    if depth == 0:
        if boundary & 1 and bb.max_exponent(afterstate) >= 15:
            return boundary_value(wa, la, afterstate)
        total = evaluate(wa, la, afterstate, state)
        if on and bb.max_exponent(afterstate) < 15:
            total += value(table, afterstate)
        return total
    slot = (afterstate * _HASH_MULTIPLIER + np.uint64(depth)) >> np.uint64(64 - _TABLE_BITS)
    search = tt.current[0]
    if tt.searches[slot] == search and tt.boards[slot] == afterstate and tt.depths[slot] == depth:
        return tt.values[slot]
    cell_probability = 1.0 / bb.count_empty(afterstate)
    expected = 0.0
    for i in range(bb.NUM_CELLS):
        if bb.get_cell(afterstate, i) != 0:
            continue
        for exponent, spawn_probability in zip(_SPAWN_EXPONENTS, _SPAWN_PROBABILITIES):
            spawned = afterstate | (exponent << np.uint64(4 * i))
            expected += cell_probability * spawn_probability * _state_r(wa, la, table, on, boundary, spawned, depth, tt)
    tt.boards[slot], tt.depths[slot], tt.values[slot], tt.searches[slot] = afterstate, depth, expected, search
    return expected


@njit
def search(wa, la, table, on, boundary, board, depth, tt):
    """The four moves' depth-`depth` values from a real board, NaN for an illegal move: dual.py's _dual with the
    correction read at the leaves when `on`."""
    tt.current[0] += 1
    values = np.full(bb.NUM_ACTIONS, np.nan)
    for action in range(bb.NUM_ACTIONS):
        afterstate, reward = bb.move(board, action)
        if afterstate != board:
            values[action] = reward + _afterstate_r(wa, la, table, on, boundary, afterstate, board, depth - 1, tt)
    return values


@njit
def _collect(wa, la, table, on, boundary, afterstate, state, depth, probability, tt, boards, weights, count):
    if depth == 0:
        if bb.max_exponent(afterstate) < 15:
            boards[count[0]], weights[count[0]] = afterstate, probability
            count[0] += 1
        return
    cell_probability = 1.0 / bb.count_empty(afterstate)
    for i in range(bb.NUM_CELLS):
        if bb.get_cell(afterstate, i) != 0:
            continue
        for exponent, spawn_probability in zip(_SPAWN_EXPONENTS, _SPAWN_PROBABILITIES):
            spawned = afterstate | (exponent << np.uint64(4 * i))
            best, reply = -np.inf, np.uint64(0)
            for action in range(bb.NUM_ACTIONS):
                after, reward = bb.move(spawned, action)
                if after != spawned:
                    worth = reward + _afterstate_r(wa, la, table, on, boundary, after, spawned, depth - 1, tt)
                    if worth > best:
                        best, reply = worth, after
            if best > -np.inf:
                _collect(wa, la, table, on, boundary, reply, spawned, depth - 1, probability * cell_probability * spawn_probability, tt, boards, weights, count)


@njit
def leaves(wa, la, table, on, board, action, depth, tt, boards, weights):
    """The corrected leaves a root move's depth-`depth` value rests on, with the best reply taken at every board
    inside the tree: each leaf's afterstate and its probability. The move's value moves by the probability-weighted
    change in those leaves' corrections while the replies stay the same. Returns how many."""
    tt.current[0] += 1
    count = np.zeros(1, np.int64)
    afterstate, _ = bb.move(board, action)
    _collect(wa, la, table, on, 1, afterstate, board, depth - 1, 1.0, tt, boards, weights, count)
    return count[0]


@njit
def real_mass(board):
    total = 0
    for i in range(16):
        exponent = bb.get_cell(board, i)
        if exponent > 0:
            total += 1 << exponent
    return total


@njit(inline="always")
def eligible(board):
    """Whether a real board's search reads the correction."""
    return bb.max_exponent(board) == 14 and real_mass(board) >= common.GATE_MASS


@njit
def first_best(values):
    best = -1
    for a in range(4):
        if not np.isnan(values[a]) and (best < 0 or values[a] > values[best]):
            best = a
    return best


@njit(nogil=True)
def leg(w0, l0, wl, ll, table, on, wf, lf, depth, to32, max_moves, board0, score0, rng, counts):
    """A game from a board to its next stop: (score, board, why). Main searches before the first 16384, the late
    network `wl` from there to the first 32768 (with the correction at eligible roots when `on`) and the finisher
    `wf` after it, each as the reference player does. Board 0 deals a new game."""
    board, score, made = np.uint64(board0), score0, 0
    if board == 0:
        bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
        board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    early, late, post = new_transpositions(), new_transpositions(), new_transpositions()
    while True:
        top = bb.max_exponent(board)
        if top < 14:
            values = _search(w0, l0, board, depth, 0.0, early)
        elif top >= 15:
            values = _dual(wf, lf, wf, lf, 0.0, 0, 1.0, 0.0, _halved_above_gap(board), depth, post)
        elif on and real_mass(board) >= common.GATE_MASS:
            values = search(wl, ll, table, True, 1, board, depth, late)
            counts[ELIGIBLE] += 1
        else:
            values = _dual(wl, ll, wl, ll, 0.0, 1, 1.0, 0.0, board, depth, late)
        best = first_best(values)
        if best < 0:
            return score, board, OVER
        board, reward = bb.move(board, best)
        score += reward
        counts[MOVES] += 1
        made += 1
        board = bb.spawn_tile_seeded(board, rng)
        if has_two_top_tiles(board):
            return score, board, TWO32
        if to32 and bb.max_exponent(board) >= 15:
            return score, board, MADE32
        if max_moves > 0 and made >= max_moves:
            return score, board, MOVED


def largest(board, why):
    return 1 << (bb.MAX_EXPONENT + 1) if why == TWO32 else 1 << bb.max_exponent(np.uint64(board))


def new_table():
    return np.zeros((TABLES, SIZE), np.float32)


def play(nets, late, finisher, table, board, score, rng, full=True):
    """A game carried on from a real board: `late` to the first 32768 (corrected if `table` is given), `finisher`
    after it. {"first32": (score, board, moves, state) or None, "to32": (score, largest tile, board, moves),
    "end": (score, largest tile, board, moves, why) or None, "eligible": corrected searches}."""
    on, counts = table is not None, np.zeros(2, np.int64)
    held = table if on else np.zeros((TABLES, 1), np.float32)
    args = (nets.main.weights, nets.main.layout, late.weights, late.layout, held, on, finisher.weights, finisher.layout, 3)
    score, board, why = leg(*args, True, 0, np.uint64(board), score, rng, counts)
    score, board = int(score), int(board)
    record = {"first32": None, "end": None, "to32": (score, largest(board, why), board, int(counts[MOVES]))}
    if why == MADE32:
        record["first32"] = (score, board, int(counts[MOVES]), rng.bit_generator.state)
        if full:
            score, board, why = leg(*args, False, 0, np.uint64(board), score, rng, counts)
            score, board = int(score), int(board)
    if why != MADE32:
        record["end"] = (score, largest(board, why), board, int(counts[MOVES]), REASONS[why])
    record["eligible"] = int(counts[ELIGIBLE])
    return record


def finish(nets, finisher, first32):
    """A game finished from its first 32768 by `finisher` as the reference player would: (score, largest tile,
    board, moves, why)."""
    score, board, moves, state = first32
    counts, none = np.zeros(2, np.int64), np.zeros((TABLES, 1), np.float32)
    score, board, why = leg(nets.main.weights, nets.main.layout, finisher.weights, finisher.layout, none, False, finisher.weights, finisher.layout, 3, False, 0, np.uint64(board), score, common.restored(state), counts)
    return int(score), largest(int(board), why), int(board), moves + int(counts[MOVES]), REASONS[why]


def table_sha(table):
    return hashlib.sha256(np.ascontiguousarray(table).tobytes()).hexdigest()


def save(name, table, facts):
    """A correction's table under data/residuals/ (not committed) and its facts beside the data (committed)."""
    os.makedirs(common.DATA + "residuals", exist_ok=True)
    np.save(common.DATA + f"residuals/{name}.npy", table)
    facts = {"name": name, "version": VERSION, "tables": TABLES, "bits": BITS, "weights": WEIGHTS, "bytes": int(table.nbytes), "sha256": table_sha(table), "base": common.CHECKPOINTS["p7"],
             "nonzero": int(np.count_nonzero(table)), "largest": float(np.abs(table).max()), "rms_of_nonzero": float(np.sqrt((table[table != 0].astype(np.float64) ** 2).mean())) if np.count_nonzero(table) else 0.0, **facts}
    json.dump(facts, open(common.DATA + f"residual-{name}.json", "w"), indent=1, default=float)
    return facts


def load(name):
    facts = json.load(open(common.DATA + f"residual-{name}.json"))
    table = np.load(common.DATA + f"residuals/{name}.npy")
    if table_sha(table) != facts["sha256"] or facts["version"] != VERSION:
        raise SystemExit(f"the correction {name} is not the one its facts describe")
    return table
