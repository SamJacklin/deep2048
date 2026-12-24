"""Stream M's player: frozen P7 at full-width depth 3 with a teacher table read at the leaves. The search is Stream
L's (residual.py) with one change: at an eligible root a depth-zero leaf that holds no 32768 and whose raw board is
in the table takes the teacher's value in place of P7's."""
import sys

import numpy as np
from numba import njit

sys.path.insert(0, "experiments/stream-l")
import common  # noqa: E402
import residual as R  # noqa: E402
from deep_2048.agents.ntuple.network import evaluate  # noqa: E402
from deep_2048.agents.ntuple.search import _HASH_MULTIPLIER, _SPAWN_EXPONENTS, _SPAWN_PROBABILITIES, _TABLE_BITS, has_two_top_tiles, new_transpositions  # noqa: E402
from deep_2048.game import bitboard as bb  # noqa: E402

BITS = 23
BANDS = 5  # of 256 mass from 31,744; the last holds everything from 32,768
SEARCHES, TOUCHED, LEAVES, FOUND, CHANGED = range(5)


@njit
def index(boards, values, bits=BITS):
    """An open-addressed table from board to value; board 0 marks an empty slot."""
    keys, held, mask = np.zeros(1 << bits, np.uint64), np.zeros(1 << bits), (1 << bits) - 1
    assert 2 * len(boards) <= len(keys)
    for board, value in zip(boards, values):
        slot = np.int64((board * _HASH_MULTIPLIER) >> np.uint64(64 - bits))
        while keys[slot] != 0:
            slot = (slot + 1) & mask
        keys[slot], held[slot] = board, value
    return keys, held


@njit(inline="always")
def slot_of(keys, board):
    """Where a board sits in the table, or -1."""
    mask, slot = len(keys) - 1, np.int64((board * _HASH_MULTIPLIER) >> np.uint64(64 - BITS))
    while keys[slot] != 0:
        if keys[slot] == board:
            return slot
        slot = (slot + 1) & mask
    return -1


@njit
def _state(wp, lp, keys, held, on, board, depth, tt, seen):
    best = -np.inf
    for action in range(bb.NUM_ACTIONS):
        afterstate, reward = bb.move(board, action)
        if afterstate != board:
            best = max(best, reward + _afterstate(wp, lp, keys, held, on, afterstate, board, depth - 1, tt, seen))
    return best if best > -np.inf else 0.0


@njit(inline="always")
def _afterstate(wp, lp, keys, held, on, afterstate, state, depth, tt, seen):
    if depth == 0:
        if bb.max_exponent(afterstate) >= 15:
            return R.boundary_value(wp, lp, afterstate)
        if on:
            seen[0] += 1
            slot = slot_of(keys, afterstate)
            if slot >= 0:
                seen[1] += 1
                return held[slot]
        return evaluate(wp, lp, afterstate, state)
    slot = (afterstate * _HASH_MULTIPLIER + np.uint64(depth)) >> np.uint64(64 - _TABLE_BITS)
    current = tt.current[0]
    if tt.searches[slot] == current and tt.boards[slot] == afterstate and tt.depths[slot] == depth:
        return tt.values[slot]
    cell_probability = 1.0 / bb.count_empty(afterstate)
    expected = 0.0
    for i in range(bb.NUM_CELLS):
        if bb.get_cell(afterstate, i) != 0:
            continue
        for exponent, spawn_probability in zip(_SPAWN_EXPONENTS, _SPAWN_PROBABILITIES):
            spawned = afterstate | (exponent << np.uint64(4 * i))
            expected += cell_probability * spawn_probability * _state(wp, lp, keys, held, on, spawned, depth, tt, seen)
    tt.boards[slot], tt.depths[slot], tt.values[slot], tt.searches[slot] = afterstate, depth, expected, current
    return expected


@njit(nogil=True)
def search(wp, lp, keys, held, on, board, depth, tt, seen):
    """The four moves' values from a real board, NaN for an illegal move. `seen` counts the leaves evaluated without
    a 32768 and those found in the table; a leaf under a transposition already valued is counted once."""
    tt.current[0] += 1
    values = np.full(bb.NUM_ACTIONS, np.nan)
    for action in range(bb.NUM_ACTIONS):
        afterstate, reward = bb.move(board, action)
        if afterstate != board:
            values[action] = reward + _afterstate(wp, lp, keys, held, on, afterstate, board, depth - 1, tt, seen)
    return values


@njit(nogil=True)
def leg(wp, lp, keys, held, board0, score0, rng, counts):
    """From an arrival to the first 32768 or the end: (score, board, moves, why). P7's own choice is searched beside
    the teacher's at every eligible root, only to count where they differ."""
    board, score, moves = np.uint64(board0), score0, 0
    mine, plain = new_transpositions(), new_transpositions()
    while True:
        on, seen = R.eligible(board), np.zeros(2, np.int64)
        values = search(wp, lp, keys, held, on, board, 3, mine, seen)
        best = R.first_best(values)
        if best < 0:
            return score, board, moves, R.OVER
        if on:
            band = min((R.real_mass(board) - common.GATE_MASS) // 256, BANDS - 1)
            counts[band, SEARCHES] += 1
            counts[band, TOUCHED] += seen[1] > 0
            counts[band, LEAVES] += seen[0]
            counts[band, FOUND] += seen[1]
            counts[band, CHANGED] += best != R.first_best(search(wp, lp, keys, held, False, board, 3, plain, seen))
        board, reward = bb.move(board, best)
        score += reward
        moves += 1
        board = bb.spawn_tile_seeded(board, rng)
        if has_two_top_tiles(board):
            return score, board, moves, R.TWO32
        if bb.max_exponent(board) >= 15:
            return score, board, moves, R.MADE32


def play(p7, table, start):
    """One saved arrival (seed, score, board, generator state) played by the teacher in `table` (index())."""
    _, score, board, state = start
    assert bb.max_exponent(np.uint64(board)) == 14
    counts = np.zeros((BANDS, 5), np.int64)
    score, board, moves, why = leg(p7.weights, p7.layout, *table, np.uint64(board), score, common.restored(state), counts)
    return {"hit": why == R.MADE32, "score": int(score), "board": int(board), "moves": int(moves), "counts": counts.tolist()}
