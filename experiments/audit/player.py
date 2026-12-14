"""The reference player (dual.py with BOUNDARY, BETA=0, one network after the first 16384) written again with
corrections that can be switched on by `flags`, for the audit's candidates. With flags 0 it is the reference move for
move (a2.py and test_audit.py check that). Every candidate keeps three player decisions in the search.

TERMINAL  an afterstate at the horizon after which every tile that can spawn ends the game is worth 0, not the
          network's value (A1)."""
import sys
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple.network import evaluate
from deep_2048.agents.ntuple.search import _HASH_MULTIPLIER, _SPAWN_EXPONENTS, _SPAWN_PROBABILITIES, _TABLE_BITS, has_two_top_tiles, new_transpositions
from deep_2048.game import bitboard as bb

TERMINAL = 1


@njit
def has_top_pair(board):
    """Whether two 32768s sit side by side: a merge the real game allows and the bitboard, capped at 32768, does not."""
    for i in range(16):
        if bb.get_cell(board, i) == bb.MAX_EXPONENT:
            if (i % 4 < 3 and bb.get_cell(board, i + 1) == bb.MAX_EXPONENT) or (i < 12 and bb.get_cell(board, i + 4) == bb.MAX_EXPONENT):
                return True
    return False


@njit
def dead(board):
    """Whether no move is legal on the board in the real game: the bitboard's own test, with the capped merge allowed."""
    return bb.is_game_over(board) and not has_top_pair(board)


@njit
def spawn_deaths(afterstate):
    """(deaths, spawns): how many of the tiles that can spawn on the afterstate leave no legal move, of how many.
    With two or more empty cells none can, since one stays empty."""
    empty = bb.count_empty(afterstate)
    if empty != 1:
        return 0, 2 * empty
    deaths = 0
    for i in range(16):
        if bb.get_cell(afterstate, i) == 0:
            for exponent in _SPAWN_EXPONENTS:
                deaths += dead(afterstate | (exponent << np.uint64(4 * i)))
    return deaths, 2


@njit
def guaranteed_terminal(afterstate):
    """Whether every tile that can spawn on the afterstate ends the game. False for a board with no empty cell, which
    is no afterstate of a legal move."""
    deaths, spawns = spawn_deaths(afterstate)
    return spawns > 0 and deaths == spawns


@njit(inline="always")
def halved_above_gap(board):
    missing, halved = bb.largest_gap(board), board
    for i in range(16):
        if missing > 0 and bb.get_cell(board, i) > missing:
            halved -= np.uint64(1) << np.uint64(4 * i)
    return halved


@njit
def prepare(board):
    """(the board searched, whether the second network searches it, whether a 32768 at the horizon is read halved) for
    a real board, as the reference game() sets them."""
    root = halved_above_gap(board) if bb.max_exponent(board) >= 15 else board
    late = bb.max_exponent(root) >= 14
    return root, late, late and bb.max_exponent(board) == 14


@njit
def leaf(w, lay, boundary, flags, afterstate, state):
    """An afterstate's value at the horizon."""
    if flags & TERMINAL and guaranteed_terminal(afterstate):
        return 0.0
    if boundary and bb.max_exponent(afterstate) >= 15:
        halved = halved_above_gap(afterstate)
        return evaluate(w, lay, halved, halved)
    return evaluate(w, lay, afterstate, state)


@njit
def _state(w, lay, boundary, flags, board, depth, table):
    best = -np.inf
    for action in range(bb.NUM_ACTIONS):
        afterstate, reward = bb.move(board, action)
        if afterstate != board:
            best = max(best, reward + _afterstate(w, lay, boundary, flags, afterstate, board, depth - 1, table))
    return best if best > -np.inf else 0.0


@njit(inline="always")
def _afterstate(w, lay, boundary, flags, afterstate, state, depth, table):
    if depth == 0:
        return leaf(w, lay, boundary, flags, afterstate, state)
    slot = (afterstate * _HASH_MULTIPLIER + np.uint64(depth)) >> np.uint64(64 - _TABLE_BITS)
    search = table.current[0]
    if table.searches[slot] == search and table.boards[slot] == afterstate and table.depths[slot] == depth:
        return table.values[slot]
    cell_probability = 1.0 / bb.count_empty(afterstate)
    expected = 0.0
    for i in range(bb.NUM_CELLS):
        if bb.get_cell(afterstate, i) != 0:
            continue
        for exponent, spawn_probability in zip(_SPAWN_EXPONENTS, _SPAWN_PROBABILITIES):
            spawned = afterstate | (exponent << np.uint64(4 * i))
            expected += cell_probability * spawn_probability * _state(w, lay, boundary, flags, spawned, depth, table)
    table.boards[slot], table.depths[slot], table.values[slot], table.searches[slot] = afterstate, depth, expected, search
    return expected


@njit
def values(w, lay, boundary, flags, root, depth, table):
    """Each move's value from the board searched, NaN for a move that changes nothing."""
    table.current[0] += 1
    out = np.full(bb.NUM_ACTIONS, np.nan)
    for action in range(bb.NUM_ACTIONS):
        afterstate, reward = bb.move(root, action)
        if afterstate != root:
            out[action] = reward + _afterstate(w, lay, boundary, flags, afterstate, root, depth - 1, table)
    return out


@njit
def decide(w0, lay0, wa, la, flags, depth, board, table):
    """The move values the player reads for a real board: the first network before the first 16384, the second after."""
    root, late, boundary = prepare(board)
    if late:
        return values(wa, la, boundary, flags, root, depth, table)
    return values(w0, lay0, False, flags, root, depth, table)


@njit
def first_best(move_values):
    """The first of the best moves, -1 if none is legal: the reference's tie rule."""
    best = -1
    for a in range(4):
        if not np.isnan(move_values[a]) and (best < 0 or move_values[a] > move_values[best]):
            best = a
    return best


@njit(nogil=True)
def game(w0, lay0, wa, la, flags, depth, to32, board0, score0, rng, trace, stages):
    """(score, largest tile, first board holding a 16384 or 0, last board, decisions recorded). Every board a move was
    chosen from goes to `trace` while it has room, with its part of the game in `stages`: 0 before the first 16384,
    1 from it to the first board holding the 16384, 8192 and 4096, 2 from there to the first 32768, 3 after it."""
    board, score = np.uint64(board0), score0
    if board == 0:
        bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
        board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    table, handover, stage, recorded = new_transpositions(), np.uint64(0), 0, 0
    while True:
        top = bb.max_exponent(board)
        if top >= 15:
            stage = 3
        elif top == 14:
            if handover == 0:
                handover = board
            stage = 2 if stage == 2 or bb.largest_gap(board) < 12 else 1
        if recorded < len(trace):
            trace[recorded], stages[recorded] = board, stage
            recorded += 1
        best = first_best(decide(w0, lay0, wa, la, flags, depth, board, table))
        if best < 0:
            return score, 1 << bb.max_exponent(board), handover, board, recorded
        board, reward = bb.move(board, best)
        score += reward
        board = bb.spawn_tile_seeded(board, rng)
        if has_two_top_tiles(board):
            return score, 1 << (bb.MAX_EXPONENT + 1), handover, board, recorded
        if to32 and bb.max_exponent(board) >= 15:
            return score, 1 << bb.max_exponent(board), handover, board, recorded
