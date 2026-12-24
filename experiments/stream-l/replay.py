"""Stream L's window player: the reference depth-3 search with Split512 everywhere after the first 16384 except
where Split64 is given a turn inside the window 32,000 <= M < 32,512, before the first 32768. Two ways to give it:
    a budget   Split64 decides the next `budget` real moves made inside the window (0: Split512 throughout, K0;
               1, 8: the L2 arms R1 and R8; a large number: to the window's exit, K1 and RW)
    the gate   both networks search each window board until their moves first differ; there the margin rule
               commits once, to Split64 for the rest of the window if its preference for its own move (by its own
               values) is strictly the larger, else to Split512
A game is played in legs that return to Python at a mass, after a number of moves or at the first 32768, where the
generator's state is read, so any stop can be carried on from exactly. Scores are capped as the reference's are."""
import sys

import numpy as np
from numba import njit

sys.path.insert(0, "experiments/stream-l")
import common  # noqa: E402
from deep_2048.agents.ntuple.search import _search, has_two_top_tiles, new_transpositions  # noqa: E402
from deep_2048.game import bitboard as bb  # noqa: E402

OVER, STOP, MADE32, TWO32, MOVED = 0, 1, 2, 3, 4
REASONS = {OVER: "no legal move", TWO32: "two 32768s (capped)"}
FOREVER = 1 << 40
# state: moves made, Split64's decisions, its remaining budget, the gate's choice (-1 undecided, 0 Split512, 1 Split64),
# the move index of the first disagreement the gate saw, and the boards both networks searched
MOVES, Y_DECISIONS, BUDGET, CHOICE, FIRST, DOUBLE = range(6)
_dual, _halved_above_gap = common.dual, common.halved_above_gap


@njit
def first_best(values):
    best = -1
    for a in range(4):
        if not np.isnan(values[a]) and (best < 0 or values[a] > values[best]):
            best = a
    return best


@njit
def real_mass(board):
    total = 0
    for i in range(16):
        exponent = bb.get_cell(board, i)
        if exponent > 0:
            total += 1 << exponent
    return total


@njit
def legal_moves(board):
    count = 0
    for action in range(bb.NUM_ACTIONS):
        count += bb.move(board, action)[0] != board
    return count


@njit(nogil=True)
def leg(w0, l0, wx, lx, wy, ly, gate, depth, stop_mass, max_moves, to32, board0, score0, rng, state, first_board, first_values):
    """A game from a board to its next stop: (score, board, why). `state` carries the budget and the gate's choice
    between legs. With `gate`, the first board where the networks' moves differ is kept with Split64's four values
    then Split512's."""
    board, score, made = np.uint64(board0), score0, 0
    early, table_x, table_y, table_post = new_transpositions(), new_transpositions(), new_transpositions(), new_transpositions()
    while True:
        top = bb.max_exponent(board)
        mass = real_mass(board) if top == 14 else 0
        inside = top == 14 and mass >= common.ENTER and mass < common.LEAVE
        if top < 14:
            values = _search(w0, l0, board, depth, 0.0, early)
        elif top >= 15:
            values = _dual(wx, lx, wx, lx, 0.0, 0, 1.0, 0.0, _halved_above_gap(board), depth, table_post)
        elif inside and gate and state[CHOICE] < 0:
            mine = _dual(wy, ly, wy, ly, 0.0, 1, 1.0, 0.0, board, depth, table_y)
            values = _dual(wx, lx, wx, lx, 0.0, 1, 1.0, 0.0, board, depth, table_x)
            state[DOUBLE] += 1
            i64, i512 = first_best(mine), first_best(values)
            if i64 != i512:
                state[FIRST] = state[MOVES]
                first_board[0] = board
                first_values[:4] = mine
                first_values[4:] = values
                if mine[i64] - mine[i512] > values[i512] - values[i64]:
                    state[CHOICE], state[BUDGET] = 1, FOREVER
                    values = mine
                    state[Y_DECISIONS] += 1
                else:
                    state[CHOICE] = 0
        elif inside and state[BUDGET] > 0:
            values = _dual(wy, ly, wy, ly, 0.0, 1, 1.0, 0.0, board, depth, table_y)
            state[BUDGET] -= 1
            state[Y_DECISIONS] += 1
        else:
            values = _dual(wx, lx, wx, lx, 0.0, 1, 1.0, 0.0, board, depth, table_x)
        best = first_best(values)
        if best < 0:
            return score, board, OVER
        board, reward = bb.move(board, best)
        score += reward
        state[MOVES] += 1
        made += 1
        board = bb.spawn_tile_seeded(board, rng)
        if has_two_top_tiles(board):
            return score, board, TWO32
        if to32 and bb.max_exponent(board) >= 15:
            return score, board, MADE32
        if stop_mass > 0 and real_mass(board) >= stop_mass:
            return score, board, STOP
        if max_moves > 0 and made >= max_moves:
            return score, board, MOVED


def new_state(budget=0):
    state = np.zeros(6, np.int64)
    state[BUDGET], state[CHOICE], state[FIRST] = budget, -1, -1
    return state


def _leg(nets, gate, stop_mass, max_moves, to32, board, score, rng, state, first_board, first_values):
    score, board, why = leg(nets.main.weights, nets.main.layout, nets.split512.weights, nets.split512.layout, nets.split64.weights, nets.split64.layout,
                            gate, 3, stop_mass, max_moves, to32, np.uint64(board), score, rng, state, first_board, first_values)
    return int(score), int(board), why


def largest(board, why):
    return 1 << (bb.MAX_EXPONENT + 1) if why == TWO32 else 1 << bb.max_exponent(np.uint64(board))


def warm(nets):
    """The player compiled before any thread calls it."""
    _leg(nets, True, 0, 0, False, common.DEAD_BOARD, 0, np.random.default_rng(0), new_state(), np.zeros(1, np.uint64), np.zeros(8))


def play(nets, board, score, rng, budget=0, gate=False, full=True):
    """A game carried on from a real board with a budget of Split64 moves, or with the gate. A dict:
    exit     (score, board, moves, generator state, legal moves) at the first board with M >= 32,512, None if the
             game ended first or started beyond it
    first32  (score, board, moves, generator state) at the first 32768, None if the game ended first
    to32     (score, largest tile, board, moves) at the first 32768 or the end before it
    end      (score, largest tile, board, moves, why) at the end of the game (None if `full` is false and the 32768
             was made: its state is in first32 to carry on from)
    y        Split64's decisions; gate: the choice, the move of the first disagreement, its board and both value
             vectors, and how many boards both networks searched. Moves count from the board given."""
    state, first_board, first_values = new_state(budget), np.zeros(1, np.uint64), np.zeros(8)
    record, why = {"exit": None, "first32": None, "end": None}, STOP
    if real_mass(np.uint64(board)) < common.LEAVE and bb.max_exponent(np.uint64(board)) < 15:
        score, board, why = _leg(nets, gate, common.LEAVE, 0, True, board, score, rng, state, first_board, first_values)
        if why == STOP:
            record["exit"] = (score, board, int(state[MOVES]), rng.bit_generator.state, int(legal_moves(np.uint64(board))))
    if why == STOP and bb.max_exponent(np.uint64(board)) < 15:
        score, board, why = _leg(nets, gate, 0, 0, True, board, score, rng, state, first_board, first_values)
    elif why == STOP:
        why = MADE32
    record["to32"] = (score, largest(board, why), board, int(state[MOVES]))
    if why == MADE32:
        record["first32"] = (score, board, int(state[MOVES]), rng.bit_generator.state)
        if full:
            score, board, why = _leg(nets, False, 0, 0, False, board, score, rng, state, first_board, first_values)
    if why != MADE32:
        record["end"] = (score, largest(board, why), board, int(state[MOVES]), REASONS[why])
    record["y"] = int(state[Y_DECISIONS])
    if gate:
        record["gate"] = {"choice": int(state[CHOICE]), "first": int(state[FIRST]), "board": int(first_board[0]), "q64": tuple(first_values[:4]), "q512": tuple(first_values[4:]), "double": int(state[DOUBLE])}
    return record


def finish(nets, record):
    """A game stopped at its first 32768 carried on from its saved state by Split512 to the end."""
    if record["end"] is not None:
        return record
    score, board, moves, saved = record["first32"]
    state = new_state()
    score, board, why = _leg(nets, False, 0, 0, False, board, score, common.restored(saved), state, np.zeros(1, np.uint64), np.zeros(8))
    return {**record, "end": (score, largest(board, why), board, moves + int(state[MOVES]), REASONS[why])}


def decision_state(nets, entry, moves):
    """The real state `moves` common moves after a window entry (score, board, moves, generator state, legal moves):
    (score, board, generator), with Split512 playing the moves both networks agree on."""
    score, board, _, saved, _ = entry
    rng = common.restored(saved)
    if moves > 0:
        score, board, why = _leg(nets, False, 0, moves, True, board, score, rng, new_state(), np.zeros(1, np.uint64), np.zeros(8))
        assert why == MOVED, "the game stopped before the stored decision"
    return score, board, rng


def both_values(nets, board):
    """Split64's and Split512's move values at a window board, as the players compute them."""
    q64 = _dual(nets.split64.weights, nets.split64.layout, nets.split64.weights, nets.split64.layout, 0.0, 1, 1.0, 0.0, np.uint64(board), 3, new_transpositions())
    q512 = _dual(nets.split512.weights, nets.split512.layout, nets.split512.weights, nets.split512.layout, 0.0, 1, 1.0, 0.0, np.uint64(board), 3, new_transpositions())
    return q64, q512
