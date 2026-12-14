"""A3's machinery: the real tree beside the halved one the reference searches after a 32768.

The reference halves the real root above its largest missing tile (the root's gap g) and searches that board as if it
were real. While no tile of size 2**g is on the board the two trees are the same tree: the halving keeps tiles above the
gap equal to each other and unlike any tile below it. A merge of two 2**(g-1) tiles (or a spawned 2**g when g is 1 or 2)
puts a real 2**g beside real 2**(g+1) tiles, which the halved board also shows as 2**g: from there the halved tree can
merge tiles the real board cannot.

real_values() values a root's moves by the real tree with no table, three ways (B, C, D): player.py's REAL search with
a table is checked against it."""
import sys
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from experiments.audit import player
from experiments.audit.player import moved
from deep_2048.agents.ntuple.network import evaluate
from deep_2048.agents.ntuple.search import _SPAWN_EXPONENTS, _SPAWN_PROBABILITIES
from deep_2048.game import bitboard as bb


@njit
def real_leaf(w, lay, gap, mode, afterstate):
    """A real afterstate's value at the horizon: read halved above the root's gap (mode 0), or above its own (1, 2)."""
    return evaluate(w, lay, bb.shift_above(afterstate, gap, -1), afterstate) if mode == 0 else evaluate(w, lay, player.halved_above_gap(afterstate), afterstate)


@njit
def real_state(w, lay, gap, mode, board, depth):
    """The best move's value from a real board, searching the real tree. Mode 0: rewards on the root's halved scale and
    leaves halved above the root's gap (candidate B). Mode 1: the same rewards, leaves halved above their own gap (C).
    Mode 2: real rewards, leaves halved above their own gap (D, the earlier OWN)."""
    best = -np.inf
    for action in range(bb.NUM_ACTIONS):
        after, real, scaled, _, _ = moved(board, action, gap)
        if after == board:
            continue
        value = real_leaf(w, lay, gap, mode, after) if depth == 1 else real_chance(w, lay, gap, mode, after, depth - 1)
        best = max(best, (real if mode == 2 else scaled) + value)
    return best if best > -np.inf else 0.0


# Inlined into the function it recurses with, as search.py does: numba can abort at run time on mutual recursion
@njit(inline="always")
def real_chance(w, lay, gap, mode, afterstate, depth):
    cell_probability = 1.0 / bb.count_empty(afterstate)
    expected = 0.0
    for i in range(bb.NUM_CELLS):
        if bb.get_cell(afterstate, i) != 0:
            continue
        for exponent, spawn_probability in zip(_SPAWN_EXPONENTS, _SPAWN_PROBABILITIES):
            expected += cell_probability * spawn_probability * real_state(w, lay, gap, mode, afterstate | (exponent << np.uint64(4 * i)), depth)
    return expected


@njit
def real_values(w, lay, mode, board, depth):
    """Each move's value from a real board holding a 32768 with a gap, by the real tree (see real_state)."""
    gap, out = bb.largest_gap(board), np.full(bb.NUM_ACTIONS, np.nan)
    for action in range(bb.NUM_ACTIONS):
        after, real, scaled, _, _ = moved(board, action, gap)
        if after != board:
            value = real_leaf(w, lay, gap, mode, after) if depth == 1 else real_chance(w, lay, gap, mode, after, depth - 1)
            out[action] = (real if mode == 2 else scaled) + value
    return out


@njit
def partings(board, gap, depth):
    """How many moves in the real tree `depth` moves deep make a tile the size of `gap`, or the next, or merge tiles above it."""
    found = 0
    for action in range(bb.NUM_ACTIONS):
        after, real, scaled, fills, crossings = moved(board, action, gap)
        if after == board:
            continue
        found += fills + crossings + (real != scaled)
        if depth > 1:
            for i in range(bb.NUM_CELLS):
                if bb.get_cell(after, i) == 0:
                    for exponent in _SPAWN_EXPONENTS:
                        found += partings(after | (exponent << np.uint64(4 * i)), gap, depth - 1)
    return found
