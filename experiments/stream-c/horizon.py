"""Stream C: the reference's depth 3 search (core.late_values, BOUNDARY=1, halved root after a 32768) with, beside every
value, the probability-weighted features of the horizon leaves its maximising choices select, and an optional linear
residual theta . f(leaf) added to the evaluator at those leaves.

    Q3(a)          = reward + sum over spawns p * max_b [ reward_b + sum over spawns p' * max_c [ reward_c + V(leaf) ] ]
    g_a            = the same tree with V(leaf) replaced by f(leaf), at the max nodes' chosen branches only
    V_new(leaf)    = V(leaf) + theta . f(leaf)        (the residual; theta = 0 is the reference)
so, while no maximising choice inside the tree changes, Q3_new(a) = Q3(a) + theta . g_a. A state with no legal move is
worth 0 and contributes no features (its probability is not redistributed), the reference's convention. Ties at a max
node keep the first action in action order, as max() in core._state does. f is read from exactly the board the
evaluator reads: the afterstate, halved above its gap when BOUNDARY applies (holding a 32768 while the root's real
board holds the 16384), and the root board halved after a 32768.

The transposition table stores (afterstate, depth) -> (value, features); it holds values computed under the same
theta in the same search, so it changes nothing but speed. Gating (C2): the residual is applied only when `active`
(the caller decides from the real root: the last quarter before the first 32768), to every leaf of that root's tree.
"""
import sys
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple.network import evaluate
from deep_2048.agents.ntuple.search import _HASH_MULTIPLIER, _SPAWN_EXPONENTS, _SPAWN_PROBABILITIES
from deep_2048.game import bitboard as bb
from experiments.streamb.core import halved_above_gap

NF = 14
NAMES = ["empty", "chain_len", "chain_adjacent", "top_corner", "top_edge", "chain_distance", "large_inside",
         "work_largest", "work_regions", "merges", "mid_tiles", "small_tiles", "large_duplicates", "lap_mass"]
BITS = 18


@njit(inline="always")
def _cells(board):
    g = np.empty(16, np.int64)
    for i in range(16):
        g[i] = (board >> np.uint64(4 * i)) & np.uint64(15)
    return g


@njit
def features(board):
    """14 board features, each unchanged by the board's eight symmetries. Cell i is at row i // 4, column i % 4."""
    g = _cells(board)
    f = np.zeros(NF)
    top, present = 0, np.zeros(16, np.int64)
    for i in range(16):
        e = g[i]
        if e == 0:
            f[0] += 1
        present[e] += 1
        top = max(top, e)
    # chain from the top down: top-1, top-2, ... present
    chain = 0
    while top - 1 - chain > 0 and present[top - 1 - chain] > 0:
        chain += 1
    f[1] = chain
    # adjacency and distance between consecutive chain tiles (any copies), the top tile down to the chain's end
    dist = 0
    for k in range(chain):
        a, b = top - k, top - k - 1
        best = 99
        for i in range(16):
            if g[i] != a:
                continue
            for j in range(16):
                if g[j] == b:
                    d = abs(i // 4 - j // 4) + abs(i % 4 - j % 4)
                    best = min(best, d)
        if best == 1:
            f[2] += 1
        dist += min(best, 6)
    f[5] = dist
    for i in range(16):
        if g[i] == top:
            r, c = i // 4, i % 4
            if (r == 0 or r == 3) and (c == 0 or c == 3):
                f[3] = 1
            if r == 0 or r == 3 or c == 0 or c == 3:
                f[4] = 1
        if g[i] >= 10 and 0 < i // 4 < 3 and 0 < i % 4 < 3:
            f[6] += 1
    # working area: 4-connected regions of cells empty or below 512
    seen = np.zeros(16, np.bool_)
    stack = np.empty(16, np.int64)
    for s in range(16):
        if g[s] >= 9 or seen[s]:
            continue
        n, top_s = 0, 0
        stack[0] = s
        top_s = 1
        seen[s] = True
        while top_s > 0:
            top_s -= 1
            i = stack[top_s]
            n += 1
            r, c = i // 4, i % 4
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < 4 and 0 <= cc < 4:
                    j = 4 * rr + cc
                    if not seen[j] and g[j] < 9:
                        seen[j] = True
                        stack[top_s] = j
                        top_s += 1
        f[7] = max(f[7], n)
        f[8] += 1
    for i in range(16):
        if g[i] == 0:
            continue
        if i % 4 < 3 and g[i + 1] == g[i]:
            f[9] += 1
        if i < 12 and g[i + 4] == g[i]:
            f[9] += 1
        if 6 <= g[i] <= 9:
            f[10] += 1
        elif g[i] < 6:
            f[11] += 1
    mass = 0.0
    for e in range(8, 16):
        if present[e] >= 2:
            f[12] += present[e] - 1
    for i in range(16):
        if g[i] > 0 and g[i] != top:
            mass += 2.0 ** g[i]
    f[13] = mass / 16384.0
    return f


@njit
def new_table():
    size = 1 << BITS
    return (np.zeros(size, np.uint64), np.zeros(size, np.int64), np.zeros(size), np.zeros((size, NF)),
            np.zeros(size, np.int64), np.zeros(2, np.int64))


@njit
def _state(w, l, theta, use, boundary, board, depth, tb, out):
    """Best move's value from a state (0 with no legal move); its chosen branch's weighted features are written to out."""
    best = -np.inf
    tmp = np.zeros(NF)
    for i in range(NF):
        out[i] = 0.0
    for action in range(bb.NUM_ACTIONS):
        afterstate, reward = bb.move(board, action)
        if afterstate != board:
            v = reward + _afterstate(w, l, theta, use, boundary, afterstate, board, depth - 1, tb, tmp)
            if v > best:
                best = v
                for i in range(NF):
                    out[i] = tmp[i]
    return best if best > -np.inf else 0.0


@njit(inline="always")
def _afterstate(w, l, theta, use, boundary, afterstate, state, depth, tb, out):
    if depth == 0:
        if boundary and bb.max_exponent(afterstate) >= 15:
            afterstate = state = halved_above_gap(afterstate)
        f = features(afterstate)
        v = evaluate(w, l, afterstate, state)
        for i in range(NF):
            out[i] = f[i]
            if use:
                v += theta[i] * f[i]
        return v
    boards, depths, values, feats, searches, current = tb
    slot = (afterstate * _HASH_MULTIPLIER + np.uint64(depth)) >> np.uint64(64 - BITS)
    if searches[slot] == current[0] and boards[slot] == afterstate and depths[slot] == depth:
        for i in range(NF):
            out[i] = feats[slot, i]
        return values[slot]
    cell_probability = 1.0 / bb.count_empty(afterstate)
    expected = 0.0
    acc = np.zeros(NF)
    sub = np.zeros(NF)
    for i in range(bb.NUM_CELLS):
        if bb.get_cell(afterstate, i) != 0:
            continue
        for exponent, spawn_probability in zip(_SPAWN_EXPONENTS, _SPAWN_PROBABILITIES):
            spawned = afterstate | (exponent << np.uint64(4 * i))
            p = cell_probability * spawn_probability
            expected += p * _state(w, l, theta, use, boundary, spawned, depth, tb, sub)
            for k in range(NF):
                acc[k] += p * sub[k]
    boards[slot], depths[slot], values[slot], searches[slot] = afterstate, depth, expected, current[0]
    for k in range(NF):
        feats[slot, k] = acc[k]
        out[k] = acc[k]
    return expected


@njit
def horizon(w, l, theta, use, board, depth, tb):
    """At a real board holding a 16384 or more: every move's value (NaN: illegal) and its horizon features g (4 x NF;
    the immediate reward carries no features)."""
    root = board
    if bb.max_exponent(board) >= 15:
        root = halved_above_gap(board)
    boundary = bb.max_exponent(board) == 14
    tb[5][0] += 1
    values = np.full(bb.NUM_ACTIONS, np.nan)
    g = np.zeros((bb.NUM_ACTIONS, NF))
    out = np.zeros(NF)
    for action in range(bb.NUM_ACTIONS):
        afterstate, reward = bb.move(root, action)
        if afterstate != root:
            values[action] = reward + _afterstate(w, l, theta, use, boundary, afterstate, root, depth - 1, tb, out)
            for k in range(NF):
                g[action, k] = out[k]
    return values, g


@njit
def immediate(board):
    """Model 1's features: f of each move's afterstate as the evaluator would read it at depth 1 (NaN rows: illegal)."""
    root = board
    if bb.max_exponent(board) >= 15:
        root = halved_above_gap(board)
    boundary = bb.max_exponent(board) == 14
    out = np.full((bb.NUM_ACTIONS, NF), np.nan)
    for action in range(bb.NUM_ACTIONS):
        afterstate, reward = bb.move(root, action)
        if afterstate != root:
            if boundary and bb.max_exponent(afterstate) >= 15:
                afterstate = halved_above_gap(afterstate)
            out[action] = features(afterstate)
    return out
