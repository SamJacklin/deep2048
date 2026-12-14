"""What one update of an afterstate does to other afterstates' values, on the weights they share.

An afterstate's value is the sum of the weights it reads, a weight read m times counted m times: V(x) = phi(x) . w.
A temporal coherence update of x by error e at rate a adds a * c_i * e to weight i at each of its reads, c_i the
weight's coherence, so to first order (coherence frozen for the update)
    delta w = a * e * C phi(x)        delta V(y) = a * e * K(y, x),   K(y, x) = phi(y)' C phi(x) = sum_i m_y(i) c_i m_x(i)
K(x, x) * a is the share of its own error one update removes (A5's step); K(y, x) / K(x, x) is how much of x's own
change another afterstate y receives. Nothing here writes to a checkpoint."""
import sys
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple.network import evaluate, fill_indices
from deep_2048.agents.ntuple.train import expected_target
from deep_2048.game import bitboard as bb

READS = 128
TUPLE_WEIGHTS = 8 * 16 ** 6


@njit(inline="always")
def coherence(E, A, i):
    return abs(E[i]) / A[i] if A[i] > 0 else 1.0


@njit
def halved_above_gap(board):
    missing, halved = bb.largest_gap(board), board
    for i in range(16):
        if missing > 0 and bb.get_cell(board, i) > missing:
            halved -= np.uint64(1) << np.uint64(4 * i)
    return halved


@njit
def input_board(board, deployed):
    """The board the evaluator is given for a real board: itself in training, halved above its gap after a 32768 in
    deployed play."""
    return halved_above_gap(board) if deployed and bb.max_exponent(board) >= 15 else board


@njit
def kernel(ix, nx, iy, ny, E, A):
    """K(y, x) from the two afterstates' reads."""
    total = 0.0
    for p in range(nx):
        i = ix[p]
        c = coherence(E, A, i)
        for q in range(ny):
            if iy[q] == i:
                total += c
    return total


@njit
def shared(ix, nx, iy, ny):
    """Reads of y that are of a weight x reads too, counted with x's multiplicity: phi(y) . phi(x)."""
    total = 0
    for p in range(nx):
        for q in range(ny):
            if iy[q] == ix[p]:
                total += 1
    return total


@njit
def moves(w, lay, root, afters, rewards, values, idx, n):
    """The legal moves of a root: afterstate, reward, value and reads of each; returns which are legal."""
    legal = np.zeros(4, np.bool_)
    for action in range(4):
        after, reward = bb.move(root, action)
        if after == root:
            continue
        legal[action], afters[action], rewards[action] = True, after, reward
        values[action] = evaluate(w, lay, after, root)
        n[action] = fill_indices(lay, after, root, idx[action])
    return legal


@njit
def best_two(legal, q):
    """The preferred action (the first of the best, as the players choose) and the next best, -1 if none."""
    best, second = -1, -1
    for a in range(4):
        if legal[a] and (best < 0 or q[a] > q[best]):
            best = a
    for a in range(4):
        if legal[a] and a != best and (second < 0 or q[a] > q[second]):
            second = a
    return best, second


@njit
def concentration(ix, nx, iy, ny, E, A):
    """Of K(y, x): the share from its largest weight, from its five largest, from the small tables; the different
    weights shared."""
    seen, parts, small, total = np.zeros(nx, np.int64), np.zeros(nx), 0.0, 0.0
    k = 0
    for p in range(nx):
        i, first = ix[p], True
        for r in range(p):
            if ix[r] == i:
                first = False
        if not first:
            continue
        mx = my = 0
        for r in range(nx):
            mx += ix[r] == i
        for q in range(ny):
            my += iy[q] == i
        if my == 0:
            continue
        part = mx * my * coherence(E, A, i)
        seen[k], parts[k] = i, part
        k += 1
        total += part
        if i >= TUPLE_WEIGHTS:
            small += part
    if total <= 0:
        return np.nan, np.nan, np.nan, k
    ordered = np.sort(parts[:k])[::-1]
    return ordered[0] / total, ordered[:5].sum() / total, small / total, k


@njit
def root_record(w, E, A, lay, root, others):
    """Everything about one root (the evaluator's input board): each legal afterstate's reward, value, expected target
    and reads, K and the shared reads between every pair, and K between each afterstate and the best and next best
    afterstates of each board in `others` (0 where there is none), with that board's margin."""
    afters, rewards, values, targets = np.zeros(4, np.uint64), np.zeros(4), np.zeros(4), np.zeros(4)
    idx, n = np.zeros((4, READS), np.int64), np.zeros(4, np.int64)
    legal = moves(w, lay, root, afters, rewards, values, idx, n)
    K, S = np.zeros((4, 4)), np.zeros((4, 4))
    for a in range(4):
        if not legal[a]:
            continue
        targets[a] = expected_target(w, lay, afters[a])
        for b in range(4):
            if legal[b]:
                K[a, b] = kernel(idx[b], n[b], idx[a], n[a], E, A)
                S[a, b] = shared(idx[b], n[b], idx[a], n[a])
    oK, margin = np.zeros((len(others), 4, 2)), np.full(len(others), np.nan)
    o_afters, o_rewards, o_values = np.zeros(4, np.uint64), np.zeros(4), np.zeros(4)
    o_idx, o_n = np.zeros((4, READS), np.int64), np.zeros(4, np.int64)
    for j in range(len(others)):
        if others[j] == 0:
            continue
        o_legal = moves(w, lay, others[j], o_afters, o_rewards, o_values, o_idx, o_n)
        best, second = best_two(o_legal, o_rewards + o_values)
        if best < 0:
            continue
        margin[j] = o_rewards[best] + o_values[best] - (o_rewards[second] + o_values[second]) if second >= 0 else np.inf
        for a in range(4):
            if legal[a]:
                oK[j, a, 0] = kernel(idx[a], n[a], o_idx[best], o_n[best], E, A)
                if second >= 0:
                    oK[j, a, 1] = kernel(idx[a], n[a], o_idx[second], o_n[second], E, A)
    return legal, rewards, values, targets, K, S, oK, margin, afters, idx, n


@njit
def snapshot(w, E, A, idx, n):
    out = np.zeros((n, 3))
    for p in range(n):
        out[p, 0], out[p, 1], out[p, 2] = w[idx[p]], E[idx[p]], A[idx[p]]
    return out


@njit
def restore(w, E, A, idx, n, saved):
    for p in range(n):
        w[idx[p]], E[idx[p]], A[idx[p]] = saved[p, 0], saved[p, 1], saved[p, 2]


@njit
def add(w, idx, vals, k, scale):
    """Add scale * vals to the weights at idx (different weights); returns what they held, to put back."""
    held = np.zeros(k, np.float32)
    for p in range(k):
        held[p] = w[idx[p]]
        w[idx[p]] += scale * vals[p]
    return held


@njit
def put_back(w, idx, held, k):
    for p in range(k):
        w[idx[p]] = held[p]


@njit
def union(reads, counts, m):
    """The different weights read by the first m afterstates (reads[j, :counts[j]]), sorted, and each afterstate's
    feature counts over them: phi[j, u]."""
    total = 0
    for j in range(m):
        total += counts[j]
    flat, k = np.zeros(total, np.int64), 0
    for j in range(m):
        for p in range(counts[j]):
            flat[k] = reads[j, p]
            k += 1
    u = np.unique(flat)
    phi = np.zeros((m, len(u)))
    for j in range(m):
        for p in range(counts[j]):
            phi[j, np.searchsorted(u, reads[j, p])] += 1
    return u, phi


@njit
def value_change(u, dw, iy, ny):
    """What a change dw of the weights u (sorted) does to the value of an afterstate reading iy."""
    total = 0.0
    for q in range(ny):
        at = np.searchsorted(u, iy[q])
        if at < len(u) and u[at] == iy[q]:
            total += dw[at]
    return total
