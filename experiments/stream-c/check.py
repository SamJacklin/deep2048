"""Stream C4: technical validation of horizon.py.
    uv run python experiments/stream-c/check.py N_PARITY N_GRAD N_SLOW
1. Zero-residual parity: at N_PARITY last-quarter roots of roots-q4ref42.npz and N_PARITY roots after the 32768 from
   roots-ref42.npz, horizon(theta=0) values equal the saved core.late_values values of seed 42 bit for bit (legal moves
   and the chosen move therefore match); with use=True and theta=0 the same.
2. Gradients: at N_GRAD last-quarter roots, (Q3(theta = eps e_k) - Q3(0)) / eps against g[a, k] for every legal a and
   feature k, eps such that eps * (feature's typical size) ~ 1 point; strict where no maximising choice changed
   (g(eps) == g(0)), counted separately where one did.
3. Independent implementation: at N_SLOW roots, a plain recursive expectimax in Python with no table, evaluate and
   features called leaf by leaf, against horizon's values and g.
4. Cost: root decisions a second, one thread, for late_values, horizon(use=False) and horizon with a residual."""
import sys, time
import numpy as np
from numba import njit
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-c")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import evaluate
from deep_2048.agents.ntuple.search import new_transpositions
from deep_2048.game import bitboard as bb
from experiments.streamb.core import halved_above_gap, late_values
import horizon as H

n_par, n_grad, n_slow = (int(x) for x in sys.argv[1:4])
net = NTupleNetwork.load("checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/stall_6600000.npz")[0]
w, l = net.weights, net.layout
Rq = np.load("experiments/streamb/b4/roots-q4ref42.npz")
Rp = np.load("experiments/streamb/b4/roots-ref42.npz")
rng = np.random.default_rng(0)
q_idx = rng.choice(len(Rq["boards"]), n_par, replace=False)
post = np.flatnonzero(Rp["rows"][:, 1] >= 2)
p_idx = rng.choice(post, min(n_par, len(post)), replace=False)
tb = H.new_table()
zero = np.zeros(H.NF)

# 1. parity
bad = 0
for R, idx, label in ((Rq, q_idx, "last quarter"), (Rp, p_idx, "after the 32768")):
    k_ref = 0  # seed 42 is network 0 in both files
    same = same_use = 0
    for i in idx:
        v, g = H.horizon(w, l, zero, False, np.uint64(R["boards"][i]), 3, tb)
        vu, gu = H.horizon(w, l, zero, True, np.uint64(R["boards"][i]), 3, tb)
        saved = R["values"][i, k_ref]
        ok = np.array_equal(np.isnan(v), np.isnan(saved)) and np.array_equal(v[~np.isnan(v)], saved[~np.isnan(saved)])
        same += ok
        same_use += np.array_equal(vu, v, equal_nan=True) and np.array_equal(gu, g)
    print(f"1. parity, {label}: {same} of {len(idx)} roots' values bit for bit equal to the saved late_values; "
          f"use=True with theta=0 identical at {same_use} of {len(idx)}")
    bad += len(idx) - same

# 2. gradients
scale = np.zeros(H.NF)
G0 = []
for i in q_idx[:n_grad]:
    v, g = H.horizon(w, l, zero, False, np.uint64(Rq["boards"][i]), 3, tb)
    G0.append((i, v, g))
    scale = np.maximum(scale, np.nanmax(np.abs(g), axis=0))
eps = 1.0 / np.maximum(scale, 1e-6)
strict_ok = strict_n = changed = 0
worst = 0.0
for i, v0, g0 in G0:
    for k in range(H.NF):
        th = np.zeros(H.NF); th[k] = eps[k]
        v1, g1 = H.horizon(w, l, th, True, np.uint64(Rq["boards"][i]), 3, tb)
        legal = ~np.isnan(v0)
        num = (v1[legal] - v0[legal]) / eps[k]
        if np.array_equal(g1[legal], g0[legal]):
            strict_n += legal.sum()
            err = np.abs(num - g0[legal, k]) / np.maximum(1.0, np.abs(g0[legal, k]))
            worst = max(worst, err.max())
            strict_ok += (err < 1e-6).sum()
        else:
            changed += 1
print(f"2. gradients: {strict_ok} of {strict_n} (root, move, feature) derivatives within 1e-6 (relative) of g where no "
      f"maximising choice changed (worst {worst:.2e}); {changed} of {len(G0) * H.NF} (root, feature) perturbations changed a choice")


# 3. slow independent search
@njit
def leaf_value(w, l, b, s):
    return evaluate(w, l, b, s)


def slow_state(board, depth, boundary, theta):
    best, bf = None, np.zeros(H.NF)
    for a in range(4):
        after, r = bb.move(np.uint64(board), a)
        after = np.uint64(after)
        if after != board:
            v, f = slow_after(after, board, depth - 1, boundary, theta)
            if best is None or r + v > best:
                best, bf = r + v, f
    return (0.0, np.zeros(H.NF)) if best is None else (best, bf)


def slow_after(after, state, depth, boundary, theta):
    if depth == 0:
        if boundary and bb.max_exponent(after) >= 15:
            after = state = np.uint64(halved_above_gap(after))
        f = H.features(after)
        return leaf_value(w, l, after, state) + float(theta @ f), f
    empties = [i for i in range(16) if bb.get_cell(after, i) == 0]
    ev, ef = 0.0, np.zeros(H.NF)
    for i in empties:
        for e, p in ((1, 0.9), (2, 0.1)):
            v, f = slow_state(np.uint64(after | np.uint64(e << (4 * i))), depth, boundary, theta)
            ev += p / len(empties) * v
            ef += p / len(empties) * f
    return ev, ef


th = rng.normal(0, 1, H.NF) * eps * 50
mv = mg = 0
for i in q_idx[:n_slow]:
    board = np.uint64(Rq["boards"][i])
    v, g = H.horizon(w, l, th, True, board, 3, tb)
    boundary = bb.max_exponent(board) == 14
    sv, sg = np.full(4, np.nan), np.zeros((4, H.NF))
    for a in range(4):
        after, r = bb.move(board, a)
        if np.uint64(after) != board:
            x, f = slow_after(np.uint64(after), board, 2, boundary, th)
            sv[a], sg[a] = r + x, f
    mv += np.allclose(v, sv, equal_nan=True, rtol=1e-9, atol=1e-6)
    mg += np.allclose(g, sg, rtol=1e-9, atol=1e-9)
print(f"3. plain uncached search with a random residual: values agree at {mv} of {n_slow} roots, g at {mg} of {n_slow}")

# 4. cost
boards = [np.uint64(b) for b in Rq["boards"][q_idx]]
tt = new_transpositions()
for label, fn in (("late_values", lambda b: late_values(w, l, b, 3, tt)),
                  ("horizon, no residual", lambda b: H.horizon(w, l, zero, False, b, 3, tb)),
                  ("horizon, residual on", lambda b: H.horizon(w, l, th, True, b, 3, tb))):
    fn(boards[0])  # compiled before timing
    t = time.perf_counter()
    for b in boards:
        fn(b)
    print(f"4. {label}: {len(boards) / (time.perf_counter() - t):,.1f} root decisions a second, one thread")
sys.exit(1 if bad else 0)
