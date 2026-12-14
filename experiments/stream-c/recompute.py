"""Stream C6 diagnostic (no gameplay candidate is built, C5 having found no signal beyond M1): with a fitted M2 residual,
the full depth 3 search recomputed at every last-quarter root of roots-q4ref42.npz (a representative sample of the
reference's last-quarter positions, uniform rate). Reports the share of roots whose move changes at strength s x theta,
how often the local prediction Q3 + theta . g agrees with the recomputed values, and how many changed roots also had a
maximising choice inside the tree change.
    uv run python experiments/stream-c/recompute.py THETA.npz KEY"""
import sys
import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-c")
from deep_2048.agents.ntuple import NTupleNetwork
import horizon as H

T = np.load(sys.argv[1]); theta = T[sys.argv[2]]
net = NTupleNetwork.load("checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/stall_6600000.npz")[0]
R = np.load("experiments/streamb/b4/roots-q4ref42.npz")
idx = np.flatnonzero(R["rows"][:, 1] == 1)
tb = H.new_table(); zero = np.zeros(H.NF)
base = [H.horizon(net.weights, net.layout, zero, False, np.uint64(R["boards"][i]), 3, tb) for i in idx]
print(f"# {sys.argv[2]}: {len(idx)} last-quarter roots from {len(np.unique(R['seeds'][idx]))} games; theta {np.round(theta, 1).tolist()}")
for s in (0.01, 0.03, 0.1, 0.3, 1.0):
    th = s * theta
    changed = local_right = inner = 0
    err = []
    for (v0, g0), i in zip(base, idx):
        v1, g1 = H.horizon(net.weights, net.layout, th, True, np.uint64(R["boards"][i]), 3, tb)
        legal = ~np.isnan(v0)
        if not legal.any():
            continue
        loc = np.where(legal, v0 + g0 @ th, -np.inf)
        a0, a1 = np.nanargmax(np.where(legal, v0, -np.inf)), np.nanargmax(np.where(legal, v1, -np.inf))
        changed += a0 != a1
        local_right += np.argmax(loc) == a1
        inner += not np.allclose(g1[legal], g0[legal])
        err.append(np.max(np.abs(v1[legal] - loc[legal])))
    print(f"  strength {s:g}: move changed at {changed / len(idx):.1%} of roots; local prediction picks the recomputed move at "
          f"{local_right / len(idx):.1%}; an inner maximising choice changed at {inner / len(idx):.1%}; median max |local - recomputed| {np.median(err):,.1f}")
