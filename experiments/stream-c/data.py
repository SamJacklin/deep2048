"""Stream C1: the learning dataset from Stream B's last-quarter depth 3 rollouts (B8.0-verified, no label needed
correcting). One row per (root, alternative move a, reference move b), b = seed 42's depth 3 choice, a every other move
played there (the other networks' choices at disagreements; the reference's second choice at agreements).
    uv run python experiments/stream-c/data.py ROOTS.npz ROLLOUTS.npz OUT.npz
Saved per row: root, source seed, stratum (disagreement or agreement), a, b, the reference's depth 3 values of a and b
(gap = Q3(a) - Q3(b) <= 0), horizon features g_a, g_b (horizon.py, theta 0), immediate-afterstate features f_a, f_b, and
per repetition the returns (rewards from the root on + POST if the 32768 was made) and whether the 32768 was made."""
import sys
import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-c")
from deep_2048.agents.ntuple import NTupleNetwork
import horizon as H

R, O = np.load(sys.argv[1]), np.load(sys.argv[2])
net = NTupleNetwork.load(str(O["cont"]))[0]
assert str(O["cont"]) == str(R["nets"][0])
values, boards, seeds, stage = R["values"], R["boards"], R["seeds"], R["rows"][:, 1].astype(int)
best = np.where(np.isnan(values), -np.inf, values).argmax(axis=2)
reps = int(O["reps"])
ret, made = {}, {}
for i, a, r, v, m in zip(O["root"], O["action"], O["rep"], O["ret"], O["made"]):
    ret.setdefault((i, a), np.full(reps, np.nan))[r] = v
    made.setdefault((i, a), np.full(reps, np.nan))[r] = m
tb = H.new_table()
zero = np.zeros(H.NF)
rows = []
for i in sorted(set(O["root"])):
    b = best[i, 0]
    acts = sorted({a for (j, a) in ret if j == i})
    if b not in acts:
        continue
    v, g = H.horizon(net.weights, net.layout, zero, False, np.uint64(boards[i]), int(R["depth"]), tb)
    assert np.allclose(v, values[i, 0], equal_nan=True, rtol=0, atol=0)
    f = H.immediate(np.uint64(boards[i]))
    dis = bool((best[i] != b).any())
    for a in acts:
        if a == b:
            continue
        rows.append((i, seeds[i], stage[i], dis, a, b, v[a], v[b], g[a], g[b], f[a], f[b], ret[(i, a)], ret[(i, b)], made[(i, a)], made[(i, b)]))
cols = list(zip(*rows))
np.savez(sys.argv[3], root=np.array(cols[0]), seed=np.array(cols[1]), stage=np.array(cols[2]), disagree=np.array(cols[3]),
         a=np.array(cols[4]), b=np.array(cols[5]), qa=np.array(cols[6]), qb=np.array(cols[7]), ga=np.array(cols[8]),
         gb=np.array(cols[9]), fa=np.array(cols[10]), fb=np.array(cols[11]), ret_a=np.array(cols[12]), ret_b=np.array(cols[13]),
         made_a=np.array(cols[14]), made_b=np.array(cols[15]), names=np.array(H.NAMES), roots=sys.argv[1], rollouts=sys.argv[2],
         post=float(O["post"]), depth=int(O["depth"]))
print(f"{sys.argv[3]}: {len(rows)} pairs at {len(set(cols[0]))} roots from {len(set(cols[1]))} source games "
      f"({sum(cols[3])} pairs at disagreement roots); mean gap Q3(a)-Q3(b) {np.mean(np.array(cols[6]) - np.array(cols[7])):,.0f}")
