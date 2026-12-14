"""Stream B, B2: Main then a network against the network alone, paired game for game over the same seeds.
    uv run python experiments/streamb/b2.py MAIN_THEN.npz ALONE.npz"""
import sys
import numpy as np
A, B = np.load(sys.argv[1]), np.load(sys.argv[2])
assert (A["seeds"] == B["seeds"]).all()
n = len(A["seeds"])
def pair(x, y, label, pct=False):
    d = x - y
    f = (lambda v: f"{v:.1%}") if pct else (lambda v: f"{v:,.0f}")
    g = (lambda v: f"{100 * v:+.1f} ± {100 * d.std(ddof=1) / n ** .5:.1f} points") if pct else (lambda v: f"{v:+,.0f} ± {d.std(ddof=1) / n ** .5:,.0f}")
    print(f"| {label} | {f(x.mean())} | {f(y.mean())} | {g(d.mean())} |")
print(f"{n:,} paired games, seeds {A['seeds'][0]}-{A['seeds'][-1]}; depth {int(A['depth'])}")
print("| | Main then the network | The network alone | Difference |\n|---|---|---|---|")
pair(A["score"], B["score"], "Average score")
for k, name in ((1, "16384"), (3, "32768"), (4, "second 16384 after it")):
    pair((A["mark_move"][:, k] >= 0).astype(float), (B["mark_move"][:, k] >= 0).astype(float), f"Reaches {name}", True)
r = (A["mark_move"][:, 1] >= 0) & (B["mark_move"][:, 1] >= 0)
ca, cb = A["mark_move"][r, 3] >= 0, B["mark_move"][r, 3] >= 0
d = ca.astype(float) - cb
print(f"| 16384 to 32768, games where both reach 16384 ({r.sum()}) | {ca.mean():.1%} | {cb.mean():.1%} | {100 * d.mean():+.1f} ± {100 * d.std(ddof=1) / r.sum() ** .5:.1f} points |")
b = A["mark_board"][:, 1]
