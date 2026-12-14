"""Stream B, B2: Main then a network against the network alone, paired game for game over the same seeds.
    uv run python experiments/streamb/b2.py MAIN_THEN.npz ALONE.npz [MAIN_THEN.npz ALONE.npz ...]
Several pairs (other seed ranges) are pooled."""
import sys
import numpy as np
pairs = [(np.load(a), np.load(b)) for a, b in zip(sys.argv[1::2], sys.argv[2::2])]
for a, b in pairs:
    assert (a["seeds"] == b["seeds"]).all()
A = {k: np.concatenate([a[k] for a, _ in pairs]) for k in ("seeds", "score", "mark_move", "mark_board")} | {"depth": pairs[0][0]["depth"]}
B = {k: np.concatenate([b[k] for _, b in pairs]) for k in ("seeds", "score", "mark_move", "mark_board")}
n = len(A["seeds"])
def pair(x, y, label, pct=False):
    d = x - y
    f = (lambda v: f"{v:.1%}") if pct else (lambda v: f"{v:,.0f}")
    g = (lambda v: f"{100 * v:+.1f} ± {100 * d.std(ddof=1) / n ** .5:.1f} points") if pct else (lambda v: f"{v:+,.0f} ± {d.std(ddof=1) / n ** .5:,.0f}")
    print(f"| {label} | {f(x.mean())} | {f(y.mean())} | {g(d.mean())} |")
print(f"{n:,} paired games, seeds {A['seeds'].min()}-{A['seeds'].max()}; depth {int(A['depth'])}")
print("| | Main then the network | The network alone | Difference |\n|---|---|---|---|")
pair(A["score"], B["score"], "Average score")
for k, name in ((1, "16384"), (3, "32768"), (4, "second 16384 after it")):
    pair((A["mark_move"][:, k] >= 0).astype(float), (B["mark_move"][:, k] >= 0).astype(float), f"Reaches {name}", True)
r = (A["mark_move"][:, 1] >= 0) & (B["mark_move"][:, 1] >= 0)
ca, cb = A["mark_move"][r, 3] >= 0, B["mark_move"][r, 3] >= 0
d = ca.astype(float) - cb
print(f"| 16384 to 32768, games where both reach 16384 ({r.sum()}) | {ca.mean():.1%} | {cb.mean():.1%} | {100 * d.mean():+.1f} ± {100 * d.std(ddof=1) / r.sum() ** .5:.1f} points |")
