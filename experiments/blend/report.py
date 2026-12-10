"""The table of experiments/blend/run.sh: every blend played so far against the scratch split64 network (beta 0), paired
by seed, with the repaired network (beta 1) at depth 3 beside them. From the repository root:
    uv run python experiments/blend/report.py"""
from pathlib import Path
import numpy as np

GAMES = Path("experiments/paired-games/games")


def pm(d):
    return f"{d.mean():+,.0f} ± {d.std(ddof=1) / len(d) ** .5:,.0f}"


def cells(x, base):
    if x is None:
        return " | | "
    n = min(len(x), len(base))
    return f"{x[:, 0].mean():,.0f} ± {x[:, 0].std(ddof=1) / len(x) ** .5:,.0f} | {(x[:, 1] >= 32768).sum() / (x[:, 1] >= 16384).sum():.1%} | {'' if x is base else pm(x[:n, 0] - base[:n, 0])}"


load = lambda f: np.load(GAMES / f) if (GAMES / f).exists() else None
greedy, deep = load("two-three-split64-scratch-6.4M-d1-10000.npy"), load("two-three-split64-scratch-7.3M-d3-4000.npy")[:1000]
rows = [("0, the scratch network", greedy, deep)]
for path in sorted(GAMES.glob("two-three-blend-b*-d1-10000.npy"), key=lambda p: float(p.name.split("-blend-b")[1].split("-d1")[0])):
    beta = path.name.split("-blend-b")[1].split("-d1")[0]
    rows.append((beta, np.load(path), load(f"two-three-blend-b{beta}-d3-1000.npy")))
rows.append(("1, the repaired network", None, load("two-three-split64-7.6M-d3-4000.npy")[:1000]))
print("| Share of the repaired network | Greedy, 10,000 seeds | 16384->32768 | Minus the scratch network | Depth 3, 1,000 seeds | 16384->32768 | Minus the scratch network |\n|---|---|---|---|---|---|---|")
for beta, g, d in rows:
    print(f"| {beta} | {cells(g, greedy)} | {cells(d, deep)} |")
