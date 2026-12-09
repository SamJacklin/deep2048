"""The table of experiments/targeted/confirm.sh: the named arms at TOTAL games on seeds 100,000 on, against the finished
split64 network there and against the first arm named after it (the control, if it is named). From the repository root:
    uv run python experiments/targeted/confirm.py TOTAL ARM [ARM...]"""
import sys
from pathlib import Path
import numpy as np

GAMES, total, arms = "experiments/paired-games/games/two-three-", int(sys.argv[1]), sys.argv[2:]
name = f"{total / 1e6:g}M"


def pm(d):
    return f"{d.mean():+,.0f} ± {d.std(ddof=1) / len(d) ** .5:,.0f}"


def minus(a, b):
    n = min(len(a), len(b))
    return "" if a is b else pm(a[:n, 0] - b[:n, 0])


def deep_file(arm):
    found = sorted(Path(GAMES).parent.glob(f"two-three-targeted-{arm}-{name}-d3-*-from100000.npy"), key=lambda p: int(p.name.split("-d3-")[1].split("-")[0]))
    return np.load(found[-1]) if found else None


rows = {"Start, 6.4M": (np.load(GAMES + "split64-scratch-6.4M-d1-10000-from100000.npy"), np.load(GAMES + "split64-scratch-7.3M-d3-4000-from100000.npy"))}
for arm in arms:
    greedy = Path(f"{GAMES}targeted-{arm}-{name}-d1-10000-from100000.npy")
    if greedy.exists() and deep_file(arm) is not None:
        rows[arm] = (np.load(greedy), deep_file(arm))
start, control = rows["Start, 6.4M"], rows.get("control")
print("| Network | Greedy, seeds 100,000 to 109,999 | >=32768 | Minus the start | Minus the control | Depth 3 | Seeds | 16384->32768 | Its 32768 games | Minus the start, same seeds | Minus the control |\n|---|---|---|---|---|---|---|---|---|---|---|")
for arm, (g, d) in rows.items():
    other = control if control is not None and arm not in ("Start, 6.4M", "control") else None
    made = d[d[:, 1] >= 32768]
    print(f"| {arm} | {g[:, 0].mean():,.0f} ± {g[:, 0].std(ddof=1) / len(g) ** .5:,.0f} | {(g[:, 1] >= 32768).mean():.1%} | {minus(g, start[0])} | {'' if other is None else minus(g, other[0])} | "
          f"{d[:, 0].mean():,.0f} ± {d[:, 0].std(ddof=1) / len(d) ** .5:,.0f} | {len(d):,} | {len(made) / (d[:, 1] >= 16384).sum():.1%} | {made[:, 0].mean():,.0f} | {minus(d, start[1])} | {'' if other is None else minus(d, other[1])} |")
