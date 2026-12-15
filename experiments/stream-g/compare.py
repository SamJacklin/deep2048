"""Stream G: each arm against the control (and the 6.6M reference) at equal games, paired on the same seeds/arrivals.
    uv run python experiments/stream-g/compare.py 300k [500k ...]
Greedy: 2,000 whole games, seeds 600,000-601,999 (same tile generator per seed; paired until the trajectories part).
chain / chain512: the benchmarks' arrivals carried to the first 32768 at depth 3 by the arm alone. Differences are
arm minus control, per game, se = sd / sqrt(n)."""
import sys
import numpy as np

S, P = "experiments/streamb/games/", "experiments/paired-games/games/"


def load(tag):
    out = {}
    try:
        for k in ("alone", "main"):
            z = np.load(f"{S}g-{tag}-{k}-d1-2000-from600000.npz")
            out[k] = (z["score"], z["tile"], z["mark_move"])
        for b, n in (("chain", 3303), ("chain512", 3129)):
            x = np.load(f"{P}g-{b}-{tag}-d3-4000-from300000.npy")
            arr = np.load(f"{P}{b}-split512-beta0-boundary-to32-d3-4000-from300000-boards.npy")[:, 0] != 0
            out[b] = (x[:, 1] >= 32768)[arr]
    except FileNotFoundError:
        return None
    return out


def d(a, b):
    v = a.astype(float) - b.astype(float)
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v))


ref = load("ref-6.6M")
for age in sys.argv[1:]:
    ctl = load(f"control-{age}")
    print(f"\n## {age} games (difference against the control at {age}; the 6.6M reference for scale)")
    print("| Arm | Greedy alone | vs control | Main + arm greedy | vs control | 16384 / 32768 (alone) | chain | vs control | chain512 | vs control |")
    print("|---|---:|---:|---:|---:|---|---:|---:|---:|---:|")
    for arm in ("control", "late40", "quarter20", "ref"):
        x = ref if arm == "ref" else load(f"{arm}-{age}")
        if x is None or ctl is None:
            continue
        name = "reference 6.6M" if arm == "ref" else arm
        g, m = x["alone"][0], x["main"][0]
        dg, dm = d(g, ctl["alone"][0]), d(m, ctl["main"][0])
        dc, dc5 = d(x["chain"], ctl["chain"]), d(x["chain512"], ctl["chain512"])
        print(f"| {name} | {g.mean():,.0f} ± {g.std(ddof=1) / np.sqrt(len(g)):,.0f} | {dg[0]:+,.0f} ± {dg[1]:,.0f} | {m.mean():,.0f} | {dm[0]:+,.0f} ± {dm[1]:,.0f} | "
              f"{(x['alone'][1] >= 16384).mean():.1%} / {(x['alone'][1] >= 32768).mean():.1%} | {x['chain'].mean():.1%} | {100 * dc[0]:+.1f} ± {100 * dc[1]:.1f} | "
              f"{x['chain512'].mean():.1%} | {100 * dc5[0]:+.1f} ± {100 * dc5[1]:.1f} |")
