"""Paired depth 3 comparison on the 4,000 prefix seeds: python cmp.py NAME [NAME...]; each against the 7.3M player and the names before it."""
import sys, numpy as np
g = "experiments/paired-games/games/two-three-"
held = sys.argv[1] == "HELD"  # the held-out seeds, 100,000-103,999
tail = "-d3-4000-from100000.npy" if held else "-d3-4000.npy"
runs = {"7.3M": np.load(g + "from64-7.3M" + tail) if held else np.concatenate([np.load(g + "from64-7.3M-d3-" + n + ".npy") for n in ("1000", "1000-from1000", "2000-from2000")])}
for name in sys.argv[1 + held:]:
    runs[name] = np.load(g + name + tail)
conv = lambda z: (z[:, 1] >= 32768).sum() / (z[:, 1] >= 16384).sum()
for name, x in runs.items():
    made = x[x[:, 1] >= 32768]
    print(f"{name}: {x[:, 0].mean():,.0f} ± {x[:, 0].std(ddof=1) / len(x) ** .5:,.0f}, 16384->32768 {conv(x):.1%}, mean 32768 game {made[:, 0].mean():,.0f}")
names = list(runs)
for i, a in enumerate(names):
    for b in names[:i]:
        d = runs[a][:, 0] - runs[b][:, 0]
        halves = ", ".join(f"{d[lo:lo + 2000].mean():+,.0f}" for lo in (0, 2000))
        print(f"  {a} minus {b}: {d.mean():+,.0f} ± {d.std(ddof=1) / len(d) ** .5:,.0f} (halves {halves})")
