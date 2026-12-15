"""Stream H: paired comparison of evaluated checkpoints (eval.sh tags), game for game on the same seeds.
    uv run python experiments/stream-h-split256/compare.py BASE TAG [TAG ...]
Greedy: N whole games at depth 1 from seed 600,000, alone and after Main (to the first 16384). chain / chain512: the
benchmarks' arrivals (3,303 / 3,129) to the first 32768 at depth 3, the checkpoint alone. Each row: the tag's level and
its difference from BASE (tag minus base, se = sd of the per-seed difference / sqrt(n)). '16384->32768' is the share of
games reaching a 16384 that reach a 32768 (difference not paired; se from the two proportions)."""
import glob, sys
import numpy as np

S, P = "experiments/streamb/games/", "experiments/paired-games/games/"


def load(tag):
    out = {}
    for k in ("alone", "main"):
        f = sorted(glob.glob(f"{S}h-{tag}-{k}-d1-*-from600000.npz"))
        if f:
            z = np.load(f[-1])
            out[k] = (z["score"], z["tile"])
    for b, n in (("chain", 3303), ("chain512", 3129)):
        f = glob.glob(f"{P}g-{b}-h-{tag}-d3-4000-from300000.npy")
        if f:
            arr = np.load(f"{P}{b}-split512-beta0-boundary-to32-d3-4000-from300000-boards.npy")[:, 0] != 0
            out[b] = (np.load(f[0])[:, 1] >= 32768)[arr]
    return out


def pd(a, b):
    n = min(len(a), len(b)); v = a[:n].astype(float) - b[:n].astype(float)
    return v.mean(), v.std(ddof=1) / np.sqrt(n)


base = load(sys.argv[1])
print(f"| Tag | Greedy alone | vs {sys.argv[1]} | ≥16384 / ≥32768 / 16384→32768 (alone) | Main + net | vs {sys.argv[1]} | 16384→32768 (Main + net) | chain | vs | chain512 | vs |")
print("|---|---:|---:|---|---:|---:|---|---:|---:|---:|---:|")
for tag in sys.argv[1:]:
    x = load(tag); row = [tag]
    for k in ("alone", "main"):
        if k not in x:
            row += ["", "", ""]; continue
        s, t = x[k]
        m, e = pd(s, base[k][0]) if k in base else (np.nan, np.nan)
        r16, r32 = (t >= 16384).mean(), (t >= 32768).mean()
        conv = (t >= 32768).sum() / max((t >= 16384).sum(), 1)
        row += [f"{s.mean():,.0f} ± {s.std(ddof=1) / np.sqrt(len(s)):,.0f} ({len(s):,})", f"{m:+,.0f} ± {e:,.0f}",
                f"{r16:.1%} / {r32:.1%} / {conv:.1%}" if k == "alone" else f"{conv:.1%}"]
    for b in ("chain", "chain512"):
        if b not in x:
            row += ["", ""]; continue
        m, e = pd(100.0 * x[b], 100.0 * base[b]) if b in base else (np.nan, np.nan)
        row += [f"{x[b].mean():.1%}", f"{m:+.1f} ± {e:.1f}"]
    print("| " + " | ".join(row) + " |")
