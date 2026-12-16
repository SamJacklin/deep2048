"""Stream I: the incremental depth 3 benefit on chain and chain512: per arrival, (makes the 32768 at depth 3) minus
(at depth 1), each network on the same arrivals; and each tag's benefit minus BASE's, paired arrival for arrival.
    uv run python experiments/stream-i-split1024/searchgain.py BASE TAG [TAG ...]"""
import sys
import numpy as np

P = "experiments/paired-games/games/"


def conv(b, tag, d):
    arr = np.load(f"{P}{b}-split512-beta0-boundary-to32-d3-4000-from300000-boards.npy")[:, 0] != 0
    name = f"{P}g-{b}-h-{tag}-d3-4000-from300000.npy" if d == 3 else f"{P}g-{b}-h-{tag}-depth1-d1-4000-from300000.npy"
    try:
        return 100.0 * (np.load(name)[:, 1] >= 32768)[arr]
    except FileNotFoundError:
        return None


def se(v):
    return f"{v.mean():+.1f} ± {v.std(ddof=1) / np.sqrt(len(v)):.1f}"


print(f"| Tag | chain d1 | chain d3 | gain | gain vs {sys.argv[1]} | chain512 d1 | d3 | gain | gain vs {sys.argv[1]} |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for tag in sys.argv[1:]:
    row = [tag]
    for b in ("chain", "chain512"):
        x1, x3, b1, b3 = conv(b, tag, 1), conv(b, tag, 3), conv(b, sys.argv[1], 1), conv(b, sys.argv[1], 3)
        if x1 is None or x3 is None:
            row += ["", "", "", ""]
            continue
        g = x3 - x1
        row += [f"{x1.mean():.1f}%", f"{x3.mean():.1f}%", se(g), se(g - (b3 - b1)) if b1 is not None and b3 is not None else ""]
    print("| " + " | ".join(row) + " |")
