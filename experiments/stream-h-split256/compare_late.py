"""Stream H: q4, q4b (conversion to the first 32768, points) and the after-32768 score, each tag against a base tag,
paired game for game. Tags are g-file tags ('h-s256-2000k', 'control-2000k', or 'ref' for the 6.6M reference).
    uv run python experiments/stream-h-split256/compare_late.py BASE TAG..."""
import pickle, sys
import numpy as np

G = "experiments/paired-games/games/"
q4m = np.load(G + "q4-split512-beta0-boundary-to32-d3-4000-boards.npy")[:, 0] != 0
q4bm = np.load(G + "q4b-split512-beta0-boundary-to32-d3-4000-from300000-boards.npy")[:, 0] != 0
p32 = pickle.load(open(G + "post32-q4-split512-beta0-boundary-to32-d3-4000.pkl", "rb"))["games"]
p32m = np.array([p32[i][2] != 0 for i in range(len(p32))])
REF = {"q4": np.load(G + "q4-split512-beta0-boundary-to32-d3-4000.npy"),
       "q4b": np.load(G + "q4b-split512-beta0-boundary-to32-d3-4000-from300000.npy"),
       "post32": np.load(G + "post32-split512-beta0-boundary-d3-4000.npy")}


def load(tag):
    if tag == "ref":
        return REF
    try:
        return {"q4": np.load(f"{G}g-q4-{tag}-d3-4000-from0.npy"), "q4b": np.load(f"{G}g-q4b-{tag}-d3-4000-from300000.npy"),
                "post32": np.load(f"{G}post32-g-{tag}-d3-4000.npy")}
    except FileNotFoundError:
        return None


def series(x):
    return (100.0 * (x["q4"][q4m, 1] >= 32768), 100.0 * (x["q4b"][q4bm, 1] >= 32768), x["post32"][p32m, 0].astype(float))


def d(a, b):
    v = a - b
    return f"{v.mean():+,.2f} ± {v.std(ddof=1) / np.sqrt(len(v)):,.2f}"


base = series(load(sys.argv[1]))
print(f"| Tag | q4 | vs {sys.argv[1]} | q4b | vs | after 32768 | vs |")
print("|---|---:|---:|---:|---:|---:|---:|")
for tag in sys.argv[1:]:
    x = load(tag)
    if x is None:
        print(f"| {tag} | missing |"); continue
    s = series(x)
    print(f"| {tag} | {s[0].mean():.1f}% | {d(s[0], base[0])} | {s[1].mean():.1f}% | {d(s[1], base[1])} | {s[2].mean():,.0f} | {d(s[2], base[2])} |")
