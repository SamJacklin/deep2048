"""Stream G7: original quarter, independent quarter (conversion to the first 32768) and after the first 32768 (mean
score of the 2,313 boards' games), each arm against the control and the 6.6M reference, paired game for game.
    uv run python experiments/stream-g/compare_late.py 1000k [2000k]"""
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
    try:
        return {"q4": np.load(f"{G}g-q4-{tag}-d3-4000-from0.npy"), "q4b": np.load(f"{G}g-q4b-{tag}-d3-4000-from300000.npy"),
                "post32": np.load(f"{G}post32-g-{tag}-d3-4000.npy")}
    except FileNotFoundError:
        return None


def diff(a, b):
    v = a - b
    return f"{v.mean():+,.2f} ± {v.std(ddof=1) / np.sqrt(len(v)):,.2f}"


for age in sys.argv[1:]:
    ctl = load(f"control-{age}")
    print(f"\n## {age}: quarter conversions (points) and after-32768 score")
    print("| Arm | Quarter | vs control | vs reference | Independent quarter | vs control | vs reference | After 32768 (2,313) | vs control | vs reference |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in ("control", "late40", "quarter20", "ref"):
        x = REF if arm == "ref" else load(f"{arm}-{age}")
        if x is None:
            continue
        c4, c4b = 100.0 * (x["q4"][q4m, 1] >= 32768), 100.0 * (x["q4b"][q4bm, 1] >= 32768)
        r4, r4b = 100.0 * (REF["q4"][q4m, 1] >= 32768), 100.0 * (REF["q4b"][q4bm, 1] >= 32768)
        k4, k4b = 100.0 * (ctl["q4"][q4m, 1] >= 32768), 100.0 * (ctl["q4b"][q4bm, 1] >= 32768)
        s, rs, ks = x["post32"][p32m, 0], REF["post32"][p32m, 0], ctl["post32"][p32m, 0]
        print(f"| {'reference 6.6M' if arm == 'ref' else arm} | {c4.mean():.1f}% | {diff(c4, k4)} | {diff(c4, r4)} | {c4b.mean():.1f}% | {diff(c4b, k4b)} | {diff(c4b, r4b)} | "
              f"{s.mean():,.0f} | {diff(s, ks)} | {diff(s, rs)} |")
