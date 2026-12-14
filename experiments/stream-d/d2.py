"""D2: the cap on a board's step, measured and not trained with. The cap of the audit (A5):
    step = rate * K(x, x)        multiplier = min(1, BETA / step)        every weight's change times the multiplier
with BETA = 0.5, fixed in advance. For checkpoints of the Split512 run at the rate each was trained at, on corpus.py's
roots (the 6.6M network's boards; the chosen afterstate is each checkpoint's own best): how often the cap acts on a
chosen and on an unchosen afterstate, what it takes off, and what it changes of one all-afterstate sweep of a root
(every legal afterstate updated once, to first order, each by its error before any).
    uv run python experiments/stream-d/d2.py [CHECKPOINT ...]"""
import sys, time
import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-d")
import interfere as it
from corpus import PARTS
from d1 import load, records

BETA = 0.5
FOLDER = "checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/"
CHECKPOINTS = ("games_500000", "games_2000000", "stall_3300000", "stall_4600000", "stall_5600000", "stall_6600000")

if __name__ == "__main__":
    z = dict(np.load("experiments/stream-d/data/roots.npz"))
    train = z["source"] == 0   # one reading of each kind of board is enough here: the training source
    for path in sys.argv[1:] or [FOLDER + c + ".npz" for c in CHECKPOINTS]:
        began = time.perf_counter()
        w, lay, traces, metadata = load(path)
        E, A, rate = traces.errors, traces.abs_errors, metadata.learning_rate
        rows = []
        for r, root, (legal, rewards, values, targets, K, S, oK, margin, afters, idx, n), ch in records(w, lay, E, A, {k: v[train] for k, v in z.items()}):
            q, errors = rewards + values, targets - values
            step = rate * np.diag(K)
            mult = np.where(legal, np.minimum(1.0, BETA / np.maximum(step, 1e-300)), 0.0)
            plain = (rate * errors * legal) @ K.T          # every afterstate updated once: each value's change
            capped = (rate * errors * legal * mult) @ K.T
            own = rate * errors * np.diag(K)
            for x in range(4):
                if legal[x]:
                    rows.append((z["part"][train][r], x == ch, step[x], mult[x], errors[x], plain[x] - own[x], capped[x] - own[x] * mult[x], own[x],
                                 it.best_two(legal, q + plain)[0] != ch, it.best_two(legal, q + capped)[0] != ch))
        d = np.array(rows, float)
        print(f"\n== {path.split('/')[-1]}: {metadata.games_played:,} games, rate {rate} ({time.perf_counter() - began:,.0f} s)")
        print("| Boards | Afterstate | n | Step, median (95th; largest) | Cap acts | Multiplier where it acts, mean | Own change one update, mean \\|.\\| | with the cap | Change from the root's other updates, mean \\|.\\| | with the cap | Preferred action changes after one sweep | with the cap |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for p in range(5):
            for chosen, label in ((1, "chosen"), (0, "not chosen")):
                m = (d[:, 0] == p) & (d[:, 1] == chosen)
                acts = m & (d[:, 3] < 1)
                print(f"| {PARTS[p]} | {label} | {m.sum():,} | {np.median(d[m, 2]):.4f} ({np.percentile(d[m, 2], 95):.4f}; {d[m, 2].max():.3f}) | {acts.sum() / m.sum():.2%} | {d[acts, 3].mean() if acts.any() else float('nan'):.3f} | "
                      f"{np.abs(d[m, 7]).mean():,.1f} | {np.abs(d[m, 7] * d[m, 3]).mean():,.1f} | {np.abs(d[m, 5]).mean():,.1f} | {np.abs(d[m, 6]).mean():,.1f} | {d[m, 8].mean():.2%} | {d[m, 9].mean():.2%} |")
        m = d[:, 1] == 0
        print(f"all unchosen afterstates: the cap acts on {(d[m, 3] < 1).mean():.2%}; all chosen: {(d[~m, 3] < 1).mean():.3%}. Sum of |change from other updates| on chosen afterstates: {np.abs(d[~m, 6]).sum() / np.abs(d[~m, 5]).sum():.1%} of the uncapped", flush=True)
        del w, traces, E, A
