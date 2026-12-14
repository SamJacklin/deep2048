"""D1, one more reading: when removing an alternative's whole error would change the greedy preferred action, does the
reference search (depth 3) agree with the change? For every d3 root of corpus.py: depth 3 values of the root, and for
each alternative whether the change comes from its own value overtaking the chosen one (direct) or only from what the
update does to other values (overlap), with the share of each kind that depth 3 values above the chosen move.
    uv run python experiments/stream-d/d1_search.py"""
import sys
import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-d")
import interfere as it
from corpus import PARTS
from d1 import load, records
from experiments.audit import ref
from deep_2048.agents.ntuple.search import new_transpositions
from deep_2048.game import bitboard as bb

if __name__ == "__main__":
    w, lay, traces, metadata = load(ref.SPLIT512)
    E, A = traces.errors, traces.abs_errors
    z = dict(np.load("experiments/stream-d/data/roots.npz"))
    d3 = z["source"] == 1
    sub = {k: v[d3] for k, v in z.items()}
    table, rows = new_transpositions(), []
    for r, root, (legal, rewards, values, targets, K, S, oK, margin, afters, idx, n), ch in records(w, lay, E, A, sub):
        searched = ref.dual(w, lay, w, lay, 0.0, 1 if bb.max_exponent(np.uint64(sub["roots"][r])) == 14 else 0, 1.0, 0.0, root, 3, table)
        q, errors = rewards + values, targets - values
        deep_best = it.best_two(legal, np.where(legal, searched, -np.inf))[0]
        for x in range(4):
            if not legal[x] or x == ch:
                continue
            direct = q[x] + errors[x] > q[ch]
            new = it.best_two(legal, q + errors[x] * K[:, x] / K[x, x])[0]
            rows.append((sub["part"][r], direct, new, x, ch, searched[x] > searched[ch], searched[new] > searched[ch] if new != ch else np.nan, deep_best == ch, deep_best == x,
                         searched[x] - searched[ch], errors[x] - (q[ch] - q[x])))
    d = np.array(rows, float)
    print(f"{len(d):,} alternatives of {int(d3.sum()):,} d3 roots; depth 3 prefers greedy's chosen move at {d[:, 7].mean():.1%} of them")
    print("| Roots | Alternatives | Depth 3 values the alternative above the chosen: all | where its own corrected value overtakes (direct) | n | where it does not | Change only through the overlap, to a third action: n | depth 3 values the new action above the chosen | Change only through the overlap, direct change undone: n |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for p in [1, 2, 3, 4, -1]:
        m = d[:, 0] == p if p > 0 else np.ones(len(d), bool)
        direct = m & (d[:, 1] == 1)
        third = m & (d[:, 2] != d[:, 4]) & (d[:, 2] != d[:, 3])
        undone = direct & (d[:, 2] == d[:, 4])
        print(f"| {'all' if p < 0 else PARTS[p]} | {m.sum():,} | {d[m, 5].mean():.1%} | {d[direct, 5].mean():.1%} | {direct.sum():,} | {d[m & ~direct, 5].mean():.1%} | {third.sum():,} | {np.nanmean(d[third, 6]):.1%} | {undone.sum():,} |")
    direct = d[:, 1] == 1
    print(f"where the corrected value overtakes: depth 3's value of the alternative less the chosen, mean {d[direct, 9].mean():+,.0f} (median {np.median(d[direct, 9]):+,.0f}); the corrected greedy lead, mean {d[direct, 10].mean():+,.0f}")
