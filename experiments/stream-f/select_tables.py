"""Stream F, F1: which two of the eight tuple tables get a later-stage copy of their own. Read from Stream E's saved
TD errors of Split512's own greedy games (experiments/stream-e/data/e1-split512-bias.npz: for each weight two laps
visit 20 times each, the sum of its errors and its visits by lap and by half of the source games).

    uv run python experiments/stream-f/select_tables.py

The rule, fixed before this was run and before any scratch game was played. On the weights laps 1 and 2 both visit 20
times (and at least once in each half of the games), a table's conflict is the error its two laps cancel:
sum over weights of |errors of lap 1| + |errors of lap 2| - |errors of both|. It grows with how many shared weights
the table has, how often the later lap reads them and how squarely the laps' errors oppose. The two tables with the
most are taken if the same two lead in each half of the games taken alone; if not, tables 0 and 1."""
import sys
import numpy as np
sys.path.insert(0, ".")
from deep_2048.agents.ntuple.network import NETWORKS

SHARED_VISITS, TABLE = 20, 16 ** 6

if __name__ == "__main__":
    d = np.load("experiments/stream-e/data/e1-split512-bias.npz")
    ids, sums, visits = d["ids"], d["sums"].astype(float), d["visits"].astype(np.int64)
    both = (visits[:, 0].sum(1) >= SHARED_VISITS) & (visits[:, 1].sum(1) >= SHARED_VISITS) & (visits[:, 0].min(1) > 0) & (visits[:, 1].min(1) > 0)
    table = ids // TABLE
    r = lambda x, y: np.corrcoef(x, y)[0, 1]
    print("| Table | Cells | Shared weights | Lap 2 reads on them | Errors cancelled: all | first half | second half | Share cancelled | "
          "Lap 2 reads where the laps oppose in both halves | Correlation of the laps' mean errors, noise removed |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    cancelled = np.zeros((8, 3))
    for t in range(8):
        at = both & (table == t)
        a, b = sums[at][:, 0], sums[at][:, 1]
        mass = lambda x, y: (np.abs(x) + np.abs(y) - np.abs(x + y)).sum()
        cancelled[t] = mass(a.sum(1), b.sum(1)), mass(a[:, 0], b[:, 0]), mass(a[:, 1], b[:, 1])
        m = sums[at] / np.maximum(visits[at], 1)
        sa, sb, reads = np.sign(m[:, 0]), np.sign(m[:, 1]), visits[at][:, 1].sum(1).astype(float)
        oppose = (sa[:, 0] == sa[:, 1]) & (sb[:, 0] == sb[:, 1]) & (sa[:, 0] != sb[:, 0])
        cross = (r(m[:, 0, 0], m[:, 1, 1]) + r(m[:, 0, 1], m[:, 1, 0])) / 2
        within = np.sqrt(r(m[:, 0, 0], m[:, 0, 1]) * r(m[:, 1, 0], m[:, 1, 1]))
        share = cancelled[t, 0] / (np.abs(a.sum(1)) + np.abs(b.sum(1))).sum()
        print(f"| {t} | {'-'.join(map(str, NETWORKS['8x6'][t]))} | {int(at.sum()):,} | {int(reads.sum()):,} | {cancelled[t, 0]:,.0f} | {cancelled[t, 1]:,.0f} | {cancelled[t, 2]:,.0f} | "
              f"{100 * share:.1f}% | {100 * reads[oppose].sum() / reads.sum():.1f}% | {cross / within:+.2f} |")
    order = [list(np.argsort(-cancelled[:, k])) for k in range(3)]
    print("\nTables by errors cancelled: all games " + ", ".join(map(str, order[0])) + "; first half " + ", ".join(map(str, order[1])) + "; second half " + ", ".join(map(str, order[2])))
    agree = set(order[0][:2]) == set(order[1][:2]) == set(order[2][:2])
    chosen = sorted(int(t) for t in order[0][:2]) if agree else [0, 1]
    print(f"The same two lead in each half: {agree}. Tables chosen: {chosen[0]} and {chosen[1]} "
          f"({'-'.join(map(str, NETWORKS['8x6'][chosen[0]]))} and {'-'.join(map(str, NETWORKS['8x6'][chosen[1]]))})"
          + ("" if agree else ", the fallback"))
    print(f"Gap from the second table to the third: {100 * (cancelled[order[0][1], 0] / cancelled[order[0][2], 0] - 1):.1f}% of the third's")
