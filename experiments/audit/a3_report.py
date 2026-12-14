"""A3.3's table: what each candidate adds after the first 32768 on the 2,313 boards of the post-32768 benchmark, game
for game against the reference, with the last boards. From the repository root:
    uv run python experiments/audit/a3_report.py NAME [NAME ...]      the NAMEs given to bench.py post32"""
import pickle, sys
import numpy as np
sys.path.insert(0, ".")
from experiments.audit import ref
from deep_2048.game import bitboard as bb

REFERENCE = "post32-split512-beta0-boundary-d3-4000"


def tiles(board):
    return sorted((bb.get_cell(np.uint64(board), i) for i in range(16)), reverse=True)


if __name__ == "__main__":
    start = pickle.load(open(ref.POST32, "rb"))["games"]
    rows = np.array([i for i in sorted(start) if start[i][2] != 0])
    before = np.array([start[i][0] for i in rows], float)
    base = None
    print(f"{len(rows):,} boards at the first 32768, score there {before.mean():,.0f}\n")
    print("| Player | Added after the 32768 (± 1 se) | Minus the reference, game for game (± 1 se) | Games that differ | Last board holds a 16384 | an 8192 its next largest | a 4096 or less | two 32768s |\n|---|---:|---:|---:|---:|---:|---:|---:|")
    for name in [REFERENCE] + [f"audit-post32-{n}" for n in sys.argv[1:]]:
        played, boards = np.load(ref.GAMES + name + ".npy")[rows], np.load(ref.GAMES + name + "-boards.npy")[rows, 1]
        added = played[:, 0] - before
        last = [tiles(b) for b in boards]
        second = np.array([t[1] for t in last])
        if base is None:
            base, versus, differ = added, "", ""
        else:
            gap = added - base
            versus, differ = f"{gap.mean():+,.0f} ± {gap.std(ddof=1) / len(gap) ** .5:,.0f}", f"{(gap != 0).mean():.1%}"
        print(f"| {'reference' if name == REFERENCE else name[13:]} | {added.mean():,.0f} ± {added.std(ddof=1) / len(added) ** .5:,.0f} | {versus} | {differ} | {(second == 14).mean():.1%} | {(second == 13).mean():.1%} | {(second <= 12).mean():.1%} | {(second == 15).mean():.1%} |")
