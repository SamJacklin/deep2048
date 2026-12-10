"""The last line of a chain's log and, if a measurement is under way, a saved run's average over the same first seeds.
    uv run python experiments/targeted/progress.py LOG GREEDY.npy DEEP.npy
GREEDY and DEEP are the saved games to compare with: 10,000 greedy games and depth 3 games on the seeds being played."""
import sys
from pathlib import Path
import numpy as np

last = [line for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()][-1].strip()
print(last[:220])
if " games in " in last:
    n, of = (int(x.replace(",", "")) for x in (last.split()[0], last.split()[2]))
    same = np.load(sys.argv[2] if of == 10_000 else sys.argv[3])[:n, 0]
    print(f"the saved run over the same {n:,} seeds: avg {same.mean():,.0f} ± {same.std(ddof=1) / n ** .5:,.0f}")
