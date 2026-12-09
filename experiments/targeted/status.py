"""Where experiments/targeted/run.sh stands: one row an arm, as a table. From the repository root:
    uv run python experiments/targeted/status.py [TARGET]
TARGET is the game count the arms are training to (default 6500000). Training figures are over the arm's whole games
so far (not the ones started from a pool), and the control's over the same number of games beside them. The measured
columns appear once two_nets.py has saved the arm's games; a line of run.log shows the measurement under way."""
import csv, sys
from pathlib import Path
import numpy as np

ARMS, GAMES, START = ("control", "ordinary", "large", "mixed"), "experiments/paired-games/games/two-three-", 6_400_000
target = int(sys.argv[1]) if len(sys.argv) > 1 else 6_500_000
name = f"{target / 1e6:g}M"


def history(arm):
    path = Path(f"experiments/targeted-{arm}/training_history.csv")
    return [h for h in csv.DictReader(open(path)) if int(h["games"]) <= target] if path.exists() else []


def pm(d):
    return f"{d.mean():+,.0f} ± {d.std(ddof=1) / len(d) ** .5:,.0f}"


def played(arm, tail):
    path = Path(f"{GAMES}targeted-{arm}-{name}-{tail}.npy")
    return np.load(path) if path.exists() else None


base_greedy, base_deep, control = np.load(GAMES + "split64-scratch-6.4M-d1-10000.npy"), np.load(GAMES + "split64-scratch-7.3M-d3-4000.npy"), history("control")
mean = lambda rows, key: np.mean([float(h[key]) for h in rows])
print(f"| Arm | Games trained | Games/s | Training score | Control's, same games | >=16384 | >=32768 | Pool games | Moves a pool game | Greedy, 10,000 | Minus the start | Depth 3, 1,000 | Minus the start |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for arm in ARMS:
    rows = history(arm)
    if not rows:
        print(f"| {arm} | waiting | | | | | | | | | | | |")
        continue
    done, pool = int(rows[-1]["games"]) - START, sum(int(h["afterstate_games"]) for h in rows)
    greedy, deep = played(arm, "d1-10000"), played(arm, "d3-1000")
    print(f"| {arm} | {done:,} of {target - START:,} | {mean(rows, 'games_per_second'):.0f} | {mean(rows, 'avg_score'):,.0f} | {mean(control[:len(rows)], 'avg_score'):,.0f} | {mean(rows, 'rate_16384'):.1f}% | {mean(rows, 'rate_32768'):.1f}% | "
          f"{pool:,} | {sum(int(h['afterstate_moves']) for h in rows) / pool if pool else 0:,.0f} | "
          + (f"{greedy[:, 0].mean():,.0f} | {pm(greedy[:, 0] - base_greedy[:, 0])}" if greedy is not None else " | ") + " | "
          + (f"{deep[:, 0].mean():,.0f} | {pm(deep[:, 0] - base_deep[:len(deep), 0])}" if deep is not None else " | ") + " |")
print(f"\nThe start (6.4M): greedy {base_greedy[:, 0].mean():,.0f}, depth 3 on the first 1,000 seeds {base_deep[:1000, 0].mean():,.0f}")
log = Path("experiments/targeted/run.log")
if log.exists():
    last = log.read_text().splitlines()[-1].strip()
    print("run.log: " + last[:200])
    if " games in " in last:  # a measurement under way: the start's average over the same first seeds
        n, of = (int(x.replace(",", "")) for x in (last.split()[0], last.split()[2]))
        same = (base_greedy if of == 10_000 else base_deep)[:n, 0]
        print(f"the start over the same {n:,} seeds: avg {same.mean():,.0f} ± {same.std(ddof=1) / n ** .5:,.0f}")
