"""Where the split-boundary runs of the 8 December roadmap's B1 stand against the split64 run at the same games: training
scores over the last WINDOW games (default 100,000) and each run's greedy evaluations, paired by seed with split64's.
From the repository root:
    uv run python experiments/boundaries/status.py [WINDOW]"""
import csv, json, sys
from pathlib import Path
import numpy as np

RUN, window = "experiments/methods-8x6-scratch-stall-small-three-", int(sys.argv[1]) if len(sys.argv) > 1 else 100_000


def history(rule):
    path = Path(f"{RUN}{rule}/training_history.csv")
    return list(csv.DictReader(open(path))) if path.exists() else []


def evaluations(rule):
    path = Path(f"{RUN}{rule}/evaluations.json")
    return {int(e["key"]["label"].split("(")[1].split(" games")[0].replace(",", "")): np.array(e["result"]["scores"]) for e in json.loads(path.read_text())} if path.exists() else {}


def mean(rows, column):
    return sum(float(r[column]) for r in rows) / len(rows)


base, base_scores = history("split64"), evaluations("split64")
print(f"| Rule | Games | Games/s | Training score, last {window:,} | split64's, same games | >=16384 | split64's | >=32768 | split64's | Moves | split64's |\n|---|---|---|---|---|---|---|---|---|---|---|")
for rule in ("split128", "split256", "split512"):
    rows = history(rule)
    if not rows:
        continue
    games = int(rows[-1]["games"])
    mine, theirs = ([r for r in h if games - window < int(r["games"]) <= games] for h in (rows, base))
    print(f"| {rule} | {games:,} | {float(rows[-1]['games_per_second']):.0f} | {mean(mine, 'avg_score'):,.0f} | {mean(theirs, 'avg_score'):,.0f} | {mean(mine, 'rate_16384'):.1f}% | {mean(theirs, 'rate_16384'):.1f}% | "
          f"{mean(mine, 'rate_32768'):.1f}% | {mean(theirs, 'rate_32768'):.1f}% | {int(rows[-1]['moves']) / 1e6:,.0f}M | {int(theirs[-1]['moves']) / 1e6:,.0f}M |")
print("\n| Rule | Evaluated at | Greedy, seeds 0 to 999 | split64 | Difference, paired |\n|---|---|---|---|---|")
for rule in ("split128", "split256", "split512"):
    for games, scores in sorted(evaluations(rule).items()):
        other = base_scores[games]
        d = scores - other
        print(f"| {rule} | {games:,} | {scores.mean():,.0f} ± {scores.std(ddof=1) / len(scores) ** .5:,.0f} | {other.mean():,.0f} ± {other.std(ddof=1) / len(other) ** .5:,.0f} | {d.mean():+,.0f} ± {d.std(ddof=1) / len(d) ** .5:,.0f} |")
