"""The screen's table: each arm's training games over a window, beside the small-tile run and the plain 8x6 at the same games.
usage: report.py [FROM TO]   (default 400000 500000; run from anywhere)"""
import csv, glob, os, sys

lo, hi = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (400_000, 500_000)
here = os.path.dirname(os.path.abspath(__file__))
main = os.path.join(here, "../../../deep2048/experiments")  # the first runs' histories are in the main checkout
runs = [("Plain 8x6", f"{main}/methods-8x6-scratch-stall"), ("Small-tile tables (first run)", f"{main}/methods-8x6-scratch-stall-small"),
        ("Two-large-tile tables (stopped run)", f"{here}/../methods-8x6-scratch-stall-small-over2")]
runs += [(os.path.basename(d).replace("methods-8x6-scratch-stall-", "Arm ").replace("small-", ""), d) for d in sorted(glob.glob(f"{here}/../methods-8x6-scratch-stall-*small-*")) if not d.endswith("small-over2")]
print(f"Training games {lo:,} to {hi:,}\n\n| Run | Games so far | Avg score | ≥16384 | ≥32768 | 16384→32768 | Games/s |\n|---|---|---|---|---|---|---|")
for name, folder in runs:
    try:
        rows = [{k: float(v or 0) for k, v in r.items()} for r in csv.DictReader(open(f"{folder}/training_history.csv"))]
    except FileNotFoundError:
        continue
    window = [r for r in rows if lo < r["games"] <= hi]
    if not window:
        print(f"| {name} | {int(rows[-1]['games']) if rows else 0:,} | — | — | — | — | — |")
        continue
    games = [r["games"] - p for r, p in zip(window, [lo] + [r["games"] for r in window])]  # each row covers the games since the last
    mean = lambda key: sum(r[key] * g for r, g in zip(window, games)) / sum(games)
    a, b = mean("rate_16384"), mean("rate_32768")
    print(f"| {name} | {int(rows[-1]['games']):,} | {mean('avg_score'):,.0f} | {a:.1f}% | {b:.1f}% | {b / a if a else 0:.1%} | {sum(games) / sum(g / r['games_per_second'] for r, g in zip(window, games)):.0f} |")
