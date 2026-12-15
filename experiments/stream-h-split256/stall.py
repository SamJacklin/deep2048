"""Stream H2: when scratch-stall's adaptive rule (scripts/methods.py, Run.stalled_long and run_scratch_stall) would have
moved a run on, recorded beside the fixed schedule actually followed. Read from a run's training_history.csv only.
Rule: checked at every 100,000 games once a phase has run 500,000; a stall is a gain of under 3,000 in the training
score AND under 0.5 points in the 32768 rate, each the mean of the last 50 history rows (50,000 games), over the last
500,000 games; it is acted on only once the phase has run its floor (1.5M for the first phase, 1M for the rest), and the
first point the criteria are met earlier is the 'would have' point.
    uv run python experiments/stream-h-split256/stall.py HISTORY.csv [PHASE_STARTS, default 0,3300000,4600000,5600000]
With the fixed starts, each phase is checked as if it began there (the principal schedule is not changed)."""
import sys
import numpy as np

h = np.genfromtxt(sys.argv[1], delimiter=",", names=True)
starts = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "0,3300000,4600000,5600000").split(",")]
floors = [1_500_000, 1_000_000, 1_000_000, 1_000_000]
end = int(h["games"][-1])


def smooth(col, g):
    v = h[col][h["games"] <= g]
    return v[-50:].mean() if v.size >= 50 else None


for p, since in enumerate(starts):
    until = starts[p + 1] if p + 1 < len(starts) else end
    first = stall = None
    for g in range(since + 500_000, min(until, end) + 1, 100_000):
        a, b = smooth("avg_score", g), smooth("avg_score", g - 500_000)
        c, d = smooth("rate_32768", g), smooth("rate_32768", g - 500_000)
        if a is None or b is None:
            continue
        hit = (a - b) < 3000 and (c - d) < 0.5
        print(f"phase {p + 1} (from {since:,}): check at {g:,}: score {a - b:+,.0f}, 32768 rate {c - d:+.2f} points{'  <- criteria met' if hit else ''}")
        if hit and first is None:
            first = g
        if hit and g - since >= floors[p] and stall is None:
            stall = g
    print(f"phase {p + 1}: criteria first met at {first if first is None else f'{first:,}'}; the rule (with its floor of {floors[p]:,}) "
          f"would have moved on at {stall if stall is None else f'{stall:,}'} (fixed schedule: {until:,}{', run end' if until == end else ''})\n")
