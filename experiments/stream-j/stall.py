"""Stream J: the original Split512 run's stall rule (scripts/methods.py, scratch-stall), read off a run's training history.
Every 100,000 games, once a phase has run 500,000: a stall is a gain of under 3,000 in the training score and under
0.5 points in the 32768 rate over the last 500,000 games, each the mean of the last 50 history rows (50,000 games). A
stall is acted on only once the phase has run its floor (1.5M for the first phase, 1M after); earlier, the first
point the criteria are met is noted as where it would have moved on. The phases: TC at 0.02; at 0.02 with the sums
reset; 0.005; 0.00125. A stall in the last phase ends the run. From the repository root:
    uv run python experiments/stream-j/stall.py RUN [--starts G ...]     replay the rule over the history so far
    uv run python experiments/stream-j/stall.py RUN --check G --starts G ...     one check: prints continue, stall or end
`--starts` gives the phase starts already taken (the first is 0); without it the replay takes the rule's own."""
import csv, sys
import numpy as np

PHASES = ((0.02, False), (0.02, True), (0.005, False), (0.00125, False))
FLOORS = (1_500_000, 1_000_000, 1_000_000, 1_000_000)
STEP, WINDOW, SMOOTH, GAIN, GAIN_32768 = 100_000, 500_000, 50, 3_000.0, 0.5


def history(run):
    rows = {int(r["games"]): (float(r["avg_score"]), float(r["rate_32768"])) for r in csv.DictReader(open(f"experiments/{run}/training_history.csv"))}
    games = np.array(sorted(rows))
    return games, np.array([rows[g] for g in games])


def smoothed(h, games):
    g, x = h
    upto = x[g <= games]
    return upto[-SMOOTH:].mean(axis=0) if len(upto) >= SMOOTH else None


def criteria(h, games, since):
    """(score gain, 32768 gain, met) over the last window, or None before the phase has run a window."""
    if games - since < WINDOW:
        return None
    now, before = smoothed(h, games), smoothed(h, games - WINDOW)
    if now is None or before is None:
        return None
    d = now - before
    return d[0], d[1], d[0] < GAIN and d[1] < GAIN_32768


def check(h, games, starts):
    """The rule at `games` with these phase starts: ('continue' | 'would' | 'stall' | 'end', gains)."""
    phase = len(starts) - 1
    c = criteria(h, games, starts[-1])
    if c is None or not c[2]:
        return "continue", c
    if games - starts[-1] < FLOORS[phase]:
        return "would", c
    return ("end" if phase == len(PHASES) - 1 else "stall"), c


def replay(h, starts=None, upto=None):
    """Walk the history in steps of STEP, taking the rule's stalls after the given starts. Prints each check."""
    starts = list(starts or [0])
    would = {}
    last = int(h[0][-1]) if upto is None else upto
    for g in range(STEP, last + 1, STEP):
        if g <= starts[-1]:
            continue
        what, c = check(h, g, starts)
        if c is not None:
            print(f"  {g:>9,} phase {len(starts)}: score {c[0]:+8,.0f}, 32768 {c[1]:+5.2f} points: {what}")
        if what == "would":
            would.setdefault(len(starts), g)
        elif what == "stall":
            starts.append(g)
        elif what == "end":
            print(f"  ends at {g:,}")
            break
    print(f"phase starts {[f'{s:,}' for s in starts]}; would have moved on at {would}")
    return starts


if __name__ == "__main__":
    args = sys.argv[1:]
    run = args[0]
    starts = [int(x) for x in args[args.index("--starts") + 1:]] if "--starts" in args else None
    h = history(run)
    if "--check" in args:
        what, c = check(h, int(args[args.index("--check") + 1]), starts)
        print(what if c is None else f"{what} {c[0]:+.0f} {c[1]:+.2f}")
    else:
        replay(h, starts)
