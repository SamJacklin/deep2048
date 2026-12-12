"""The last-quarter benchmark's table: players carried on from the same arrivals (two_nets.py's UNTIL=12 boards) on the
same tile streams to their first 32768 (TO32=1), each paired with the first.
    uv run python experiments/search/quarter.py ARRIVALS.pkl BASELINE.npy [PLAYER.npy ...]
The .npy files are two_nets.py's or dual.py's game files for the arrivals' seeds, in experiments/paired-games/games/."""
import pickle, sys
import numpy as np

GAMES = "experiments/paired-games/games/"
se = lambda v: v.std(ddof=1) / len(v) ** .5

if __name__ == "__main__":
    saved = pickle.load(open(sys.argv[1], "rb"))["games"]
    seeds = sorted(saved)
    arrived = np.array([saved[s][2] != 0 for s in seeds])
    at_arrival = np.array([saved[s][0] for s in seeds], float)
    print(f"{arrived.sum():,} arrivals of {len(seeds):,} games\n")
    print("| Player | Makes the 32768 (± 1 se) | Minus the first row | Rewards from the arrival on | Minus the first row |\n|---|---|---|---|---|")
    first = None
    for name in sys.argv[2:]:
        x = np.load(name if "/" in name else GAMES + name)[:len(seeds)]
        made, rewards = (x[arrived, 1] >= 32768).astype(float), x[arrived, 0] - at_arrival[arrived]
        if first is None:
            first = made, rewards
        d, r = made - first[0], rewards - first[1]
        paired = "—" if first[0] is made else f"{100 * d.mean():+.1f} ± {100 * se(d):.1f} points"
        paired_rewards = "—" if first[0] is made else f"{r.mean():+,.0f} ± {se(r):,.0f}"
        print(f"| {name.split('/')[-1].removesuffix('.npy')} | {made.mean():.1%} ± {se(made):.1%} | {paired} | {rewards.mean():,.0f} | {paired_rewards} |")
