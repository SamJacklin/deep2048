"""Stream F: what a checkpoint's small whole-board tables hold, entry by entry, for the earlier stage (and the later
where anything was written), and how its own greedy games ended (monitor.py's saved games).
From the repository root:    uv run python experiments/stream-f/global_tables.py CHECKPOINT NAME"""
import sys
import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-f")
from common import load, saved
from deep_2048.agents.ntuple.network import GLOBAL_SIZES

if __name__ == "__main__":
    path, name = sys.argv[1], sys.argv[2]
    a = load(path)
    at = a.layout.sharing.global_offset
    starts = np.cumsum((0,) + GLOBAL_SIZES)
    table = lambda k, shape: a.weights[at + starts[k]: at + starts[k + 1]].reshape(shape)
    chain, distances, inventory = table(1, (2, 16, 16)), table(2, (2, 7, 7)), table(3, (2, 17, 17))
    np.set_printoptions(linewidth=250, suppress=True)
    print(f"{name} ({path})")
    for stage, word in enumerate(("earlier", "later")):
        if not inventory[stage].any():
            print(f"\n{word} stage: nothing written")
            continue
        print(f"\n{word} stage, inventory: rows are cells holding a 512 or more (0 to 8), columns are empty cells (0 to 10)")
        print(inventory[stage, :9, :11].round().astype(int))
        written = inventory[stage] != 0
        rows = [f"{n}: {inventory[stage, n][written[n]].mean():+,.0f} ({written[n].sum()})" for n in range(17) if written[n].any()]
        print("    mean over the entries written, by cells holding a 512 or more: " + "; ".join(rows))
        print(f"{word} stage, chain: rows are sizes present below the largest without a gap (0 to 6), columns are links adjacent from the top (0 to 6)")
        print(chain[stage, :7, :7].round().astype(int))
        print(f"{word} stage, distances: rows are steps from the largest tile to its half (1 to 6), columns from the half to the next (1 to 6)")
        print(distances[stage, 1:, 1:].round().astype(int))
    games = saved("monitor", name + ".npz")
    played = np.load(games)
    score, top = played["alone"], played["alone_top"]
    cuts = np.percentile(score, [1, 10, 25, 50, 75, 90, 99, 100]).astype(int)
    print(f"\nits {len(score):,} greedy games: scores at the 1st, 10th, 25th, 50th, 75th, 90th, 99th percentile and the highest: " + ", ".join(f"{c:,}" for c in cuts))
    print("    largest tile at the end: " + ", ".join(f"{2 ** int(e):,} in {n:,}" for e, n in zip(*np.unique(top, return_counts=True))))
