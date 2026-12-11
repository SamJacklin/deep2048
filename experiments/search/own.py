"""Does search help a network in the last stretch of the 16384 stage? Its own greedy games, read as it was trained;
from each the first board with 16384, 8192, 4096 and 2048 all on it (cross.py's boards); greedy, depth 2 and depth 3
then carry every board on to a 32768 or the game's end, on the same tile stream for a board. No correction to the
values. From the repository root:
    uv run python experiments/search/own.py CHECKPOINT GAMES
DEPTHS in the environment (default 1,2,3) carries on at other depths; differences are from the first. A progress line
is printed every EVERY seconds (default 600) within a depth."""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path[:0] = [".", "experiments/search"]
from cross import carry_on, entry
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import with_repeated_halving

if __name__ == "__main__":
    (net, meta), games = NTupleNetwork.load(sys.argv[1]), int(sys.argv[2])
    w, lay = net.weights, with_repeated_halving(net.layout)
    pool, t = ThreadPoolExecutor(8), time.perf_counter()
    depths = [int(d) for d in os.environ.get("DEPTHS", "1,2,3").split(",")]
    EVERY = float(os.environ.get("EVERY", 600))
    se = lambda v: v.std(ddof=1) / len(v) ** .5
    boards = np.array(list(pool.map(lambda s: entry(w, lay, np.random.default_rng(s)), range(games))), np.uint64)
    boards = boards[boards != 0]
    print(f"{sys.argv[1]} at {meta.games_played:,} games: {len(boards):,} boards from {games:,} greedy games ({len(boards) / games:.1%} get there)\n")
    print("| Carried on by | Makes the 32768 (± 1 se) | Minus the first row | Rewards from the board on | Moves |\n|---|---|---|---|---|", flush=True)
    saved = []
    for depth in depths:
        r, told = [], time.perf_counter()
        for one in pool.map(lambda i: carry_on(w, lay, boards[i], depth, False, np.random.default_rng([7, i])), range(len(boards))):
            r.append(one)
            if time.perf_counter() - told > EVERY and len(r) < len(boards):
                told = time.perf_counter()
                print(f"  depth {depth}: {len(r):,} of {len(boards):,} boards in {told - t:,.0f} s, {np.mean([q[0] for q in r]):.1%} make the 32768", flush=True)
        r = np.array(r)
        saved.append(r)
        d = r[:, 0] - saved[0][:, 0]
        print(f"| {'Greedy' if depth == 1 else f'Depth {depth}'} | {r[:, 0].mean():.1%} ± {se(r[:, 0]):.1%} | {'—' if depth == depths[0] else f'{100 * d.mean():+.1f} ± {100 * se(d):.1f} points'} | {r[:, 1].mean():,.0f} | {r[:, 2].mean():,.0f} |", flush=True)
    # one row a board: (made it, rewards, moves) at each depth in turn
    suffix = "" if depths == [1, 2, 3] else "-d" + "".join(map(str, depths))
    np.save(f"experiments/paired-games/games/own-{os.path.basename(os.path.dirname(sys.argv[1]))}-{meta.games_played}-{games}{suffix}.npy", np.column_stack(saved))
    print(f"\n{time.perf_counter() - t:.0f} s")
