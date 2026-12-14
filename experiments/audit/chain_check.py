"""Exact replay of the last-stretch benchmark (chain.py). From the repository root:
    uv run python experiments/audit/chain_check.py [WHOLE] [CONTINUED] [AUDIT]      default 100 150 300
1. dual.py's own games carried on from each stop's file to the first 32768 (the benchmark's reference files), every
   game against what the generating run recorded.
2. WHOLE games played without a break from the deal by dual.py's game, against the generating run's results: the
   arrivals are the reference player's and stopping a game does not change it.
3. CONTINUED games carried on from each stop to the end of the game by dual.py's game.
4. AUDIT games from each stop by bench.py's player with no correction on."""
import pickle, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, ".")
from experiments.audit import bench, ref
from experiments.audit.chain import STOPS
from experiments.audit.roots import load

if __name__ == "__main__":
    whole, continued, audit = (int(v) for v in (sys.argv[1:4] + ["100", "150", "300"][len(sys.argv) - 1:]))
    games = pickle.load(open(ref.CHAIN_REFERENCE, "rb"))["games"]
    seeds = sorted(games)
    e, a = load()
    ref.game(e.weights, e.layout, a.weights, a.layout, a.weights, a.layout, 0.0, 3, False, True, 1.0, 0.0, False, False, np.uint64(0x1212212112122121), 0, np.random.default_rng(0))
    reference = lambda to32, board, score, rng: ref.game(e.weights, e.layout, a.weights, a.layout, a.weights, a.layout, 0.0, 3, to32, True, 1.0, 0.0, False, False, np.uint64(board), score, rng)

    print("== 1. dual.py from each stop to the first 32768, every game")
    to32 = np.array([games[s]["to32"][:2] for s in seeds], float)
    last = np.array([games[s]["to32"][2] for s in seeds], np.uint64)
    for name, _ in STOPS:
        file = ref.GAMES + bench.KINDS[name][2]
        x, boards = np.load(file), np.load(file.replace(".npy", "-boards.npy"))
        at = np.array([name in games[s] for s in seeds])
        starts = np.array([games[s][name][1] if name in games[s] else 0 for s in seeds], np.uint64)
        print(f"{name}: {at.sum():,} boards carried on. Score and largest tile as recorded in {int((x == to32).all(axis=1).sum()):,} of {len(seeds):,} games, last board in {int((boards[:, 1] == last).sum()):,}, first board in {int((boards[:, 0] == starts).sum()):,}")

    print(f"== 2. {whole} whole games from the deal without a break")
    began = time.perf_counter()
    with ThreadPoolExecutor() as pool:
        played = list(pool.map(lambda s: reference(False, 0, 0, np.random.default_rng(s)), seeds[:whole]))
    same = sum((g[0], g[1], int(g[3])) == games[s]["end"][:3] for s, g in zip(seeds, played))
    print(f"seeds {seeds[0]:,} to {seeds[whole - 1]:,}: score, largest tile and last board as the generating run's in {same} of {whole}, {time.perf_counter() - began:,.0f} s")

    print(f"== 3. the first {continued} boards of each stop carried on to the end of the game")
    for name, _ in STOPS:
        began, chosen = time.perf_counter(), [s for s in seeds if name in games[s]][:continued]
        def carry(seed):
            score, board, _, state = games[seed][name]
            rng = np.random.default_rng(seed)
            rng.bit_generator.state = state
            return reference(False, board, score, rng)
        with ThreadPoolExecutor() as pool:
            played = list(pool.map(carry, chosen))
        same = sum((g[0], g[1], int(g[3])) == games[s]["end"][:3] for s, g in zip(chosen, played))
        print(f"{name}: score, largest tile and last board as the generating run's in {same} of {len(chosen)}, {time.perf_counter() - began:,.0f} s")

    print(f"== 4. bench.py's player with no correction on, the first {audit} seeds of each stop to the first 32768")
    for name, _ in STOPS:
        chosen, _, played, seconds = bench.run(name, 0, audit, e, a)
        same = sum((g[0], g[1], int(g[3])) == games[s]["to32"][:3] for s, g in zip(chosen, played))
        print(f"{name}: score, largest tile and last board as the generating run's in {same} of {len(chosen)}, {seconds:,.0f} s")
