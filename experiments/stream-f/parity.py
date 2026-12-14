"""Stream F, preflight: with the new tables off, existing checkpoints play exactly as they did before this branch's
changes to the network code. Games saved by the code before (the audit's and Stream E's) are replayed and compared
game for game:
    the reference Split512 on chain512 at depth 3 in the reference player, against the reference's saved games
    Stream E's lap checkpoint (every tuple table copied) on chain512, against Stream E's saved screen
    the reference Split512's greedy games alone and in the reference player, against Stream E's monitor
From the repository root:    uv run python experiments/stream-f/parity.py"""
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-e")
from e1 import trace_game
from experiments.audit import bench, player, ref
from experiments.audit.roots import DEAD_BOARD
from deep_2048.agents.ntuple import NTupleNetwork

LAP = "checkpoints/ntuple/stream-e-lap-from3.3M/games_3400000.npz"
GAMES, FIRST, ROOM = 1000, 600_000, 250_000

if __name__ == "__main__":
    e = NTupleNetwork.load(ref.MAIN)[0]
    none, no_stages = np.zeros(0, np.uint64), np.zeros(0, np.int64)
    for name, path, saved in (("the reference Split512", ref.SPLIT512, ref.GAMES + bench.KINDS["chain512"][2]), ("Stream E's lap checkpoint at 3.4M", LAP, "experiments/stream-e/data/screen-chain512-lap-3400000.npy")):
        a = NTupleNetwork.load(path)[0]
        player.game(e.weights, e.layout, a.weights, a.layout, 0, 3, False, DEAD_BOARD, 0, np.random.default_rng(0), none, no_stages)
        seeds, prefix, played, seconds = bench.run("chain512", 0, 4000, e, a)
        x, y = np.array([g[:2] for g in played], float), np.load(saved)[: len(seeds)]
        print(f"{name} on chain512, depth 3: {len(x):,} games in {seconds:,.0f} s, {int((x != y[:, :2]).any(1).sum())} differ from the saved games "
              f"(makes the 32768 {100 * (x[:, 1] >= 32768).mean():.2f}% of all source games)", flush=True)
        assert (x == y[:, :2]).all()
    a = NTupleNetwork.load(ref.SPLIT512)[0]
    old = np.load("experiments/stream-e/data/monitor-reference.npz")

    def alone(seed):
        room = (np.zeros(ROOM, np.uint64), np.zeros(ROOM, np.uint64), np.zeros(ROOM, np.float32), np.zeros(ROOM, np.int32))
        n = trace_game(a.weights, a.layout, np.random.default_rng(seed), *room)
        return int(room[3][:n].astype(np.int64).sum())

    with ThreadPoolExecutor(10) as pool:
        scores = np.array(list(pool.map(alone, range(FIRST, FIRST + GAMES))), float)
        both = np.array(list(pool.map(lambda seed: player.game(e.weights, e.layout, a.weights, a.layout, 0, 1, False, np.uint64(0), 0, np.random.default_rng(seed), none, no_stages)[:2], range(FIRST, FIRST + GAMES))), float)
    print(f"the reference Split512, greedy, {GAMES:,} games from seed {FIRST:,}: alone {int((scores != old['alone'][:GAMES]).sum())} scores differ (mean {scores.mean():,.0f}); "
          f"in the reference player {int((both != old['composite'][:GAMES]).any(1).sum())} differ (mean {both[:, 0].mean():,.0f})")
    assert (scores == old["alone"][:GAMES]).all() and (both == old["composite"][:GAMES]).all()
    print("parity holds")
