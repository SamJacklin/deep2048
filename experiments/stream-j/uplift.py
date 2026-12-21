"""Stream J: search uplift on identical seeds. The reference player (the main network to the first 16384, the checkpoint
after) plays greedily (depth 1) the same whole games, seeds 0 on, that screen.py's `whole` kind played at depth 3, and
the uplift is the depth-3 score less the greedy score, game for game. From the repository root:
    uv run python experiments/stream-j/uplift.py CHECKPOINT NAME GAMES [--against NAME ...]
NAME is the screened name (screen-whole-NAME.npy); `reference` takes the reference's own saved depth-3 games.
Writes experiments/stream-j/data/greedy-whole-NAME.npy: (score, largest tile) by seed."""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, ".")
from experiments.audit import bench, player, ref
from experiments.audit.roots import DEAD_BOARD
from deep_2048.agents.ntuple import NTupleNetwork

se = lambda v: v.std(ddof=1) / len(v) ** .5
DATA = "experiments/stream-j/data/"
NONE, NO_STAGES = np.zeros(0, np.uint64), np.zeros(0, np.int64)


def depth3(name, games):
    if name == "reference":
        return np.load(ref.GAMES + bench.KINDS["whole"][2])[:games, :2].astype(float)
    return np.load(f"{DATA}screen-whole-{name}.npy")[:games]


def greedy(path, name, games):
    """The reference player's greedy whole games with this second network on seeds 0 to games - 1, saved once."""
    out = f"{DATA}greedy-whole-{name}.npy"
    if os.path.exists(out) and len(np.load(out)) >= games:
        return np.load(out)[:games]
    e, a = NTupleNetwork.load(ref.MAIN)[0], NTupleNetwork.load(path)[0]
    player.game(e.weights, e.layout, a.weights, a.layout, 0, 1, False, DEAD_BOARD, 0, np.random.default_rng(0), NONE, NO_STAGES)
    began = time.perf_counter()
    with ThreadPoolExecutor(10) as pool:
        x = np.array(list(pool.map(lambda s: player.game(e.weights, e.layout, a.weights, a.layout, 0, 1, False, np.uint64(0), 0,
                                                         np.random.default_rng(s), NONE, NO_STAGES)[:2], range(games))), float)
    np.save(out, x)
    print(f"{name}: {games:,} greedy games, seeds 0 on, in {time.perf_counter() - began:,.0f} s", flush=True)
    return x


if __name__ == "__main__":
    args = sys.argv[1:]
    against = args[args.index("--against") + 1:] if "--against" in args else []
    args = args[: args.index("--against")] if "--against" in args else args
    path, name, games = args[0], args[1], int(args[2])
    g, d = greedy(path, name, games), depth3(name, games)
    top = lambda x: 100 * (x[:, 1] >= 32768)
    u, ut = d[:, 0] - g[:, 0], top(d) - top(g)
    print(f"{name}, {games:,} games, seeds 0 on: greedy {g[:, 0].mean():,.0f} ± {se(g[:, 0]):,.0f} (a 32768 in {top(g).mean():.1f}%), "
          f"depth 3 {d[:, 0].mean():,.0f} ± {se(d[:, 0]):,.0f} ({top(d).mean():.1f}%); uplift {u.mean():+,.0f} ± {se(u):,.0f}, "
          f"32768s {ut.mean():+.2f} ± {se(ut):.2f} points")
    for o in against:
        og = np.load(f"{DATA}greedy-whole-{o}.npy")
        n = min(games, len(og), len(depth3(o, games)))
        ou = depth3(o, n)[:, 0] - og[:n, 0]
        diff, dg = u[:n] - ou, g[:n, 0] - og[:n, 0]
        print(f"    against {o}, {n:,} games: greedy {dg.mean():+,.0f} ± {se(dg):,.0f}; uplift {diff.mean():+,.0f} ± {se(diff):,.0f}")
