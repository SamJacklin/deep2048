"""Stream E, E5: what a checkpoint's own greedy play and values look like, for watching a training run.
    training policy   the checkpoint alone, greedy whole games as it trains (seeds 600,000 on): score, how often it makes
                      the 16384 and the 32768, the value less the rewards collected by lap, the mean TD error by lap,
                      how many weights each lap reads in each block of tables
    lap alias         on its lap 2 afterstates without a 512: the value less that of the lap 1 board every unsplit
                      network reads them as (0 without a second copy of the tuple tables)
    reference player  the main network to the first 16384 and the checkpoint after, greedy (depth 1), the same seeds
From the repository root:
    uv run python experiments/stream-e/monitor.py CHECKPOINT NAME [GAMES] [--against NAME ...]      default 1000 games
Writes experiments/stream-e/data/monitor-NAME.npz."""
import sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-e")
from e1 import CELLS, clustered, describe, trace_game
from e1_alias import shifted
from experiments.audit import player, ref
from experiments.audit.roots import DEAD_BOARD
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import evaluate, fill_indices
from deep_2048.game import bitboard as bb

FIRST, ROOM = 600_000, 250_000
se = lambda v: v.std(ddof=1) / len(v) ** .5


@njit
def alias_gap(w, lay, afters, out):
    for i in range(len(afters)):
        mirror = shifted(afters[i], 10, -1)
        out[i] = evaluate(w, lay, afters[i], afters[i]) - evaluate(w, lay, mirror, mirror)


@njit
def visited(lay, afters, laps, seen):
    idx = np.zeros(128, np.int64)
    for i in range(len(afters)):
        for k in range(fill_indices(lay, afters[i], afters[i], idx)):
            seen[laps[i], idx[k]] = True


if __name__ == "__main__":
    args = sys.argv[1:]
    against = args[args.index("--against") + 1:] if "--against" in args else []
    args = args[: args.index("--against")] if "--against" in args else args
    path, name = args[0], args[1]
    games = int(args[2]) if len(args) > 2 else 1000
    a = NTupleNetwork.load(path)[0]
    w, lay = a.weights, a.layout
    trace_game(w, lay, np.random.default_rng(0), np.zeros(4, np.uint64), np.zeros(4, np.uint64), np.zeros(4, np.float32), np.zeros(4, np.int32))
    began = time.perf_counter()

    def play(seed):
        s, af, v, r = np.zeros(ROOM, np.uint64), np.zeros(ROOM, np.uint64), np.zeros(ROOM, np.float32), np.zeros(ROOM, np.int32)
        n = trace_game(w, lay, np.random.default_rng(seed), s, af, v, r)
        r = r[:n].astype(np.int64)
        td = np.append(r[1:] + v[1:n], 0.0) - v[:n]
        return af[:n].copy(), v[:n].copy(), (r.sum() - np.cumsum(r)).astype(np.float32), td.astype(np.float32), int(r.sum()), int(bb.max_exponent(af[n - 1]))

    with ThreadPoolExecutor(10) as pool:
        played = list(pool.map(play, range(FIRST, FIRST + games)))
    afters, values, returns, errors = (np.concatenate([g[k] for g in played]) for k in range(4))
    game = np.concatenate([np.full(len(g[0]), i, np.int32) for i, g in enumerate(played)])
    scores, tops = np.array([g[4] for g in played], float), np.array([g[5] for g in played])
    cells, laps = np.zeros(len(afters), np.int8), np.zeros(len(afters), np.int8)
    describe(afters, cells, laps)
    seconds = time.perf_counter() - began
    print(f"{name} ({path}), {lay.n_weights:,} weights")
    print(f"training policy: {games:,} greedy games alone, seeds {FIRST:,} on, {len(afters) / seconds:,.0f} moves a second on 10 threads: score {scores.mean():,.0f} ± {se(scores):,.0f}, "
          f"a 16384 in {100 * (tops >= 14).mean():.1f}%, a 32768 in {100 * (tops >= 15).mean():.1f}%", flush=True)
    print("| Afterstates | Value | Rewards collected afterwards | Value less rewards (± over games) | Mean TD error | Mean absolute TD error |\n|---|---:|---:|---:|---:|---:|")
    rows = [(CELLS[c], cells == c) for c in range(9)] + [("lap 1", laps == 0), ("lap 2", laps == 1)]
    for label, at in rows:
        if at.sum() > 100:
            d, s, _ = clustered((values[at] - returns[at]).astype(float), game[at], games)
            print(f"| {label} | {values[at].mean():,.0f} | {returns[at].mean():,.0f} | {d:+,.0f} ± {s:,.0f} | {errors[at].mean():+.2f} | {np.abs(errors[at]).mean():.1f} |")
    seen = np.zeros((3, lay.n_weights), np.bool_)
    visited(lay, afters, laps, seen)
    tuple_weights, base = int(lay.offsets[-1]) + 16 ** 6, lay.n_weights - (int(lay.offsets[-1]) + 16 ** 6 if lay.sharing.lap_offset else 0)
    for lap in range(3):
        print(f"  lap {lap + 1} reads {int(seen[lap, :tuple_weights].sum()):,} weights of the first copy of the tuple tables, {int(seen[lap, tuple_weights:base].sum()):,} of the small tables, {int(seen[lap, base:].sum()):,} of the second copy")
    del seen
    x = afters[(cells == 4) | (cells == 5)][::20]
    gap = np.zeros(len(x))
    alias_gap(w, lay, x, gap)
    print(f"lap alias: {len(x):,} lap 2 afterstates without a 512, value less the value of the lap 1 board they mirror: mean {gap.mean():+,.0f}, sd {gap.std():,.0f}, median {np.median(gap):+,.0f}", flush=True)

    e = NTupleNetwork.load(ref.MAIN)[0]
    none = np.zeros(0, np.uint64)
    player.game(e.weights, e.layout, w, lay, 0, 1, False, DEAD_BOARD, 0, np.random.default_rng(0), none, np.zeros(0, np.int64))
    with ThreadPoolExecutor(10) as pool:
        out = np.array(list(pool.map(lambda seed: player.game(e.weights, e.layout, w, lay, 0, 1, False, np.uint64(0), 0, np.random.default_rng(seed), none, np.zeros(0, np.int64))[:2], range(FIRST, FIRST + games))), float)
    print(f"reference player, greedy, {games:,} games: score {out[:, 0].mean():,.0f} ± {se(out[:, 0]):,.0f}, a 16384 in {100 * (out[:, 1] >= 16384).mean():.1f}%, a 32768 in {100 * (out[:, 1] >= 32768).mean():.1f}%", flush=True)
    np.savez(f"experiments/stream-e/data/monitor-{name}.npz", alone=scores, alone_top=tops, composite=out)
    for other in against:
        o = np.load(f"experiments/stream-e/data/monitor-{other}.npz")
        n = min(games, len(o["alone"]))
        print(f"    against {other}: alone {(scores[:n] - o['alone'][:n]).mean():+,.0f} ± {se(scores[:n] - o['alone'][:n]):,.0f}; in the reference player {(out[:n, 0] - o['composite'][:n, 0]).mean():+,.0f} ± {se(out[:n, 0] - o['composite'][:n, 0]):,.0f}")
