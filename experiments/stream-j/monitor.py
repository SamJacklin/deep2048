"""Stream J: what a checkpoint's own greedy play and values look like.
    alone             the checkpoint from the first board, greedy whole games as it trains (seeds 600,000 on): score,
                      how often it makes the 8192, 16384 and 32768, moves a game in each stage
    values            on the first 1,000 of those games: value less the rewards collected, TD error, by stage
    tables            for each table: weights not zero, reads a board, what it adds to a value, by stage
    reference player  the main network to the first 16384 and the checkpoint after, greedy (depth 1), the same seeds
A stage is the afterstate's own: earlier below a 16384, later with one. Seeds and measures are Stream F's monitor's.
From the repository root:
    uv run python experiments/stream-j/monitor.py CHECKPOINT NAME [GAMES] [--against NAME ...]      default 4000 games
Writes experiments/stream-j/data/monitor-NAME.npz."""
import sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-e")
sys.path.insert(0, "experiments/stream-j")
from common import DATA, load, saved, se, table_of, tables
from e1 import clustered, describe, trace_game
from experiments.audit import player, ref
from experiments.audit.roots import DEAD_BOARD
from deep_2048.agents.ntuple.network import fill_indices
from deep_2048.game import bitboard as bb

FIRST, ROOM, TRACED = 600_000, 250_000, 1000


@njit
def tally(w, lay, afters, stages, starts, sums, sizes, reads):
    """By stage and table: the sum of what the table adds to each value, of its size and of its reads."""
    idx, part = np.zeros(160, np.int64), np.zeros(len(starts))
    for i in range(len(afters)):
        part[:] = 0.0
        for k in range(fill_indices(lay, afters[i], afters[i], idx)):
            t = table_of(idx[k], starts)
            part[t] += w[idx[k]]
            reads[stages[i], t] += 1
        for t in range(len(starts)):
            sums[stages[i], t] += part[t]
            sizes[stages[i], t] += abs(part[t])


if __name__ == "__main__":
    args = sys.argv[1:]
    against = args[args.index("--against") + 1:] if "--against" in args else []
    args = args[: args.index("--against")] if "--against" in args else args
    path, name = args[0], args[1]
    games = int(args[2]) if len(args) > 2 else 4000
    a = load(path)
    w, lay = a.weights, a.layout
    trace_game(w, lay, np.random.default_rng(0), np.zeros(4, np.uint64), np.zeros(4, np.uint64), np.zeros(4, np.float32), np.zeros(4, np.int32))
    began = time.perf_counter()

    def play(seed):
        s, af, v, r = np.zeros(ROOM, np.uint64), np.zeros(ROOM, np.uint64), np.zeros(ROOM, np.float32), np.zeros(ROOM, np.int32)
        n = trace_game(w, lay, np.random.default_rng(seed), s, af, v, r)
        r = r[:n].astype(np.int64)
        cells, laps = np.zeros(n, np.int8), np.zeros(n, np.int8)
        describe(af[:n], cells, laps)
        stage = np.minimum(laps, 1)
        summary = (int(r.sum()), int(bb.max_exponent(af[n - 1])), int((stage == 0).sum()), int((stage == 1).sum()))
        if seed >= FIRST + TRACED:
            return summary, None
        td = np.append(r[1:] + v[1:n], 0.0) - v[:n]
        return summary, (af[:n].copy(), v[:n].copy(), (r.sum() - np.cumsum(r)).astype(np.float32), td.astype(np.float32), stage)

    with ThreadPoolExecutor(10) as pool:
        played = list(pool.map(play, range(FIRST, FIRST + games)))
    seconds = time.perf_counter() - began
    summary = np.array([g[0] for g in played], float)
    scores, tops, moves = summary[:, 0], summary[:, 1], summary[:, 2:]
    traced = [g[1] for g in played if g[1] is not None]
    afters, values, returns, errors, stages = (np.concatenate([g[k] for g in traced]) for k in range(5))
    game = np.concatenate([np.full(len(g[0]), i, np.int32) for i, g in enumerate(traced)])
    del played, traced
    made = lambda e: 100 * (tops >= e).mean()
    print(f"{name} ({path}), {lay.n_weights:,} weights")
    print(f"alone: {games:,} greedy games, seeds {FIRST:,} on, {moves.sum() / seconds:,.0f} moves a second on 10 threads: score {scores.mean():,.0f} ± {se(scores):,.0f}; "
          f"8192 in {made(13):.1f}%, 16384 in {made(14):.1f}%, 32768 in {made(15):.1f}% ({100 * (tops >= 15).sum() / max((tops >= 14).sum(), 1):.1f}% of the games with a 16384); "
          f"moves a game {moves.sum(1).mean():,.0f}, {moves[:, 0].mean():,.0f} in the earlier stage and {moves[:, 1].mean():,.0f} in the later", flush=True)
    print(f"values, first {len(np.unique(game)):,} games:\n| Stage | Afterstates | Value | Rewards collected afterwards | Value less rewards (± over games) | Mean TD error | Mean absolute TD error |\n|---|---:|---:|---:|---:|---:|---:|")
    for stage, label in enumerate(("earlier", "later")):
        at = stages == stage
        if at.sum() > 100:
            d, s, _ = clustered((values[at] - returns[at]).astype(float), game[at], int(game.max()) + 1)
            print(f"| {label} | {int(at.sum()):,} | {values[at].mean():,.0f} | {returns[at].mean():,.0f} | {d:+,.0f} ± {s:,.0f} | {errors[at].mean():+.2f} | {np.abs(errors[at]).mean():.1f} |")

    names, _, _, starts, table_sizes = tables(lay)
    sums, sizes, reads = np.zeros((2, len(starts))), np.zeros((2, len(starts))), np.zeros((2, len(starts)), np.int64)
    tally(w, lay, afters, stages.astype(np.int64), starts, sums, sizes, reads)
    n = np.array([(stages == 0).sum(), (stages == 1).sum()], float)
    print("tables:\n| Table | Weights | Not zero | Reads a board: earlier | later | Adds to a value, mean: earlier | later | Mean size of what it adds: earlier | later |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for t in range(len(starts)):
        per = lambda x: " | ".join(f"{x[s, t] / n[s]:,.2f}" if n[s] else "" for s in range(2))
        print(f"| {names[t]} | {table_sizes[t]:,} | {int(np.count_nonzero(w[starts[t]: starts[t] + table_sizes[t]])):,} | {per(reads)} | {per(sums)} | {per(sizes)} |")
    del afters, values, returns, errors, stages, game

    e = load(ref.MAIN)
    none = np.zeros(0, np.uint64)
    player.game(e.weights, e.layout, w, lay, 0, 1, False, DEAD_BOARD, 0, np.random.default_rng(0), none, np.zeros(0, np.int64))
    with ThreadPoolExecutor(10) as pool:
        out = np.array(list(pool.map(lambda seed: player.game(e.weights, e.layout, w, lay, 0, 1, False, np.uint64(0), 0, np.random.default_rng(seed), none, np.zeros(0, np.int64))[:2], range(FIRST, FIRST + games))), float)
    print(f"reference player, greedy, {games:,} games: score {out[:, 0].mean():,.0f} ± {se(out[:, 0]):,.0f}, 16384 in {100 * (out[:, 1] >= 16384).mean():.1f}%, 32768 in {100 * (out[:, 1] >= 32768).mean():.1f}% "
          f"({100 * (out[:, 1] >= 32768).sum() / max((out[:, 1] >= 16384).sum(), 1):.1f}% of the games with a 16384)", flush=True)
    np.savez(f"{DATA}monitor-{name}.npz", alone=scores, alone_top=tops, alone_moves=moves, composite=out)
    for other in against:
        o = np.load(saved("monitor", other + ".npz"))
        m = min(games, len(o["alone"]))
        print(f"    against {other}: alone {(scores[:m] - o['alone'][:m]).mean():+,.0f} ± {se(scores[:m] - o['alone'][:m]):,.0f}; in the reference player {(out[:m, 0] - o['composite'][:m, 0]).mean():+,.0f} ± {se(out[:m, 0] - o['composite'][:m, 0]):,.0f}")
