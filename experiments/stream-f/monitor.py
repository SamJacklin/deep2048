"""Stream F: what a checkpoint's own greedy play and values look like.
    alone             the checkpoint from the first board, greedy whole games as it trains (seeds 600,000 on): score,
                      how often it makes the 8192, 16384 and 32768, moves a game in each stage
    values            on the first 1,000 of those games: value less the rewards collected, TD error, by stage
    tables            which weights each stage reads in each group of tables, and what each group adds to a value
    shared weights    on the tuple-table weights both stages read 20 times: how much of the stages' TD errors cancel
    whole-board       (with the whole-board tables) what they add to a value and to the gap between the two best moves
    reference player  the main network to the first 16384 and the checkpoint after, greedy (depth 1), the same seeds
A stage is the afterstate's own: earlier below a 16384, later with one (laps 2 and 3 of Stream E together).
From the repository root:
    uv run python experiments/stream-f/monitor.py CHECKPOINT NAME [GAMES] [--against NAME ...]      default 4000 games
Writes experiments/stream-f/data/monitor-NAME.npz. CHECKPOINT@noglobal reads a network without its whole-board tables."""
import sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-e")
sys.path.insert(0, "experiments/stream-f")
from common import DATA, GROUPS, TABLE, group_of, load, saved, se, spans
from e1 import clustered, describe, trace_game
from experiments.audit import player, ref
from experiments.audit.roots import DEAD_BOARD
from deep_2048.agents.ntuple.network import GLOBAL_SIZES, evaluate, fill_indices, global_indices
from deep_2048.game import bitboard as bb

FIRST, ROOM, TRACED, SHARED_VISITS = 600_000, 250_000, 1000, 20


@njit
def tally(w, lay, afters, stages, starts, groups, sums, sizes, reads, seen):
    """By stage and group of tables: the sum of what the group adds to each value, of its size and of its reads; and
    which stages read each weight."""
    idx, part = np.zeros(128, np.int64), np.zeros(8)
    for i in range(len(afters)):
        part[:] = 0.0
        for k in range(fill_indices(lay, afters[i], afters[i], idx)):
            g = group_of(idx[k], starts, groups)
            part[g] += w[idx[k]]
            reads[stages[i], g] += 1
            seen[idx[k]] |= 1 << stages[i]
        for g in range(8):
            sums[stages[i], g] += part[g]
            sizes[stages[i], g] += abs(part[g])


@njit
def count_seen(seen, starts, groups, out):
    k = 0
    for i in range(len(seen)):
        while k + 1 < len(starts) and starts[k + 1] <= i:
            k += 1
        if seen[i] & 1:
            out[0, groups[k]] += 1
        if seen[i] & 2:
            out[1, groups[k]] += 1
        if seen[i] == 3:
            out[2, groups[k]] += 1


@njit
def stage_errors(lay, afters, stages, errors, tuple_weights, sums, visits):
    """Each stage's TD errors and visits on the tuple-table weights of the first copies."""
    idx = np.zeros(128, np.int64)
    for i in range(len(afters)):
        for k in range(fill_indices(lay, afters[i], afters[i], idx)):
            if idx[k] < tuple_weights:
                sums[stages[i], idx[k]] += errors[i]
                if visits[stages[i], idx[k]] < 65535:
                    visits[stages[i], idx[k]] += 1


@njit
def whole_board_part(w, lay, board):
    total, at = 0.0, lay.sharing.global_offset
    for index in global_indices(board):
        total += w[at + index]
    return total


@njit
def two_best(w, lay, states, out):
    """For each board with two legal moves: the best move's value less the second's, the same of the whole-board
    tables' part alone, and whether the best move changes with that part taken away."""
    for i in range(len(states)):
        best, second, part_best, part_second, bare_best, bare_at, at, n = -np.inf, -np.inf, 0.0, 0.0, -np.inf, -1, -1, 0
        for a in range(4):
            after, reward = bb.move(states[i], a)
            if after == states[i]:
                continue
            n += 1
            part = whole_board_part(w, lay, after)
            v = reward + evaluate(w, lay, after, states[i])
            if v > best:
                second, part_second = best, part_best
                best, part_best, at = v, part, a
            elif v > second:
                second, part_second = v, part
            if v - part > bare_best:
                bare_best, bare_at = v - part, a
        out[i, 0], out[i, 1], out[i, 2] = (best - second, part_best - part_second, 1.0 if bare_at != at else 0.0) if n > 1 else (np.nan, np.nan, np.nan)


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
        return summary, (s[:n].copy(), af[:n].copy(), v[:n].copy(), (r.sum() - np.cumsum(r)).astype(np.float32), td.astype(np.float32), stage)

    with ThreadPoolExecutor(10) as pool:
        played = list(pool.map(play, range(FIRST, FIRST + games)))
    seconds = time.perf_counter() - began
    summary = np.array([g[0] for g in played], float)
    scores, tops, moves = summary[:, 0], summary[:, 1], summary[:, 2:]
    traced = [g[1] for g in played if g[1] is not None]
    states, afters, values, returns, errors, stages = (np.concatenate([g[k] for g in traced]) for k in range(6))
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

    starts, groups = spans(lay)
    sums, sizes, reads, seen = np.zeros((2, 8)), np.zeros((2, 8)), np.zeros((2, 8), np.int64), np.zeros(lay.n_weights, np.uint8)
    tally(w, lay, afters, stages.astype(np.int64), starts, groups, sums, sizes, reads, seen)
    read_by = np.zeros((3, 8), np.int64)
    count_seen(seen, starts, groups, read_by)
    del seen
    nonzero = np.zeros(8, np.int64)
    edges = np.append(starts, lay.n_weights)
    for k in range(len(starts)):
        nonzero[groups[k]] += int(np.count_nonzero(w[edges[k]:edges[k + 1]]))
    n = np.array([(stages == 0).sum(), (stages == 1).sum()], float)
    print("tables:\n| Group | Weights not zero | Read by the earlier stage | by the later | by both | Reads a board: earlier | later | Adds to a value, mean: earlier | later | Mean size of what it adds: earlier | later |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for g in range(8):
        if reads[:, g].sum():
            per = lambda x: " | ".join(f"{x[s, g] / n[s]:,.1f}" if n[s] else "" for s in range(2))
            print(f"| {GROUPS[g]} | {nonzero[g]:,} | {read_by[0, g]:,} | {read_by[1, g]:,} | {read_by[2, g]:,} | {per(reads)} | {per(sums)} | {per(sizes)} |")

    tuple_weights = len(lay.offsets) * TABLE
    if n[1] > 1000:
        e, v = np.zeros((2, tuple_weights), np.float32), np.zeros((2, tuple_weights), np.uint16)
        stage_errors(lay, afters, stages.astype(np.int64), errors, tuple_weights, e, v)
        rows = []
        for t in range(len(lay.offsets)):
            x = slice(t * TABLE, (t + 1) * TABLE)
            both = (v[0, x] >= SHARED_VISITS) & (v[1, x] >= SHARED_VISITS)
            p, q = e[0, x][both].astype(float), e[1, x][both].astype(float)
            rows.append((int(both.sum()), int(v[1, x][both].sum(dtype=np.int64)), np.abs(p).sum() + np.abs(q).sum(), np.abs(p + q).sum()))
        cancel = lambda ts: 100 * (1 - sum(rows[t][3] for t in ts) / max(sum(rows[t][2] for t in ts), 1e-9))
        kept = [t for t in range(len(rows)) if rows[t][0]]
        print(f"shared weights: tuple-table weights both stages read {SHARED_VISITS} times: " + "; ".join(f"table {t} {rows[t][0]:,} weights, {cancel([t]):.1f}% of the stages' errors cancel" for t in kept))
        if kept:
            print(f"    all of them: {sum(rows[t][0] for t in kept):,} weights, {sum(rows[t][1] for t in kept):,} later-stage reads, {cancel(kept):.1f}% cancel"
                  + (f"; tables 1 and 5: {cancel([1, 5]):.1f}%; the other six: {cancel([0, 2, 3, 4, 6, 7]):.1f}%" if rows[1][0] and rows[5][0] else ""))
        del e, v

    if lay.sharing.global_offset >= 0:
        at = lay.sharing.global_offset
        for k, label in enumerate(GROUPS[4:]):
            x = w[at + sum(GLOBAL_SIZES[:k]): at + sum(GLOBAL_SIZES[: k + 1])]
            x = x[x != 0]
            print(f"  {label}: {len(x):,} weights not zero" + (f", from {x.min():,.0f} to {x.max():,.0f}, mean {x.mean():,.0f}, sd {x.std():,.0f}" if len(x) else ""))
        sample = states[::50]
        out = np.zeros((len(sample), 3))
        two_best(w, lay, sample, out)
        for stage, label in enumerate(("earlier", "later")):
            x = out[(np.minimum(np.array([bb.max_exponent(s) for s in sample]) >= 14, 1) == stage) & ~np.isnan(out[:, 0])]
            if len(x) > 50:
                print(f"  whole-board, boards of the {label} stage ({len(x):,}): best move ahead of the second by {x[:, 0].mean():,.0f}, of which the whole-board tables {x[:, 1].mean():+,.0f} "
                      f"(mean size {np.abs(x[:, 1]).mean():,.0f}); the best move changes without them at {100 * x[:, 2].mean():.2f}%")
    del states, afters, values, returns, errors, stages, game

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
