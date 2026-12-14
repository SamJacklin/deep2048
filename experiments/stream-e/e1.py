"""Stream E's lap-alias measurements on one network's own greedy whole games, played as it trains (real boards, no
learning). Development seeds 500,000 on (Split512) and 520,000 on (main network); no benchmark uses them.
From the repository root:
    uv run python experiments/stream-e/e1.py split512|main [GAMES]      default 2000
Every chosen afterstate is kept with its value, its TD error and the rewards the game goes on to collect from it.
Laps are told by the afterstate's real largest tile: 1 below 16384, 2 with a 16384, 3 with a 32768. Prints
    the calibration of the value against the rewards collected, by lap and place in the chain,
    exact collisions of the board the tuples read between laps,
    how many weights the laps share and the share of each lap's reads on them,
    the TD errors of the laps on the weights they share, halves A and B being games with even and odd seeds.
Writes experiments/stream-e/data/e1-NAME.npz (a sample of 300 afterstates a game) and e1-NAME-bias.npz (each lap's
mean error on the weights two laps share)."""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from experiments.audit import ref
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import _tuple_board, evaluate, fill_indices
from deep_2048.agents.ntuple.train import _best_move
from deep_2048.game import bitboard as bb

NETWORKS = {"split512": (ref.SPLIT512, 500_000), "main": (ref.MAIN, 520_000)}
ROOM, READS, SAMPLE, SHARED_VISITS = 250_000, 128, 300, 20
CELLS = ("lap 1, largest below 4096", "lap 1, a 4096", "lap 1, an 8192, not the chain to 512", "lap 1, 8192 to 512 (mirror of the full chain)",
         "lap 2, no 512, before the full chain", "lap 2, no 512, full chain 16384 to 1024", "lap 2, a 512, before the full chain",
         "lap 2, a 512, full chain", "lap 3 (a 32768)")


@njit(nogil=True)
def trace_game(w, lay, rng, states, afters, values, rewards):
    """A greedy whole game as training plays it; every board, chosen afterstate, its value and reward are written."""
    board, n = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng), 0
    while n < len(states):
        after, reward, value = _best_move(w, lay, board)
        if value == -np.inf:
            break
        states[n], afters[n], values[n], rewards[n] = board, after, value - reward, reward
        n += 1
        board = bb.spawn_tile_seeded(after, rng)
    return n


@njit
def has_512(board):
    for i in range(16):
        if bb.get_cell(board, i) == 9:
            return True
    return False


@njit
def chain_full(board):
    """Whether every size from the largest tile down to 1024 is on the board."""
    top, present = bb.max_exponent(board), 0
    for i in range(16):
        present |= 1 << bb.get_cell(board, i)
    for e in range(10, top):
        if not present & (1 << e):
            return False
    return True


@njit
def cell_of(after):
    top = bb.max_exponent(after)
    if top >= 15:
        return 8
    if top == 14:
        return 4 + 2 * int(has_512(after)) + int(chain_full(after))
    if top == 13:
        return 3 if bb.largest_gap(after) < 9 else 2
    return 1 if top == 12 else 0


@njit
def describe(afters, cells, laps):
    for i in range(len(afters)):
        cells[i] = cell_of(afters[i])
        laps[i] = 0 if cells[i] < 4 else 1 if cells[i] < 8 else 2


@njit
def canonical(lay, afters, out):
    """The board the tuples read, the smallest of its eight symmetries."""
    for i in range(len(afters)):
        best = np.uint64(0xFFFFFFFFFFFFFFFF)
        for s in bb.symmetries(_tuple_board(lay, afters[i])):
            best = min(best, s)
        out[i] = best


@njit
def count_visits(lay, afters, laps, counts):
    idx = np.zeros(READS, np.int64)
    for i in range(len(afters)):
        n = fill_indices(lay, afters[i], afters[i], idx)
        for k in range(n):
            counts[laps[i], idx[k]] += 1


@njit
def shared_reads(lay, afters, counts, floor, tuple_weights, out):
    """For each afterstate: tuple reads, tuple reads on weights the other lap visits at least `floor` times, and the
    same two for the small tables."""
    idx = np.zeros(READS, np.int64)
    for i in range(len(afters)):
        n = fill_indices(lay, afters[i], afters[i], idx)
        for k in range(n):
            small = int(idx[k] >= tuple_weights)
            out[i, 2 * small] += 1
            out[i, 2 * small + 1] += counts[idx[k]] >= floor
    return out


@njit
def add_errors(lay, afters, laps, halves, errors, place, sums, visits):
    idx = np.zeros(READS, np.int64)
    for i in range(len(afters)):
        n = fill_indices(lay, afters[i], afters[i], idx)
        for k in range(n):
            p = place[idx[k]]
            if p >= 0:
                sums[p, laps[i], halves[i]] += errors[i]
                visits[p, laps[i], halves[i]] += 1


def clustered(x, game, games):
    """Mean of each game's mean and its standard error over the games that have any."""
    n = np.bincount(game, minlength=games)
    m = np.bincount(game, x, games)[n > 0] / n[n > 0]
    return m.mean(), m.std(ddof=1) / np.sqrt(len(m)) if len(m) > 1 else np.nan, len(m)


def conflict(sums, visits, a, b, tuple_part, name):
    """The laps a and b on the weights both visit SHARED_VISITS times: opposition of their mean errors."""
    both = (visits[:, a].sum(1) >= SHARED_VISITS) & (visits[:, b].sum(1) >= SHARED_VISITS) & (visits[:, a].min(1) > 0) & (visits[:, b].min(1) > 0)
    for label, at in (("all", both), ("tuple tables", both & tuple_part), ("small tables", both & ~tuple_part)):
        if at.sum() < 100:
            continue
        m = sums[at] / np.maximum(visits[at], 1)
        sa, sb, weight = np.sign(m[:, a]), np.sign(m[:, b]), visits[at][:, b].sum(1).astype(float)
        steady = (sa[:, 0] == sa[:, 1]) & (sb[:, 0] == sb[:, 1])
        oppose, agree = steady & (sa[:, 0] != sb[:, 0]), steady & (sa[:, 0] == sb[:, 0])
        r = lambda x, y: np.corrcoef(x, y)[0, 1]
        cross = (r(m[:, a, 0], m[:, b, 1]) + r(m[:, a, 1], m[:, b, 0])) / 2
        ra, rb = r(m[:, a, 0], m[:, a, 1]), r(m[:, b, 0], m[:, b, 1])
        ta, tb = sums[at][:, a].sum(1), sums[at][:, b].sum(1)
        cancels = 1 - np.abs(ta + tb).sum() / (np.abs(ta) + np.abs(tb)).sum()
        print(f"  {name}, {label}: {int(at.sum()):,} weights; later lap's visits on weights whose laps' errors oppose (same signs in both halves) "
              f"{100 * weight[oppose].sum() / weight.sum():.1f}%, agree {100 * weight[agree].sum() / weight.sum():.1f}% (noise alone 12.5% each); "
              f"error sums cancelling {100 * cancels:.1f}%; correlation of the laps' mean errors across halves {cross:+.3f}, "
              f"within a lap {ra:+.3f} and {rb:+.3f}, noise removed {f'{cross / np.sqrt(ra * rb):+.2f}' if min(ra, rb) > 0.1 else 'not measurable'}", flush=True)


if __name__ == "__main__":
    name = sys.argv[1]
    games = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    path, first = NETWORKS[name]
    net = NTupleNetwork.load(path)[0]
    w, lay = net.weights, net.layout
    tuple_weights = int(lay.offsets[-1]) + 16 ** 6
    trace_game(w, lay, np.random.default_rng(0), np.zeros(4, np.uint64), np.zeros(4, np.uint64), np.zeros(4, np.float32), np.zeros(4, np.int32))
    began = time.perf_counter()

    def play(seed):
        s, a, v, r = np.zeros(ROOM, np.uint64), np.zeros(ROOM, np.uint64), np.zeros(ROOM, np.float32), np.zeros(ROOM, np.int32)
        n = trace_game(w, lay, np.random.default_rng(seed), s, a, v, r)
        assert n < ROOM
        r = r[:n].astype(np.int64)
        after_this = r.sum() - np.cumsum(r)
        td = np.append(r[1:] + v[1:n], 0.0) - v[:n]
        return s[:n].copy(), a[:n].copy(), v[:n].copy(), after_this.astype(np.float32), td.astype(np.float32), int(r.sum())

    with ThreadPoolExecutor(10) as pool:
        played = list(pool.map(play, range(first, first + games)))
    states, afters, values, returns, errors = (np.concatenate([g[k] for g in played]) for k in range(5))
    game = np.concatenate([np.full(len(g[0]), i, np.int32) for i, g in enumerate(played)])
    move = np.concatenate([np.arange(len(g[0]), dtype=np.int32) for g in played])
    scores = np.array([g[5] for g in played])
    del played
    cells, laps = np.zeros(len(afters), np.int8), np.zeros(len(afters), np.int8)
    describe(afters, cells, laps)
    print(f"{name}: {games} greedy whole games, seeds {first:,} to {first + games - 1:,}, {len(afters):,} afterstates in {time.perf_counter() - began:,.0f} s; "
          f"score {scores.mean():,.0f} ± {scores.std(ddof=1) / np.sqrt(games):,.0f}; games with a 16384 {100 * np.mean(np.bincount(game[laps >= 1], minlength=games) > 0):.1f}%, "
          f"with a 32768 {100 * np.mean(np.bincount(game[laps == 2], minlength=games) > 0):.1f}%", flush=True)

    print("\nCalibration: the value less the rewards the game collects afterwards (each game's mean, ± over games), and the mean TD error an update")
    print("| Afterstates | Share of updates | Games | Value | Rewards collected afterwards | Value less rewards | Mean TD error | Mean absolute TD error | Slope of rewards on value |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c, label in enumerate(CELLS):
        at = cells == c
        if not at.any():
            continue
        v, _, n = clustered(values[at].astype(float), game[at], games)
        g, _, _ = clustered(returns[at].astype(float), game[at], games)
        d, se, _ = clustered((values[at] - returns[at]).astype(float), game[at], games)
        slope = np.polyfit(values[at].astype(float), returns[at].astype(float), 1)[0]
        print(f"| {label} | {100 * at.mean():.1f}% | {n:,} | {v:,.0f} | {g:,.0f} | {d:+,.0f} ± {se:,.0f} | {errors[at].mean():+.2f} | {np.abs(errors[at]).mean():.1f} | {slope:.2f} |", flush=True)

    print("\nValue less rewards at like values (each game's mean, ± over games)")
    edges = np.quantile(values[cells == 5], [0, 0.25, 0.5, 0.75, 1]) if (cells == 5).any() else np.quantile(values, [0, 0.25, 0.5, 0.75, 1])
    print("| Value between | " + " | ".join(CELLS[c] for c in (3, 5, 7)) + " |\n|---|---:|---:|---:|")
    for lo, hi in zip(edges[:-1], edges[1:]):
        row = []
        for c in (3, 5, 7):
            at = (cells == c) & (values >= lo) & (values <= hi)
            if at.sum() < 100:
                row.append("few")
                continue
            d, se, n = clustered((values[at] - returns[at]).astype(float), game[at], games)
            row.append(f"{d:+,.0f} ± {se:,.0f} ({n:,} games)")
        print(f"| {lo:,.0f} to {hi:,.0f} | " + " | ".join(row) + " |", flush=True)

    key = np.zeros(len(afters), np.uint64)
    canonical(lay, afters, key)
    print("\nExact collisions of the board the tuples read (smallest symmetry)")
    unique = {}
    for lap in range(3):
        unique[lap] = np.unique(key[laps == lap], return_counts=True)
        print(f"  lap {lap + 1}: {int((laps == lap).sum()):,} afterstates, {len(unique[lap][0]):,} different boards read")
    for a, b in ((0, 1), (1, 2)):
        common = np.intersect1d(unique[a][0], unique[b][0])
        in_a, in_b = np.isin(key[laps == a], common), np.isin(key[laps == b], common)
        print(f"  laps {a + 1} and {b + 1}: {len(common):,} boards read in both; {int(in_a.sum()):,} of lap {a + 1}'s afterstates ({100 * in_a.mean():.4f}%) and "
              f"{int(in_b.sum()):,} of lap {b + 1}'s ({100 * in_b.mean():.4f}%)", flush=True)
        if a == 0 and len(common):
            ya, yb = (laps == 0) & np.isin(key, common), (laps == 1) & np.isin(key, common)
            print(f"    on those: lap 1 value {values[ya].mean():,.0f}, rewards afterwards {returns[ya].mean():,.0f}; lap 2 value {values[yb].mean():,.0f}, rewards afterwards {returns[yb].mean():,.0f}")
    del key, unique

    began = time.perf_counter()
    counts = np.zeros((3, len(w)), np.uint32)
    count_visits(lay, afters, laps, counts)
    tuple_part = np.arange(len(w)) < tuple_weights
    print(f"\nWeights visited, {len(w):,} in all, {tuple_weights:,} in the tuple tables ({time.perf_counter() - began:,.0f} s)")
    print("| Laps | Weights both visit | at least 20 times each | Share of the earlier lap's reads on them | Share of the later lap's reads on them | Tuple tables alone: earlier | later |\n|---|---:|---:|---:|---:|---:|---:|")
    for a, b in ((0, 1), (1, 2), (0, 2)):
        if not counts[b].any():
            continue
        any_both = (counts[a] > 0) & (counts[b] > 0)
        often = (counts[a] >= SHARED_VISITS) & (counts[b] >= SHARED_VISITS)
        share = lambda lap, part: 100 * counts[lap][often & part].sum(dtype=np.int64) / max(counts[lap][part].sum(dtype=np.int64), 1)
        everything = np.ones(len(w), bool)
        print(f"| {a + 1} and {b + 1} | {int(any_both.sum()):,} | {int(often.sum()):,} | {share(a, everything):.1f}% | {share(b, everything):.1f}% | {share(a, tuple_part):.1f}% | {share(b, tuple_part):.1f}% |", flush=True)
    for lap in range(3):
        print(f"  lap {lap + 1}: {int((counts[lap] > 0).sum()):,} weights visited, {int(counts[lap].sum(dtype=np.int64)):,} reads")
    print("\nReads of lap 2 afterstates on weights lap 1 visits at least 20 times, by afterstate")
    print("| Lap 2 afterstates | Tuple reads on such weights | Small-table reads a board | of them on such weights |\n|---|---:|---:|---:|")
    for c in (4, 5, 6, 7):
        at = np.flatnonzero(cells == c)[:: max(1, int((cells == c).sum()) // 400_000)]
        if len(at) == 0:
            continue
        out = shared_reads(lay, afters[at], counts[0], SHARED_VISITS, tuple_weights, np.zeros((len(at), 4), np.int64))
        print(f"| {CELLS[c]} | {100 * out[:, 1].sum() / out[:, 0].sum():.1f}% | {out[:, 2].mean():.1f} | {100 * out[:, 3].sum() / max(out[:, 2].sum(), 1):.1f}% |", flush=True)

    often = ((counts >= SHARED_VISITS).sum(0) >= 2)
    place = np.full(len(w), -1, np.int32)
    ids = np.flatnonzero(often)
    place[ids] = np.arange(len(ids), dtype=np.int32)
    del counts
    sums, visits = np.zeros((len(ids), 3, 2)), np.zeros((len(ids), 3, 2), np.int64)
    halves = (game % 2).astype(np.int8)
    add_errors(lay, afters, laps, halves, errors, place, sums, visits)
    print(f"\nTD errors on the {len(ids):,} weights two laps visit at least {SHARED_VISITS} times each")
    for lap in range(3):
        at = laps == lap
        if at.any():
            print(f"  lap {lap + 1}: {int(at.sum()):,} updates, mean error {errors[at].mean():+.2f}, mean absolute {np.abs(errors[at]).mean():.1f}")
    conflict(sums, visits, 0, 1, tuple_part[ids], "laps 1 and 2")
    conflict(sums, visits, 1, 2, tuple_part[ids], "laps 2 and 3")

    os.makedirs("experiments/stream-e/data", exist_ok=True)
    np.savez(f"experiments/stream-e/data/e1-{name}-bias.npz", ids=ids, sums=sums.astype(np.float32), visits=visits.astype(np.int32))
    rng = np.random.default_rng(2026)
    starts = np.flatnonzero(np.diff(game, prepend=-1))
    lengths = np.diff(np.append(starts, len(game)))
    keep = np.sort(np.concatenate([s + rng.choice(n, min(SAMPLE, n), replace=False) for s, n in zip(starts, lengths)]))
    # where each game's laps end, for rewards collected to the end of a lap
    lap_end = np.full((games, 3), -1, np.int64)
    for lap in range(3):
        at = np.flatnonzero(laps == lap)
        last = np.zeros(games, np.int64) - 1
        last[game[at]] = at  # the last afterstate of the lap, as at is ascending
        lap_end[:, lap] = last
    np.savez(f"experiments/stream-e/data/e1-{name}.npz", states=states[keep], afters=afters[keep], values=values[keep], returns=returns[keep], errors=errors[keep],
             game=game[keep], move=move[keep], cells=cells[keep], laps=laps[keep], scores=scores, first_seed=first,
             lap_end_return=returns[np.maximum(lap_end, 0)] * (lap_end >= 0), lap_end_value=values[np.maximum(lap_end, 0)] * (lap_end >= 0), lap_reached=lap_end >= 0)
    print(f"\nsaved {len(keep):,} sampled afterstates; {time.perf_counter() - began:,.0f} s for the weights", flush=True)
