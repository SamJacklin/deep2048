"""Start pools for training from the decisions greedy and depth 3 disagree on (the 8 December roadmap's A1). truth.py
found that greedy loses real points at the decisions of its own games that depth 3 values 10,000 or more above its
move. This saves such decisions from other games, so training games can start after either move and learn both by
play: nothing of the search's values is taught. From each first-16384 board of PREFIX, LATE plays greedily through the
16384 stage with depth 3 looking on, and every decision where depth 3 values its move FLOOR or more above greedy's is a
root, as in truth.py with OWN=1.
    uv run python experiments/search/targets.py LATE.npz PREFIX.pkl OUT_DIR
PREFIX is a two_nets.py PREFIX=1 file at depth 1: the greedy two-network player's games up to their handover. Saved:
OUT_DIR/roots.npz           one row a root kept: every one of 10,000 or more (at most LARGE a game, default 8) and at
                            most SMALL a game of the rest (default 8). Its game's seed, the decision's number in the
                            stage, the board, both moves with their afterstates and rewards, every move's value to
                            greedy and to depth 3 (nan where not legal), the board's tile sum, empty cells and largest gap
OUT_DIR/pool-large.npy      (board, afterstate) rows for NTUPLE_AFTERSTATE_POOL: both moves of every large root
OUT_DIR/pool-mixed.npy      the same with a third as many rows again from the smaller roots (three large to one small)
OUT_DIR/pool-ordinary.npy   greedy's move at decisions that are not roots, as many as pool-large.npy and matched to its
                            boards by tile sum (in bands of 1,024) and empty cells: every EVERY-th such decision
                            (default 16) is a candidate
Environment: FLOOR (default 1000), LARGE, SMALL, EVERY, GAMES (only the first n games of PREFIX that reach a 16384),
TELL (seconds between progress lines, default 120)."""
import hashlib, json, os, pickle, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from numba import njit
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/search")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.search import _search, new_transpositions, tile_sum
from deep_2048.game import bitboard as bb
from truth import pick


@njit(nogil=True)
def walk(w, lay, board, rng, floor, every, boards, moves, values, spare, spare_moves):
    """Greedy's play through the 16384 stage. Roots: boards[i], moves[i] = (decision, the search's move, greedy's),
    values[i] = depth 3's value of each move then greedy's. Every `every`-th other decision: spare[j], spare_moves[j] =
    (decision, greedy's move). Returns (roots, spares, decisions, whether the game made the 32768)."""
    deep, shallow, n, m, decision = new_transpositions(), new_transpositions(), 0, 0, 0
    while bb.max_exponent(board) == 14:
        searched, greedy = _search(w, lay, board, 3, 0.0, deep), _search(w, lay, board, 1, 0.0, shallow)
        t, g = pick(searched), pick(greedy)
        if t < 0:
            break
        if t != g and searched[t] - searched[g] >= floor:
            if n < len(boards):
                boards[n] = board
                moves[n, 0], moves[n, 1], moves[n, 2] = decision, t, g
                values[n, :4], values[n, 4:] = searched, greedy
                n += 1
        elif decision % every == 0 and m < len(spare):
            spare[m] = board
            spare_moves[m, 0], spare_moves[m, 1] = decision, g
            m += 1
        board = bb.spawn_tile_seeded(bb.move(board, g)[0], rng)
        decision += 1
    return n, m, decision, bb.max_exponent(board) >= 15


@njit
def described(boards, actions):
    """(afterstate, reward, tile sum, empty cells, largest gap) of each board and action."""
    after, facts = np.zeros(len(boards), np.uint64), np.zeros((len(boards), 4), np.int64)
    for i in range(len(boards)):
        after[i], facts[i, 0] = bb.move(boards[i], actions[i])
        facts[i, 1], facts[i, 2], facts[i, 3] = tile_sum(boards[i]), bb.count_empty(boards[i]), bb.largest_gap(boards[i])
    return after, facts


if __name__ == "__main__":
    late, prefix_path, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    tell = float(os.environ.get("TELL", 120))
    floor, large_cap, small_cap, every = float(os.environ.get("FLOOR", 1000)), int(os.environ.get("LARGE", 8)), int(os.environ.get("SMALL", 8)), int(os.environ.get("EVERY", 16))
    prefix = pickle.load(open(prefix_path, "rb"))
    starts = [(seed, np.uint64(g[2])) for seed, g in sorted(prefix["games"].items()) if g[2] != 0][:int(os.environ.get("GAMES", 10**9))]
    net = NTupleNetwork.load(late)[0]
    w, lay, t0 = net.weights, net.layout, time.perf_counter()

    def one(start):
        seed, board = start
        boards, moves, values = np.zeros(4000, np.uint64), np.zeros((4000, 3), np.int64), np.zeros((4000, 8), np.float32)
        spare, spare_moves = np.zeros(2048, np.uint64), np.zeros((2048, 2), np.int64)
        n, m, decisions, made = walk(w, lay, board, np.random.default_rng([15, seed]), floor, every, boards, moves, values, spare, spare_moves)
        return seed, boards[:n], moves[:n], values[:n], spare[:m], spare_moves[:m], decisions, made
    walked, told = [], time.perf_counter()
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        for g in pool.map(one, starts):
            walked.append(g)
            if time.perf_counter() - told > tell and len(walked) < len(starts):
                told, big = time.perf_counter(), sum(int((x[3][np.arange(len(x[2])), x[2][:, 1]] - x[3][np.arange(len(x[2])), x[2][:, 2]] >= 10_000).sum()) for x in walked)
                print(f"  {len(walked):,} of {len(starts):,} games in {told - t0:,.0f} s (about {(told - t0) * (len(starts) / len(walked) - 1) / 60:,.0f} min to go): {sum(len(x[1]) for x in walked) / len(walked):.1f} roots a game, "
                      f"{big / len(walked):.2f} of 10,000 or more, {np.mean([x[7] for x in walked]):.1%} of the games make the 32768", flush=True)
    seconds, decisions = time.perf_counter() - t0, sum(g[6] for g in walked)
    found = np.concatenate([g[3][np.arange(len(g[2])), g[2][:, 1]] - g[3][np.arange(len(g[2])), g[2][:, 2]] for g in walked])
    print(f"{len(walked):,} greedy games through the 16384 stage (seeds {starts[0][0]:,} to {starts[-1][0]:,}), {np.mean([g[7] for g in walked]):.1%} make the 32768: {decisions:,} decisions, "
          f"{len(found):,} roots of {floor:,.0f} or more ({len(found) / len(walked):.1f} a game), {(found >= 10_000).sum():,} of 10,000 or more ({(found >= 10_000).sum() / len(walked):.2f} a game), {seconds:,.0f} s", flush=True)

    choose, kept = np.random.default_rng(16), []
    for seed, boards, moves, values, *_ in walked:  # the caps, game by game
        regret = values[np.arange(len(moves)), moves[:, 1]] - values[np.arange(len(moves)), moves[:, 2]]
        for band, cap in ((regret >= 10_000, large_cap), (regret < 10_000, small_cap)):
            rows = np.flatnonzero(band)
            rows = np.sort(choose.choice(rows, cap, replace=False)) if len(rows) > cap else rows
            kept.append((np.full(len(rows), seed), boards[rows], moves[rows], values[rows]))
    seeds, boards, moves, values = (np.concatenate(x) for x in zip(*kept))
    regret = values[np.arange(len(moves)), moves[:, 1]] - values[np.arange(len(moves)), moves[:, 2]]
    after_search, facts = described(boards, moves[:, 1])
    after_greedy, facts_greedy = described(boards, moves[:, 2])
    meta = {"late": late, "late_sha256": hashlib.file_digest(open(late, "rb"), "sha256").hexdigest(), "prefix": prefix_path, "early": prefix["early"], "early_sha256": prefix["sha256"],
            "floor": floor, "large_cap": large_cap, "small_cap": small_cap, "every": every, "games": len(walked), "decisions": int(decisions), "roots_found": len(found),
            "large_found": int((found >= 10_000).sum()), "spawns": "numpy default_rng([15, seed]) from the game's first 16384", "caps": "numpy default_rng(16)", "seconds": round(seconds)}
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "roots.npz", seed=seeds, decision=moves[:, 0].astype(np.int32), board=boards, search=moves[:, 1].astype(np.int8), greedy=moves[:, 2].astype(np.int8),
                        after_search=after_search, after_greedy=after_greedy, reward_search=facts[:, 0].astype(np.int32), reward_greedy=facts_greedy[:, 0].astype(np.int32),
                        value_search=values[:, :4], value_greedy=values[:, 4:], tile_sum=facts[:, 1].astype(np.int32), empty=facts[:, 2].astype(np.int8), gap=facts[:, 3].astype(np.int8), meta=json.dumps(meta))

    def both(rows):
        """(board, afterstate) for greedy's move and the search's at each root."""
        return np.concatenate([np.column_stack([boards[rows], after_greedy[rows]]), np.column_stack([boards[rows], after_search[rows]])])
    large, small = np.flatnonzero(regret >= 10_000), np.flatnonzero(regret < 10_000)
    pool_large = both(large)
    drawn = np.sort(choose.choice(small, min(len(small), len(pool_large) // 6), replace=False))
    np.save(out / "pool-large.npy", pool_large)
    np.save(out / "pool-mixed.npy", np.concatenate([pool_large, both(drawn)]))

    spare, spare_moves = np.concatenate([g[4] for g in walked]), np.concatenate([g[5] for g in walked])
    spare_after, spare_facts = described(spare, spare_moves[:, 1])
    strata = lambda f: (np.clip(f[:, 1] - 16384, 0, 16383) // 1024) * 16 + f[:, 2]
    wanted, have, matched, short = strata(facts[large]), strata(spare_facts), [], 0
    for s in np.unique(wanted):
        need, candidates = 2 * (wanted == s).sum(), np.flatnonzero(have == s)
        if len(candidates) == 0:  # no ordinary decision like these roots: the nearest band of tile sums with the same empty cells
            near = np.flatnonzero(have % 16 == s % 16)
            candidates = near[np.abs(have[near] // 16 - s // 16) == np.abs(have[near] // 16 - s // 16).min()]
        short += max(0, need - len(candidates))
        matched.append(choose.choice(candidates, need, replace=len(candidates) < need))
    matched = np.concatenate(matched)
    np.save(out / "pool-ordinary.npy", np.column_stack([spare[matched], spare_after[matched]]))

    print(f"kept {len(large):,} roots of 10,000 or more from {len(np.unique(seeds[large])):,} games (at most {large_cap} a game; the search's estimate {regret[large].mean():+,.0f}, greedy's {(values[large, 4 + moves[large, 1]] - values[large, 4 + moves[large, 2]]).mean():+,.0f}) "
          f"and {len(small):,} smaller ones from {len(np.unique(seeds[small])):,} games (at most {small_cap} a game; {regret[small].mean():+,.0f})")
    print(f"pool-large.npy {len(pool_large):,} rows ({len(np.unique(pool_large[:, 1])):,} different afterstates), pool-mixed.npy {len(pool_large) + 2 * len(drawn):,} rows, "
          f"pool-ordinary.npy {len(matched):,} rows from {len(spare):,} candidates ({len(np.unique(matched)):,} different, {short:,} drawn again for want of candidates)")
    print("\n| | Tile sum, mean | Empty cells, mean | 0 or 1 empty | Largest gap, mean |\n|---|---|---|---|---|")
    for name, f in (("Roots of 10,000 or more", facts[large]), ("Smaller roots kept", facts[small]), ("Ordinary decisions, all candidates", spare_facts), ("Ordinary decisions, matched", spare_facts[matched])):
        print(f"| {name} | {f[:, 1].mean():,.0f} | {f[:, 2].mean():.2f} | {(f[:, 2] <= 1).mean():.1%} | {f[:, 3].mean():.2f} |")
