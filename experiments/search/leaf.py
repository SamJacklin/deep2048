"""Values to search with after 16384. cross.py found that Guei's network, weaker than ours at greedy, gains 17 points of
conversion from depth 3 where ours gains none, and that his reads the real tiles there while ours reads them halved.
This adds a correction to our frozen network's value on every board with a 16384 or more: a constant plus an 8x6
network that reads the real tiles (deep_2048/agents/ntuple/residual.py, with the 8x6 tuples in place of its four
5-tuples). The games are our greedy player's, so greedy play is untouched and the correction learns what its positions
are worth: each game is played on from a greedy game's first 16384, then learned from its end backwards (TD(0) with
temporal coherence, zero to start). Only the search reads it, and only from a board that already has a 16384, so no
search compares corrected values with uncorrected ones.

After each round, the players of cross.py's test: its boards (start of the last stretch, seeds 0 up) carried on to a
32768 or the game's end at depths 2 and 3 on its tile streams. With cross.py's saved file for the same base and games,
the differences from its players are paired board by board. From the repository root:
    uv run python experiments/search/leaf.py BASE.npz NAME ROUNDS GAMES_A_ROUND [TEST GAMES, default 2000] [CROSS FILE]
In the environment: RATE (a board, default 0.1), FALL_AT (games after which the rate is a quarter; a copy of the weights
is kept at that point), POOL (greedy games searched for boards to learn from, default 10,000), and SMALL=1 to give a new
set of weights its own small-tile tables beside the 8x6: the base's strips and shapes, read after 16384 only."""
import os, shutil, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from numba import njit
sys.path[:0] = [".", "experiments/search"]
argv, sys.argv = sys.argv, sys.argv[:1]  # search_fix.py, which cross.py imports, reads its own settings from the command line
from cross import entry
sys.argv = argv
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import NETWORKS, _small_offset, _small_shapes, _small_spec, _weight_index, evaluate, fill_small_indices, with_repeated_halving
from deep_2048.agents.ntuple.residual import CorrectedNetwork, CorrectionMetadata
from deep_2048.agents.ntuple.search import _search, has_two_top_tiles, new_transpositions
from deep_2048.bench import file_sha256
from deep_2048.game import bitboard as bb

THREADS, POOL, LONGEST = 8, int(os.environ.get("POOL", 10_000)), 60_000
# A weight's rate: a board reads 64, and a weight's coherence scales its step down as its errors start to cancel. At 1 a
# board, 80 games took depth 3 from 42% to 2% on 45 boards: one game's result lands whole on weights seen once. At 0.1
# a weight needs about ten errors pointing the same way to move as far, so rarely read ones stay near the base's value.
RATE = float(os.environ.get("RATE", 0.1)) / 64
FALL_AT = int(os.environ.get("FALL_AT", 1 << 62))  # games learned from after which the rate is a quarter


@njit(nogil=True)
def greedy(w, play, board):
    """The base's move: (afterstate, reward, whether there was a move)."""
    best, reward, bv = board, 0, -np.inf
    for a in range(4):
        after, r = bb.move(board, a)
        if after != board:
            v = r + evaluate(w, play, after, board)
            if v > bv:
                best, reward, bv = after, r, v
    return best, reward, bv > -np.inf


@njit(nogil=True)
def start(w, play, rng):
    """A greedy game's first board with a 16384 (0 if it never makes one)."""
    board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    while bb.max_exponent(board) < 14:
        after, _, moved = greedy(w, play, board)
        if not moved:
            return np.uint64(0)
        board = bb.spawn_tile_seeded(after, rng)
    return board


@njit(nogil=True)
def carry_on(w, lay, board, depth, rng):
    """cross.py's carry_on without the link correction, which can't read a corrected layout: (made the 32768, rewards
    from the board on, moves)."""
    table = new_transpositions()
    total = moves = 0
    while bb.max_exponent(board) <= 14:
        values = _search(w, lay, board, depth, 0.0, table)
        best, bv = -1, -np.inf
        for a in range(4):
            if not np.isnan(values[a]) and values[a] > bv:
                best, bv = a, values[a]
        if best < 0:
            return 0.0, total, moves
        board, reward = bb.move(board, best)
        total += reward
        moves += 1
        board = bb.spawn_tile_seeded(board, rng)
    return 1.0, total, moves


@njit(inline="always")
def step(w, sums, i, first, rate, error):
    """One weight's move towards the error, scaled by its coherence: |sum of its errors| over the sum of their sizes."""
    j = i - first
    w[i] += rate * error * (abs(sums[j, 0]) / sums[j, 1] if sums[j, 1] > 0 else 1.0)
    sums[j, 0] += error
    sums[j, 1] += abs(error)


@njit(nogil=True)
def game(w, sums, lay, first, board, rate, rng, afters, states, rewards):
    """One game on from the board by the base's greedy moves, then one pass back from its end: each afterstate's
    corrected value moves towards the next move's reward plus the next afterstate's corrected value (0 at the game's
    end), by changing the real-tile weights it reads (those from weights[first] on). Returns (moves, the sum over its
    afterstates of what was earned from there on minus the value before the pass, whether it made a 32768)."""
    n, over = 0, False
    small, reads = _small_offset(lay.residual), np.empty(8 * (3 + len(_small_shapes(lay.residual)[1])), np.int64)
    while n < len(afters) and not has_two_top_tiles(board):
        after, reward, moved = greedy(w, lay.base, board)
        if not moved:
            over = True
            break
        afters[n], states[n], rewards[n] = after, board, reward
        n += 1
        board = bb.spawn_tile_seeded(after, rng)
    made = bb.max_exponent(board) > 14
    k, follows, earned, gap = n - 1, 0.0, 0.0, 0.0  # follows, earned: the value and the rewards of all that follows afterstate k
    if not over and n > 0:  # stopped short of the end (two 32768s): the last afterstate's value stands for the rest
        follows = earned = rewards[k] + evaluate(w, lay, afters[k], states[k])
        k -= 1
    while k >= 0:
        value = evaluate(w, lay, afters[k], states[k])
        error = follows - value
        gap += earned - value
        if rate > 0:
            for symmetric in bb.symmetries(afters[k]):
                for t in range(len(lay.residual.offsets)):
                    step(w, sums, _weight_index(lay.residual, t, symmetric), first, rate, error)
            if small >= 0:  # the residual's own small-tile tables
                for q in range(fill_small_indices(small, afters[k], reads, 0, _small_spec(lay.residual), _small_shapes(lay.residual))):
                    step(w, sums, reads[q], first, rate, error)
            value = evaluate(w, lay, afters[k], states[k])
        follows = rewards[k] + value
        earned += rewards[k]
        k -= 1
    return n, gap, made


if __name__ == "__main__":
    path, name, rounds, per = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    tests = int(sys.argv[5]) if len(sys.argv) > 5 else 2000
    out = f"checkpoints/ntuple/{name}/latest.npz"
    if os.path.exists(out):
        net = CorrectedNetwork.load(out)  # ponytail: the coherence sums aren't saved, so a resumed run starts them again
    else:
        base, meta = NTupleNetwork.load(path)
        net = CorrectedNetwork(base, meta, CorrectionMetadata(base_checkpoint=path, base_sha256=file_sha256(Path(path)), base_games_played=meta.games_played,
                                                              residual_tuples=[list(t) for t in NETWORKS["8x6"]], residual_rate=RATE,
                                                              residual_small_shapes=[(list(cells), tile) for cells, tile in base.small_shapes] if os.environ.get("SMALL") else None, notes="experiments/search/leaf.py"))
    w, first, done = net.weights, net.base.weights.size, net.correction
    play = with_repeated_halving(net.base.layout)
    lay = net.layout._replace(base=play)
    sums = np.zeros((w.size - first, 2), np.float32)  # as the trainer keeps them; with small-tile tables there are 289M weights
    pool, t = ThreadPoolExecutor(THREADS), time.perf_counter()
    se = lambda v: v.std(ddof=1) / len(v) ** .5

    starts = np.array(list(pool.map(lambda s: start(w, play, np.random.default_rng(1_000_000 + s)), range(POOL))), np.uint64)
    starts = starts[starts != 0]
    boards = np.array(list(pool.map(lambda s: entry(w, play, np.random.default_rng(s)), range(tests))), np.uint64)
    boards = boards[boards != 0]
    print(f"{name} on {path}, rate {RATE * 64:g} a board: {len(starts):,} first-16384 boards to learn from (seeds 1,000,000 up), {len(boards):,} boards to test on, {time.perf_counter() - t:.0f} s", flush=True)
    check = [(evaluate(w, lay, b, b), evaluate(w, play, b, b)) for b in boards[:50]]
    assert done.residual_games > 0 or all(a == b + w[-1] for a, b in check), "with nothing learned, the corrected value is the base's plus the constant"

    def learn(games, rate, seed):
        """Games shared over the threads: (games played, moves, mean of earned minus value, share making a 32768)."""
        def work(k):
            rng = np.random.default_rng([seed, k])
            buffers = np.empty(LONGEST, np.uint64), np.empty(LONGEST, np.uint64), np.empty(LONGEST, np.int64)
            return np.sum([game(w, sums, lay, first, starts[rng.integers(len(starts))], rate, rng, *buffers) for _ in range(games // THREADS)], axis=0)
        moves, gap, made = np.sum(list(pool.map(work, range(THREADS))), axis=0)
        return games // THREADS * THREADS, int(moves), gap / moves, made / (games // THREADS * THREADS)

    cross = np.load(sys.argv[6]) if len(sys.argv) > 6 else None  # cross.py's rows: boards' network, player's network, depth, link correction, board, made it, rewards, moves
    theirs = lambda other, depth, fixed: cross[(cross[:, 0] == 0) & (cross[:, 1] == other) & (cross[:, 2] == depth) & (cross[:, 3] == fixed), 5][:len(boards)]

    def test(depths=(2, 3)):
        for depth in depths:
            r = np.array(list(pool.map(lambda i: carry_on(w, lay, boards[i], depth, np.random.default_rng([7, i])), range(len(boards)))))
            np.save(f"experiments/paired-games/games/leaf-{name}-{done.residual_games}-d{depth}.npy", r)
            line = f"| {done.residual_games:,} | {depth} | {r[:, 0].mean():.1%} ± {se(r[:, 0]):.1%} | {r[:, 1].mean():,.0f} |"
            if cross is not None:
                for d in (r[:, 0] - theirs(0, 1, 0), r[:, 0] - theirs(0, 3, 1), r[:, 0] - theirs(1, depth, 0)):
                    line += f" {100 * d.mean():+.1f} ± {100 * se(d):.1f} |"
            print(line + f" {time.perf_counter() - t:.0f} s |", flush=True)

    header = ("| Games learned from | Depth | Makes the 32768 (± 1 se) | Rewards from the board on |" + (" Minus our greedy | Minus our depth 3 with the link correction | Minus Guei's at this depth |" if cross is not None else "") + " Clock |")
    header += "\n" + "|---" * (header.count("|") - 1) + "|"
    if done.residual_games == 0:
        print("\nNothing learned, no constant: depth 1 is cross.py's greedy player, depth 3 its plain depth 3\n\n" + header, flush=True)
        test((1, 3))
        games, moves, gap, made = learn(2000, 0.0, 0)
        w[-1] = done.constant = round(gap)
        print(f"\nConstant {w[-1]:+,.0f}: the mean of what greedy play earned minus the base's value over {moves:,} afterstates of {games:,} games ({made:.1%} made a 32768)\n", flush=True)
    print(header, flush=True)
    if done.residual_games == 0:
        test()
    for _ in range(rounds):
        t0 = time.perf_counter()
        rate = RATE / 4 if done.residual_games >= FALL_AT else RATE
        games, moves, gap, made = learn(per, rate, done.residual_games + 1)
        done.residual_games += games
        done.residual_moves += moves
        net.save(out)
        if done.residual_games == FALL_AT:  # the last round at the full rate, which has tested best; with small-tile tables a copy is 1.2 GB
            shutil.copy(out, f"checkpoints/ntuple/{name}/games_{done.residual_games}.npz")
        print(f"  learned from {games:,} games at rate {rate * 64:g} a board, {games / (time.perf_counter() - t0):,.0f} a second ({moves / games:,.0f} moves a game, {made:.1%} made a 32768): earned minus value before each update {gap:+,.0f}", flush=True)
        test()
