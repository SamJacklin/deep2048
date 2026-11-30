"""Search with the end boards' values put on one scale across a change of halving pattern. From the repository root:
    uv run python search_fix.py CHECKPOINT NAME MODE DEPTH GAMES [SCALE] [FIRST SEED] [DEATH]
MODE 0: each end board read with its own halving (search.py's, here to check this file against it).
MODE 1: end boards in the root's stage read with the ROOT's halving pattern; rewards inside the search stay real.
MODE 2: own halving, plus the average jump calib.py measured for each link the chain gained or lost since the root
        (16384 stage: +15,871 a link gained, -5,309 a link lost; 32768 stage: +11,151 a link gained)."""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import _small_offset, _small_shapes, _small_spec, _small_value, _weight_index, evaluate, with_repeated_halving
from deep_2048.agents.ntuple.search import has_two_top_tiles
from deep_2048.game import bitboard as bb

SPAWNS = ((np.uint64(1), 0.9), (np.uint64(2), 0.1))
SCALE = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0
START = int(sys.argv[7]) if len(sys.argv) > 7 else 0  # first seed  # multiplies mode 2's and mode 3's offsets
# What a finished game counts for inside the search while a 16384 is the top tile. The network values live boards there
# about 93k above what they go on to earn (doom.py), so 93000 puts a death on the same scale; 0 is the true value.
DEATH = float(sys.argv[8]) if len(sys.argv) > 8 else 0.0
# MODE 3: the mean r + V' - V calib.py measured (400 greedy games) for the first gap moving from g to g - 1 (DOWN) and
# from g to g + 1 (UP) with a 16384 on the board, by g; an end board gets minus the sum over the steps since the root.
DOWN = np.zeros(16)
DOWN[4:14] = (-1_438, -960, -3_842, -13_418, -31_206, -21_592, -34_382, -18_733, -19_309, -12_842)
UP = np.zeros(16)
UP[3:13] = (562, 1_003, 1_170, 1_278, 1_077, 6_042, 6_027, 10_202, 12_171, 12_752)
DOWN15 = np.full(16, -17_000.0)  # with a 32768: 14 -> 13 measured, the rarer steps below it taken together
DOWN15[14] = -6_138


@njit
def pattern(board):
    """(times halved, first gap, second gap) of the board's repeated halving from 16384."""
    b, k, g1, g2 = board, 0, 0, 0
    while bb.max_exponent(b) >= 14:
        gap = bb.largest_gap(b)
        if gap == 0:
            break
        if k == 0:
            g1 = gap
        elif k == 1:
            g2 = gap
        b = bb.shift_above(b, gap, -1)
        k += 1
    return k, g1, g2


@njit
def read(w, lay, board, k, g1, g2):
    """The network's value with the tuples reading the board halved above g1 (then g2); the small-tile tables read the real board."""
    tb = board
    if k >= 1:
        tb = bb.shift_above(tb, g1, -1)
    if k >= 2:
        tb = bb.shift_above(tb, g2, -1)
    total = 0.0
    for t in range(len(lay.offsets)):
        for sb in bb.symmetries(tb):
            total += w[_weight_index(lay, t, sb)]
    small = _small_offset(lay)
    if small >= 0:
        total += _small_value(w, small, board, _small_spec(lay), _small_shapes(lay))
    return total


@njit
def leaf(w, lay, after, mode, top, k, g1, g2):
    if mode == 0 or bb.max_exponent(after) != top or top < 14:
        return evaluate(w, lay, after, after)
    if mode == 1:
        return read(w, lay, after, k, g1, g2)
    lk, lg1, _ = pattern(after)
    v = evaluate(w, lay, after, after)
    if lk == 0 or k == 0:
        return v
    links = g1 - lg1
    if mode == 2:
        if top == 14:
            return v + SCALE * (15_871.0 * links if links > 0 else 5_309.0 * links)
        return v + SCALE * (11_151.0 * links if links > 0 else 0.0)
    jump = 0.0
    for g in range(lg1 + 1, g1 + 1):  # links gained
        jump += DOWN[g] if top == 14 else DOWN15[g]
    if top == 14:
        for g in range(g1, lg1):  # links lost
            jump += UP[g]
    return v - SCALE * jump


@njit
def state_value(w, lay, board, depth, mode, top, k, g1, g2):
    best = -np.inf
    for action in range(bb.NUM_ACTIONS):
        after, reward = bb.move(board, action)
        if after != board:
            best = max(best, reward + after_value(w, lay, after, depth - 1, mode, top, k, g1, g2))
    return best if best > -np.inf else (DEATH if top == 14 and bb.max_exponent(board) == 14 else 0.0)


@njit(inline="always")
def after_value(w, lay, after, depth, mode, top, k, g1, g2):
    if depth == 0:
        return leaf(w, lay, after, mode, top, k, g1, g2)
    share, expected = 1.0 / bb.count_empty(after), 0.0
    for i in range(bb.NUM_CELLS):
        if bb.get_cell(after, i) == 0:
            for exponent, p in SPAWNS:
                expected += share * p * state_value(w, lay, after | (exponent << np.uint64(4 * i)), depth, mode, top, k, g1, g2)
    return expected


@njit(nogil=True)
def play(w, lay, depth, mode, rng):
    bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    score = 0
    while True:
        k, g1, g2 = pattern(board)
        top = bb.max_exponent(board)
        best, best_value = -1, -np.inf
        for action in range(bb.NUM_ACTIONS):
            after, reward = bb.move(board, action)
            if after != board:
                value = reward + after_value(w, lay, after, depth - 1, mode, top, k, g1, g2)
                if best < 0 or value > best_value:
                    best, best_value = action, value
        if best < 0:
            return score, 1 << bb.max_exponent(board)
        board, reward = bb.move(board, best)
        score += reward
        board = bb.spawn_tile_seeded(board, rng)
        if has_two_top_tiles(board):
            return score, 1 << (bb.MAX_EXPONENT + 1)


if __name__ == "__main__":
    path, name, mode, depth, games = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    net = NTupleNetwork.load(path)[0]
    w, lay = net.weights, with_repeated_halving(net.layout)
    assert lay.sharing.stage_exponent == 0
    out, t = [], time.perf_counter()
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        for r in pool.map(lambda s: play(w, lay, depth, mode, np.random.default_rng(s)), range(START, START + games)):
            out.append(r)
            if r[1] >= 65536:
                print(f"!!! TILE CAP HIT: seed {len(out) - 1} made two 32768 tiles and was cut short at {r[0]:,} ({sum(x[1] >= 65536 for x in out)} of {len(out)} games so far) !!!", flush=True)
            if len(out) % 100 == 0 or len(out) == games:
                a = np.array(out, float)
                print(f"{name} mode {mode} x{SCALE:g} depth {depth}: {len(out):,} games, avg {a[:, 0].mean():,.0f} ± {a[:, 0].std(ddof=1) / len(a) ** .5:,.0f}, >=16384 {(a[:, 1] >= 16384).mean():.1%}, >=32768 {(a[:, 1] >= 32768).mean():.1%}, conv {(a[:, 1] >= 32768).sum() / max((a[:, 1] >= 16384).sum(), 1):.1%}, {(time.perf_counter() - t) / 60:.0f} min", flush=True)
    np.save(f"experiments/paired-games/games/{name}-fix{mode}{'' if SCALE == 1 else f'x{SCALE:g}'}-d{depth}-{games}{'' if START == 0 else f'-from{START}'}.npy", np.array(out, float))
