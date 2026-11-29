"""When 3-ply and greedy choose different moves, which is right? Greedy games (repeated halving); every STEP moves with
8192 or 16384 on top, both players' moves. Where they differ, each move is played and the game carried on by greedy
play until the next top tile is made or the game ends, K times a move on shared spawn streams. The 8192 stage is the
control: search is known to help there. With WINDOW, the positions are instead the last WINDOW moves before a greedy game
dies in the stage (sampled evenly, a disagreement is worth too little to measure). From the repository root:
    uv run python experiments/search/disagree.py CHECKPOINT GAMES [MOST POSITIONS JUDGED A STAGE] [WINDOW]"""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import evaluate, with_repeated_halving
from deep_2048.agents.ntuple.search import _search, new_transpositions
from deep_2048.game import bitboard as bb

STEP, DEPTH, K = 20, 3, 32


@njit(nogil=True)
def best(values):
    b, bv = -1, -np.inf
    for a in range(4):
        if not np.isnan(values[a]) and values[a] > bv:
            b, bv = a, values[a]
    return b


@njit(nogil=True)
def collect(w, lay, rng, out, window):
    """One greedy game to its first 32768 or its end. Rows of out: board, top exponent, greedy's move, 3-ply's move,
    moves before the game's end (0 without a window), where the two moves differ. Returns (rows written, positions
    looked at with 8192 on top and with 16384)."""
    ring = np.zeros(max(window, 1), np.uint64)
    shallow, deep = new_transpositions(), new_transpositions()
    board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    n = moves = 0
    seen = np.zeros(2, np.int64)
    while True:
        g = best(_search(w, lay, board, 1, 0.0, shallow))
        top = bb.max_exponent(board)
        if g < 0 or top > 14:
            if g < 0 and top >= 13:
                for back in range(1, min(window, moves) + 1):
                    b = ring[(moves - back) % window]
                    if bb.max_exponent(b) != top:
                        break
                    seen[top - 13] += 1
                    gb, s = best(_search(w, lay, b, 1, 0.0, shallow)), best(_search(w, lay, b, DEPTH, 0.0, deep))
                    if s != gb and n < out.shape[0]:
                        out[n, 0], out[n, 1], out[n, 2], out[n, 3], out[n, 4] = b, top, gb, s, back
                        n += 1
            return n, seen
        if window > 0:
            ring[moves % window] = board
        elif top >= 13 and moves % STEP == 0:
            s = best(_search(w, lay, board, DEPTH, 0.0, deep))
            seen[top - 13] += 1
            if s != g and n < out.shape[0]:
                out[n, 0], out[n, 1], out[n, 2], out[n, 3] = board, top, g, s
                n += 1
        board = bb.spawn_tile_seeded(bb.move(board, g)[0], rng)
        moves += 1


@njit(nogil=True)
def finish(w, lay, board, action, top, rng):
    """Play `action`, then greedy until 2**(top + 1) is made or the game ends: (made it, rewards from the board on)."""
    after, total = bb.move(board, action)
    while bb.max_exponent(after) <= top:
        board = bb.spawn_tile_seeded(after, rng)
        a, bv, r = -1, -np.inf, 0
        for m in range(4):
            moved, reward = bb.move(board, m)
            if moved != board:
                v = reward + evaluate(w, lay, moved, board)
                if v > bv:
                    a, bv, after, r = m, v, moved, reward
        if a < 0:
            return 0.0, total
        total += r
    return 1.0, total


if __name__ == "__main__":
    path, games = sys.argv[1], int(sys.argv[2])
    most = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
    window = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    net = NTupleNetwork.load(path)[0]
    w, lay = net.weights, with_repeated_halving(net.layout)
    pool = ThreadPoolExecutor(8)
    se = lambda v: v.std(ddof=1) / len(v) ** .5

    def one(seed):
        out = np.zeros((4000, 5), np.uint64)
        n, seen = collect(w, lay, np.random.default_rng(seed), out, window)
        return out[:n], seen

    t = time.perf_counter()
    found = list(pool.map(one, range(games)))
    rows, seen = np.concatenate([f[0] for f in found]), sum(f[1] for f in found)
    print(f"{path}: {games} greedy games, {f'the last {window} moves before a death in the stage' if window else f'a position every {STEP} moves'}, {time.perf_counter() - t:.0f} s\n", flush=True)

    def judge(i):
        b, top, g, s, _ = rows[i]
        o = np.empty((K, 4))
        for j in range(K):  # the same spawn stream for both moves, until their boards differ
            o[j, :2] = finish(w, lay, b, int(g), int(top), np.random.default_rng([int(i), j]))
            o[j, 2:] = finish(w, lay, b, int(s), int(top), np.random.default_rng([int(i), j]))
        d = o[:, 3] - o[:, 1]
        gap = int(bb.largest_gap(b))
        changes = any(int(bb.largest_gap(np.uint64(bb.move(b, int(a))[0]))) != gap for a in (g, s))
        return (*o.mean(0), d.std(ddof=1) / K ** .5, changes)

    print("| Top tile | Positions | 3-ply differs | Judged | Makes the next tile: greedy's move | 3-ply's move | Δ (± 1 se) | Rewards to the stage's end: greedy's | 3-ply's | Δ (± 1 se) | 3-ply's clearly better | clearly worse |\n|---|---|---|---|---|---|---|---|---|---|---|---|", flush=True)
    kept = {}
    for top in (13, 14):
        ids = np.flatnonzero(rows[:, 1] == top)
        differs = len(ids) / max(seen[top - 13], 1)
        ids = np.random.default_rng(0).permutation(ids)[:most]
        r = np.array(list(pool.map(judge, ids)), float)
        kept[top] = np.column_stack([rows[ids].astype(float), r])
        back = rows[ids, 4].astype(int)
        parts = [("all", r)] + ([(f"{a} to {b} moves before the death", r[(back >= a) & (back <= b)]) for a, b in ((1, 4), (5, 16), (17, 64), (65, 256))] if window else
                                [("halving pattern changes on either move", r[r[:, 5] == 1]), ("it doesn't", r[r[:, 5] == 0])] * (top == 14))
        for name, part in parts:
            if len(part) < 2:
                continue
            made, score = part[:, 2] - part[:, 0], part[:, 3] - part[:, 1]
            print(f"| {1 << top:,} ({name}) | {seen[top - 13]:,} | {differs:.1%} | {len(part):,} | {part[:, 0].mean():.1%} | {part[:, 2].mean():.1%} | {100 * made.mean():+.2f} ± {100 * se(made):.2f} | "
                  f"{part[:, 1].mean():,.0f} | {part[:, 3].mean():,.0f} | {score.mean():+,.0f} ± {se(score):,.0f} | {(score > 2 * part[:, 4]).mean():.1%} | {(score < -2 * part[:, 4]).mean():.1%} |", flush=True)
    np.save(f"experiments/paired-games/games/disagree-{os.path.basename(os.path.dirname(path))}-{games}{f'-last{window}' if window else ''}.npy", np.concatenate(list(kept.values())))
    print(f"\n{time.perf_counter() - t:.0f} s in all")
