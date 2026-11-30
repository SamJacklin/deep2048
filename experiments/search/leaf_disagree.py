"""Where do leaf.py's weights choose better than the base network at depth 3, and where worse? Whole games with them
lost 100k to plain depth 3 by dying early in the 16384 stage, though they gain from the start of the last stretch.
Greedy games by the base (the positions the weights learned from); every STEP moves with a 16384 on top, both depth 3
moves. Where they differ, each is played and the game carried on by greedy play to a 32768 or its end, K times a move
on shared tiles (disagree.py's finish), by how far the chain is built. If the weights' moves are worse on these boards,
their values are at fault there; if not, the fault is the boards a search player reaches and greedy play doesn't.
From the repository root:
    uv run python experiments/search/leaf_disagree.py CORRECTED.npz GAMES"""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path[:0] = [".", "experiments/search"]
from disagree import best, finish
from deep_2048.agents.ntuple.network import with_repeated_halving
from deep_2048.agents.ntuple.residual import CorrectedNetwork
from deep_2048.agents.ntuple.search import _search, new_transpositions
from deep_2048.game import bitboard as bb

STEP, K, MOST = 20, 32, 1500
STRETCHES = ("16384 alone", "8192 built", "4096 built", "2048 built, to the 32768")


@njit(nogil=True)
def collect(w, play, lay, rng, out, seen):
    """One greedy game to its first 32768 or its end. Rows of out: board, stretch, the base's depth 3 move, the
    weights' depth 3 move, where the two differ. seen counts the positions looked at by stretch. Returns the rows."""
    shallow, plain, ours = new_transpositions(), new_transpositions(), new_transpositions()
    board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    n = moves = 0
    while True:
        g = best(_search(w, play, board, 1, 0.0, shallow))
        top = bb.max_exponent(board)
        if g < 0 or top > 14:
            return n
        if top == 14 and moves % STEP == 0:
            gap = bb.largest_gap(board)  # the largest tile missing below the 16384
            s = 0 if gap == 13 else 1 if gap == 12 else 2 if gap == 11 else 3
            a, b = best(_search(w, play, board, 3, 0.0, plain)), best(_search(w, lay, board, 3, 0.0, ours))
            seen[s] += 1
            if a != b and n < out.shape[0]:
                out[n, 0], out[n, 1], out[n, 2], out[n, 3] = board, s, a, b
                n += 1
        board = bb.spawn_tile_seeded(bb.move(board, g)[0], rng)
        moves += 1


if __name__ == "__main__":
    path, games = sys.argv[1], int(sys.argv[2])
    net = CorrectedNetwork.load(path)
    w, play = net.weights, with_repeated_halving(net.base.layout)
    lay = net.layout._replace(base=play)
    pool, t = ThreadPoolExecutor(8), time.perf_counter()
    se = lambda v: v.std(ddof=1) / len(v) ** .5

    def one(seed):
        out, seen = np.zeros((2000, 4), np.uint64), np.zeros(4, np.int64)
        return out[:collect(w, play, lay, np.random.default_rng(seed), out, seen)], seen

    found = list(pool.map(one, range(games)))
    rows, seen = np.concatenate([f[0] for f in found]), sum(f[1] for f in found)
    print(f"{path}: {games} greedy games, a position every {STEP} moves with a 16384 on top, {time.perf_counter() - t:.0f} s\n", flush=True)

    def judge(i):
        b, _, a, c = rows[i]
        o = np.empty((K, 4))
        for j in range(K):  # the same tiles for both moves, until their boards differ
            o[j, :2] = finish(w, play, b, int(a), 14, np.random.default_rng([int(i), j]))
            o[j, 2:] = finish(w, play, b, int(c), 14, np.random.default_rng([int(i), j]))
        return o.mean(0)

    print("| Chain | Positions | The weights' move differs | Judged | Makes the 32768: the base's move | the weights' move | Δ (± 1 se) | Rewards to the stage's end: the base's | the weights' | Δ (± 1 se) |\n|---|---|---|---|---|---|---|---|---|---|", flush=True)
    kept = []
    for s, name in enumerate(STRETCHES):
        ids = np.flatnonzero(rows[:, 1] == s)
        differs = len(ids) / max(seen[s], 1)
        ids = np.random.default_rng(0).permutation(ids)[:MOST]
        r = np.array(list(pool.map(judge, ids)))
        kept.append(np.column_stack([rows[ids, 1:].astype(float), r]))
        made, score = r[:, 2] - r[:, 0], r[:, 3] - r[:, 1]
        print(f"| {name} | {seen[s]:,} | {differs:.1%} | {len(ids):,} | {r[:, 0].mean():.1%} | {r[:, 2].mean():.1%} | {100 * made.mean():+.2f} ± {100 * se(made):.2f} | {r[:, 1].mean():,.0f} | {r[:, 3].mean():,.0f} | {score.mean():+,.0f} ± {se(score):,.0f} |", flush=True)
    # rows: stretch, the base's move, the weights' move, then for each move the share making the 32768 and the mean rewards
    np.save(f"experiments/paired-games/games/leaf-disagree-{os.path.basename(os.path.dirname(path))}-{games}.npy", np.concatenate(kept))
    print(f"\n{time.perf_counter() - t:.0f} s in all")
