"""Does a network refuse to build the third-largest tile? Greedy games (the network read as it was trained); at every
board with a top tile T, one tile of the next size down and none of the size below that, where some move would make
that third size: does greedy make it, and how much does it prefer the best move that doesn't? T = 8192 is the control
(real tiles). Written for the network that reads large tiles by their place below the largest (bb.anchored).
From the repository root:
    uv run python experiments/search/trap.py CHECKPOINT GAMES"""
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import evaluate
from deep_2048.game import bitboard as bb


@njit(nogil=True)
def count(board, e):
    n = 0
    for i in range(16):
        n += bb.get_cell(board, i) == e
    return n


@njit(nogil=True)
def game(w, lay, rng, out, end):
    board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    score = 0
    while True:
        top = bb.max_exponent(board)
        k = top - 13
        open_ = 0 <= k < 2 and count(board, top - 1) == 1 and count(board, top - 2) == 0
        best, bv, br, make, other = board, -np.inf, 0, -np.inf, -np.inf
        for a in range(4):
            after, r = bb.move(board, a)
            if after != board:
                v = r + evaluate(w, lay, after, board)
                if v > bv:
                    best, bv, br = after, v, r
                if open_ and count(after, top - 2) > 0:
                    make = max(make, v)
                else:
                    other = max(other, v)
        if bv == -np.inf:
            break
        if open_ and make > -np.inf and other > -np.inf:
            out[k, 0] += 1
            out[k, 1] += count(best, top - 2) > 0
            out[k, 2] += other - make
        score += br
        board = bb.spawn_tile_seeded(best, rng)
    end[0], end[1], end[2], end[3], end[4] = top, count(board, top - 1), count(board, top - 2), count(board, top - 3), score


if __name__ == "__main__":
    net = NTupleNetwork.load(sys.argv[1])[0]
    w, lay, games = net.weights, net.layout, int(sys.argv[2])

    def one(seed):
        out, end = np.zeros((2, 3)), np.zeros(5)
        game(w, lay, np.random.default_rng(seed), out, end)
        return out, end

    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(one, range(games)))
    out, end = sum(r[0] for r in rows), np.array([r[1] for r in rows])
    print(f"{games} greedy games, mean score {end[:, 4].mean():,.0f}")
    for k, name in enumerate(("8192 (control)", "16384")):
        print(f"top {name}: {out[k, 0]:,.0f} boards where the third size could be made; greedy makes it {out[k, 1] / out[k, 0]:.1%}; "
              f"best other move valued {out[k, 2] / out[k, 0]:+,.0f} above making it")
    d = end[end[:, 0] == 14]
    print(f"deaths with 16384 on top: {len(d)}; with an 8192 {(d[:, 1] > 0).mean():.1%}; with an 8192 and a 4096 {((d[:, 1] > 0) & (d[:, 2] > 0)).mean():.1%}; "
          f"with an 8192, no 4096: {((d[:, 1] > 0) & (d[:, 2] == 0)).mean():.1%}, of which two or more 2048s {(d[(d[:, 1] > 0) & (d[:, 2] == 0), 3] >= 2).mean():.1%}")
