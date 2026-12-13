"""Whether the moves greedy does not play are valued through weights training never reached: along a network's greedy
play from the first 16384 to the first 32768, at every 20th board and for every legal move, how many of the weights its
afterstate reads are still exactly 0, by how far the move's value is behind the played one. From the repository root:
    uv run python experiments/search/unvisited.py NETWORK.npz STARTS.pkl GAMES
STARTS is a prefix file of two_nets.py (the boards at the first 16384)."""
import pickle, sys
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import evaluate, fill_indices
from deep_2048.game import bitboard as bb


@njit
def walk(w, lay, board0, rng, every, rows):
    board, n, moves, idx = np.uint64(board0), 0, 0, np.zeros(512, np.int64)
    while bb.max_exponent(board) < 15:
        q, xs = np.full(4, -np.inf), np.zeros(4, np.uint64)
        for a in range(4):
            x, reward = bb.move(board, a)
            if x != board:
                xs[a], q[a] = x, reward + evaluate(w, lay, x, board)
        best = np.argmax(q)
        if q[best] == -np.inf:
            break
        if moves % every == 0:
            for a in range(4):
                if q[a] > -np.inf and n < len(rows):
                    k = fill_indices(lay, xs[a], board, idx)
                    zero = 0
                    small = 0
                    for i in range(k):
                        zero += 1 if w[idx[i]] == 0 else 0
                        small += 1 if abs(w[idx[i]]) < 1.0 else 0
                    rows[n, 0], rows[n, 1], rows[n, 2], rows[n, 3], rows[n, 4], rows[n, 5] = q[best] - q[a], k, zero, small, q[a], 1.0 if a == best else 0.0
                    n += 1
        board = bb.spawn_tile_seeded(bb.move(board, best)[0], rng)
        moves += 1
    return n


net = NTupleNetwork.load(sys.argv[1])[0]
starts = pickle.load(open(sys.argv[2], "rb"))["games"]
out = []
for seed in range(int(sys.argv[3])):
    board = starts[seed][2]
    if board == 0:
        continue
    rows = np.zeros((40_000, 6))
    n = walk(net.weights, net.layout, np.uint64(board), np.random.default_rng([seed, 7]), 20, rows)
    out.append(rows[:n])
r = np.concatenate(out)
print(f"{len(out)} games, {len(r):,} afterstates, weights read by one: {r[:, 1].mean():.1f}; weights at exactly 0 in the whole network: {(net.weights == 0).mean():.1%}")
print(f"{'':28}{'n':>9}{'value':>10}{'weights at 0':>14}{'share':>8}{'under 1':>9}")
for label, m in (("played", r[:, 5] == 1), ("under 500 behind", (r[:, 5] == 0) & (r[:, 0] < 500)), ("500 to 2,000", (r[:, 5] == 0) & (r[:, 0] >= 500) & (r[:, 0] < 2000)),
                 ("2,000 to 10,000", (r[:, 5] == 0) & (r[:, 0] >= 2000) & (r[:, 0] < 10000)), ("10,000 or more", (r[:, 5] == 0) & (r[:, 0] >= 10000))):
    s = r[m]
    print(f"{label:28}{len(s):>9,}{s[:, 4].mean():>10,.0f}{s[:, 2].mean():>14.1f}{(s[:, 2] / s[:, 1]).mean():>8.1%}{(s[:, 3] / s[:, 1]).mean():>9.1%}")
