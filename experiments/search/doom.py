"""Does the network see a death coming? Greedy games (repeated halving) played to their end; for the games that die
with 8192 or 16384 on top, the value of the board chosen k moves before the death beside the rewards that really
followed it, and the same over every move of the stage in all games; then every move of all games by the empty cells and
the pairs of equal neighbours on the board chosen (a value the patterns get right needs no such split). From the repository root:
    uv run python experiments/search/doom.py CHECKPOINT GAMES"""
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import evaluate, with_repeated_halving
from deep_2048.game import bitboard as bb

LAGS = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048])


@njit(nogil=True)
def pairs(board):
    """Pairs of equal neighbouring tiles."""
    n = 0
    for i in range(16):
        c = bb.get_cell(board, i)
        if c:
            n += (i % 4 < 3 and bb.get_cell(board, i + 1) == c) + (i < 12 and bb.get_cell(board, i + 4) == c)
    return n


@njit(nogil=True)
def play(w, lay, rng):
    """[stage, lag or all moves, (count, value, rewards to come)] sums for one game."""
    out = np.zeros((2, len(LAGS) + 1, 3))
    room = np.zeros((2, 16, 4, 3))
    rooms = np.zeros(200_000, np.int64)
    values, gained, tops = np.zeros(200_000), np.zeros(200_000), np.zeros(200_000, np.int64)
    board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    n, total = 0, 0.0
    while True:
        a, bv, after, r, v = -1, -np.inf, board, 0, 0.0
        for m in range(4):
            moved, reward = bb.move(board, m)
            if moved != board:
                value = evaluate(w, lay, moved, board)
                if reward + value > bv:
                    a, bv, after, r, v = m, reward + value, moved, reward, value
        if a < 0:
            break
        total += r
        values[n], gained[n], tops[n] = v, total, bb.max_exponent(board)
        rooms[n] = bb.count_empty(after) * 4 + min(pairs(after), 3)
        n += 1
        board = bb.spawn_tile_seeded(after, rng)
    top = bb.max_exponent(board)
    for i in range(n):
        s = tops[i] - 13
        if 0 <= s <= 1:
            out[s, -1] += np.array([1.0, values[i], total - gained[i]])
            room[s, rooms[i] // 4, rooms[i] % 4] += np.array([1.0, values[i], total - gained[i]])
    if 13 <= top <= 14:
        for j, lag in enumerate(LAGS):
            i = n - lag
            if i >= 0 and tops[i] == top:
                out[top - 13, j] += np.array([1.0, values[i], total - gained[i]])
    return out, room


if __name__ == "__main__":
    path, games = sys.argv[1], int(sys.argv[2])
    net = NTupleNetwork.load(path)[0]
    w, lay = net.weights, with_repeated_halving(net.layout)
    found = list(ThreadPoolExecutor(8).map(lambda s: play(w, lay, np.random.default_rng(s)), range(games)))
    t, room = sum(f[0] for f in found), sum(f[1] for f in found)
    print(f"{path}: {games} greedy games\n\n| Top tile | Moves before the death | Boards | Network's value | Rewards that followed | Value too high by |\n|---|---|---|---|---|---|")
    for s in (0, 1):
        for j in [len(LAGS)] + list(range(len(LAGS) - 1, -1, -1)):
            c, v, g = t[s, j]
            if c:
                print(f"| {8192 << s:,} | {'every move of the stage, all games' if j == len(LAGS) else LAGS[j]} | {c:,.0f} | {v / c:,.0f} | {g / c:,.0f} | {(v - g) / c:+,.0f} |")
    print("\n| Top tile | Empty cells | Pairs of equal neighbours | Share of the stage's moves | Network's value | Rewards that followed | Value too high by |\n|---|---|---|---|---|---|---|")
    for s in (0, 1):
        for e in range(16):
            for m in range(4):
                c, v, g = room[s, e, m]
                if c >= 200:
                    print(f"| {8192 << s:,} | {e} | {m}{'+' * (m == 3)} | {c / room[s, :, :, 0].sum():.2%} | {v / c:,.0f} | {g / c:,.0f} | {(v - g) / c:+,.0f} |")
