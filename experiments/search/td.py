"""Do a network's values fall by what a merge pays? Greedy games (boards read as the network was trained); at every move
the one-step error r' + V' - V between two afterstates of the same stage, by stage and by the size of the reward r'.
Zero on average for values that are consistent with the rewards; positive where a reward is larger than the values
allowed for. From the repository root:
    uv run python experiments/search/td.py CHECKPOINT [GAMES]"""
import os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.search import _search, new_transpositions
from deep_2048.game import bitboard as bb


@njit(nogil=True)
def game(w, lay, rng):
    out = np.zeros((60_000, 3))  # largest tile's exponent after the move, the afterstate's value, the move's reward
    board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    n, table = 0, new_transpositions()
    while n < len(out) and bb.max_exponent(board) < 15:
        values = _search(w, lay, board, 1, 0.0, table)
        best = -1
        for a in range(bb.NUM_ACTIONS):
            if not np.isnan(values[a]) and (best < 0 or values[a] > values[best]):
                best = a
        if best < 0:
            break
        after, r = bb.move(board, best)
        out[n, 0], out[n, 1], out[n, 2] = bb.max_exponent(after), values[best] - r, r
        n += 1
        board = bb.spawn_tile_seeded(after, rng)
    return out[:n]


net, meta = NTupleNetwork.load(sys.argv[1])
games = int(sys.argv[2]) if len(sys.argv) > 2 else 400
with ThreadPoolExecutor(os.cpu_count()) as pool:
    recs = list(pool.map(lambda s: game(net.weights, net.layout, np.random.default_rng(s)), range(games)))
m = np.concatenate([np.column_stack([a[:-1, 0], a[1:, 2], a[1:, 2] + a[1:, 1] - a[:-1, 1]])[a[1:, 0] == a[:-1, 0]] for a in recs if len(a) > 1])
print(f"{sys.argv[1]} at {meta.games_played:,} games, {games} greedy games\n")
print("| Largest tile | Reward of the next move | Moves | Share of the stage's rewards | Mean r' + V' − V | As a share of the reward |\n|---|---|---|---|---|---|")
for e in (12, 13, 14):
    x = m[m[:, 0] == e]
    for lo, hi in ((0, 1), (1, 64), (64, 512), (512, 4096), (4096, 1 << 20)):
        y = x[(x[:, 1] >= lo) & (x[:, 1] < hi)]
        if len(y) > 30:
            print(f"| {1 << e:,} | {'none' if hi == 1 else f'{lo:,} to {hi - 1:,}' if hi < 1 << 20 else f'{lo:,} or more'} | {len(y):,} | {y[:, 1].sum() / x[:, 1].sum():.1%} | {y[:, 2].mean():+,.0f} | {'' if hi == 1 else f'{y[:, 2].mean() / y[:, 1].mean():+.2f}'} |")
    print(f"| {1 << e:,} | all | {len(x):,} | | {x[:, 2].mean():+,.1f} | {x[:, 2].mean() / x[:, 1].mean():+.2f} |")
