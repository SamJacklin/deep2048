"""Are the network's values on one scale? Greedy games (repeated halving); at every move the chosen afterstate's value V
against the score still to come G, by stage and by how the board was halved when read (times halved, first gap), and
the one-step error r + V' - V where that halving pattern changes against where it doesn't. From the repository root:
    uv run python calib.py CHECKPOINT [GAMES]"""
import os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import with_repeated_halving
from deep_2048.agents.ntuple.search import _search, has_two_top_tiles, new_transpositions
from deep_2048.game import bitboard as bb


@njit(nogil=True)
def game(w, lay, rng):
    out = np.zeros((60_000, 6))  # largest tile's exponent, V, score after the move, times halved, first gap, reward
    bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    score, n, table = 0, 0, new_transpositions()
    while n < len(out):
        values = _search(w, lay, board, 1, 0.0, table)
        best = -1
        for a in range(bb.NUM_ACTIONS):
            if not np.isnan(values[a]) and (best < 0 or values[a] > values[best]):
                best = a
        if best < 0:
            break
        after, r = bb.move(board, best)
        score += r
        b, k, g = after, 0, 0
        while bb.max_exponent(b) >= 14:
            gap = bb.largest_gap(b)
            if gap == 0:
                break
            if k == 0:
                g = gap
            b = bb.shift_above(b, gap, -1)
            k += 1
        out[n, 0], out[n, 1], out[n, 2], out[n, 3], out[n, 4], out[n, 5] = bb.max_exponent(after), values[best] - r, score, k, g, r
        n += 1
        board = bb.spawn_tile_seeded(after, rng)
        if has_two_top_tiles(board):
            break
    return out[:n]


net = NTupleNetwork.load(sys.argv[1])[0]
w, lay = net.weights, with_repeated_halving(net.layout)
games = int(sys.argv[2]) if len(sys.argv) > 2 else 200
with ThreadPoolExecutor(os.cpu_count()) as pool:
    recs = list(pool.map(lambda s: game(w, lay, np.random.default_rng(s)), range(games)))
rows, flips, moves = [], [], []
for a in recs:
    G = a[-1, 2] - a[:, 2]
    rows.append(np.column_stack([a[:, 0], a[:, 1], G, a[:, 3], a[:, 4]]))
    delta = a[1:, 5] + a[1:, 1] - a[:-1, 1]  # r' + V' - V: zero on average for a value on one scale
    same_stage = a[1:, 0] == a[:-1, 0]
    flip = (a[1:, 3] != a[:-1, 3]) | (a[1:, 4] != a[:-1, 4])
    flips.append(np.column_stack([a[:-1, 0], flip, delta])[same_stage])
    moves.append(np.column_stack([a[:-1, 0], a[1:, 0], a[:-1, 3], a[1:, 3], a[:-1, 4], a[1:, 4], delta]))
r, f = np.concatenate(rows), np.concatenate(flips)
print(f"{games} greedy games, {len(r):,} moves, average score {np.mean([a[-1, 2] for a in recs]):,.0f}\n")
print("| Largest tile | Moves | Mean value V | Mean score to come G | G − V | Slope of G on V | Corr |\n|---|---|---|---|---|---|---|")
for e in (11, 12, 13, 14, 15):
    x = r[r[:, 0] == e]
    if len(x) > 100:
        print(f"| {1 << e:,} | {len(x):,} | {x[:, 1].mean():,.0f} | {x[:, 2].mean():,.0f} | {(x[:, 2] - x[:, 1]).mean():+,.0f} | {np.polyfit(x[:, 1], x[:, 2], 1)[0]:.2f} | {np.corrcoef(x[:, 1], x[:, 2])[0, 1]:.2f} |")
print("\n| Largest tile | Times halved | First gap | Share of the stage's moves | Mean V | Mean G | G − V |\n|---|---|---|---|---|---|---|")
for e in (14, 15):
    x = r[r[:, 0] == e]
    keys = sorted({(k, g) for k, g in zip(x[:, 3], x[:, 4])})
    for k, g in keys:
        y = x[(x[:, 3] == k) & (x[:, 4] == g)]
        if len(y) >= 0.01 * len(x):
            print(f"| {1 << e:,} | {k:.0f} | {g:.0f} | {len(y) / len(x):.1%} | {y[:, 1].mean():,.0f} | {y[:, 2].mean():,.0f} | {(y[:, 2] - y[:, 1]).mean():+,.0f} |")
print("\n| Largest tile | Halving pattern changes on | Mean r + V' − V there | Mean size there | Mean size elsewhere |\n|---|---|---|---|---|")
for e in (13, 14, 15):
    x = f[f[:, 0] == e]
    if len(x) > 100:
        a, b = x[x[:, 1] == 1, 2], x[x[:, 1] == 0, 2]
        print(f"| {1 << e:,} | {len(a) / len(x):.2%} of moves | {a.mean() if len(a) else 0:+,.0f} | {np.abs(a).mean() if len(a) else 0:,.0f} | {np.abs(b).mean():,.0f} |")

m = np.concatenate(moves)
print("\n| Change between one move and the next | Times a game | Mean r + V' − V | Mean size |\n|---|---|---|---|")
for name, sel in (("16384 stage: chain gains a link (gap moves down)", (m[:, 0] == 14) & (m[:, 1] == 14) & (m[:, 5] < m[:, 4])),
                  ("16384 stage: gap moves up", (m[:, 0] == 14) & (m[:, 1] == 14) & (m[:, 5] > m[:, 4])),
                  ("32768 stage: first gap moves down", (m[:, 0] == 15) & (m[:, 1] == 15) & (m[:, 5] < m[:, 4])),
                  ("32768 stage: first gap moves up", (m[:, 0] == 15) & (m[:, 1] == 15) & (m[:, 5] > m[:, 4])),
                  ("32768 stage: first gap the same, times halved changes", (m[:, 0] == 15) & (m[:, 1] == 15) & (m[:, 5] == m[:, 4]) & (m[:, 2] != m[:, 3])),
                  ("8192 -> 16384 made", (m[:, 0] == 13) & (m[:, 1] == 14)), ("16384 -> 32768 made", (m[:, 0] == 14) & (m[:, 1] == 15))):
    d = m[sel, 6]
    if len(d):
        print(f"| {name} | {len(d) / games:.2f} | {d.mean():+,.0f} ± {d.std() / len(d) ** .5:,.0f} | {np.abs(d).mean():,.0f} |")

print("\n| Stage | Gap moves from → to | Times a game | Mean r + V' − V | Mean reward r | Mean V' − V |\n|---|---|---|---|---|---|")
rw = np.concatenate([a[1:, 5] for a in recs])  # the reward of the second move of each pair, in the same order as m
for e in (14, 15):
    s = (m[:, 0] == e) & (m[:, 1] == e) & (m[:, 4] != m[:, 5])
    for a_, b_ in sorted({(x, y) for x, y in zip(m[s, 4], m[s, 5])}):
        t = s & (m[:, 4] == a_) & (m[:, 5] == b_)
        if t.sum() >= 30:
            print(f"| {1 << e:,} | {a_:.0f} → {b_:.0f} | {t.sum() / games:.2f} | {m[t, 6].mean():+,.0f} ± {m[t, 6].std() / t.sum() ** .5:,.0f} | {rw[t].mean():,.0f} | {(m[t, 6] - rw[t]).mean():+,.0f} |")
