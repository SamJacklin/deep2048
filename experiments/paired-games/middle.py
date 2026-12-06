"""Middle-chain rollout teacher check (roadmap C2): can the base's own rollouts beat its greedy play between the
arrival (16384, 8192, 4096 and 2048 held, nothing larger) and the 32768 finisher's window (tiles within 64 of 32768)?

From each arrival board the game is played on until it enters the window or ends, once by greedy play and once by each
rollout teacher: Q(a) = r_a + mean over K rollouts of [L greedy moves' rewards + V(last afterstate)], overriding greedy
only above z standard errors (rollout.py's teacher, the one the 16384 finisher learns from). The game's spawns come
from the same seeded stream for every player, so each pairs with greedy until their moves differ.

usage: middle.py BASE POSITIONS.csv BOARDS L:K:Z10 ...   (Z10 = z x 10; greedy is always played)"""
import csv, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.arrival import chain_reach
from deep_2048.agents.ntuple.search import tile_sum
from deep_2048.game import bitboard as bb
sys.path.insert(0, os.path.dirname(__file__))
from rollout import greedy, rollout

TOP, MARGIN = 14, 64


@njit(nogil=True)
def play(w, lay, start, length, k, z, top, low, rng, rrng):
    """(entered the window, decisions, decisions where the move differed from greedy, the longest the chain ran)."""
    board = np.uint64(start)
    decisions = differs = 0
    reach = chain_reach(board)
    while True:
        g, _, _ = greedy(w, lay, board)
        if g < 0:
            return 0, decisions, differs, reach
        best = g
        if k > 0:
            u = rrng.random((k, length, 2))
            vals = np.full((4, k), np.nan)
            for a in range(4):
                after, r = bb.move(board, a)
                if after == board:
                    continue
                for j in range(k):
                    vals[a, j] = r + rollout(w, lay, after, board, u[j], length, top)
            margin = 0.0
            for a in range(4):
                if a == g or np.isnan(vals[a, 0]):
                    continue
                d = vals[a] - vals[g]
                m, sd = d.mean(), d.std()
                if m > margin and m > z * sd / np.sqrt(k):
                    best, margin = a, m
        decisions += 1
        differs += best != g
        board, _ = bb.move(board, best)
        board = bb.spawn_tile_seeded(board, rng)
        reach = max(reach, chain_reach(board))
        if bb.max_exponent(board) > top or tile_sum(board) >= low:
            return 1, decisions, differs, reach


if __name__ == "__main__":
    base, positions, n_boards = sys.argv[1], sys.argv[2], int(sys.argv[3])
    configs = [(0, 0, 0)] + [tuple(map(int, c.split(":"))) for c in sys.argv[4:]]
    net, _ = NTupleNetwork.load(base)
    w, lay = net.weights, net.layout
    rows = list(csv.DictReader(open(positions)))[:n_boards]
    boards, seeds = [np.uint64(int(r["board"], 16)) for r in rows], [int(r["seed"]) for r in rows]
    pool = ThreadPoolExecutor(os.cpu_count())
    se = lambda v: v.std(ddof=1) / len(v) ** .5
    low = (1 << (TOP + 1)) - MARGIN
    print(f"{base}: {len(boards):,} arrival boards from {positions}, played on to within {MARGIN} of {1 << (TOP + 1):,}\n", flush=True)
    print("| Player | Enters the window | vs greedy (± 1 se) | Chain ran to 1024 | 512 | 256 | 128 | Moves differing from greedy | Time |\n|---|---|---|---|---|---|---|---|---|", flush=True)
    ref = None
    for length, k, z10 in configs:
        t = time.perf_counter()
        out = np.array(list(pool.map(lambda i: play(w, lay, boards[i], length, k, z10 / 10, TOP, low, np.random.default_rng([seeds[i], 11]),
                                                     np.random.default_rng([seeds[i], 12])), range(len(boards)))), float)
        name = "greedy" if k == 0 else f"L{length}-K{k}-z{z10 / 10:g}"
        np.save(f"{os.path.dirname(__file__)}/games/middle-{os.path.basename(os.path.dirname(base))}-{name}-{len(boards)}.npy", out)
        made = out[:, 0]
        ref = made if ref is None else ref
        d = made - ref
        steps = " | ".join(f"{(out[:, 3] >= r).mean():.1%}" for r in (5, 6, 7, 8))
        print(f"| {name} | {made.mean():.1%} | {'—' if k == 0 else f'{100 * d.mean():+.1f} ± {100 * se(d):.1f}'} | {steps} | {out[:, 2].sum() / out[:, 1].sum():.1%} of {out[:, 1].mean():.0f} | {time.perf_counter() - t:.0f} s |", flush=True)
