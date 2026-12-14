"""Stream B8.1-B8.2: sparse overrides of seed 42 by the seed 43/44 agreement, from a benchmark's arrivals to the first 32768.
    uv run python experiments/stream-b8/sparse.py ARRIVALS.pkl NAME A.npz B.npz C.npz POLICY [POLICY ...]
POLICY is one of
  ref      always A's depth 3 move (must reproduce the benchmark's saved reference games: CHECK=file.npy)
  once     B8-A: at each eligible disagreement accept the alternative with probability P (default 0.05); after the first
           accepted override A plays alone for the rest of the game (zero or one override)
  sparse   B8-B: at each eligible disagreement accept with probability P independently, no cap
  all      the unrestricted vote (every eligible disagreement overridden): the negative control, here on this benchmark
Eligible disagreement: B and C choose the same depth 3 move and it differs from A's (legal on the real board, since
late_values returns NaN for illegal moves). The search is core.late_values, unchanged (DEPTH 3, each network its own
transposition table). The accept/reject draw comes from a generator of its own, seeded [source seed, ISEED (default
20261215)], drawn only at eligible disagreements; the environment's tile generator is never touched by it. Every policy
starts every arrival from the same tile-generator state. A player stops at its first 32768 (or two top tiles) or death.
Saved per policy as experiments/stream-b8/games/NAME-POLICY.npz: seeds, score, tile, moves, eligible (eligible
disagreements met), overrides, and for every override (up to 64 a game) its move index from the arrival, the real
board's stage and whether a real 512 was on the board. THREADS (default 16)."""
import hashlib, os, pickle, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.search import has_two_top_tiles, new_transpositions
from deep_2048.game import bitboard as bb
from experiments.streamb.core import argmax, late_values

MAXLOG = 64
POLICIES = {"ref": 0, "once": 1, "sparse": 2, "all": 3}


@njit
def has_512(board):
    for i in range(16):
        if bb.get_cell(board, i) == 9:
            return True
    return False


@njit(nogil=True)
def play(wa, la, wb, lb, wc, lc, mode, p, board, score, depth, rng, pick):
    ta, tb, tc = new_transpositions(), new_transpositions(), new_transpositions()
    moves, eligible, overrides = 0, 0, 0
    log = np.zeros((MAXLOG, 3), np.int64)  # move index, gap exponent, real 512 present
    while True:
        best = argmax(late_values(wa, la, board, depth, ta))
        if best < 0:
            return score, board, moves, eligible, overrides, log
        if mode > 0 and not (mode == 1 and overrides > 0):
            b = argmax(late_values(wb, lb, board, depth, tb))
            c = argmax(late_values(wc, lc, board, depth, tc))
            if b == c and b != best and b >= 0:
                eligible += 1
                if mode == 3 or pick.random() < p:
                    if overrides < MAXLOG:
                        log[overrides, 0], log[overrides, 1], log[overrides, 2] = moves, bb.largest_gap(board), has_512(board)
                    overrides += 1
                    best = b
        board, reward = bb.move(board, best)
        score += reward
        board = bb.spawn_tile_seeded(board, rng)
        moves += 1
        if has_two_top_tiles(board) or bb.max_exponent(board) >= 15:
            return score, board, moves, eligible, overrides, log


if __name__ == "__main__":
    arrivals_path, name, pa, pb, pc = sys.argv[1:6]
    policies = sys.argv[6:]
    a, b, c = (NTupleNetwork.load(x)[0] for x in (pa, pb, pc))
    depth, threads, p = int(os.environ.get("DEPTH", 3)), int(os.environ.get("THREADS", 16)), float(os.environ.get("P", 0.05))
    iseed = int(os.environ.get("ISEED", 20261215))
    games = pickle.load(open(arrivals_path, "rb"))["games"]
    seeds = sorted(games)[:int(os.environ.get("LIMIT", 10**9))]
    if any(200000 <= s < 210000 for s in seeds):
        raise SystemExit("seeds 200,000 to 209,999 are the untouched final evaluation seeds")
    os.makedirs("experiments/stream-b8/games", exist_ok=True)
    for pol in policies:
        mode = POLICIES[pol]

        def one(seed):
            score, tile, board, last, state = games[seed]
            if board == 0:
                return score, tile, 0, 0, 0, np.zeros((MAXLOG, 3), np.int64)
            rng = np.random.default_rng(seed)
            rng.bit_generator.state = state
            pick = np.random.default_rng([seed, iseed])
            s, last, m, e, o, log = play(a.weights, a.layout, b.weights, b.layout, c.weights, c.layout, mode, p,
                                         np.uint64(board), score, depth, rng, pick)
            return s, 1 << bb.max_exponent(np.uint64(last)), m, e, o, log

        began, cpu0, out = time.perf_counter(), time.process_time(), []
        with ThreadPoolExecutor(threads) as pool:
            for r in pool.map(one, seeds):
                out.append(r)
        wall, cpu = time.perf_counter() - began, time.process_time() - cpu0
        arrived = np.array([games[s][2] != 0 for s in seeds])
        x = np.array([r[:5] for r in out], float)
        path = f"experiments/stream-b8/games/{name}-{pol}.npz"
        np.savez(path, seeds=np.array(seeds), arrived=arrived, score=x[:, 0], tile=x[:, 1], moves=x[:, 2], eligible=x[:, 3],
                 overrides=x[:, 4], log=np.array([r[5] for r in out]), p=p if mode in (1, 2) else (1.0 if mode == 3 else 0.0),
                 mode=pol, iseed=iseed, depth=depth, arrivals=arrivals_path, nets=np.array([pa, pb, pc]),
                 sha256=np.array([hashlib.file_digest(open(q, "rb"), "sha256").hexdigest() for q in (pa, pb, pc)]),
                 wall=wall, cpu=cpu)
        print(f"{path}: {arrived.sum():,} arrivals in {wall:,.0f} s wall, {cpu:,.0f} s CPU; makes the 32768 "
              f"{(x[arrived, 1] >= 32768).mean():.1%}; mean score {x[arrived, 0].mean():,.0f}; eligible a game "
              f"{x[arrived, 3].mean():.1f}; overrides a game {x[arrived, 4].mean():.2f}; games with one {np.mean(x[arrived, 4] > 0):.1%}", flush=True)
        if pol == "ref" and "CHECK" in os.environ:
            saved = np.load(os.environ["CHECK"])
            print(f"  CHECK against {os.environ['CHECK']}: {int((saved[:len(seeds)][arrived, 0] == x[arrived, 0]).sum())} of {arrived.sum()} scores identical", flush=True)
