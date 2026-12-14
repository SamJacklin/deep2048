"""Stream B, B5: a three-network majority vote in the last quarter, on the quarter benchmark's arrivals.
    uv run python experiments/streamb/vote.py ARRIVALS.pkl NAME A.npz [B.npz C.npz]
Hypothesis (from B4's last-quarter extension, seed 42 the reference): at last-quarter positions where seeds 43 and 44
choose another move than seed 42, that move played out at depth 3 did better (+8,215 ± 3,468 and +5,933 ± 3,693 a
disagreement), while seed 43 or 44 playing the whole last quarter is not better (B0). Changing only the moves where
the other two agree against A (A's move otherwise) converts more of the last quarter than A alone.
From each arrival (the first 16384+8192+4096) the player carries on to its first 32768 or the end, as dual.py with
BETA=0 BOUNDARY=1 TO32=1 (core.late_values, each network with a transposition table of its own; DEPTH default 3).
Without B and C it is A alone and must reproduce dual.py's saved game file for A (CHECK=file.npy). START is the
arrivals' first seed (read from the file's keys). THREADS (default 8). Saved in experiments/paired-games/games/ as
NAME-d3-GAMES-fromSTART.npy (score, tile; quarter.py's format), -boards.npy (zeros) and -overturned.npy (moves where
the vote overturned A)."""
import os, pickle, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.search import has_two_top_tiles, new_transpositions
from deep_2048.game import bitboard as bb
from experiments.streamb.core import argmax, late_values


@njit(nogil=True)
def play(wa, la, wb, lb, wc, lc, vote, board, score, depth, rng):
    ta, tb, tc = new_transpositions(), new_transpositions(), new_transpositions()
    overturned = 0
    while True:
        best = argmax(late_values(wa, la, board, depth, ta))
        if best < 0:
            return score, board, overturned
        if vote:
            b = argmax(late_values(wb, lb, board, depth, tb))
            c = argmax(late_values(wc, lc, board, depth, tc))
            if b == c and b != best:
                best = b
                overturned += 1
        board, reward = bb.move(board, best)
        score += reward
        board = bb.spawn_tile_seeded(board, rng)
        if has_two_top_tiles(board) or bb.max_exponent(board) >= 15:
            return score, board, overturned


if __name__ == "__main__":
    arrivals_path, name = sys.argv[1], sys.argv[2]
    nets = [NTupleNetwork.load(p)[0] for p in sys.argv[3:]]
    vote = len(nets) == 3
    a, b, c = (nets + [nets[0], nets[0]])[:3]
    depth, threads = int(os.environ.get("DEPTH", 3)), int(os.environ.get("THREADS", 8))
    games = pickle.load(open(arrivals_path, "rb"))["games"]
    seeds = sorted(games)
    if any(200000 <= s < 210000 for s in seeds):
        raise SystemExit("seeds 200,000 to 209,999 are the untouched final evaluation seeds")

    def one(seed):
        score, tile, board, last, state = games[seed]
        if board == 0:
            return score, tile, 0
        rng = np.random.default_rng(seed)
        rng.bit_generator.state = state
        s, last, n = play(a.weights, a.layout, b.weights, b.layout, c.weights, c.layout, vote, np.uint64(board), score, depth, rng)
        return s, 1 << bb.max_exponent(np.uint64(last)), n

    began, out, told = time.perf_counter(), [], time.perf_counter()
    with ThreadPoolExecutor(threads) as pool:
        for r in pool.map(one, seeds):
            out.append(r)
            if time.perf_counter() - told > 600:
                told = time.perf_counter()
                print(f"  {len(out):,} of {len(seeds):,} in {told - began:,.0f} s", flush=True)
    x = np.array([r[:2] for r in out], float)
    path = f"experiments/paired-games/games/{name}-d{depth}-{len(seeds)}-from{seeds[0]}"
    np.save(path + ".npy", x)
    np.save(path + "-boards.npy", np.zeros((len(seeds), 2), np.uint64))
    np.save(path + "-overturned.npy", np.array([r[2] for r in out]))
    arrived = np.array([games[s][2] != 0 for s in seeds])
    print(f"{path}.npy: {arrived.sum():,} arrivals in {time.perf_counter() - began:,.0f} s; makes the 32768 {(x[arrived, 1] >= 32768).mean():.1%}; "
          f"moves overturned {np.sum([r[2] for r in out]):,}")
    if "CHECK" in os.environ:
        saved = np.load(os.environ["CHECK"])
        print(f"CHECK against {os.environ['CHECK']}: {int((saved[arrived, 0] == x[arrived, 0]).sum())} of {arrived.sum()} scores identical")
