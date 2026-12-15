"""Stream H4 diagnostic (not a player change): a network alone from a benchmark's arrivals to its first 32768, as
vote.py, with the search's horizon reading varied. BOUNDARY=1 is the champion's reading (an afterstate at the horizon
holding a 32768 is valued halved above its largest missing tile while the real board's top tile is the 16384);
BOUNDARY=0 values it as it is. DEPTH (default 3). Same arrivals, tiles and seeds as vote.py.
    BOUNDARY=0 uv run python experiments/stream-h-split256/searchvar.py ARRIVALS.pkl NAME NET.npz"""
import os, pickle, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.search import has_two_top_tiles, new_transpositions
from deep_2048.game import bitboard as bb
from experiments.streamb.core import _afterstate, argmax


@njit(nogil=True)
def values(w, l, board, depth, table, use_boundary):
    boundary = use_boundary and bb.max_exponent(board) == 14
    table.current[0] += 1
    v = np.full(bb.NUM_ACTIONS, np.nan)
    for a in range(bb.NUM_ACTIONS):
        after, r = bb.move(board, a)
        if after != board:
            v[a] = r + _afterstate(w, l, boundary, after, board, depth - 1, table)
    return v


@njit(nogil=True)
def play(w, l, board, score, depth, rng, use_boundary):
    t = new_transpositions()
    while True:
        best = argmax(values(w, l, board, depth, t, use_boundary))
        if best < 0:
            return score, board
        board, reward = bb.move(board, best)
        score += reward
        board = bb.spawn_tile_seeded(board, rng)
        if has_two_top_tiles(board) or bb.max_exponent(board) >= 15:
            return score, board


if __name__ == "__main__":
    arr, name, path = sys.argv[1:4]
    net = NTupleNetwork.load(path)[0]
    depth, use_b = int(os.environ.get("DEPTH", 3)), os.environ.get("BOUNDARY", "1") == "1"
    games = pickle.load(open(arr, "rb"))["games"]
    seeds = sorted(games)
    if any(200000 <= s < 210000 for s in seeds):
        raise SystemExit("seeds 200,000 to 209,999 are the untouched final evaluation seeds")

    def one(seed):
        score, tile, board, last, state = games[seed]
        if board == 0:
            return -1, 0
        rng = np.random.default_rng(seed)
        rng.bit_generator.state = state
        s, b = play(net.weights, net.layout, np.uint64(board), score, depth, rng, use_b)
        return s, int(1 << bb.max_exponent(np.uint64(b)))

    t0 = time.perf_counter()
    with ThreadPoolExecutor(int(os.environ.get("THREADS", 8))) as pool:
        out = np.array(list(pool.map(one, seeds)))
    ok = out[:, 0] >= 0
    os.makedirs("experiments/stream-h-split256/searchvar", exist_ok=True)
    np.save(f"experiments/stream-h-split256/searchvar/{name}.npy", out)
    print(f"{name}: depth {depth}, BOUNDARY={int(use_b)}: {ok.sum():,} arrivals in {time.perf_counter() - t0:,.0f} s; makes the 32768 {(out[ok, 1] >= 32768).mean():.1%}")
