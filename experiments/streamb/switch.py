"""Stream B, B5: the part of the game after the first 32768 with a second network switched in while the board is in
B4's stage 2 (the tiles other than the 32768 sum to under 8192), the first network everywhere else.
    uv run python experiments/streamb/switch.py A.npz [B.npz] NAME
Hypothesis (from B4, seed 42 the reference): seed 43's depth 3 move is better than seed 42's where they differ just
after the 32768 (+7,150 ± 2,547 greedy, +10,515 ± 6,937 depth 3), so a player using seed 43 there and seed 42
elsewhere adds more after the 32768 than seed 42 alone. Without B the arm is A alone (and must reproduce dual.py's
saved games for A, game for game: CHECK=file.npy).
Boards and tiles: the 2,313 boards of post32-q4-split512-beta0-boundary-to32-d3-4000.pkl, each with its own stream, as
post32.py; the search is the player's (core.late_values: halved root, full width, DEPTH default 3), each network with a
transposition table of its own. THREADS (default 8). Saved as experiments/paired-games/games/post32-NAME-d3-4000.npy
(score, tile per game, post32.py's format) with -boards.npy (unused, 0) and -stage2.npy (moves played by B)."""
import os, pickle, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.search import has_two_top_tiles, new_transpositions
from deep_2048.game import bitboard as bb
from experiments.streamb.core import argmax, late_values
from experiments.streamb.roots import stage_of


@njit(nogil=True)
def play(wa, la, wb, lb, switch, board, score, depth, rng):
    ta, tb = new_transpositions(), new_transpositions()
    by_b = 0
    while True:
        if switch and stage_of(board) == 2:
            values = late_values(wb, lb, board, depth, tb)
            by_b += 1
        else:
            values = late_values(wa, la, board, depth, ta)
        best = argmax(values)
        if best < 0:
            return score, board, by_b
        board, reward = bb.move(board, best)
        score += reward
        board = bb.spawn_tile_seeded(board, rng)
        if has_two_top_tiles(board):
            return score, board, by_b


if __name__ == "__main__":
    name = sys.argv[-1]
    a = NTupleNetwork.load(sys.argv[1])[0]
    b = NTupleNetwork.load(sys.argv[2])[0] if len(sys.argv) == 4 else a
    switch = len(sys.argv) == 4
    depth, threads = int(os.environ.get("DEPTH", 3)), int(os.environ.get("THREADS", 8))
    G = "experiments/paired-games/games/"
    games = pickle.load(open(G + "post32-q4-split512-beta0-boundary-to32-d3-4000.pkl", "rb"))["games"]

    def one(i):
        score, tile, board, last, state = games[i]
        if board == 0:
            return score, tile, 0
        rng = np.random.default_rng(i)
        rng.bit_generator.state = state
        s, last, n = play(a.weights, a.layout, b.weights, b.layout, switch, np.uint64(board), score, depth, rng)
        return s, 1 << bb.max_exponent(np.uint64(last)), n

    began, out, told = time.perf_counter(), [], time.perf_counter()
    with ThreadPoolExecutor(threads) as pool:
        for r in pool.map(one, range(len(games))):
            out.append(r)
            if time.perf_counter() - told > 600:
                told = time.perf_counter()
                print(f"  {len(out):,} of {len(games):,} in {told - began:,.0f} s", flush=True)
    x = np.array([r[:2] for r in out], float)
    path = f"{G}post32-{name}-d{depth}-{len(games)}"
    np.save(path + ".npy", x)
    np.save(path + "-boards.npy", np.zeros((len(games), 2), np.uint64))
    np.save(path + "-stage2.npy", np.array([r[2] for r in out]))
    made = np.array([g[2] != 0 for g in games.values()])
    print(f"{path}.npy: {len(games):,} games ({made.sum():,} from a 32768) in {time.perf_counter() - began:,.0f} s; "
          f"avg {x[:, 0].mean():,.0f}; moves by B {np.sum([r[2] for r in out]):,}")
    if "CHECK" in os.environ:
        saved = np.load(os.environ["CHECK"])
        print(f"CHECK against {os.environ['CHECK']}: {int((saved[made, 0] == x[made, 0]).sum())} of {made.sum()} scores identical")
