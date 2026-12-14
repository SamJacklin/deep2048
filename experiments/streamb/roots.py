"""Stream B, B4.1: roots from the depth 3 player's own games, valued at depth 3 by several LATE networks.
    uv run python experiments/streamb/roots.py OUT.npz REF.npz NET.npz [NET.npz ...]
The player (Main to the first 16384, REF after it, BOUNDARY=1, halved root after a 32768, full-width depth 3) plays on
from the cached handovers of prefix-main-d3-4000-from0.pkl (development seeds; START, GAMES in the environment, default
0 and 200), exactly as the saved whole games. Along each game every board from the first 16384 on is a root with a
stage-dependent probability, drawn from a generator of its own so the game's tiles are untouched. At each root every
network in NET (REF should be among them) values every legal move as the player would (core.late_values, DEPTH,
default 3). Stages (of the real board):
  0  first three quarters after the 16384 (16384 on the board, not all of 8192 and 4096)
  1  last quarter before the first 32768 (16384, 8192 and 4096, no 32768)
  2  early after the 32768 (tiles other than the 32768 sum to under 8192)
  3  later after the 32768
RATES (default 0.0008,0.0025,0.0012,0.0008) are the per-move probabilities by stage; the saved `rate` column lets the
strata be reweighted to the moves they stand for. THREADS (default 8)."""
import hashlib, os, pickle, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.search import has_two_top_tiles, new_transpositions
from deep_2048.game import bitboard as bb
from experiments.streamb.core import argmax, late_values, player_values

MAXROWS = 256


@njit
def stage_of(board):
    top = bb.max_exponent(board)
    if top < 14:
        return -1
    if top == 14:
        return 1 if bb.largest_gap(board) < 12 else 0
    rest = 0
    for i in range(16):
        e = bb.get_cell(board, i)
        if e and e != 15:
            rest += 1 << e
    return 2 if rest < 8192 else 3


@njit(nogil=True)
def game(w0, l0, w, l, nets_w, nets_l, nnets, board, score, depth, rates, rng, pick):
    """Plays the game on; returns (final score, last board, n roots, roots' boards, roots' rows, values)."""
    early, late, table = new_transpositions(), new_transpositions(), new_transpositions()
    boards = np.zeros(MAXROWS, np.uint64)
    rows = np.zeros((MAXROWS, 4))  # move index, stage, score, rate
    values = np.full((MAXROWS, nnets, 4), np.nan)
    n, moves = 0, 0
    while True:
        s = stage_of(board)
        if s >= 0 and n < MAXROWS and pick.random() < rates[s]:
            boards[n] = board
            rows[n, 0], rows[n, 1], rows[n, 2], rows[n, 3] = moves, s, score, rates[s]
            for k in range(nnets):
                values[n, k] = late_values(nets_w[k], nets_l[k], board, depth, table)
            n += 1
        v = player_values(w0, l0, w, l, board, depth, early, late)
        best = argmax(v)
        if best < 0:
            break
        board, reward = bb.move(board, best)
        score += reward
        board = bb.spawn_tile_seeded(board, rng)
        moves += 1
        if has_two_top_tiles(board):
            break
    return score, board, n, boards, rows, values


if __name__ == "__main__":
    out, ref_path, net_paths = sys.argv[1], sys.argv[2], sys.argv[3:]
    start, games = int(os.environ.get("START", 0)), int(os.environ.get("GAMES", 200))
    depth, threads = int(os.environ.get("DEPTH", 3)), int(os.environ.get("THREADS", 8))
    rates = np.array([float(r) for r in os.environ.get("RATES", "0.0008,0.0025,0.0012,0.0008").split(",")])
    G = "experiments/paired-games/games/"
    prefix_path = G + "prefix-main-d3-4000-from0.pkl"
    prefix = pickle.load(open(prefix_path, "rb"))["games"]
    main = NTupleNetwork.load("checkpoints/ntuple/small-three-nolate/latest.npz")[0]
    ref = NTupleNetwork.load(ref_path)[0]
    nets = [NTupleNetwork.load(p)[0] for p in net_paths]
    from numba.typed import List
    nets_w, nets_l = List([n.weights for n in nets]), List([n.layout for n in nets])

    def play(seed):
        score, tile, board, last, state = prefix[seed]
        if board == 0:
            return seed, score, last, 0, None, None, None
        rng = np.random.default_rng(seed)
        rng.bit_generator.state = state
        pick = np.random.default_rng([seed, 20261214])
        s, b, n, boards, rows, values = game(main.weights, main.layout, ref.weights, ref.layout, nets_w, nets_l, len(nets),
                                             np.uint64(board), score, depth, rates, rng, pick)
        return seed, s, b, n, boards[:n], rows[:n], values[:n]

    began = time.perf_counter()
    finals, B, R, V, S = {}, [], [], [], []
    with ThreadPoolExecutor(threads) as pool:
        for k, (seed, s, b, n, boards, rows, values) in enumerate(pool.map(play, range(start, start + games))):
            finals[seed] = (s, int(b))
            if n:
                B.append(boards); R.append(rows); V.append(values); S.append(np.full(n, seed))
            if (k + 1) % 25 == 0:
                print(f"  {k + 1} games, {sum(len(x) for x in B):,} roots, {time.perf_counter() - began:,.0f} s", flush=True)
    boards, rows, values, seeds = np.concatenate(B), np.concatenate(R), np.concatenate(V), np.concatenate(S)
    np.savez(out, boards=boards, rows=rows, values=values, seeds=seeds, nets=np.array(net_paths), ref=ref_path,
             final_seeds=np.array(sorted(finals)), final_scores=np.array([finals[s][0] for s in sorted(finals)]),
             depth=depth, rates=rates, prefix=prefix_path,
             sha256=np.array([hashlib.file_digest(open(p, "rb"), "sha256").hexdigest() for p in net_paths]))
    st = rows[:, 1].astype(int)
    print(f"{out}: {len(boards):,} roots from {games} games in {time.perf_counter() - began:,.0f} s; by stage {np.bincount(st, minlength=4)}; "
          f"mean final score {np.mean([f[0] for f in finals.values()]):,.0f}")
    best = np.nanargmax(np.where(np.isnan(values), -np.inf, values), axis=2)
    for k in range(1, len(nets)):
        print(f"  {net_paths[k]} agrees with {net_paths[0]} at " + ", ".join(f"stage {s}: {np.mean(best[st == s, k] == best[st == s, 0]):.1%}" for s in range(4) if (st == s).any()))
