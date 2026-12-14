"""Stream B, B2: seeded whole games by the two-network player, with every milestone recorded.
    uv run python experiments/streamb/whole.py EARLY.npz LATE.npz NAME GAMES
EARLY searches (plain full-width search, as two_nets.py and dual.py) until the board holds a 16384, LATE after it with
BOUNDARY=1 and the halved root after a 32768 (core.py). EARLY = LATE gives the single-network player. Same seeds and
dealing as dual.py (seed i is np.random.default_rng(i); a board is dealt and thrown away first), so with EARLY = Main
the games are dual.py's game for game (checked against saved games with CHECK=file.npy). START (default 0), DEPTH
(default 3), THREADS (default 8). FROM=a two_nets.py prefix file carries its saved games on from the handover instead
of replaying EARLY's part (the scores at the first 8192 are then not known: NaN).
Saved as experiments/streamb/games/NAME-dDEPTH-GAMES-fromSTART.npz: per game the final score, largest tile, moves, and
at the first 8192, first 16384 (the handover), first board with 16384+8192+4096 (the last quarter), first 32768 and the
first second 16384 after it: the move, score and board (0 if never)."""
import os, pickle, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.search import has_two_top_tiles, new_transpositions
from deep_2048.game import bitboard as bb
from experiments.streamb.core import argmax, player_values

MILESTONES = ("8192", "16384", "q4", "32768", "second16384")


@njit
def _second_16384(board):
    if bb.max_exponent(board) < 15:
        return False
    for i in range(16):
        if bb.get_cell(board, i) == 14:
            return True
    return False


@njit(nogil=True)
def game(w0, l0, w, l, board, score, moves, depth, rng, mark_move, mark_score, mark_board):
    """Plays on; fills the milestone arrays the first time each is reached (index as MILESTONES)."""
    early, late = new_transpositions(), new_transpositions()
    if board == 0:
        bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
        board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    while True:
        top = bb.max_exponent(board)
        flags = (top >= 13, top >= 14, top == 14 and bb.largest_gap(board) < 12, top >= 15, _second_16384(board))
        for k in range(5):
            if flags[k] and mark_move[k] < 0:
                mark_move[k], mark_score[k], mark_board[k] = moves, score, board
        values = player_values(w0, l0, w, l, board, depth, early, late)
        best = argmax(values)
        if best < 0:
            return score, 1 << bb.max_exponent(board), board, moves
        board, reward = bb.move(board, best)
        score += reward
        board = bb.spawn_tile_seeded(board, rng)
        moves += 1
        if has_two_top_tiles(board):
            return score, 1 << (bb.MAX_EXPONENT + 1), board, moves


if __name__ == "__main__":
    early_path, late_path, name, games = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    start, depth, threads = int(os.environ.get("START", 0)), int(os.environ.get("DEPTH", 3)), int(os.environ.get("THREADS", 8))
    if 200000 <= start + games and start < 210000:
        raise SystemExit("seeds 200,000 to 209,999 are the untouched final evaluation seeds")
    e, l = NTupleNetwork.load(early_path)[0], NTupleNetwork.load(late_path)[0]
    prefix = pickle.load(open(os.environ["FROM"], "rb"))["games"] if "FROM" in os.environ else None

    def play(seed):
        rng = np.random.default_rng(seed)
        mm, ms, mb = np.full(5, -1, np.int64), np.full(5, np.nan), np.zeros(5, np.uint64)
        board, score = np.uint64(0), 0
        if prefix is not None:
            score, tile, b, last, state = prefix[seed]
            if b == 0:
                return seed, score, tile, last, -1, mm, ms, mb
            rng.bit_generator.state = state
            board = np.uint64(b)
            mm[0] = 0  # reached, score unknown
        s, t, last, moves = game(e.weights, e.layout, l.weights, l.layout, board, score, 0, depth, rng, mm, ms, mb)
        return seed, s, t, last, moves, mm, ms, mb

    began, told, out = time.perf_counter(), time.perf_counter(), []
    with ThreadPoolExecutor(threads) as pool:
        for g in pool.map(play, range(start, start + games)):
            out.append(g)
            if time.perf_counter() - told > 300:
                told = time.perf_counter()
                x = np.array([o[1] for o in out], float)
                print(f"  {len(out):,} of {games:,} in {told - began:,.0f} s: avg {x.mean():,.0f} ± {x.std(ddof=1) / len(x) ** .5:,.0f}", flush=True)
    os.makedirs("experiments/streamb/games", exist_ok=True)
    path = f"experiments/streamb/games/{name}-d{depth}-{games}-from{start}.npz"
    score = np.array([o[1] for o in out], float)
    tile = np.array([o[2] for o in out], float)
    np.savez(path, seeds=np.array([o[0] for o in out]), score=score, tile=tile, last=np.array([o[3] for o in out], np.uint64),
             moves=np.array([o[4] for o in out]), mark_move=np.array([o[5] for o in out]), mark_score=np.array([o[6] for o in out]),
             mark_board=np.array([o[7] for o in out]), milestones=np.array(MILESTONES), early=early_path, late=late_path, depth=depth,
             prefix=os.environ.get("FROM", ""))
    r16 = tile >= 16384
    print(f"{path}: {games:,} games in {time.perf_counter() - began:,.0f} s, avg {score.mean():,.0f} ± {score.std(ddof=1) / games ** .5:,.0f}, "
          f">=16384 {r16.mean():.1%}, >=32768 {(tile >= 32768).mean():.1%}, 16384->32768 {(tile >= 32768).sum() / max(r16.sum(), 1):.1%}")
    if "CHECK" in os.environ:
        saved = np.load(os.environ["CHECK"])[start - int(os.environ.get("CHECK_FROM", 0)):][:games]
        print(f"CHECK against {os.environ['CHECK']}: {int((saved[:, 0] == score).sum())} of {games} scores identical")
