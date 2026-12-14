"""A3.2's check of player.py's REAL search: on every board after the 32768 in some reference games, and on the roots of
a3_fills.py, the values decide() gives with REAL, REAL + FRESH and REAL + FRESH + REAL_REWARDS against shadow.py's
search of the real tree with no table and no test of whether the trees can part. From the repository root:
    uv run python experiments/audit/a3_check.py [GAMES]      default 10 (seeds 100 on, not the games of a3_fills.py)"""
import sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, ".")
from experiments.audit import player, shadow
from experiments.audit.roots import load
from deep_2048.agents.ntuple.search import new_transpositions
from deep_2048.game import bitboard as bb

FLAGS = (player.REAL, player.REAL | player.FRESH, player.REAL | player.FRESH | player.REAL_REWARDS)

if __name__ == "__main__":
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    e, a = load()
    began = time.perf_counter()

    def play(seed):
        trace, stages = np.zeros(80_000, np.uint64), np.zeros(80_000, np.int64)
        n = player.game(e.weights, e.layout, a.weights, a.layout, 0, 3, False, np.uint64(0), 0, np.random.default_rng(seed), trace, stages)[4]
        return trace[:n][stages[:n] == 3]

    with ThreadPoolExecutor() as pool:
        boards = np.concatenate(list(pool.map(play, range(100, 100 + games))))
    boards = boards[[not bb.is_game_over(b) for b in boards]]
    fills = np.load("experiments/audit/data/a3_fills.npz")["boards"]
    print(f"{len(boards):,} boards after the 32768 in {games} reference games (seeds 100 on) in {time.perf_counter() - began:,.0f} s, and the {len(fills):,} roots of a3_fills.py", flush=True)
    shadow.real_values(a.weights, a.layout, 0, fills[0], 3)
    player.could_part(fills[0])
    for flags in (0,) + FLAGS:
        player.decide(e.weights, e.layout, a.weights, a.layout, flags, 3, fills[0], new_transpositions())

    def check(chunk):
        table = new_transpositions()
        gated = worst = 0
        wrong, moves = np.zeros(3, np.int64), np.zeros(3, np.int64)
        for board in chunk:
            if bb.largest_gap(board) == 0:
                continue
            gated += player.could_part(board)
            reference = player.decide(e.weights, e.layout, a.weights, a.layout, 0, 3, board, table)
            for k, flags in enumerate(FLAGS):
                mine = player.decide(e.weights, e.layout, a.weights, a.layout, flags, 3, board, table)
                theirs = shadow.real_values(a.weights, a.layout, k, board, 3)
                wrong[k] += not np.array_equal(mine, theirs, equal_nan=True)
                moves[k] += np.nanargmax(theirs) != np.nanargmax(reference)
        return len(chunk), gated, wrong, moves

    for name, sample in (("every board after the 32768", boards), ("a3_fills.py's roots", fills)):
        began = time.perf_counter()
        with ThreadPoolExecutor() as pool:
            done = list(pool.map(check, np.array_split(sample, 200)))
        n, gated = sum(d[0] for d in done), sum(d[1] for d in done)
        wrong, moves = sum(d[2] for d in done), sum(d[3] for d in done)
        print(f"{name}: {n:,} roots in {time.perf_counter() - began:,.0f} s, {gated:,} ({gated / n:.2%}) searched by the real tree")
        for k, label in enumerate(("REAL (B)", "REAL + FRESH (C)", "REAL + FRESH + REAL_REWARDS (D)")):
            print(f"  {label}: values unlike the search with no table and no test at {wrong[k]:,} roots; best move unlike the reference's at {moves[k]:,} ({moves[k] / n:.3%})")
