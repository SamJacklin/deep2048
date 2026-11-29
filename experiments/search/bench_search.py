"""Time one move of expectimax at each depth on boards spread through a greedy game. Run from the repository root:
    uv run python bench_search.py CHECKPOINT MAX_DEPTH [CUTOFF]
Prints ms a move (one thread) by depth, and the hours 1,000 games would take on 8 threads at 20,000 moves a game."""
import sys, time
import numpy as np
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import with_repeated_halving
from deep_2048.agents.ntuple.search import action_values
from deep_2048.game import bitboard as bb

path, max_depth = sys.argv[1], int(sys.argv[2])
cutoff = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
net = NTupleNetwork.load(path)[0]
w, lay = net.weights, with_repeated_halving(net.layout)
rng = np.random.default_rng(0)
board = np.uint64(bb.spawn_tile_seeded(np.uint64(bb.spawn_tile_seeded(np.uint64(0), rng)), rng))
boards, moves = [], 0
while True:  # one greedy game, a board kept every 300 moves
    v = action_values(w, lay, board, 1)
    if np.isnan(v).all():
        break
    if moves % 300 == 0:
        boards.append(board)
    board = np.uint64(bb.spawn_tile_seeded(np.uint64(bb.move(board, int(np.nanargmax(v)))[0]), rng))
    moves += 1
print(f"{moves:,} moves in the greedy game, {len(boards)} boards timed, cutoff {cutoff:g}", flush=True)
for depth in range(2, max_depth + 1):
    action_values(w, lay, boards[0], depth, cutoff)  # compile
    sample = boards if depth <= 4 else boards[:: max(1, len(boards) // (12 if depth == 5 else 5))]
    t = time.perf_counter()
    for b in sample:
        action_values(w, lay, b, depth, cutoff)
    ms = 1000 * (time.perf_counter() - t) / len(sample)
    print(f"depth {depth}: {ms:,.2f} ms a move over {len(sample)} boards -> 1,000 games of 20,000 moves on 8 threads: {ms * 20_000 * 1000 / 8 / 3.6e6:,.1f} h", flush=True)
