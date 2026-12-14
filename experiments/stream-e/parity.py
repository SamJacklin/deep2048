"""Stream E, E2: a network with a second copy of its tuple tables values every board exactly as the network it was
copied from, in every reading the players use. Compares the two on genuine boards (e1.py's sample of the network's own
greedy games, Stream D's roots from the reference player's depth-3 games):
    afterstates of each lap, read as training reads them
    every move's value, greedy and at depth 3, on the boards of 400 more greedy games (seeds 590,000 on) where the chosen
    move makes the first 16384 or the first 32768, and on boards of the full chain and of lap 3
    the reference player's depth-3 move values (BOUNDARY on, the root halved above its gap after a 32768)
    after one update of a lap 2 afterstate and one of a lap 1 afterstate, which entries changed
and times greedy play with both. From the repository root:
    uv run python experiments/stream-e/parity.py [CHECKPOINT]      default the reference Split512"""
import sys, time
import numpy as np
from numba import njit
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-e")
from add_lap import add_lap
from e1 import trace_game
from experiments.audit import player, ref
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import CoherenceTraces, evaluate, fill_indices, update_coherent
from deep_2048.agents.ntuple.search import _search, new_transpositions
from deep_2048.game import bitboard as bb


@njit
def differing(w, lay, v, lap, boards):
    n = 0
    for b in boards:
        n += evaluate(w, lay, b, b) != evaluate(v, lap, b, b)
    return n


@njit
def boundary_roots(states, afters, top):
    """Boards whose chosen move makes the first tile of 2**top."""
    keep = np.zeros(len(states), np.bool_)
    for i in range(len(states)):
        keep[i] = bb.max_exponent(states[i]) == top - 1 and bb.max_exponent(afters[i]) == top
    return keep


@njit
def move_values(w, lay, board, depth):
    out = np.full(4, np.nan)
    if depth == 1:
        for a in range(4):
            after, reward = bb.move(board, a)
            if after != board:
                out[a] = reward + evaluate(w, lay, after, board)
        return out
    return _search(w, lay, board, depth, 0.0, new_transpositions())


@njit
def search_differs(w, lay, v, lap, boards, depth):
    n = 0
    for b in boards:
        x, y = move_values(w, lay, b, depth), move_values(v, lap, b, depth)
        for a in range(4):
            n += not (x[a] == y[a] or (np.isnan(x[a]) and np.isnan(y[a])))
    return n


@njit
def player_differs(w0, lay0, w, lay, v, lap, boards):
    n = 0
    for b in boards:
        x = player.decide(w0, lay0, w, lay, 0, 3, b, new_transpositions())
        y = player.decide(w0, lay0, v, lap, 0, 3, b, new_transpositions())
        for a in range(4):
            n += not (x[a] == y[a] or (np.isnan(x[a]) and np.isnan(y[a])))
    return n


@njit
def reads(lay, board):
    idx = np.zeros(128, np.int64)
    return idx[: fill_indices(lay, board, board, idx)].copy()


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else ref.SPLIT512
    plain = NTupleNetwork.load(path)[0]
    lapped = add_lap(plain, 16384)
    main = NTupleNetwork.load(ref.MAIN)[0]
    w, lay, v, lap = plain.weights, plain.layout, lapped.weights, lapped.layout
    tuple_weights = lap.n_weights - lay.n_weights
    print(f"{path}: {lay.n_weights:,} weights; with the second copy {lap.n_weights:,} ({tuple_weights:,} more), second copy from {lap.sharing.lap_offset:,}, small tables from {lap.sharing.small_offset:,} in both")
    z = np.load("experiments/stream-e/data/e1-split512.npz")
    print("| Boards | n | Values that differ |\n|---|---:|---:|")
    for lap_number in range(3):
        boards = z["afters"][z["laps"] == lap_number]
        print(f"| afterstates of lap {lap_number + 1}, as training reads them | {len(boards):,} | {differing(w, lay, v, lap, boards)} |", flush=True)
    room = (np.zeros(250_000, np.uint64), np.zeros(250_000, np.uint64), np.zeros(250_000, np.float32), np.zeros(250_000, np.int32))
    crossing = {14: [], 15: []}
    for seed in range(590_000, 590_400):  # the network's own greedy games, for the one move of each that makes a new largest tile
        n = trace_game(w, lay, np.random.default_rng(seed), *room)
        for top in (14, 15):
            crossing[top].append(room[0][:n][boundary_roots(room[0][:n], room[1][:n], top)])
    for top in (14, 15):
        roots = np.concatenate(crossing[top])
        for depth in (1, 3):
            print(f"| boards where the chosen move makes the first {1 << top}: every move's value at depth {depth} | {len(roots):,} | {search_differs(w, lay, v, lap, roots, depth)} |", flush=True)
    for cell, name in ((5, "lap 2 full chain without a 512"), (7, "lap 2 full chain with a 512"), (8, "lap 3")):
        roots = z["states"][z["cells"] == cell][:2000]
        print(f"| boards of {name}: every move's value at depth 3 | {len(roots):,} | {search_differs(w, lay, v, lap, roots, 3)} |", flush=True)
    d = np.load("experiments/stream-d/data/roots.npz")
    names = ("before the 16384", "16384, first three quarters", "last quarter before the full chain", "full chain", "after the 32768")
    for part in range(1, 5):
        roots = d["roots"][(d["source"] == 1) & (d["part"] == part)][:1000]
        print(f"| the reference player's boards, {names[part]}: its depth-3 move values | {len(roots):,} | {player_differs(main.weights, main.layout, w, lay, v, lap, roots)} |", flush=True)

    late, early = z["afters"][z["cells"] == 5][0], z["afters"][z["cells"] == 3][0]
    for name, board in (("a lap 2 afterstate", late), ("a lap 1 afterstate", early)):
        before = v.copy()
        update_coherent(v, CoherenceTraces.zeros(v.size), lap, board, board, 0.01, 100.0)
        changed = np.flatnonzero(v != before)
        first, small, second = int((changed < tuple_weights).sum()), int(((changed >= tuple_weights) & (changed < lay.n_weights)).sum()), int((changed >= lay.n_weights).sum())
        print(f"one update of {name}: {len(changed)} weights changed, {first} in the first copy, {small} in the small tables, {second} in the second copy; it reads {len(np.unique(reads(lap, board)))} different weights")
        v[:] = before

    trace_game(w, lay, np.random.default_rng(0), np.zeros(4, np.uint64), np.zeros(4, np.uint64), np.zeros(4, np.float32), np.zeros(4, np.int32))
    trace_game(v, lap, np.random.default_rng(0), np.zeros(4, np.uint64), np.zeros(4, np.uint64), np.zeros(4, np.float32), np.zeros(4, np.int32))
    for name, (x, l) in (("copied from", (w, lay)), ("with the second copy", (v, lap)), ("copied from", (w, lay)), ("with the second copy", (v, lap))):
        began, moves = time.perf_counter(), 0
        for seed in range(30):
            moves += trace_game(x, l, np.random.default_rng(seed), *room)
        print(f"greedy play, one thread, {name}: {moves:,} moves in 30 games, {moves / (time.perf_counter() - began):,.0f} a second")
