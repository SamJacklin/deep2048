"""Stream B: the two-network player's search, with dual.py's semantics at BETA=0, BOUNDARY=1 (no OWN, HANDOVER or GOAL),
as importable functions, so several networks can value the same root exactly as the player would.

The player (two_nets.py / dual.py game()): EARLY (Main) searches until the board holds a 16384; from then LATE searches,
on the root halved above its largest missing tile once the board holds a 32768; while the real board's largest tile is
the 16384, an afterstate at the horizon holding a 32768 is valued halved above its largest missing tile (BOUNDARY=1).
Full width, no probability cutoff. dual.py with BETA=0 BOUNDARY=1 and this module play the same games move for move
(checked by `uv run python experiments/streamb/core.py`)."""
import sys
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple.network import evaluate
from deep_2048.agents.ntuple.search import _HASH_MULTIPLIER, _SPAWN_EXPONENTS, _SPAWN_PROBABILITIES, _TABLE_BITS, _search, has_two_top_tiles, new_transpositions
from deep_2048.game import bitboard as bb


@njit(inline="always")
def halved_above_gap(board):
    missing, halved = bb.largest_gap(board), board
    for i in range(16):
        if missing > 0 and bb.get_cell(board, i) > missing:
            halved -= np.uint64(1) << np.uint64(4 * i)
    return halved


@njit
def _state(w, l, boundary, board, depth, table):
    best = -np.inf
    for action in range(bb.NUM_ACTIONS):
        afterstate, reward = bb.move(board, action)
        if afterstate != board:
            best = max(best, reward + _afterstate(w, l, boundary, afterstate, board, depth - 1, table))
    return best if best > -np.inf else 0.0


@njit(inline="always")
def _afterstate(w, l, boundary, afterstate, state, depth, table):
    if depth == 0:
        if boundary and bb.max_exponent(afterstate) >= 15:
            afterstate = state = halved_above_gap(afterstate)
        return evaluate(w, l, afterstate, state)
    slot = (afterstate * _HASH_MULTIPLIER + np.uint64(depth)) >> np.uint64(64 - _TABLE_BITS)
    search = table.current[0]
    if table.searches[slot] == search and table.boards[slot] == afterstate and table.depths[slot] == depth:
        return table.values[slot]
    cell_probability = 1.0 / bb.count_empty(afterstate)
    expected = 0.0
    for i in range(bb.NUM_CELLS):
        if bb.get_cell(afterstate, i) != 0:
            continue
        for exponent, spawn_probability in zip(_SPAWN_EXPONENTS, _SPAWN_PROBABILITIES):
            spawned = afterstate | (exponent << np.uint64(4 * i))
            expected += cell_probability * spawn_probability * _state(w, l, boundary, spawned, depth, table)
    table.boards[slot], table.depths[slot], table.values[slot], table.searches[slot] = afterstate, depth, expected, search
    return expected


@njit
def late_values(w, l, board, depth, table):
    """LATE's action values at a real board holding a 16384 or more, as the player computes them (NaN: illegal)."""
    root = board
    if bb.max_exponent(board) >= 15:
        root = halved_above_gap(board)
    boundary = bb.max_exponent(board) == 14
    table.current[0] += 1
    values = np.full(bb.NUM_ACTIONS, np.nan)
    for action in range(bb.NUM_ACTIONS):
        afterstate, reward = bb.move(root, action)
        if afterstate != root:
            values[action] = reward + _afterstate(w, l, boundary, afterstate, root, depth - 1, table)
    return values


@njit
def player_values(w0, l0, w, l, board, depth, early, late):
    if bb.max_exponent(board) >= 14:
        return late_values(w, l, board, depth, late)
    return _search(w0, l0, board, depth, 0.0, early)


@njit
def argmax(values):
    best = -1
    for a in range(4):
        if not np.isnan(values[a]) and (best < 0 or values[a] > values[best]):
            best = a
    return best


@njit(nogil=True)
def play_on(w0, l0, w, l, board, score, depth, to32, max_moves, rng):
    """The player from a real board (after its tile has appeared) to the end, or to its first 32768 if to32 and the
    board holds none, or for max_moves moves if max_moves > 0. Returns (score, last board, moves, ended: 0 death,
    1 first 32768, 2 two 32768s (the game's cap), 3 move limit)."""
    early, late = new_transpositions(), new_transpositions()
    moves = 0
    while True:
        if max_moves > 0 and moves >= max_moves:
            return score, board, moves, 3
        values = player_values(w0, l0, w, l, board, depth, early, late)
        best = argmax(values)
        if best < 0:
            return score, board, moves, 0
        board, reward = bb.move(board, best)
        score += reward
        board = bb.spawn_tile_seeded(board, rng)
        moves += 1
        if has_two_top_tiles(board):
            return score, board, moves, 2
        if to32 and bb.max_exponent(board) >= 15:
            return score, board, moves, 1


if __name__ == "__main__":
    # parity with dual.py's saved games: the benchmark's first arrivals carried on to the 32768 by seed 43
    import pickle
    from deep_2048.agents.ntuple import NTupleNetwork
    G = "experiments/paired-games/games/"
    main = NTupleNetwork.load("checkpoints/ntuple/small-three-nolate/latest.npz")[0]
    late = NTupleNetwork.load("checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512-seed43/stall_6400000.npz")[0]
    arrivals = pickle.load(open(G + "arrivals-q4-d3-4000-from0.pkl", "rb"))["games"]
    saved = np.load(G + "q4-split512-seed43-beta0-boundary-to32-d3-4000.npy")
    checked = 0
    for seed in range(40):
        score, tile, board, last, state = arrivals[seed]
        if board == 0:
            continue
        rng = np.random.default_rng(seed)
        rng.bit_generator.state = state
        s, b, m, e = play_on(main.weights, main.layout, late.weights, late.layout, np.uint64(board), score, 3, True, 0, rng)
        assert s == saved[seed, 0], (seed, s, saved[seed])
        checked += 1
    print(f"core.py matches dual.py on {checked} arrivals")
