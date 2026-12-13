"""two_nets.py's player with two networks sharing the part after the first 16384: every afterstate at the search's
horizon is valued at (1 - BETA) of A's value plus BETA of B's, each network reading the board by its own rule, in one
search. EARLY plays until the first 16384, with the halving at the root after a 32768 as in two_nets.py. From the
repository root:
    uv run python experiments/search/dual.py EARLY.npz A.npz B.npz NAME DEPTH GAMES
BETA in the environment (default 0.5); 0 is two_nets.py with A and 1 with B, game for game. START is the first seed
(default 0). FROM=a prefix or arrivals file of two_nets.py carries its games on from their saved boards. TO32=1 ends each
game at its first 32768. BOUNDARY=1 values an afterstate at the horizon that holds a 32768, while the board being
searched from holds none, as the player will read it once the 32768 is real: halved above its largest missing tile,
in the 16384 stage (the 11 December roadmap's A3; the default is the stage of the board the move was made from, as
trained); SHARE=s with it values that afterstate at s of the halved reading and 1 - s of the trained one (BETA must
be 0). OWN=1 does that and carries it past the 32768: the search runs on the real board, with no halving at the
root, and every afterstate at the horizon that holds a 32768 is halved above its own largest missing tile. The halving
at the root reads the whole tree by the root's missing tile, so a tile that fills it inside the tree stands beside its
halved neighbour as an equal the search may merge; read by its own missing tile, each board at the horizon is read as
the player will read it when it is the root. HANDOVER=1 does the same at the first 16384: while EARLY searches, an
afterstate at the horizon that holds a 16384 is valued by the network that will play it (A; BETA must be 0),
in place of EARLY's own value of a stage it does not play. GOAL=v values every afterstate in the tree that holds a
32768, while the board being searched from holds none, at v flat, as goal training does (NTUPLE_GOAL_VALUE). A progress line is printed every EVERY seconds (default 120)."""
import os, pickle, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import evaluate
from deep_2048.agents.ntuple.search import _HASH_MULTIPLIER, _SPAWN_EXPONENTS, _SPAWN_PROBABILITIES, _TABLE_BITS, _search, has_two_top_tiles, new_transpositions
from deep_2048.game import bitboard as bb


@njit(inline="always")
def _halved_above_gap(board):
    missing, halved = bb.largest_gap(board), board
    for i in range(16):
        if missing > 0 and bb.get_cell(board, i) > missing:
            halved -= np.uint64(1) << np.uint64(4 * i)
    return halved


@njit
def _state(wa, la, wb, lb, beta, boundary, share, goal, board, depth, table):
    best = -np.inf
    for action in range(bb.NUM_ACTIONS):
        afterstate, reward = bb.move(board, action)
        if afterstate != board:
            best = max(best, reward + _afterstate(wa, la, wb, lb, beta, boundary, share, goal, afterstate, board, depth - 1, table))
    return best if best > -np.inf else 0.0


@njit(inline="always")
def _afterstate(wa, la, wb, lb, beta, boundary, share, goal, afterstate, state, depth, table):
    """search._afterstate_value with the two networks' weighted mean at the horizon."""
    if boundary & 4 and bb.max_exponent(afterstate) >= 15:
        return goal
    if depth == 0:
        if boundary & 1 and bb.max_exponent(afterstate) >= 15:
            halved = _halved_above_gap(afterstate)
            if share < 1.0:
                return (1 - share) * evaluate(wa, la, afterstate, state) + share * evaluate(wa, la, halved, halved)
            afterstate = state = halved
        if boundary & 2 and bb.max_exponent(afterstate) >= 14:  # EARLY is searching: wa is EARLY's and wb the network after it
            return evaluate(wb, lb, afterstate, afterstate)
        if beta == 0.0:
            return evaluate(wa, la, afterstate, state)
        return (1 - beta) * evaluate(wa, la, afterstate, state) + beta * evaluate(wb, lb, afterstate, state)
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
            expected += cell_probability * spawn_probability * _state(wa, la, wb, lb, beta, boundary, share, goal, spawned, depth, table)
    table.boards[slot], table.depths[slot], table.values[slot], table.searches[slot] = afterstate, depth, expected, search
    return expected


@njit
def _dual(wa, la, wb, lb, beta, boundary, share, goal, board, depth, table):
    table.current[0] += 1
    values = np.full(bb.NUM_ACTIONS, np.nan)
    for action in range(bb.NUM_ACTIONS):
        afterstate, reward = bb.move(board, action)
        if afterstate != board:
            values[action] = reward + _afterstate(wa, la, wb, lb, beta, boundary, share, goal, afterstate, board, depth - 1, table)
    return values


@njit(nogil=True)
def game(w0, lay0, wa, la, wb, lb, beta, depth, to32, boundary, share, goal, own, handover_leaf, board0, score0, rng):
    """(score, max tile), then the first board holding a 16384 (0 if none) and the last board."""
    board, score = np.uint64(board0), score0
    if board == 0:
        bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)  # play_seeded deals a board and throws it away
        board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    early, late, handover = new_transpositions(), new_transpositions(), np.uint64(0)
    while True:
        root = board
        if bb.max_exponent(board) >= 15 and not own:
            missing = bb.largest_gap(board)
            for i in range(16):
                if missing > 0 and bb.get_cell(board, i) > missing:
                    root -= np.uint64(1) << np.uint64(4 * i)
        if bb.max_exponent(root) >= 14:
            if handover == 0:
                handover = board
            values = _dual(wa, la, wb, lb, beta, (1 if own or (boundary and bb.max_exponent(board) == 14) else 0) | (4 if goal > 0 and bb.max_exponent(board) == 14 else 0), share, goal, root, depth, late)
        elif handover_leaf:
            values = _dual(w0, lay0, wa, la, 0.0, 2, 1.0, 0.0, root, depth, early)
        else:
            values = _search(w0, lay0, root, depth, 0.0, early)
        best = -1
        for a in range(4):
            if not np.isnan(values[a]) and (best < 0 or values[a] > values[best]):
                best = a
        if best < 0:
            return score, 1 << bb.max_exponent(board), handover, board
        board, reward = bb.move(board, best)
        score += reward
        board = bb.spawn_tile_seeded(board, rng)
        if has_two_top_tiles(board):
            return score, 1 << (bb.MAX_EXPONENT + 1), handover, board
        if to32 and bb.max_exponent(board) >= 15:
            return score, 1 << bb.max_exponent(board), handover, board


name, depth, games = sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
beta, start = float(os.environ.get("BETA", 0.5)), int(os.environ.get("START", 0))
EVERY = float(os.environ.get("EVERY", 120))
e, a, b = (NTupleNetwork.load(path)[0] for path in sys.argv[1:4])
prefix = pickle.load(open(os.environ["FROM"], "rb"))["games"] if "FROM" in os.environ else None
to32, boundary, own, handover_leaf = "TO32" in os.environ, "BOUNDARY" in os.environ, "OWN" in os.environ, "HANDOVER" in os.environ
share, goal = float(os.environ.get("SHARE", 1.0)), float(os.environ.get("GOAL", 0))
if handover_leaf and beta != 0:
    raise SystemExit("HANDOVER values a 16384 at the horizon by A alone: BETA must be 0")
if share != 1 and (beta != 0 or own or not boundary):
    raise SystemExit("SHARE mixes A's two readings of a 32768 at the horizon: it needs BOUNDARY=1 and BETA=0, without OWN")
name += f"-beta{beta:g}" + ("-own" if own else "-boundary" if boundary else "") + (f"-share{share:g}" if share != 1 else "") + (f"-goal{goal:g}" if goal else "") + ("-handover" if handover_leaf else "") + ("-to32" if to32 else "")


def play(seed):
    rng, board, score = np.random.default_rng(seed), 0, 0
    if prefix is not None:
        score, tile, board, last, state = prefix[seed]
        if board == 0:  # over before the handover
            return score, tile, 0, last
        rng.bit_generator.state = state
    return game(e.weights, e.layout, a.weights, a.layout, b.weights, b.layout, beta, depth, to32, boundary, share, goal, own, handover_leaf, np.uint64(board), score, rng)


played, began, told = [], time.perf_counter(), time.perf_counter()
with ThreadPoolExecutor(os.cpu_count()) as pool:
    for g in pool.map(play, range(start, start + games)):
        played.append(g)
        if time.perf_counter() - told > EVERY and len(played) < games:
            told, x = time.perf_counter(), np.array([q[:2] for q in played], float)
            print(f"  {len(played):,} of {games:,} games in {told - began:,.0f} s: avg {x[:, 0].mean():,.0f} ± {x[:, 0].std(ddof=1) / len(x) ** .5:,.0f}, >=16384 {(x[:, 1] >= 16384).mean():.1%}, >=32768 {(x[:, 1] >= 32768).mean():.1%}", flush=True)
x = np.array([g[:2] for g in played], float)
tail = f"-from{start}" if start else ""
np.save(f"experiments/paired-games/games/{name}-d{depth}-{games}{tail}-boards.npy", np.array([g[2:4] for g in played], np.uint64))
np.save(f"experiments/paired-games/games/{name}-d{depth}-{games}{tail}.npy", x)
made = x[x[:, 1] >= 32768]
print(f"{name} depth {depth}: {games:,} games, avg {x[:, 0].mean():,.0f} ± {x[:, 0].std(ddof=1) / games ** .5:,.0f}, >=16384 {(x[:, 1] >= 16384).mean():.1%}, >=32768 {len(made) / games:.1%} (mean {made[:, 0].mean():,.0f}), 16384->32768 {len(made) / (x[:, 1] >= 16384).sum():.1%}")
