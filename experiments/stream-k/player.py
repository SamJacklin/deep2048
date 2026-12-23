"""Stream K's player: the reference depth-3 search (dual.py's own, loaded unchanged by the audit's ref.py) with the
network at each real board chosen by policy.expert. One network searches the whole tree from a root, with the
reference's reading of a 32768 at the horizon (BOUNDARY=1, BETA=0, SHARE=1, no GOAL, OWN or HANDOVER), three player
decisions, every spawn and no cutoff. With every choice Split512 it is the reference player move for move.

A game is played in legs that return to Python at each mass threshold and at the first 32768, where the generator's
state is read, so any stop can be carried on from exactly. Scores past two 32768s are capped as the reference's are:
the bitboard holds no 65536, and a game stops when a second 32768 appears."""
import hashlib
import os
import sys
import time
from typing import NamedTuple

import numpy as np
from numba import njit

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(__file__))
from experiments.audit import ref  # noqa: E402
from deep_2048.agents.ntuple import NTupleNetwork  # noqa: E402
from deep_2048.agents.ntuple.search import _search, has_two_top_tiles, new_transpositions  # noqa: E402
from deep_2048.game import bitboard as bb  # noqa: E402
from policy import ARMS, MAIN, POST, THRESHOLDS, Y, expert, real_mass  # noqa: E402

OVER, STOP, MADE32, TWO32 = 0, 1, 2, 3
REASONS = {OVER: "no legal move", TWO32: "two 32768s (capped)"}
DEAD_BOARD = np.uint64(0x1212212112122121)
CHECKPOINTS = {
    "main": ("checkpoints/ntuple/small-three-nolate/latest.npz", "73007d74400bb4cec3ea21eb7c201649fcd53f9751a2334d9f88072b5681739a"),
    "split512": ("checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/stall_6600000.npz", "a9668d825c2f3b7d6c0f44a57ed6c8afe261014712da57b036a74ed26cda5118"),
    "split64": ("checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split64/latest.npz", "9655030b3c080611bf169c474bc7619213a27fdabe68438f40d6e84af06c2955"),
}
# counts: moves made, slot Y's decisions, those where slot X would have moved differently, slot Y's separate turns,
# the move index of slot Y's first decision, of the first decision after its first turn, of the first that differs,
# and whether slot Y made the last decision
MOVES, Y_DECISIONS, DIFFER, SEGMENTS, ENTRY, RETURN, FIRST_DIFFER, IN_Y = range(8)
_dual = ref.dual
_halved_above_gap = ref.halved_above_gap
sha = lambda path: hashlib.file_digest(open(path, "rb"), "sha256").hexdigest()


class Nets(NamedTuple):
    main: NTupleNetwork
    split512: NTupleNetwork
    split64: NTupleNetwork


@njit
def first_best(values):
    """The first of the best moves, -1 if none is legal: the reference's tie rule."""
    best = -1
    for a in range(4):
        if not np.isnan(values[a]) and (best < 0 or values[a] > values[best]):
            best = a
    return best


@njit
def legal_moves(board):
    """How many of the four moves change the board."""
    count = 0
    for action in range(bb.NUM_ACTIONS):
        count += bb.move(board, action)[0] != board
    return count


@njit(nogil=True)
def leg(w0, l0, wx, lx, wy, ly, enter, leave, below, inside, above, shadow, depth, stop_mass, to32, board0, score0, rng, counts, differ_board, differ_values):
    """A game from a board to its next stop: (score, board, why). `stop_mass` stops at the first board after a spawn
    whose mass is at least that (0: no such stop), `to32` at the first 32768. Board 0 deals a new game as the
    reference does. With `shadow`, slot X also searches each board slot Y decides, and the first board where it would
    move differently is kept with both networks' move values."""
    board, score = np.uint64(board0), score0
    if board == 0:
        bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)  # the reference deals a board and throws it away
        board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    early, table_x, table_y, table_post, table_shadow = new_transpositions(), new_transpositions(), new_transpositions(), new_transpositions(), new_transpositions()
    while True:
        who = expert(board, enter, leave, below, inside, above)
        if who == MAIN:
            values = _search(w0, l0, board, depth, 0.0, early)
        elif who == POST:
            values = _dual(wx, lx, wx, lx, 0.0, 0, 1.0, 0.0, _halved_above_gap(board), depth, table_post)
        elif who == Y:
            values = _dual(wy, ly, wy, ly, 0.0, 1, 1.0, 0.0, board, depth, table_y)
        else:
            values = _dual(wx, lx, wx, lx, 0.0, 1, 1.0, 0.0, board, depth, table_x)
        best = first_best(values)
        if best < 0:
            return score, board, OVER
        if who == Y:
            if counts[ENTRY] < 0:
                counts[ENTRY] = counts[MOVES]
            counts[SEGMENTS] += counts[IN_Y] == 0
            counts[Y_DECISIONS] += 1
            counts[IN_Y] = 1
            if shadow:
                other = _dual(wx, lx, wx, lx, 0.0, 1, 1.0, 0.0, board, depth, table_shadow)
                if first_best(other) != best:
                    counts[DIFFER] += 1
                    if counts[FIRST_DIFFER] < 0:
                        counts[FIRST_DIFFER] = counts[MOVES]
                        differ_board[0] = board
                        differ_values[:4] = values
                        differ_values[4:] = other
        else:
            if counts[IN_Y] == 1 and counts[RETURN] < 0:
                counts[RETURN] = counts[MOVES]
            counts[IN_Y] = 0
        board, reward = bb.move(board, best)
        score += reward
        counts[MOVES] += 1
        board = bb.spawn_tile_seeded(board, rng)
        if has_two_top_tiles(board):
            return score, board, TWO32
        if to32 and bb.max_exponent(board) >= 15:
            return score, board, MADE32
        if stop_mass > 0 and real_mass(board) >= stop_mass:
            return score, board, STOP


def load(verify=True):
    """The three frozen networks, each with its own layout, checked against the pinned digests, with the player
    compiled before any thread calls it."""
    for name, (path, digest) in CHECKPOINTS.items():
        if verify and sha(path) != digest:
            raise SystemExit(f"{name}: {path} is not the pinned checkpoint (sha256 differs)")
    nets = Nets(*(NTupleNetwork.load(path)[0] for path, _ in CHECKPOINTS.values()))
    # Compiled once here: threads that first call a recursive jitted function together can abort on an unresolved symbol
    for alternate in (nets.split64, nets.split512):
        _leg(nets, alternate, ARMS["K1"], False, 0, False, DEAD_BOARD, 0, np.random.default_rng(0), new_counts(), np.zeros(1, np.uint64), np.zeros(8))
    return nets


def new_counts():
    counts = np.zeros(8, np.int64)
    counts[ENTRY:IN_Y] = -1
    return counts


def _leg(nets, alternate, arm, shadow, stop_mass, to32, board, score, rng, counts, differ_board, differ_values):
    score, board, why = leg(nets.main.weights, nets.main.layout, nets.split512.weights, nets.split512.layout, alternate.weights, alternate.layout,
                            arm.enter, arm.leave, *arm.route, shadow, 3, stop_mass, to32, np.uint64(board), score, rng, counts, differ_board, differ_values)
    return int(score), int(board), why


def largest(board, why):
    """The largest tile as the reference reports it: 65536 marks a stop at two 32768s, not a merge."""
    return 1 << (bb.MAX_EXPONENT + 1) if why == TWO32 else 1 << bb.max_exponent(np.uint64(board))


def play(nets, arm, seed, start, stop="to32", shadow=False):
    """One game of an arm, from a saved start (score, largest tile, board, last board, generator's state) or, with
    `start` None, from the deal of `seed`. A dict:

    start       (score, board, generator's state), None for a new game or one that ended before the start
    before      whether the game ended before the start: its saved result stands and nothing is played
    thresholds  {mass: (score, board, moves, generator's state, legal moves)} at the first board after a spawn at or
                above each of policy.THRESHOLDS; no legal moves means the game ended on that board
    first32     (score, board, moves, generator's state) at the first 32768, None if the game ended first
    to32        (score, largest tile, board, moves) at the first 32768 or the end before it
    end         (score, largest tile, board, moves, why) at the end of the game; None if stopped at the first 32768
    switch      slot Y's part: its decisions, turns, entry and return move indices, and with `shadow` how many of its
                decisions slot X would have made differently and the first such board with both networks' move values
    seconds     time spent playing

    `stop` is "to32" or "full" (carried on by Split512 to the end). Moves count from the start."""
    a, began = ARMS[arm], time.perf_counter()
    record = {"seed": seed, "arm": arm, "before": False, "thresholds": {}, "first32": None, "end": None, "switch": None, "seconds": 0.0}
    if start is None:
        score, board, rng = 0, 0, np.random.default_rng(seed)
        record["start"] = None
    else:
        score, tile, board, last, state = start
        if board == 0:
            record.update(start=None, before=True, to32=(score, tile, last, 0), end=(score, tile, last, 0, "before the start"))
            return record
        rng = np.random.default_rng(seed)
        rng.bit_generator.state = state
        record["start"] = (score, board, state)
    counts, differ_board, differ_values = new_counts(), np.zeros(1, np.uint64), np.zeros(8)
    alternate, why = getattr(nets, a.alternate), STOP
    for threshold in (*THRESHOLDS, 0):
        if why == STOP and (threshold == 0 or real_mass(np.uint64(board)) < threshold):
            score, board, why = _leg(nets, alternate, a, shadow, threshold, True, board, score, rng, counts, differ_board, differ_values)
        if why == STOP and threshold:
            record["thresholds"][threshold] = (score, board, int(counts[MOVES]), rng.bit_generator.state, int(legal_moves(np.uint64(board))))
    moves = int(counts[MOVES])
    record["to32"] = (score, largest(board, why), board, moves)
    if why == MADE32:
        record["first32"] = (score, board, moves, rng.bit_generator.state)
    else:
        record["end"] = (score, largest(board, why), board, moves, REASONS[why])
    first = None
    if counts[FIRST_DIFFER] >= 0:
        first = (int(counts[FIRST_DIFFER]), int(differ_board[0]), int(real_mass(differ_board[0])), tuple(differ_values[:4]), tuple(differ_values[4:]))
    record["switch"] = {"decisions": int(counts[Y_DECISIONS]), "turns": int(counts[SEGMENTS]), "entry": int(counts[ENTRY]), "return": int(counts[RETURN]),
                        "shadow": shadow, "differ": int(counts[DIFFER]), "first_differ": first}
    record["seconds"] = time.perf_counter() - began
    return extend(nets, record) if stop == "full" else record


def extend(nets, record):
    """A game stopped at its first 32768 carried on from its own saved state by Split512 to the end: the record with
    `end` filled. A game that ended before its first 32768 is returned as it is."""
    if record["end"] is not None:
        return record
    began = time.perf_counter()
    score, board, moves, state = record["first32"]
    rng = np.random.default_rng(record["seed"])
    rng.bit_generator.state = state
    counts = new_counts()
    score, board, why = _leg(nets, nets.split512, ARMS[record["arm"]], False, 0, False, board, score, rng, counts, np.zeros(1, np.uint64), np.zeros(8))
    return {**record, "end": (score, largest(board, why), board, moves + int(counts[MOVES]), REASONS[why]), "seconds": record["seconds"] + time.perf_counter() - began}
