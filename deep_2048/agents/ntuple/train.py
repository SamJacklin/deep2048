"""TD(0) afterstate training (Szubert & Jaśkowski, 2014).

The agent always plays the move with the highest reward + V(afterstate), where the afterstate
is the board after the move but before the new tile spawns. The previous afterstate's value is
then moved towards that number, or towards 0 when the game ends. There's no exploration, since
the random tile spawns already give enough variety.

The learning rate is constant by default. It can instead decay over the session
(LEARNING_RATE_END), or be scaled per weight by temporal coherence (Beal & Smith, 1999).

A share of games can start from synthetic late-game positions (LATE_START_FRACTION), made by
doubling the tiles above a gap in positions from normal play, which keeps the game's dynamics.

With LAMBDA > 0, learning is delayed TD(λ) as in Jaśkowski (2018): each afterstate is updated
LAMBDA_HORIZON moves after it was played, towards a blend of its 1- to LAMBDA_HORIZON-step returns
built from the rewards and the values computed when those moves were chosen.

With THREADS > 1, a batch's games are shared across threads that update the shared weights without
locks, as in Jaśkowski (2018). Updates are sparse, so threads rarely touch the same weight at once, but runs are
no longer bit-reproducible. The first THREADS_AFTER games stay single-threaded, because a fresh
network's few common positions make collisions frequent.

With UPDATE_ALL, every legal afterstate of each board learns, the played one and the others alike, towards the mean
over every spawn of the best next move's reward plus value (Wang et al., 2025: TDA-all with full backups). With
TARGET_SYNC_GAMES, those values are read from a copy of the weights refreshed every so many games, the current weights
choosing each spawn's move.

With OPTIMIZER=autotidbd, each weight learns its own rate by AutoStep TIDBD(0) instead (autotidbd.py). Its
checkpoints carry the optimiser's whole state, and each batch's optimiser counters go to optimizer_history.csv.
"""

import csv
import json
import os
import resource
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit

from deep_2048.agents.ntuple import autotidbd
from deep_2048.agents.ntuple.autotidbd import Tidbd
from deep_2048.agents.ntuple.config import NTupleSettings, get_ntuple_settings
from deep_2048.agents.ntuple.guidance import guided_move
from deep_2048.agents.ntuple.models import AfterstateStarts, CheckpointMetadata, GameResults, Goal, LambdaReturn, LateStarts, SearchGuide, TrainingHistoryRow, TrainingSummary
from deep_2048.agents.ntuple.search import new_transpositions
from deep_2048.agents.ntuple.network import NETWORKS, CoherenceTraces, NTupleNetwork, TupleLayout, evaluate, load_traces, network_name, parse_shapes, update, update_coherent
from deep_2048.bench import file_sha256
from deep_2048.experiments import Environment, RunManifest, TrainingSession, command_line, now, run_lock
from deep_2048.game import bitboard as bb

CHECKPOINT_NAME = "latest.npz"
HISTORY_NAME = "training_history.csv"
GUIDE_HISTORY_NAME = "guide_history.csv"
OPTIMIZER_HISTORY_NAME = "optimizer_history.csv"
CATEGORY_HISTORY_NAME = "category_history.csv"
OPTIMIZER_STATS_DIR = "optimizer_stats"
# Every this-many-th weight is read for the step sizes logged with each batch
RATE_SAMPLE_EVERY = 997
GUIDE_COLUMNS = ("decisions", "searched", "disagreed", "ranked", "chance_nodes", "leaf_values")


@njit
def _learn(weights: np.ndarray, traces: CoherenceTraces | None, layout: TupleLayout, afterstate: np.uint64, state: np.uint64, target: float, learning_rate: float) -> None:
    """Move the afterstate's value towards target, scaling each weight's step by its coherence if there are traces.

    The value is read and learned in the stage of `state`, the board the move was made from, as when it was chosen.
    """
    error = target - evaluate(weights, layout, afterstate, state)
    # numba compiles a separate version for traces=None with this branch removed, keeping the constant-rate path as fast as before
    if traces is None:
        update(weights, layout, afterstate, state, learning_rate * error)
    else:
        update_coherent(weights, traces, layout, afterstate, state, learning_rate, error)


@njit(inline="always")
def _best_move(weights: np.ndarray, layout: TupleLayout, board: np.uint64) -> tuple[np.uint64, int, float]:
    """Return the afterstate, reward and reward + value of the best move, with a value of -inf if none are legal.

    Every move is valued in the stage of `board`, so a move that reaches the next stage isn't judged on another scale.
    """
    best_afterstate = board
    best_reward = 0
    best_value = -np.inf
    for action in range(bb.NUM_ACTIONS):
        afterstate, reward = bb.move(board, action)
        if afterstate == board:
            continue
        value = reward + evaluate(weights, layout, afterstate, board)
        if value > best_value:
            best_afterstate, best_reward, best_value = afterstate, reward, value
    return best_afterstate, best_reward, best_value


@njit(inline="always")
def _best_move_goal(weights: np.ndarray, layout: TupleLayout, board: np.uint64, goal: Goal) -> tuple[np.uint64, int, float]:
    """_best_move, but a move that makes the goal tile is worth its reward plus the goal's value exactly."""
    best_afterstate = board
    best_reward = 0
    best_value = -np.inf
    for action in range(bb.NUM_ACTIONS):
        afterstate, reward = bb.move(board, action)
        if afterstate == board:
            continue
        if bb.max_exponent(afterstate) >= goal.exponent:
            value = reward + goal.value
        else:
            value = reward + evaluate(weights, layout, afterstate, board)
        if value > best_value:
            best_afterstate, best_reward, best_value = afterstate, reward, value
    return best_afterstate, best_reward, best_value


@njit
def expected_target(weights: np.ndarray, layout: TupleLayout, afterstate: np.uint64) -> float:
    """The mean over every spawn on the afterstate (each empty cell, 2 or 4 by their chances) of the best next move's
    reward plus value, 0 where the game is over: the TD(0) target with the spawn's luck taken out."""
    empty = bb._empty_cells(afterstate)
    cells = empty
    total = 0.0
    count = 0
    while cells:
        lowest = cells & (~cells + np.uint64(1))
        for exponent, chance in ((np.uint64(1), 1.0 - bb.SPAWN_FOUR_PROBABILITY), (np.uint64(2), bb.SPAWN_FOUR_PROBABILITY)):
            _, _, value = _best_move(weights, layout, afterstate | (exponent * lowest))
            if value > -np.inf:
                total += chance * value
        count += 1
        cells &= cells - np.uint64(1)
    return total / count if count else 0.0


@njit
def double_target(weights: np.ndarray, frozen: np.ndarray, layout: TupleLayout, afterstate: np.uint64) -> float:
    """expected_target with each spawn's best move chosen by `weights` and its afterstate valued by `frozen`."""
    cells = bb._empty_cells(afterstate)
    total = 0.0
    count = 0
    while cells:
        lowest = cells & (~cells + np.uint64(1))
        for exponent, chance in ((np.uint64(1), 1.0 - bb.SPAWN_FOUR_PROBABILITY), (np.uint64(2), bb.SPAWN_FOUR_PROBABILITY)):
            board = afterstate | (exponent * lowest)
            best_afterstate, best_reward, best_value = _best_move(weights, layout, board)
            if best_value > -np.inf:
                total += chance * (best_reward + evaluate(frozen, layout, best_afterstate, board))
        count += 1
        cells &= cells - np.uint64(1)
    return total / count if count else 0.0


@njit
def play_game_all(
    weights: np.ndarray, frozen: np.ndarray | None, traces: CoherenceTraces | None, layout: TupleLayout, learning_rate: float, learn: bool, start: np.uint64, harvest_exponent: int
) -> tuple[int, int, int, np.uint64]:
    """As play_game, but at each board every legal afterstate learns towards its expected_target, or its double_target
    if there are `frozen` weights. The move played is the best by the values before the board's updates."""
    board = bb.initial_board() if start == np.uint64(0) else start
    harvested = np.uint64(0)
    harvest_reward = 1 << harvest_exponent if harvest_exponent > 0 else 0
    score = 0
    moves = 0
    while True:
        best_afterstate, best_reward, best_value = _best_move(weights, layout, board)
        if best_value == -np.inf:
            return score, bb.max_exponent(board), moves, harvested
        if learn:
            for action in range(bb.NUM_ACTIONS):
                afterstate, _ = bb.move(board, action)
                if afterstate == board:
                    continue
                if frozen is None:
                    target = expected_target(weights, layout, afterstate)
                else:
                    target = double_target(weights, frozen, layout, afterstate)
                _learn(weights, traces, layout, afterstate, board, target, learning_rate)
        score += best_reward
        moves += 1
        board = bb.spawn_tile(best_afterstate)
        if harvest_reward > 0 and harvested == np.uint64(0) and best_reward >= harvest_reward and bb.max_exponent(board) >= harvest_exponent:
            harvested = board


@njit
def play_game(
    weights: np.ndarray,
    traces: CoherenceTraces | None,
    layout: TupleLayout,
    learning_rate: float,
    learn: bool,
    start: np.uint64,
    harvest_exponent: int,
    guide: SearchGuide | None = None,
    goal: Goal | None = None,
    expected_empty: int = 0,
    start_state: np.uint64 = np.uint64(0),
    quarter_out: np.ndarray | None = None,
) -> tuple[int, int, int, np.uint64]:
    """Play one greedy game, learning from it if `learn`, and return (score, max exponent, moves, harvested).

    The game starts from `start`, or a fresh board if it's 0. If `harvest_exponent` is set, `harvested`
    is the position where the game first made a 2**harvest_exponent tile, otherwise 0. With a `guide`, some
    late decisions are searched instead (guidance.guided_move); numba compiles the plain path without it. With a
    `goal`, the move that makes the goal tile ends the game: its afterstate learns towards the goal's value, which is
    also what the move before learns from. An afterstate with at most `expected_empty` empty cells (if positive)
    learns towards expected_target rather than the spawn that happened. With a `start_state`, `start` is the afterstate
    of a move made from it: a tile spawns on it and it learns from the first move, its own reward left out of the score.
    With `quarter_out` (Stream G2), its first element is set to the game's first board (after its tile) holding the
    16384, 8192 and 4096 and no 32768, if it has none yet.
    """
    board = bb.initial_board() if start == np.uint64(0) else start
    # Only guided games search, so unguided ones get a one-entry table rather than allocating a full one per game
    table = new_transpositions(True, 0 if guide is None else 16)
    harvested = np.uint64(0)
    harvest_reward = 1 << harvest_exponent if harvest_exponent > 0 else 0
    score = 0
    moves = 0
    previous_afterstate = np.uint64(0)
    previous_state = np.uint64(0)
    if start_state != np.uint64(0):
        previous_afterstate, previous_state = start, start_state
        board = bb.spawn_tile(start)

    while True:
        if goal is not None:
            best_afterstate, best_reward, best_value = _best_move_goal(weights, layout, board, goal)
        elif guide is None:
            best_afterstate, best_reward, best_value = _best_move(weights, layout, board)
        else:
            best_afterstate, best_reward, best_value = guided_move(weights, layout, board, guide, table)
        game_over = best_value == -np.inf
        if learn and previous_afterstate != np.uint64(0):
            target = 0.0 if game_over else best_value
            if expected_empty > 0 and bb._count_cells(bb._empty_cells(previous_afterstate)) <= expected_empty:
                target = expected_target(weights, layout, previous_afterstate)
            _learn(weights, traces, layout, previous_afterstate, previous_state, target, learning_rate)

        if goal is not None and not game_over and bb.max_exponent(best_afterstate) >= goal.exponent:
            if learn and goal.learned:  # the goal's afterstates learn their fixed value, so play with the network alone values them the same way
                _learn(weights, traces, layout, best_afterstate, board, goal.value, learning_rate)
            return score + best_reward, bb.max_exponent(best_afterstate), moves + 1, harvested

        if game_over:
            if guide is not None:
                guide.counts[4] += table.current[1]
                guide.counts[5] += table.current[2]
            return score, bb.max_exponent(board), moves, harvested

        previous_afterstate, previous_state = best_afterstate, board
        score += best_reward
        moves += 1
        board = bb.spawn_tile(best_afterstate)
        # Only a merge scoring at least the harvest tile can make it, so most moves skip the board scan
        if harvest_reward > 0 and harvested == np.uint64(0) and best_reward >= harvest_reward and bb.max_exponent(board) >= harvest_exponent:
            harvested = board
        if quarter_out is not None and quarter_out[0] == np.uint64(0) and is_quarter_arrival(board):
            quarter_out[0] = board


@njit
def is_quarter_arrival(board: np.uint64) -> bool:
    """The board holds a 16384, an 8192 and a 4096 and no 32768 or larger (Stream G2's genuine restart boards)."""
    has = 0
    for i in range(bb.NUM_CELLS):
        e = (board >> np.uint64(4 * i)) & np.uint64(15)
        if e >= 15:
            return False
        if e >= 12:
            has |= 1 << (int(e) - 12)
    return has == 7


@njit(nogil=True)
def play_games_quarter(n: int, weights: np.ndarray, traces: CoherenceTraces | None, layout: TupleLayout, learning_rate: float, late_starts: LateStarts,
                       quarter_pool: np.ndarray, quarter_fraction: float) -> tuple[GameResults, np.ndarray, np.ndarray, np.ndarray]:
    """Stream G2: play n learning games (plain TD(0) or TC), each starting from exactly one of: a synthetic late start
    (one uniform draw below late_starts.fraction, if that pool has boards), a genuine quarter arrival from quarter_pool
    (below late_starts.fraction + quarter_fraction, if quarter_pool has boards: the caller passes an empty pool until it
    is large enough), or a fresh board. An unavailable pool means a fresh board. Only fresh-board games donate: the
    synthetic harvest and their first quarter arrival. A quarter restart is the stored board as it is: no tile spawns
    first, the score counts from 0, and it learns from its first move with the run's own tile generator.
    Returns (results, category per game: 0 ordinary, 1 synthetic, 2 quarter; quarter arrival donated per game (0 if
    none); the quarter pool index each restart used, else -1)."""
    scores = np.zeros(n, np.int64)
    max_exponents = np.zeros(n, np.int64)
    moves = np.zeros(n, np.int64)
    synthetic = np.zeros(n, np.bool_)
    harvested = np.zeros(n, np.uint64)
    category = np.zeros(n, np.int64)
    donated = np.zeros(n, np.uint64)
    used = np.full(n, -1, np.int64)
    quarter_out = np.zeros(1, np.uint64)
    for i in range(n):
        start = np.uint64(0)
        harvest_exponent = late_starts.harvest_exponent
        u = np.random.random()
        if u < late_starts.fraction:
            if late_starts.pool.size > 0:
                start = late_starts.pool[np.random.randint(late_starts.pool.size)]
                category[i] = 1
        elif u < late_starts.fraction + quarter_fraction:
            if quarter_pool.size > 0:
                used[i] = np.random.randint(quarter_pool.size)
                start = quarter_pool[used[i]]
                category[i] = 2
        if category[i] == 0:
            quarter_out[0] = np.uint64(0)
            game = play_game(weights, traces, layout, learning_rate, True, start, harvest_exponent, None, None, 0, np.uint64(0), quarter_out)
            donated[i] = quarter_out[0]
        else:
            synthetic[i] = True
            game = play_game(weights, traces, layout, learning_rate, True, start, 0, None, None, 0, np.uint64(0), None)
        scores[i], max_exponents[i], moves[i], harvested[i] = game
    results = GameResults(scores, max_exponents, moves, synthetic, harvested, np.zeros(len(autotidbd.STATS)), np.zeros(n, np.bool_))
    return results, category, donated, used


def play_games_quarter_threaded(n: int, weights: np.ndarray, traces: CoherenceTraces | None, layout: TupleLayout, learning_rate: float, late_starts: LateStarts,
                                quarter_pool: np.ndarray, quarter_fraction: float, threads: int) -> tuple[GameResults, np.ndarray, np.ndarray, np.ndarray]:
    """play_games_quarter split across threads as play_games_threaded splits play_games."""
    shares = [len(games) for games in np.array_split(np.arange(n), 8 * threads)]
    with ThreadPoolExecutor(max_workers=threads) as pool:
        parts = list(pool.map(lambda share: play_games_quarter(share, weights, traces, layout, learning_rate, late_starts, quarter_pool, quarter_fraction), shares))
    results = GameResults(*(np.concatenate(field) for field in zip(*(p[0] for p in parts))))
    return results, np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts]), np.concatenate([p[3] for p in parts])


@njit
def play_game_tidbd(weights: np.ndarray, optimiser: Tidbd, layout: TupleLayout, start: np.uint64, harvest_exponent: int, stats: np.ndarray) -> tuple[int, int, int, np.uint64]:
    """As play_game, learning by AutoStep TIDBD(0): each afterstate is updated once the next move is chosen, as in
    play_game, from its own features, the chosen afterstate's (none when the game is over) and that move's reward.

    Three sets of features are kept and rotated: the trace (the afterstate before the one being updated, empty at a
    game's first update), the afterstate being updated, and the one just chosen. Each is read in the stage of the
    board its move was made from, as when it was chosen.
    """
    board = bb.initial_board() if start == np.uint64(0) else start
    harvested = np.uint64(0)
    harvest_reward = 1 << harvest_exponent if harvest_exponent > 0 else 0
    score = 0
    moves = 0
    reads = len(layout.offsets) * bb.NUM_SYMMETRIES + 1
    indices = np.empty((3, reads), np.int64)
    counts = np.empty((3, reads))
    sizes = np.zeros(3, np.int64)
    work = (np.empty(2 * reads, np.int64), np.empty(2 * reads), np.empty(2 * reads), np.empty(2 * reads))
    trace, current, successor = 0, 1, 2

    while True:
        best_afterstate, best_reward, best_value = _best_move(weights, layout, board)
        game_over = best_value == -np.inf
        sizes[successor] = 0
        if not game_over:
            sizes[successor] = autotidbd.features(layout, best_afterstate, board, indices[successor], counts[successor])
        if moves > 0:
            autotidbd.sparse_step(
                weights, optimiser, 1.0, float(best_reward),
                (indices[current], counts[current], sizes[current]),
                (indices[successor], counts[successor], sizes[successor]),
                (indices[trace], counts[trace], sizes[trace]),
                work, stats,
            )  # fmt: skip
        if game_over:
            return score, bb.max_exponent(board), moves, harvested

        trace, current, successor = current, successor, trace
        score += best_reward
        moves += 1
        board = bb.spawn_tile(best_afterstate)
        if harvest_reward > 0 and harvested == np.uint64(0) and best_reward >= harvest_reward and bb.max_exponent(board) >= harvest_exponent:
            harvested = board


@njit(inline="always")
def lambda_return(rewards: np.ndarray, values: np.ndarray, oldest: int, after: int, ended: bool, lam: float, horizon: int) -> float:
    """Return the truncated λ-return for the afterstate at ring position `oldest`.

    `after` steps follow it in the ring (rewards and afterstate values at those positions). If the
    game has ended, every return longer than those steps is just the rewards collected, since
    nothing more can be scored.
    """
    size = rewards.size
    target = 0.0
    collected = 0.0
    for n in range(1, horizon + 1):
        if n <= after:
            i = (oldest + n) % size
            collected += rewards[i]
            n_step = collected if ended and n == after else collected + values[i]
        else:
            n_step = collected
        weight = (1.0 - lam) * lam ** (n - 1) if n < horizon else lam ** (horizon - 1)
        target += weight * n_step
    return target


@njit
def play_game_lambda(
    weights: np.ndarray,
    traces: CoherenceTraces | None,
    layout: TupleLayout,
    learning_rate: float,
    learn: bool,
    start: np.uint64,
    harvest_exponent: int,
    td_lambda: LambdaReturn,
) -> tuple[int, int, int, np.uint64]:
    """As play_game, but each afterstate learns `horizon` moves later towards its truncated λ-return."""
    horizon = td_lambda.horizon
    size = horizon + 1
    afterstates = np.zeros(size, np.uint64)
    states = np.zeros(size, np.uint64)
    rewards = np.zeros(size)
    values = np.zeros(size)
    oldest = 0
    pending = 0
    board = bb.initial_board() if start == np.uint64(0) else start
    harvested = np.uint64(0)
    harvest_reward = 1 << harvest_exponent if harvest_exponent > 0 else 0
    score = 0
    moves = 0

    while True:
        best_afterstate, best_reward, best_value = _best_move(weights, layout, board)
        if best_value == -np.inf:
            while learn and pending > 0:
                target = lambda_return(rewards, values, oldest, pending - 1, True, td_lambda.lam, horizon)
                _learn(weights, traces, layout, afterstates[oldest], states[oldest], target, learning_rate)
                oldest = (oldest + 1) % size
                pending -= 1
            return score, bb.max_exponent(board), moves, harvested

        newest = (oldest + pending) % size
        afterstates[newest], states[newest], rewards[newest], values[newest] = best_afterstate, board, best_reward, best_value - best_reward
        pending += 1
        if pending == size:
            if learn:
                target = lambda_return(rewards, values, oldest, horizon, False, td_lambda.lam, horizon)
                _learn(weights, traces, layout, afterstates[oldest], states[oldest], target, learning_rate)
            oldest = (oldest + 1) % size
            pending -= 1

        score += best_reward
        moves += 1
        board = bb.spawn_tile(best_afterstate)
        if harvest_reward > 0 and harvested == np.uint64(0) and best_reward >= harvest_reward and bb.max_exponent(board) >= harvest_exponent:
            harvested = board


@njit(nogil=True)
def play_games(
    n: int,
    weights: np.ndarray,
    traces: CoherenceTraces | None,
    layout: TupleLayout,
    learning_rate: float,
    learn: bool,
    late_starts: LateStarts | None = None,
    td_lambda: LambdaReturn | None = None,
    guide: SearchGuide | None = None,
    tidbd: Tidbd | None = None,
    goal: Goal | None = None,
    expected_empty: int = 0,
    afterstate_starts: AfterstateStarts | None = None,
    update_all: bool = False,
    frozen: np.ndarray | None = None,
) -> GameResults:
    """Play n games, starting a share of them from `late_starts` if given, learning by TD(λ) if `td_lambda` is,
    searching some late decisions if `guide` is, learning by AutoStep TIDBD if `tidbd` is (and `learn`), and ending
    each game on the move that makes the `goal` tile if one is given. A share of `afterstate_starts`, if given, comes
    first, and the other games start as `late_starts` has them. With `update_all`, every legal afterstate learns
    (play_game_all), from the `frozen` weights if given.

    Releases the GIL, so several threads can run it at once on the same weights.
    """
    scores = np.zeros(n, np.int64)
    max_exponents = np.zeros(n, np.int64)
    moves = np.zeros(n, np.int64)
    synthetic = np.zeros(n, np.bool_)
    harvested = np.zeros(n, np.uint64)
    from_afterstate = np.zeros(n, np.bool_)
    stats = np.zeros(len(autotidbd.STATS))
    for i in range(n):
        start = np.uint64(0)
        start_state = np.uint64(0)
        harvest_exponent = 0
        if afterstate_starts is not None:
            if np.random.random() < afterstate_starts.fraction:
                chosen = np.random.randint(afterstate_starts.afterstates.size)
                start, start_state = afterstate_starts.afterstates[chosen], afterstate_starts.states[chosen]
                synthetic[i] = True
                from_afterstate[i] = True
        if late_starts is not None:
            harvest_exponent = late_starts.harvest_exponent
            if from_afterstate[i]:
                harvest_exponent = 0
            elif late_starts.pool.size > 0 and np.random.random() < late_starts.fraction:
                start = late_starts.pool[np.random.randint(late_starts.pool.size)]
                # Synthetic games don't donate positions, so starts aren't upgraded again and again
                harvest_exponent = 0
                synthetic[i] = True
        if tidbd is not None and learn:
            game = play_game_tidbd(weights, tidbd, layout, start, harvest_exponent, stats)
        elif update_all:
            game = play_game_all(weights, frozen, traces, layout, learning_rate, learn, start, harvest_exponent)
        elif td_lambda is None:
            game = play_game(weights, traces, layout, learning_rate, learn, start, harvest_exponent, guide, goal, expected_empty, start_state)
        else:
            game = play_game_lambda(weights, traces, layout, learning_rate, learn, start, harvest_exponent, td_lambda)
        scores[i], max_exponents[i], moves[i], harvested[i] = game
    return GameResults(scores, max_exponents, moves, synthetic, harvested, stats, from_afterstate)


def play_games_threaded(
    n: int,
    weights: np.ndarray,
    traces: CoherenceTraces | None,
    layout: TupleLayout,
    learning_rate: float,
    learn: bool,
    late_starts: LateStarts | None,
    threads: int,
    td_lambda: LambdaReturn | None = None,
    guide: SearchGuide | None = None,
    tidbd: Tidbd | None = None,
    goal: Goal | None = None,
    expected_empty: int = 0,
    afterstate_starts: AfterstateStarts | None = None,
    update_all: bool = False,
    frozen: np.ndarray | None = None,
) -> GameResults:
    """Play n games split across `threads` threads, which update the shared weights without locks."""
    # Game lengths vary a lot, so small shares handed out as threads free up keep every thread busy
    shares = [len(games) for games in np.array_split(np.arange(n), 8 * threads)]
    with ThreadPoolExecutor(max_workers=threads) as pool:
        parts = list(pool.map(lambda share: play_games(share, weights, traces, layout, learning_rate, learn, late_starts, td_lambda, guide, tidbd, goal, expected_empty, afterstate_starts, update_all, frozen), shares))
    return GameResults(*(np.concatenate(field) for field in zip(*parts)))


@njit
def upgrade_all(boards: np.ndarray) -> np.ndarray:
    """Upgrade each board above its largest gap, keeping only those that changed."""
    upgraded = np.zeros(boards.size, dtype=np.uint64)
    kept = 0
    for board in boards:
        candidate = bb.upgrade(board)
        if candidate != board:
            upgraded[kept] = candidate
            kept += 1
    return upgraded[:kept]


def train(
    resume_from: str | Path | None = None,
    total_games: int | None = None,
    snapshot_at: list[int] | None = None,
    settings: NTupleSettings | None = None,
    coherence_scale: float | None = None,
    optimistic_unvisited: float | None = None,
    fork_normalisation: bool = False,
) -> TrainingSummary:
    """Train until total_games have been played, including any in the resumed checkpoint.

    fork_normalisation lets a checkpoint trained with AutoTIDBD's published global normalisation carry on under a
    local rule (TIDBD_NORMALISATION), keeping every step size as it stands, and with it another normaliser decay or
    meta-rate if the settings ask for them. Without it, and in the other direction always, a checkpoint only resumes
    with the rules and settings it was trained with.

    coherence_scale multiplies the resumed temporal coherence sums. 0 resets them, giving every weight back
    its full rate. A fraction keeps each weight's rate for now but lets new errors move it sooner, since
    a rate depends on the ratio of the two sums.

    optimistic_unvisited sets every weight that training has never updated (still exactly 0) to this
    value, so positions made of unexplored patterns look promising and greedy play seeks them out.

    The network is also saved as games_<n>.npz at each game count in snapshot_at, and each call is
    recorded as a session in the run's manifest. Ctrl-C saves and stops. Refuses to start if another
    process is already training into the same output folder.
    """
    settings = settings or get_ntuple_settings()
    with run_lock(Path(settings.OUTPUT_DIR)):
        return _train(resume_from, total_games, snapshot_at, settings, coherence_scale, optimistic_unvisited, fork_normalisation)


def _train(
    resume_from: str | Path | None,
    total_games: int | None,
    snapshot_at: list[int] | None,
    settings: NTupleSettings,
    coherence_scale: float | None,
    optimistic_unvisited: float | None,
    fork_normalisation: bool = False,
) -> TrainingSummary:
    total_games = settings.TRAINING_GAMES if total_games is None else total_games
    snapshots = sorted(set(settings.SNAPSHOT_AT if snapshot_at is None else snapshot_at))
    checkpoint_dir = Path(settings.CHECKPOINT_DIR)
    checkpoint_path = checkpoint_dir / CHECKPOINT_NAME
    output_dir = Path(settings.OUTPUT_DIR)
    history_path = output_dir / HISTORY_NAME

    network, progress = _load_or_create(resume_from, settings)
    traces = _load_or_create_traces(resume_from, network, settings)
    tidbd, tidbd_totals = _load_or_create_tidbd(resume_from, network, settings, coherence_scale, optimistic_unvisited, fork_normalisation)
    if optimistic_unvisited is not None:
        unvisited = network.weights == 0
        network.weights[unvisited] = optimistic_unvisited
        print(f"{unvisited.sum():,} never-updated weights ({unvisited.mean():.1%}) set to {optimistic_unvisited:g}")
    if coherence_scale is not None and traces is not None:
        traces.errors[:] *= coherence_scale
        traces.abs_errors[:] *= coherence_scale
        print("Temporal coherence sums reset: every weight starts back at the full rate" if coherence_scale == 0 else f"Temporal coherence sums scaled by {coherence_scale}")
    start_games = progress.games_played
    if resume_from is None:
        history_path.unlink(missing_ok=True)
    manifest = RunManifest(name=output_dir.name) if resume_from is None else RunManifest.load_or_create(output_dir)
    session = TrainingSession(
        command=command_line(),
        settings=settings.model_dump(mode="json") | {"TRAINING_GAMES": total_games, "SNAPSHOT_AT": snapshots},
        resumed_from=None if resume_from is None else str(resume_from),
        resumed_from_sha256=None if resume_from is None else file_sha256(Path(resume_from)),
        environment=Environment.capture(),
        started_at=now(),
        started_with=_counts(progress),
    )
    cpu_start = time.process_time()
    manifest.sessions.append(session)
    manifest.save(output_dir)

    # Offset by games played so a resumed run doesn't replay the same tile spawns
    bb.seed(settings.SEED + progress.games_played)
    schedule = f" decaying to {settings.LEARNING_RATE_END}" if settings.LEARNING_RATE_END is not None else ""
    coherence = ", temporal coherence" if settings.TEMPORAL_COHERENCE else ""
    if settings.TEMPORAL_COHERENCE and settings.TC_DECAY < 1:
        coherence += f" decaying by {settings.TC_DECAY}"
    if settings.LAMBDA > 0:
        schedule_end = f" to {settings.LAMBDA_END}" if settings.LAMBDA_END is not None else ""
        coherence += f", TD(λ={settings.LAMBDA}{schedule_end}) over {settings.LAMBDA_HORIZON} moves"
    threads = f", {settings.THREADS} threads after {settings.THREADS_AFTER:,} games" if settings.THREADS > 1 else ""
    rule = f"lr {settings.LEARNING_RATE}{schedule}{coherence}"
    if tidbd is not None:
        rule = f"AutoStep TIDBD(0) from rate {settings.TIDBD_INITIAL_ALPHA}, θ {tidbd.theta}, τ {tidbd.tau:g}, {settings.TIDBD_NORMALISATION} normalisation"
        if tidbd.mean_decay > 0:
            rule += f", mean normaliser with decay {tidbd.mean_decay:g}"
    print(f"Training {settings.NETWORK} n-tuple network ({network.weights.size:,} weights) to {total_games:,} games, {rule}{threads}")
    late_starts = _late_starts(settings)
    quarter = settings.QUARTER_START_FRACTION > 0
    if quarter:
        if late_starts is None:
            late_starts = LateStarts(np.zeros(0, dtype=np.uint64), 0.0, 0)
        # The genuine quarter pool (Stream G2): boards and, per board, the donor game's number, the games played when it
        # was donated and how often a restart has used it. Not checkpointed: every session starts it empty.
        quarter_pool = {"boards": np.zeros(0, np.uint64), "donor": np.zeros(0, np.int64), "age": np.zeros(0, np.int64), "reuse": np.zeros(0, np.int64)}
        quarter_evicted, quarter_retired = 0, []
        print(f"{settings.QUARTER_START_FRACTION:.0%} of the games restart from genuine quarter arrivals of this run's own ordinary games "
              f"(pool of {settings.QUARTER_POOL:,}, used from {settings.QUARTER_MIN_POOL:,}), one draw a game with {late_starts.fraction:.0%} synthetic starts")
    td_lambda = _td_lambda(settings)
    guide = _search_guide(settings, network)
    if guide is not None:
        if td_lambda is not None:
            raise ValueError("search guidance works with TD(0) only, so LAMBDA must be 0")
        print(f"Searching {guide.depth} moves ahead at decisions from boards with {settings.GUIDE_TILE} or more and a greedy margin in "
              f"[{guide.margin_low:.3g}, {guide.margin_high:.3g})" + (f", with ranking updates of {guide.rank_step} from a preference of {guide.rank_min_gap:.3g}" if guide.rank_step > 0 else ""))
    if not 1 <= settings.THREADS <= (os.cpu_count() or 1):
        raise ValueError(f"THREADS must be between 1 and {os.cpu_count()}, not {settings.THREADS}")
    # Compile before timing starts, otherwise the first batch's games/s includes compilation
    goal = None
    if settings.GOAL_TILE is not None:
        goal = Goal(settings.GOAL_TILE.bit_length() - 1, settings.GOAL_VALUE, settings.DOWNGRADE_TILE is None or settings.DOWNGRADE_TILE > settings.GOAL_TILE)
        print(f"Every game ends on the move that makes {settings.GOAL_TILE}, worth {settings.GOAL_VALUE:,.0f} after its reward" + ("" if goal.learned else " (its afterstates are not learned)"))
    if settings.SMALL_TABLES and (tidbd is not None or guide is not None):
        raise ValueError("SMALL_TABLES works with plain TD(0), TD(λ) or TC only")
    expected = settings.EXPECTED_BACKUP_EMPTY
    if expected > 0:
        if td_lambda is not None or tidbd is not None or guide is not None or goal is not None:
            raise ValueError("EXPECTED_BACKUP_EMPTY works with plain TD(0) or TC only")
        print(f"Afterstates with at most {expected} empty cells learn towards the expectation over every spawn")
    afterstate_starts = _afterstate_starts(settings)
    if afterstate_starts is not None:
        print(f"{afterstate_starts.fraction:.0%} of the games start from the {afterstate_starts.afterstates.size:,} afterstates of {settings.AFTERSTATE_POOL}")
    update_all, frozen, synced_at = settings.UPDATE_ALL, None, progress.games_played
    if update_all:
        if settings.TARGET_SYNC_GAMES > 0:
            frozen = network.weights.copy()
        print("Every legal afterstate learns towards the expectation over every spawn" + ("" if frozen is None else f", valued by a copy of the weights refreshed every {settings.TARGET_SYNC_GAMES:,} games"))
    play_games(0, network.weights, traces, network.layout, settings.LEARNING_RATE, True, late_starts, td_lambda, guide, tidbd, goal, expected, afterstate_starts, update_all, frozen)

    interrupted = False
    try:
        while progress.games_played < total_games:
            stops = [total_games, *(s for s in snapshots if s > progress.games_played)]
            if settings.THREADS > 1 and settings.THREADS_AFTER > progress.games_played:
                stops.append(settings.THREADS_AFTER)
            batch = min(settings.LOG_EVERY, min(stops) - progress.games_played)
            progress.learning_rate = learning_rate_at(settings, start_games, total_games, progress.games_played)
            if td_lambda is not None:
                td_lambda = td_lambda._replace(lam=lambda_at(settings, start_games, total_games, progress.games_played))
            threaded = settings.THREADS > 1 and progress.games_played >= settings.THREADS_AFTER
            if frozen is not None and progress.games_played - synced_at >= settings.TARGET_SYNC_GAMES:
                np.copyto(frozen, network.weights)
                synced_at = progress.games_played
            started = time.monotonic()
            if quarter:
                active = quarter_pool["boards"] if quarter_pool["boards"].size >= settings.QUARTER_MIN_POOL else np.zeros(0, np.uint64)
                if threaded:
                    results, category, donated, used = play_games_quarter_threaded(batch, network.weights, traces, network.layout, progress.learning_rate, late_starts,
                                                                                   active, settings.QUARTER_START_FRACTION, settings.THREADS)
                else:
                    results, category, donated, used = play_games_quarter(batch, network.weights, traces, network.layout, progress.learning_rate, late_starts,
                                                                          active, settings.QUARTER_START_FRACTION)
                np.add.at(quarter_pool["reuse"], used[used >= 0], 1)
                new = np.flatnonzero((category == 0) & (donated != 0))
                size_before = quarter_pool["boards"].size + new.size
                overflow = max(0, size_before - settings.QUARTER_POOL)
                quarter_retired.extend(quarter_pool["reuse"][:overflow].tolist())  # how often each evicted board was used
                for key, values in (("boards", donated[new]), ("donor", progress.games_played + new), ("age", np.full(new.size, progress.games_played)), ("reuse", np.zeros(new.size, np.int64))):
                    quarter_pool[key] = np.concatenate([quarter_pool[key], values.astype(quarter_pool[key].dtype)])[-settings.QUARTER_POOL:]
                quarter_evicted += size_before - quarter_pool["boards"].size
                _append_category_history(output_dir / CATEGORY_HISTORY_NAME, progress.games_played + batch, results, category,
                                         (quarter_pool["boards"].size, new.size, size_before - quarter_pool["boards"].size, active.size > 0))
            elif threaded:
                results = play_games_threaded(
                    batch, network.weights, traces, network.layout, progress.learning_rate, True, late_starts, settings.THREADS, td_lambda, guide, tidbd, goal, expected, afterstate_starts, update_all, frozen
                )
            else:
                results = play_games(batch, network.weights, traces, network.layout, progress.learning_rate, True, late_starts, td_lambda, guide, tidbd, goal, expected, afterstate_starts, update_all, frozen)
            if tidbd is not None:
                batch_stats = autotidbd.combine_stats(results.stats)
                if batch_stats[autotidbd.NON_FINITE] > 0:
                    # Stop before a checkpoint is written, so the last one saved is still sound
                    raise FloatingPointError(f"{int(batch_stats[autotidbd.NON_FINITE])} updates had a non-finite TD error in the batch after {progress.games_played:,} games")
                tidbd_totals[:] = autotidbd.combine_stats(np.stack([tidbd_totals, batch_stats]))
            if late_starts is not None and settings.START_POOL is None:
                if not quarter:
                    _append_category_history(output_dir / CATEGORY_HISTORY_NAME, progress.games_played + batch, results, results.synthetic.astype(np.int64), None)
                late_starts = late_starts._replace(pool=_grow_pool(late_starts.pool, results, settings.LATE_START_POOL))
            progress.games_played += batch
            progress.moves_played += int(results.moves.sum())

            row = TrainingHistoryRow.from_results(progress.games_played, progress.moves_played, results, time.monotonic() - started)
            print(row, flush=True)
            _append_history(history_path, row)
            if guide is not None:
                _append_guide_history(output_dir / GUIDE_HISTORY_NAME, progress.games_played, guide.counts)
                guide.counts[:] = 0
            if tidbd is not None:
                _append_optimizer_history(output_dir / OPTIMIZER_HISTORY_NAME, progress, results, batch_stats, tidbd, settings, time.monotonic() - started, threaded)

            extra = None if tidbd is None else autotidbd.checkpoint_arrays(tidbd, settings.TIDBD_INITIAL_ALPHA, tidbd_totals)
            if progress.games_played in snapshots:
                # A TIDBD snapshot carries four more arrays the size of the weights, so it's compressed: slower, but kept for good
                _save_checkpoint(network, checkpoint_dir / f"games_{progress.games_played}.npz", progress, traces, extra, compress=tidbd is not None)
                if tidbd is not None:
                    _save_rate_diagnostics(output_dir / OPTIMIZER_STATS_DIR, progress, tidbd, tidbd_totals, settings)
            if progress.games_played % settings.CHECKPOINT_EVERY == 0 and progress.games_played < total_games:
                _save_checkpoint(network, checkpoint_path, progress, traces, extra)
    except KeyboardInterrupt:
        interrupted = True
        print(f"\nStopped at {progress.games_played:,} games")

    extra = None if tidbd is None else autotidbd.checkpoint_arrays(tidbd, settings.TIDBD_INITIAL_ALPHA, tidbd_totals)
    _save_checkpoint(network, checkpoint_path, progress, traces, extra)
    if quarter:
        # A record of the session's pool as it ended (never reloaded: the next session starts it empty)
        np.savez(output_dir / f"quarter_pool_{progress.games_played}.npz", evicted=quarter_evicted, retired_reuse=np.array(quarter_retired, np.int64), **quarter_pool)
    session.finished_at, session.finished_with, session.interrupted = now(), _counts(progress), interrupted
    session.cpu_seconds = time.process_time() - cpu_start
    session.peak_memory_gb = _peak_memory_gb()
    manifest.save(output_dir)
    return TrainingSummary(games_played=progress.games_played, checkpoint_path=checkpoint_path, interrupted=interrupted)


def _load_or_create(resume_from: str | Path | None, settings: NTupleSettings) -> tuple[NTupleNetwork, CheckpointMetadata]:
    """Return the network and how much training it has had, recording the learning setup used from now on."""
    learning = {"learning_rate": settings.LEARNING_RATE, "temporal_coherence": settings.TEMPORAL_COHERENCE, "optimizer": settings.OPTIMIZER}
    if settings.OPTIMIZER == "autotidbd":
        learning["learning_rate"] = settings.TIDBD_INITIAL_ALPHA
        if settings.TIDBD_NORMALISATION != "global":
            learning["optimizer"] = f"autotidbd-{settings.TIDBD_NORMALISATION}"
        if settings.TIDBD_NORMALISER_DECAY > 0:
            learning["optimizer"] = str(learning["optimizer"]) + "-mean"
    if settings.DOWNGRADE_TILE is not None and settings.DOWNGRADE_TILE & (settings.DOWNGRADE_TILE - 1):
        raise ValueError(f"DOWNGRADE_TILE must be a power of two, not {settings.DOWNGRADE_TILE}")
    if settings.SCALE_WHEN_DOWNGRADED and not (settings.SCALE_FEATURE and settings.DOWNGRADE_TILE):
        raise ValueError("SCALE_WHEN_DOWNGRADED needs SCALE_FEATURE and DOWNGRADE_TILE")
    if settings.STAGE_TILE is not None and settings.STAGE_TILE & (settings.STAGE_TILE - 1):
        raise ValueError(f"STAGE_TILE must be a power of two, not {settings.STAGE_TILE}")
    if settings.STAGE_DOWNGRADE_TILE is not None and settings.STAGE_TILE is None:
        raise ValueError("STAGE_DOWNGRADE_TILE needs STAGE_TILE")
    features = {
        "downgrade_tile": settings.DOWNGRADE_TILE,
        "scale_feature": settings.SCALE_FEATURE,
        "scale_when_downgraded": settings.SCALE_WHEN_DOWNGRADED,
        "stage_tile": settings.STAGE_TILE,
    } | ({} if settings.STAGE_DOWNGRADE_TILE is None else {"stage_downgrade_tile": settings.STAGE_DOWNGRADE_TILE}) \
      | ({} if settings.SCALE_RATE == 1.0 else {"scale_rate": settings.SCALE_RATE}) | ({"scale_skip_empty": True} if settings.SCALE_SKIP_EMPTY else {}) \
      | ({} if settings.SCALE_BELOW_TILE is None else {"scale_below_tile": settings.SCALE_BELOW_TILE}) | ({"scale_by_state": True} if settings.SCALE_BY_STATE else {}) \
      | ({"downgrade_repeat": True} if settings.DOWNGRADE_REPEAT else {}) | ({"small_tables": True} if settings.SMALL_TABLES else {}) \
      | ({"small_overflow": settings.SMALL_OVERFLOW} if settings.SMALL_OVERFLOW else {}) | ({} if settings.SMALL_LIMIT_TILE == 128 else {"small_limit_tile": settings.SMALL_LIMIT_TILE}) \
      | ({} if settings.SMALL_CONTEXTS == 1 else {"small_contexts": settings.SMALL_CONTEXTS}) | ({"small_ninth": True} if settings.SMALL_NINTH else {}) \
      | ({} if settings.SMALL_OVERFLOW_RATE == 1.0 else {"small_overflow_rate": settings.SMALL_OVERFLOW_RATE}) \
      | ({"small_shapes": [[list(cells), tile] for cells, tile in parse_shapes(settings.SMALL_SHAPES)]} if settings.SMALL_SHAPES else {}) \
      | ({} if settings.DOWNGRADE_RULE == "gap" else {"downgrade_rule": settings.DOWNGRADE_RULE})
    if resume_from is None:
        network = NTupleNetwork(
            NETWORKS[settings.NETWORK],
            downgrade_tile=settings.DOWNGRADE_TILE,
            scale_feature=settings.SCALE_FEATURE,
            scale_when_downgraded=settings.SCALE_WHEN_DOWNGRADED,
            stage_tile=settings.STAGE_TILE,
            stage_downgrade_tile=settings.STAGE_DOWNGRADE_TILE,
            scale_rate=settings.SCALE_RATE,
            scale_skip_empty=settings.SCALE_SKIP_EMPTY,
            scale_below_tile=settings.SCALE_BELOW_TILE,
            scale_by_state=settings.SCALE_BY_STATE,
            downgrade_repeat=settings.DOWNGRADE_REPEAT,
            small_tables=settings.SMALL_TABLES,
            small_overflow=settings.SMALL_OVERFLOW,
            small_limit_tile=settings.SMALL_LIMIT_TILE,
            small_contexts=settings.SMALL_CONTEXTS,
            small_ninth=settings.SMALL_NINTH,
            small_overflow_rate=settings.SMALL_OVERFLOW_RATE,
            small_shapes=parse_shapes(settings.SMALL_SHAPES),
            downgrade_rule=settings.DOWNGRADE_RULE,
        )
        return network, CheckpointMetadata(games_played=0, moves_played=0, **learning)

    network, metadata = NTupleNetwork.load(resume_from)
    if settings.DOWNGRADE_REPEAT and not network.downgrade_repeat:  # the same tables, read for more boards
        network = NTupleNetwork(network.tuples, network.weights, **network.features | {"downgrade_repeat": True})
    if network_name(network.tuples) != settings.NETWORK:
        raise ValueError(f"{resume_from} holds a {network_name(network.tuples) or 'custom'} network, not {settings.NETWORK}: set NTUPLE_NETWORK to match")
    if network.features != features:
        raise ValueError(f"{resume_from} was trained with {network.features}: set the settings to match")
    print(f"Resuming from {resume_from} at {metadata.games_played:,} games")
    return network, metadata.model_copy(update=learning)


def _load_or_create_traces(resume_from: str | Path | None, network: NTupleNetwork, settings: NTupleSettings) -> CoherenceTraces | None:
    """Return the coherence traces to train with: None if temporal coherence is off, else resumed or fresh."""
    if not settings.TEMPORAL_COHERENCE:
        return None
    if not 0 < settings.TC_DECAY <= 1:
        raise ValueError(f"TC_DECAY must be in (0, 1], not {settings.TC_DECAY}")
    resumed = load_traces(resume_from) if resume_from is not None else None
    traces = resumed if resumed is not None else CoherenceTraces.zeros(network.weights.size)
    return traces._replace(decay=settings.TC_DECAY)


def _load_or_create_tidbd(
    resume_from: str | Path | None,
    network: NTupleNetwork,
    settings: NTupleSettings,
    coherence_scale: float | None,
    optimistic_unvisited: float | None,
    fork_normalisation: bool = False,
) -> tuple[Tidbd | None, np.ndarray]:
    """Return AutoStep TIDBD's state and the run's optimiser counters so far, resumed or fresh, or (None, zeros) for other rules.

    A resumed checkpoint must hold the optimiser's state, made with these settings: there's no starting it afresh
    part-way, which would be a reset of every learned rate.
    """
    totals = np.zeros(len(autotidbd.STATS))
    if settings.OPTIMIZER != "autotidbd":
        return None, totals
    clashes = {
        "LAMBDA": settings.LAMBDA > 0,
        "GUIDE_DEPTH": settings.GUIDE_DEPTH > 0,
        "LEARNING_RATE_END": settings.LEARNING_RATE_END is not None,
        "--reset-coherence/--coherence-scale": coherence_scale is not None,
        "--optimistic-unvisited": optimistic_unvisited is not None,
    }
    if any(clashes.values()):
        raise ValueError(f"OPTIMIZER=autotidbd doesn't work with {', '.join(name for name, set_ in clashes.items() if set_)}")
    local, proportional = settings.TIDBD_NORMALISATION != "global", settings.TIDBD_NORMALISATION == "proportional"
    asked = {"initial_alpha": settings.TIDBD_INITIAL_ALPHA, "theta": settings.TIDBD_META_RATE, "tau": settings.TIDBD_TAU, "normalisation": settings.TIDBD_NORMALISATION, "normaliser_decay": settings.TIDBD_NORMALISER_DECAY}  # noqa: E501
    if resume_from is None:
        if fork_normalisation:
            raise ValueError("fork_normalisation needs a checkpoint to fork from")
        return Tidbd.create(network.weights.size, settings.TIDBD_INITIAL_ALPHA, settings.TIDBD_META_RATE, settings.TIDBD_TAU, local=local, proportional=proportional, mean_decay=settings.TIDBD_NORMALISER_DECAY), totals  # noqa: E501
    loaded = autotidbd.load(resume_from)
    if loaded is None:
        raise ValueError(f"{resume_from} holds no AutoTIDBD state, so training can't resume from it with OPTIMIZER=autotidbd")
    optimiser, initial_alpha, totals = loaded
    saved = {"initial_alpha": initial_alpha, "theta": optimiser.theta, "tau": optimiser.tau, "normalisation": autotidbd.normalisation(optimiser), "normaliser_decay": optimiser.mean_decay}
    if fork_normalisation:
        # The published rules (global normalisation, the listing's normaliser) can be left for the experimental ones, not the reverse
        if saved | {"theta": asked["theta"]} != asked | {"normalisation": "global", "normaliser_decay": 0.0} or not local:
            raise ValueError(f"a fork goes from global to local normalisation, with at most the normaliser's decay and the meta-rate changed besides, not from {saved} to {asked}")
        # Every step size stays exactly as it is: the shared offset is kept, and from here on is never moved
        optimiser = optimiser._replace(local=True, proportional=proportional, mean_decay=settings.TIDBD_NORMALISER_DECAY, theta=settings.TIDBD_META_RATE)
        if saved["theta"] != asked["theta"]:
            print(f"Meta-rate θ changed from {saved['theta']} to {asked['theta']}")
        print(f"Forked to {settings.TIDBD_NORMALISATION} normalisation, keeping the shared offset of {optimiser.shared[0]:.4f} fixed from here on")
    elif saved != asked:
        raise ValueError(f"{resume_from} was trained with AutoTIDBD settings {saved}, not {asked}: set the settings to match")
    if optimiser.rates.shape[0] != network.weights.size:
        raise ValueError(f"{resume_from}'s AutoTIDBD state doesn't match its weights")
    return optimiser, totals


def _peak_memory_gb() -> float:
    """The process's peak resident memory. macOS reports it in bytes, Linux in kilobytes."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024) / 1e9


def _append_optimizer_history(
    path: Path, progress: CheckpointMetadata, results: GameResults, stats: np.ndarray, optimiser: Tidbd, settings: NTupleSettings, seconds: float, threaded: bool
) -> None:
    """Add a batch's game lengths, speed, memory, optimiser counters and sampled step sizes to the run's optimiser history."""
    rates = autotidbd.rate_diagnostics(optimiser, settings.TIDBD_INITIAL_ALPHA, RATE_SAMPLE_EVERY)
    visited = rates["alpha_visited"]
    moves_p10, moves_p50, moves_p90 = np.percentile(results.moves, [10, 50, 90])
    row = {
        "games": progress.games_played,
        "moves": progress.moves_played,
        "ordinary_games": int((~results.synthetic).sum()),
        "synthetic_games": int(results.synthetic.sum()),
        "threads": settings.THREADS if threaded else 1,
        "seconds": round(seconds, 3),
        "moves_per_second": round(float(results.moves.sum()) / max(seconds, 1e-9)),
        "moves_p10": int(moves_p10),
        "moves_p50": int(moves_p50),
        "moves_p90": int(moves_p90),
        "peak_memory_gb": round(_peak_memory_gb(), 3),
        **{name: float(value) for name, value in zip(autotidbd.STATS, stats)},
        "log_offset": float(optimiser.shared[0]),
        "sampled_visited_share": rates["visited"] / rates["weights"],
        "sampled_alpha_p10": visited.get("p10"),
        "sampled_alpha_median": visited.get("median"),
        "sampled_alpha_p90": visited.get("p90"),
        "sampled_increased": rates.get("visited_increased"),
        "sampled_decreased": rates.get("visited_decreased"),
    }
    new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def _save_rate_diagnostics(directory: Path, progress: CheckpointMetadata, optimiser: Tidbd, totals: np.ndarray, settings: NTupleSettings) -> None:
    """Save the distribution of every weight's step size at a snapshot, with the run's optimiser counters so far."""
    directory.mkdir(parents=True, exist_ok=True)
    report = {"games": progress.games_played, "moves": progress.moves_played, "totals": dict(zip(autotidbd.STATS, totals.tolist()))}
    report |= autotidbd.rate_diagnostics(optimiser, settings.TIDBD_INITIAL_ALPHA)
    (directory / f"games_{progress.games_played}.json").write_text(json.dumps(report, indent=2) + "\n")


def _search_guide(settings: NTupleSettings, network: NTupleNetwork) -> SearchGuide | None:
    """Return the search guidance for training, or None if GUIDE_DEPTH is 0."""
    if settings.GUIDE_DEPTH == 0:
        return None
    return SearchGuide(settings.GUIDE_DEPTH, settings.GUIDE_TILE.bit_length() - 1, settings.GUIDE_MARGIN_LOW, settings.GUIDE_MARGIN_HIGH,
                       settings.RANK_STEP, settings.RANK_MARGIN, settings.RANK_MIN_GAP, network.n_features, np.zeros(len(GUIDE_COLUMNS), np.int64))


def _append_guide_history(path: Path, games: int, counts: np.ndarray) -> None:
    """Add a batch's search counts to the run's guide history, with a header if it's new."""
    new = not path.exists()
    with open(path, "a") as f:
        if new:
            f.write(",".join(("games", *GUIDE_COLUMNS)) + "\n")
        f.write(",".join(str(int(v)) for v in (games, *counts)) + "\n")


def learning_rate_at(settings: NTupleSettings, start_games: int, total_games: int, games_played: int) -> float:
    """Return the rate for the next batch, decaying geometrically over the session if LEARNING_RATE_END is set."""
    if settings.LEARNING_RATE_END is None or total_games <= start_games:
        return settings.LEARNING_RATE
    progress = (games_played - start_games) / (total_games - start_games)
    return settings.LEARNING_RATE * (settings.LEARNING_RATE_END / settings.LEARNING_RATE) ** progress


def _td_lambda(settings: NTupleSettings) -> LambdaReturn | None:
    """Return the TD(λ) settings, or None for plain TD(0)."""
    lambdas = [settings.LAMBDA] if settings.LAMBDA_END is None else [settings.LAMBDA, settings.LAMBDA_END]
    if not all(0 <= lam <= 1 for lam in lambdas) or settings.LAMBDA_HORIZON < 1:
        raise ValueError(f"LAMBDA and LAMBDA_END must be between 0 and 1 and LAMBDA_HORIZON at least 1, not {lambdas} and {settings.LAMBDA_HORIZON}")
    return LambdaReturn(settings.LAMBDA, settings.LAMBDA_HORIZON) if settings.LAMBDA > 0 else None


def lambda_at(settings: NTupleSettings, start_games: int, total_games: int, games_played: int) -> float:
    """Return λ for the next batch, moving linearly from LAMBDA to LAMBDA_END over the session if it's set."""
    if settings.LAMBDA_END is None or total_games <= start_games:
        return settings.LAMBDA
    progress = (games_played - start_games) / (total_games - start_games)
    return settings.LAMBDA + (settings.LAMBDA_END - settings.LAMBDA) * progress


def _late_starts(settings: NTupleSettings) -> LateStarts | None:
    """Return an empty pool of synthetic starts if they're enabled, or the fixed START_POOL that a START_POOL_FRACTION of games start from.
    The synthetic pool isn't checkpointed: a resumed run refills it."""
    if settings.START_POOL is not None:
        if settings.LATE_START_FRACTION > 0:
            raise ValueError("START_POOL replaces synthetic late starts, so LATE_START_FRACTION must be 0")
        pool = np.load(settings.START_POOL).astype(np.uint64)
        if pool.size == 0 or (pool == 0).any():
            raise ValueError(f"{settings.START_POOL} must hold boards, none of them empty")
        # No game donates, so the pool stays exactly as loaded
        return LateStarts(pool, settings.START_POOL_FRACTION, 0)
    if settings.LATE_START_FRACTION <= 0:
        return None
    if settings.LATE_START_TILE & (settings.LATE_START_TILE - 1):
        raise ValueError(f"LATE_START_TILE must be a power of two, not {settings.LATE_START_TILE}")
    if settings.LATE_START_TILE.bit_length() - 1 >= bb.MAX_EXPONENT - 1:
        # upgrade() leaves such boards alone, since doubled they could need two 32768s merged, so no starts would ever be made
        raise ValueError(f"LATE_START_TILE must be below {1 << (bb.MAX_EXPONENT - 1)}, not {settings.LATE_START_TILE}: its positions can't be doubled")
    return LateStarts(np.zeros(0, dtype=np.uint64), settings.LATE_START_FRACTION, settings.LATE_START_TILE.bit_length() - 1)


def _afterstate_starts(settings: NTupleSettings) -> AfterstateStarts | None:
    """Return the AFTERSTATE_POOL's rows, if one is set, each checked to be a board and the afterstate of a move from it."""
    if settings.AFTERSTATE_POOL is None:
        return None
    rows = np.load(settings.AFTERSTATE_POOL).astype(np.uint64)
    if rows.ndim != 2 or rows.shape[1] != 2 or len(rows) == 0:
        raise ValueError(f"{settings.AFTERSTATE_POOL} must hold rows of (board, afterstate)")
    for state, afterstate in rows:
        if state == afterstate or not any(bb.move(state, action)[0] == afterstate for action in range(bb.NUM_ACTIONS)):
            raise ValueError(f"{settings.AFTERSTATE_POOL}: {int(afterstate):#018x} is not the afterstate of a move from {int(state):#018x}")
    return AfterstateStarts(np.ascontiguousarray(rows[:, 0]), np.ascontiguousarray(rows[:, 1]), settings.AFTERSTATE_POOL_FRACTION)


def _grow_pool(pool: np.ndarray, results: GameResults, size: int) -> np.ndarray:
    """Add upgraded versions of the batch's donated positions to the pool, keeping the newest `size`."""
    donated = results.harvested[(results.harvested != 0) & ~results.synthetic]
    return np.concatenate([pool, upgrade_all(donated)])[-size:]


def _append_category_history(path: Path, games: int, results: GameResults, category: np.ndarray, pool: tuple[int, int, int, bool] | None) -> None:
    """One row per start category (0 ordinary, 1 synthetic, 2 genuine quarter restart) for the batch ending at `games`:
    games, moves (environment transitions), mean rewards after the start, and how many reached 16384 and 32768. With
    `pool` (Stream G2): the quarter pool's size after the batch, boards added and evicted, and whether it was in use."""
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["games", "category", "n", "moves", "score_sum", "reach_16384", "reach_32768", "pool_size", "pool_added", "pool_evicted", "pool_active"])
        for c in range(3):
            m = category == c
            if c == 2 and pool is None:
                continue
            writer.writerow([games, c, int(m.sum()), int(results.moves[m].sum()), int(results.scores[m].sum()), int((results.max_exponents[m] >= 14).sum()),
                             int((results.max_exponents[m] >= 15).sum()), *(("", "", "", "") if pool is None else (pool[0], pool[1], pool[2], int(pool[3])))])


def _counts(progress: CheckpointMetadata) -> dict[str, int]:
    return {"games_played": progress.games_played, "moves_played": progress.moves_played}


def _append_history(path: Path, row: TrainingHistoryRow) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    # A resumed run keeps its file's columns, so histories from before a column was added stay aligned
    fields = list(TrainingHistoryRow.model_fields) if is_new else path.open().readline().strip().split(",")
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if is_new:
            writer.writeheader()
        writer.writerow(row.model_dump())


def _save_checkpoint(
    network: NTupleNetwork, path: Path, metadata: CheckpointMetadata, traces: CoherenceTraces | None, extra: dict[str, np.ndarray] | None = None, compress: bool = False
) -> None:
    started = time.monotonic()
    network.save(path, metadata, traces, extra, compress)
    print(f"  saved {path} ({metadata.games_played:,} games, {path.stat().st_size / 1e9:.2f} GB in {time.monotonic() - started:.1f} s)", flush=True)
