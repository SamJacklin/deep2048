"""A fresh 4x6 network trained four ways with temporal coherence, one thread: plain TD(0) (ARM plain); every legal
afterstate learning from the current weights (online), from a copy refreshed every N games (syncN), or with two
networks, each learning from the other's value of its own best move (double). Prints each 250 games' average score
and the largest weight. From the repository root:
    PYTHONPATH=. uv run python experiments/update-all/small.py ARM GAMES RATE"""
import sys, time
import numpy as np
from numba import njit
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import CoherenceTraces, evaluate
from deep_2048.agents.ntuple.train import _best_move, _learn, double_target, play_games
from deep_2048.game import bitboard as bb


@njit
def play_game_double(wa, wb, ta, tb, layout, rate):
    board = bb.initial_board()
    score = 0
    while True:
        best, best_reward, best_value = board, 0, -np.inf
        for action in range(bb.NUM_ACTIONS):
            afterstate, reward = bb.move(board, action)
            if afterstate == board:
                continue
            value = reward + 0.5 * (evaluate(wa, layout, afterstate, board) + evaluate(wb, layout, afterstate, board))
            if value > best_value:
                best, best_reward, best_value = afterstate, reward, value
        if best_value == -np.inf:
            return score
        for action in range(bb.NUM_ACTIONS):
            afterstate, _ = bb.move(board, action)
            if afterstate == board:
                continue
            if np.random.random() < 0.5:
                _learn(wa, ta, layout, afterstate, board, double_target(wa, wb, layout, afterstate), rate)
            else:
                _learn(wb, tb, layout, afterstate, board, double_target(wb, wa, layout, afterstate), rate)
        score += best_reward
        board = bb.spawn_tile(best)


@njit
def play_double(n, wa, wb, ta, tb, layout, rate):
    scores = np.zeros(n)
    for i in range(n):
        scores[i] = play_game_double(wa, wb, ta, tb, layout, rate)
    return scores


if __name__ == "__main__":
    arm, games, rate = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    step = 250
    bb.seed(1)
    a = NTupleNetwork(tuples=((0, 1, 2, 3, 4, 5), (4, 5, 6, 7, 8, 9), (0, 1, 2, 4, 5, 6), (4, 5, 6, 8, 9, 10)))
    ta = CoherenceTraces.zeros(len(a.weights))
    if arm == "double":
        b = NTupleNetwork(tuples=((0, 1, 2, 3, 4, 5), (4, 5, 6, 7, 8, 9), (0, 1, 2, 4, 5, 6), (4, 5, 6, 8, 9, 10)))
        tb = CoherenceTraces.zeros(len(b.weights))
    frozen = a.weights.copy() if arm.startswith("sync") else None
    every = int(arm[4:]) if arm.startswith("sync") else 0
    started = time.time()
    for done in range(0, games, step):
        if arm == "double":
            scores = play_double(step, a.weights, b.weights, ta, tb, a.layout, rate)
            biggest = max(np.abs(a.weights).max(), np.abs(b.weights).max())
        elif arm == "plain":
            scores = play_games(step, a.weights, ta, a.layout, rate, True).scores
            biggest = np.abs(a.weights).max()
        else:
            parts = []
            for _ in range(step // every if every else 1):
                if every:
                    frozen[:] = a.weights
                parts.append(play_games(every or step, a.weights, ta, a.layout, rate, True, update_all=True, frozen=frozen).scores)
            scores = np.concatenate(parts)
            biggest = np.abs(a.weights).max()
        print(f"{arm} rate {rate:g}: games {done + step:,}  avg score {scores.mean():,.0f}  largest weight {biggest:,.0f}  {time.time() - started:,.0f} s", flush=True)
