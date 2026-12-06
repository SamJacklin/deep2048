"""On the FINISHER's layout (reads.py checked only the base's): does the learner's list of weights match what evaluate()
reads in the window, are they all the stage's own, and does one _learn call move the value by what it should?"""
import sys
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple.finisher import FinisherNetwork, _learn, _value, in_window
from deep_2048.agents.ntuple.network import evaluate, fill_indices
from deep_2048.game import bitboard as bb

@njit
def check(w, lay, boards, first, low, errors, abs_errors):
    idx, worst, n, bad, below, inwin = np.empty(512, np.int64), 0.0, 0, 0, 0, 0
    moved = np.zeros(3)  # mean value change after one _learn towards +1000, over the 8x6 reads only: expect 0.01 * 64 * 1000 = 640
    for board in boards:
        if not in_window(board, 14, low):
            continue
        inwin += 1
        for a in range(4):
            after, _ = bb.move(board, a)
            if after == board:
                continue
            total, k = 0.0, fill_indices(lay, after, board, idx)
            for j in range(k):
                total += w[idx[j]]
                below += idx[j] < first
            d = abs(total - evaluate(w, lay, after, board))
            worst, n, bad = max(worst, d), n + 1, bad + (d > 1.0)
            if n <= 2000:
                v0 = _value(w, lay, after, board)
                _learn(w, errors, abs_errors, lay, after, board, v0 + 1000.0, 0.01, first, idx, 0)
                moved[0] += _value(w, lay, after, board) - v0
                moved[1] += 1
                moved[2] += k
    return worst, n, bad, below, inwin, moved[0] / moved[1], moved[2] / moved[1]

net = FinisherNetwork.from_base(sys.argv[1], 14, (1 << 14) - 1)
boards = np.load(sys.argv[2])
boards = (boards[:, 0] if boards.ndim == 2 else boards).astype(np.uint64)
boards = boards[boards != 0][:3000]
n = net.base_layout.sharing.small_offset
print("worst |sum of listed weights - evaluate|, moves, mismatches, reads below the stage, boards in window, mean value change after one +1000 lesson, mean reads listed:")
print(check(net.weights, net.layout, boards, net.first, net.low, np.zeros(n), np.zeros(n)))
