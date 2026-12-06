"""Does the learner's list of weights (fill_indices) match what evaluate() reads, on 16384-stage boards of a network?"""
import sys
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import evaluate, fill_indices
from deep_2048.game import bitboard as bb

@njit
def check(w, lay, boards):
    idx, worst, n, bad = np.empty(512, np.int64), 0.0, 0, 0
    for board in boards:
        for a in range(4):
            after, _ = bb.move(board, a)
            if after == board:
                continue
            total = 0.0
            for k in range(fill_indices(lay, after, board, idx)):
                total += w[idx[k]]
            d = abs(total - evaluate(w, lay, after, board))
            worst, n, bad = max(worst, d), n + 1, bad + (d > 1.0)
    return worst, n, bad

net = NTupleNetwork.load(sys.argv[1])[0]
print(sys.argv[1], check(net.weights, net.layout, np.load("checkpoints/ntuple/finisher-stage/starts.npy")))
