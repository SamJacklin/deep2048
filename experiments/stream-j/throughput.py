"""Stream J, J3: how fast an architecture evaluates and decides, whatever its weights. The network the environment's
settings describe is built and its weights filled with noise (every page touched, as a trained table's are), then
timed on one thread on the same later-stage boards of the reference Split512's games that Stream F's throughput.py
searches:
    values      afterstate evaluations a second (what greedy play and training's own play spend their time on)
    decisions   full-width depth-3 decisions a second in the reference player (the main network is not consulted on
                these boards, which all hold a 16384)
Both are the best of three passes. The full search does the same work whatever the values, so noise for weights
changes the moves and not the count of evaluations. Other processes on the machine slow every row alike, so compare
rows of one run. From the repository root:    bash experiments/stream-j/throughput.sh [ARM ...]"""
import sys, time
import numpy as np
from numba import njit
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-j")
from common import load, tables
from experiments.audit import player, ref
from deep_2048.agents.ntuple.config import get_ntuple_settings
from deep_2048.agents.ntuple.network import evaluate
from deep_2048.agents.ntuple.search import new_transpositions
from deep_2048.agents.ntuple.train import _load_or_create


@njit
def decide_all(w0, lay0, w, lay, states):
    total = 0.0
    for i in range(len(states)):
        deep = player.decide(w0, lay0, w, lay, 0, 3, states[i], new_transpositions())
        for a in range(4):
            if not np.isnan(deep[a]):
                total += deep[a]
    return total


@njit
def value_all(w, lay, boards, passes):
    total = 0.0
    for _ in range(passes):
        for i in range(len(boards)):
            total += evaluate(w, lay, boards[i], boards[i])
    return total


if __name__ == "__main__":
    name = sys.argv[1]
    net = _load_or_create(None, get_ntuple_settings())[0]
    net.weights[:] = np.random.default_rng(0).standard_normal(net.weights.size, dtype=np.float32)
    base = load(ref.MAIN)
    z = np.load("experiments/stream-e/data/e1-split512.npz")
    at = np.flatnonzero((z["cells"] >= 4) & (z["cells"] < 8))[::16]
    states = z["states"][at]
    boards, states = states[:200_000], states[:: len(states) // 400][:400]
    decide_all(base.weights, base.layout, net.weights, net.layout, states[:2])
    value_all(net.weights, net.layout, boards[:2], 1)
    values, decisions = np.inf, np.inf
    for _ in range(3):
        began = time.perf_counter()
        value_all(net.weights, net.layout, boards, 5)
        values = min(values, time.perf_counter() - began)
        began = time.perf_counter()
        decide_all(base.weights, base.layout, net.weights, net.layout, states)
        decisions = min(decisions, time.perf_counter() - began)
    names = tables(net.layout)[0]
    print(f"| {name} | {net.weights.size:,} | {len(names)} | {5 * len(boards) / values / 1e6:.2f}M | {len(states) / decisions:,.1f} |", flush=True)
