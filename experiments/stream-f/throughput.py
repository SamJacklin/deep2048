"""Stream F: how fast each architecture decides at depth 3 in the reference player (full width, one thread), on the
same 400 later-stage boards of the reference Split512's games that diagnose.py searches. The boards are fixed, so
the count of decisions is the same for every network; only the time differs.
From the repository root:    uv run python experiments/stream-f/throughput.py NAME=CHECKPOINT [NAME=CHECKPOINT ...]"""
import sys, time
import numpy as np
from numba import njit
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-f")
from common import load
from experiments.audit import player, ref
from deep_2048.agents.ntuple.search import new_transpositions


@njit
def decide_all(w0, lay0, w, lay, states):
    total = 0.0
    for i in range(len(states)):
        deep = player.decide(w0, lay0, w, lay, 0, 3, states[i], new_transpositions())
        for a in range(4):
            if not np.isnan(deep[a]):
                total += deep[a]
    return total


if __name__ == "__main__":
    base = load(ref.MAIN)
    z = np.load("experiments/stream-e/data/e1-split512.npz")
    at = np.flatnonzero((z["cells"] >= 4) & (z["cells"] < 8))[::16]
    states = z["states"][at]
    states = states[:: len(states) // 400][:400]
    print("| Network | Weights | Depth-3 decisions a second, one thread (best of three) |\n|---|---:|---:|")
    for name, path in (a.split("=") for a in sys.argv[1:]):
        net = load(path)
        decide_all(base.weights, base.layout, net.weights, net.layout, states[:2])
        best = np.inf
        for _ in range(3):
            began = time.perf_counter()
            decide_all(base.weights, base.layout, net.weights, net.layout, states)
            best = min(best, time.perf_counter() - began)
        print(f"| {name} | {net.weights.size:,} | {len(states) / best:,.1f} |", flush=True)
