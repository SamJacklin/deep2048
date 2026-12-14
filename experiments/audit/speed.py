"""Search speed of each candidate: depth 3 decisions a second on the audit's sampled roots, one thread, each root
searched with a table of its own search as in a game. From the repository root:
    uv run python experiments/audit/speed.py [REPEATS]      default 3, the best of them is printed"""
import sys, time
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from experiments.audit import player
from experiments.audit.roots import load
from deep_2048.agents.ntuple.search import new_transpositions
from deep_2048.game import bitboard as bb

CANDIDATES = (("reference", 0), ("TERMINAL", player.TERMINAL), ("REAL (B)", player.REAL), ("REAL + FRESH (C)", player.REAL | player.FRESH), ("ALIAS", player.ALIAS))


@njit
def search_all(w0, lay0, wa, la, flags, boards, table):
    total = 0.0
    for board in boards:
        total += np.nanmax(player.decide(w0, lay0, wa, la, flags, 3, board, table))
    return total


if __name__ == "__main__":
    repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    e, a = load()
    saved = np.load("experiments/audit/data/roots.npz")
    alive = np.array([not bb.is_game_over(b) for b in saved["boards"]])
    fills = np.load("experiments/audit/data/a3_fills.npz")["boards"]
    table = new_transpositions()
    print("| Candidate | Before the 32768: decisions a second | against the reference | After the 32768 | against the reference | Roots whose tree can fill the gap | against the reference |\n|---|---:|---:|---:|---:|---:|---:|")
    base = None
    for name, flags in CANDIDATES:
        rates = []
        for boards in (saved["boards"][alive & (saved["stages"] < 3)], saved["boards"][alive & (saved["stages"] == 3)], fills):
            search_all(e.weights, e.layout, a.weights, a.layout, flags, boards[:2], table)
            best = np.inf
            for _ in range(repeats):
                began = time.perf_counter()
                search_all(e.weights, e.layout, a.weights, a.layout, flags, boards, table)
                best = min(best, time.perf_counter() - began)
            rates.append(len(boards) / best)
        base = base or rates
        print(f"| {name} | " + " | ".join(f"{r:,.0f} | {r / b:.2f}" for r, b in zip(rates, base)) + " |", flush=True)
