"""Stream J, J1.1: the 13 tables of the current architecture as the code, the reference checkpoints and the original
manifests have them, against the assignment's list, with a board-mask diagram of each.
From the repository root:    uv run python experiments/stream-j/j1_patterns.py"""
import json, sys
import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-j")
from common import tables
from experiments.audit import ref
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import NETWORKS

EXPECTED = {
    "S6-A": (0, 1, 2, 4, 5, 6), "S6-B": (4, 5, 6, 7, 8, 9), "S6-C": (0, 1, 2, 3, 4, 5), "S6-D": (2, 3, 4, 5, 6, 9), "S6-E": (0, 1, 2, 5, 9, 10), "S6-F": (3, 4, 5, 6, 7, 8),
    "S6-G": (1, 3, 4, 5, 6, 7), "S6-H": (0, 1, 4, 8, 9, 10), "E8-A": (0, 1, 2, 3, 4, 5, 6, 7), "E8-B": (4, 5, 6, 7, 8, 9, 10, 11), "N9-A": (0, 1, 2, 3, 4, 5, 6, 7, 8),
    "N9-B": (0, 1, 2, 3, 4, 5, 6, 7, 9), "N9-C": (0, 1, 2, 4, 5, 6, 8, 9, 10)}
LIMITS = {6: 15, 8: 7, 9: 6}
MANIFESTS = ("experiments/methods-8x6-scratch-stall-small-three-split512/manifest.json", "experiments/methods-8x6-scratch-stall-small-nine-three-64/manifest.json")


def diagram(cells):
    """Four text rows: the cell's place in the index (1 first) where the table reads it, a dot elsewhere."""
    return ["".join(f"{cells.index(c) + 1:>2}" if c in cells else " ." for c in range(4 * r, 4 * r + 4)) for r in range(4)]


if __name__ == "__main__":
    assert tuple(EXPECTED[n] for n in list(EXPECTED)[:8]) == NETWORKS["8x6"]
    for label, path in (("main network", ref.MAIN), ("mature Split512", ref.SPLIT512)):
        net, meta = NTupleNetwork.load(path)
        names, cells, limits, starts, sizes = tables(net.layout)
        assert names == list(EXPECTED) and [tuple(c) for c in cells] == list(EXPECTED.values()) and limits == [LIMITS[len(c)] for c in cells]
        by_size = {n: int(sum(z for c, z in zip(cells, sizes) if len(c) == n)) for n in (6, 8, 9)}
        assert by_size == {6: 134_217_728, 8: 33_554_432, 9: 121_060_821} and net.weights.size == 288_832_981 == net.layout.n_weights
        print(f"{label} ({path}): {meta.games_played:,} games, 13 tables in the assignment's order and cells, {by_size[6]:,} + {by_size[8]:,} + {by_size[9]:,} = {net.weights.size:,} weights; "
              f"features {json.dumps(net.features)}")
    for path in MANIFESTS:
        try:
            s = json.load(open(path))["sessions"][0]["settings"]
            print(f"{path}: NETWORK {s['NETWORK']}, SMALL_TABLES {s['SMALL_TABLES']}, SMALL_LIMIT_TILE {s['SMALL_LIMIT_TILE']}, SMALL_SHAPES {s['SMALL_SHAPES']}, DOWNGRADE_RULE {s.get('DOWNGRADE_RULE')}")
        except FileNotFoundError:
            print(f"{path}: not on this machine")
    print("\nEvery table is read on all eight rotations and reflections of the board with the same weights. Cells are 4 * row + column; the number shown is the cell's place in the index.\n")
    print("| Table | Cells | Largest tile read | Weights | Starts at |\n|---|---|---:|---:|---:|")
    for n, c, l, s, z in zip(names, cells, limits, starts, sizes):
        print(f"| {n} | {'-'.join(map(str, c))} | {1 << l:,} | {z:,} | {s:,} |")
    print()
    rows = [diagram(list(c)) for c in cells]
    for first in range(0, 13, 7):
        chunk = range(first, min(first + 7, 13))
        print("   ".join(f"{names[t]:<8}" for t in chunk))
        for r in range(4):
            print("   ".join(rows[t][r] for t in chunk))
        print()
