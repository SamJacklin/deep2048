"""Stream J: loading a candidate, naming each table of a layout and saying where its weights sit."""
import os
import numpy as np
from numba import njit
from deep_2048.agents.ntuple import NTupleNetwork

DATA = "experiments/stream-j/data/"
TABLE = 16 ** 6
SIX = tuple(f"S6-{c}" for c in "ABCDEFGH")
KNOWN = {(0, 1, 2, 3, 4, 5, 6, 7): "E8-A", (4, 5, 6, 7, 8, 9, 10, 11): "E8-B", (0, 1, 2, 3, 4, 5, 6, 7, 8): "N9-A", (0, 1, 2, 3, 4, 5, 6, 7, 9): "N9-B",
         (0, 1, 2, 4, 5, 6, 8, 9, 10): "N9-C"}
se = lambda v: v.std(ddof=1) / len(v) ** .5


def load(path):
    return NTupleNetwork.load(path)[0]


def saved(prefix, name):
    """Results saved under this name here, or in Stream F's or Stream E's data."""
    for folder in (DATA, "experiments/stream-f/data/", "experiments/stream-e/data/"):
        if os.path.exists(f"{folder}{prefix}-{name}"):
            return f"{folder}{prefix}-{name}"
    raise FileNotFoundError(f"{prefix}-{name}")


def tables(lay):
    """Every table of a single-stage layout in the order its weights sit: (names, cells, largest exponent read, starts,
    sizes). The six-cell tables read every tile (largest exponent 15)."""
    names, cells, limits, starts, sizes = list(SIX[: len(lay.offsets)]), [], [15] * len(lay.offsets), [int(o) for o in lay.offsets], [TABLE] * len(lay.offsets)
    from deep_2048.agents.ntuple.network import NETWORKS
    cells = [tuple(c) for c in NETWORKS["8x6"]][: len(lay.offsets)]
    s = lay.sharing
    at = int(s.small_offset)
    for bit, strip in ((1, tuple(range(8))), (2, tuple(range(4, 12)))):
        if s.small_strips & bit:
            names.append(KNOWN[strip]); cells.append(strip); limits.append(7); starts.append(at); sizes.append(8 ** 8)
            at += 8 ** 8
    for t in range(len(s.shape_sizes)):
        shape = tuple(int(c) for c in s.shape_cells[t, : s.shape_sizes[t]])
        limit = int(s.shape_limits[t])
        name = KNOWN.get(shape, "-".join(map(str, shape)))
        names.append(name if (len(shape), limit) in ((8, 7), (9, 6)) and shape in KNOWN else f"{name}@{1 << limit}")
        cells.append(shape); limits.append(limit); starts.append(int(s.small_offset + s.shape_offsets[t])); sizes.append((limit + 1) ** len(shape))
    assert starts == sorted(starts) and starts[-1] + sizes[-1] == lay.n_weights
    return names, cells, limits, np.array(starts, np.int64), np.array(sizes, np.int64)


@njit(inline="always")
def table_of(index, starts):
    k = len(starts) - 1
    while starts[k] > index:
        k -= 1
    return k
