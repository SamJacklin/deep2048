"""Stream F: loading a candidate, and where each weight of a layout belongs."""
import os
import numpy as np
from numba import njit
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import GLOBAL_SIZES, GLOBAL_WEIGHTS

DATA = "experiments/stream-f/data/"
TABLE = 16 ** 6
GROUPS = ("tuple tables both stages share", "separated tables, earlier-stage copy", "separated tables, later-stage copy", "small tables",
          "whole-board: large cells", "whole-board: chain", "whole-board: distances", "whole-board: inventory")
se = lambda v: v.std(ddof=1) / len(v) ** .5


def load(path):
    """The network at `path`. `path@noglobal` is the same network read without its whole-board tables (an ablation)."""
    if not path.endswith("@noglobal"):
        return NTupleNetwork.load(path)[0]
    full = NTupleNetwork.load(path[: -len("@noglobal")])[0]
    assert full.global_features
    return NTupleNetwork(full.tuples, full.weights[: full.weights.size - GLOBAL_WEIGHTS], **{k: v for k, v in full.features.items() if k != "global_features"})


def saved(prefix, name):
    """Results saved under this name here, or in Stream E's data."""
    here = f"{DATA}{prefix}-{name}"
    return here if os.path.exists(here) else f"experiments/stream-e/data/{prefix}-{name}"


def spans(lay):
    """(start of each run of weights, the group of GROUPS each run belongs to), runs in rising order."""
    lap, n = lay.sharing.lap_offsets, len(lay.offsets)
    runs = [(int(lay.offsets[t]), 1 if lap[t] else 0) for t in range(n)]
    runs.append((n * TABLE, 3))
    runs += [(int(lay.offsets[t] + lap[t]), 2) for t in range(n) if lap[t]]
    if lay.sharing.global_offset >= 0:
        runs += [(int(lay.sharing.global_offset) + sum(GLOBAL_SIZES[:k]), 4 + k) for k in range(len(GLOBAL_SIZES))]
    runs.sort()
    return np.array([r[0] for r in runs], np.int64), np.array([r[1] for r in runs], np.int64)


@njit(inline="always")
def group_of(index, starts, groups):
    k = len(starts) - 1
    while starts[k] > index:
        k -= 1
    return groups[k]
