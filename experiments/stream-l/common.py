"""What Stream L's players share: the pinned checkpoints, the reference search, the random streams and the writing
of shards."""
import hashlib
import os
import pickle
import sys
from typing import NamedTuple

import numpy as np

sys.path.insert(0, ".")
from experiments.audit import ref  # noqa: E402
from deep_2048.agents.ntuple import NTupleNetwork  # noqa: E402
from deep_2048.game import bitboard as bb  # noqa: E402

DATA = "experiments/stream-l/data/"
VERSION = 20261224
ENTER, LEAVE, GATE_MASS = 32_000, 32_512, 31_744
FINAL_SEEDS = range(200_000, 210_000)
PANEL_INDEX = {"A": 0, "B": 1}
DEAD_BOARD = np.uint64(0x1212212112122121)
CHECKPOINTS = {
    "main": ("checkpoints/ntuple/small-three-nolate/latest.npz", "73007d74400bb4cec3ea21eb7c201649fcd53f9751a2334d9f88072b5681739a"),
    "split512": ("checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/stall_6600000.npz", "a9668d825c2f3b7d6c0f44a57ed6c8afe261014712da57b036a74ed26cda5118"),
    "split64": ("checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split64/latest.npz", "9655030b3c080611bf169c474bc7619213a27fdabe68438f40d6e84af06c2955"),
    "p7": ("checkpoints/ntuple/stream-j-p7-r5-two-eights-128-seed42/games_6400000.npz", "f80987726340950157ef6ca3a827ec5638ef0bc2abe8074302da5f9a40c28d1f"),
}
dual, halved_above_gap = ref.dual, ref.halved_above_gap


class Nets(NamedTuple):
    main: NTupleNetwork = None
    split512: NTupleNetwork = None
    split64: NTupleNetwork = None
    p7: NTupleNetwork = None


def sha(path):
    return hashlib.file_digest(open(path, "rb"), "sha256").hexdigest()


def load(*names):
    """The named frozen networks, each hashed against its pinned digest before it is read."""
    found = {}
    for name in names:
        path, digest = CHECKPOINTS[name]
        if sha(path) != digest:
            raise SystemExit(f"{name}: {path} is not the pinned checkpoint (sha256 differs)")
        found[name] = NTupleNetwork.load(path)[0]
    return Nets(**found)


def stream(*key):
    """A generator for a key of integers under this experiment's version: the same whatever job asks, or when."""
    return np.random.default_rng([VERSION, *(int(k) for k in key)])


def restored(state):
    """A generator put back to a saved state."""
    rng = np.random.default_rng(0)
    rng.bit_generator.state = state
    return rng


def write(path, value):
    """The file written whole or not at all."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "wb") as f:
        pickle.dump(value, f)
    os.replace(path + ".tmp", path)


def digest_of(value):
    """A short digest of a picklable key, for matching a shard to the run that would make it."""
    return hashlib.sha256(repr(value).encode()).hexdigest()[:16]


def sharded(name, items, key, one, pool, size=128, tell=None):
    """`one(item)` for every item, in shards of `size` written whole to data/shards/NAME and reused by a rerun whose
    key and items match. Returns {item: result} in the items' order."""
    out, at = {}, DATA + f"shards/{name}/"
    for start in range(0, len(items), size):
        chunk, path = items[start : start + size], f"{at}{start // size:04d}.pkl"
        mark = digest_of((key, chunk))
        shard = pickle.load(open(path, "rb")) if os.path.exists(path) else None
        if shard is None or shard["key"] != mark or list(shard["results"]) != list(chunk):
            shard = {"key": mark, "results": dict(zip(chunk, pool.map(one, chunk)))}
            write(path, shard)
        out.update(shard["results"])
        if tell:
            tell(out)
    return out
