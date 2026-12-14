"""Stream E, E5: how checkpoints value moves across the boundaries the lap tables introduce, on fixed genuine boards
of the reference Split512's own greedy games, so the checkpoints are compared on the same boards:
    512     lap 2 boards where one move leaves a 512 and another none (e1_rank.py's 1,211 roots)
    16384   boards where the reference's chosen move makes the first 16384 (400 games, seeds 590,000 on)
    32768   the same for the first 32768
    lap 2   e1.py's sampled lap 2 afterstates, by fifth of the lap done: each checkpoint's value
A move's value is its reward and its afterstate's value. From the repository root:
    uv run python experiments/stream-e/e5_boundary.py NAME=CHECKPOINT [NAME=CHECKPOINT ...]"""
import sys
import numpy as np
from numba import njit
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-e")
import geometry
from e1 import has_512, trace_game
from experiments.audit import ref
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import evaluate
from deep_2048.game import bitboard as bb


@njit
def crossing_roots(states, afters, top):
    keep = np.zeros(len(states), np.bool_)
    for i in range(len(states)):
        keep[i] = bb.max_exponent(states[i]) == top - 1 and bb.max_exponent(afters[i]) == top
    return keep


@njit
def split(w, lay, roots, kind, top, out):
    """For each root: the best move's value on each side of a boundary (nan where a side has no move). Side 1 is a move
    that leaves a 512 (kind 0) or makes a tile of 2**top (kind 1)."""
    for i in range(len(roots)):
        out[i, 0], out[i, 1] = np.nan, np.nan
        for a in range(4):
            after, reward = bb.move(roots[i], a)
            if after == roots[i]:
                continue
            side = int(has_512(after)) if kind == 0 else int(bb.max_exponent(after) >= top)
            v = reward + evaluate(w, lay, after, roots[i])
            if np.isnan(out[i, side]) or v > out[i, side]:
                out[i, side] = v


@njit
def values_of(w, lay, boards, out):
    for i in range(len(boards)):
        out[i] = evaluate(w, lay, boards[i], boards[i])


def line(name, d):
    both = ~np.isnan(d).any(1)
    x = d[both, 1] - d[both, 0]
    return f"| {name} | {int(both.sum()):,} | {100 * (x > 0).mean():.1f}% | {x.mean():+,.0f} ± {x.std(ddof=1) / np.sqrt(len(x)):,.0f} | {np.median(x):+,.0f} |"


if __name__ == "__main__":
    nets = [a.split("=") for a in sys.argv[1:]]
    base = NTupleNetwork.load(ref.SPLIT512)[0]
    room = (np.zeros(250_000, np.uint64), np.zeros(250_000, np.uint64), np.zeros(250_000, np.float32), np.zeros(250_000, np.int32))
    crossing = {14: [], 15: []}
    for seed in range(590_000, 590_400):
        n = trace_game(base.weights, base.layout, np.random.default_rng(seed), *room)
        for top in (14, 15):
            crossing[top].append(room[0][:n][crossing_roots(room[0][:n], room[1][:n], top)])
    r = np.load("experiments/stream-e/data/e1-rank.npz")
    roots512 = r["roots"][r["kind"] == 3]
    held = np.array([has_512(b) for b in roots512])
    z = np.load("experiments/stream-e/data/e1-split512.npz")
    lap2 = z["afters"][(z["cells"] >= 4) & (z["cells"] < 8)][::4]
    done = geometry.all_features(lap2)[:, geometry.NAMES.index("share of the lap done")]
    fifth = np.minimum((np.argsort(np.argsort(done)) * 5) // len(done), 4)
    sets = [("512: the root holds none, a move makes one", roots512[~held], 0, 0), ("512: the root holds one, a move merges it away", roots512[held], 0, 0),
            ("the first 16384", np.concatenate(crossing[14]), 1, 14), ("the first 32768", np.concatenate(crossing[15]), 1, 15)]
    table = {}
    for name, path in nets:
        net = NTupleNetwork.load(path)[0]
        print(f"\n{name} ({path})")
        print("| Boundary | Roots with a move on each side | Takes the move that leaves the 512 or makes the tile | Its value less the best other move's (mean) | (median) |\n|---|---:|---:|---:|---:|")
        for label, roots, kind, top in sets:
            d = np.zeros((len(roots), 2))
            split(net.weights, net.layout, roots, kind, top, d)
            print(line(label, d))
        v = np.zeros(len(lap2))
        values_of(net.weights, net.layout, lap2, v)
        table[name] = [v[fifth == k].mean() for k in range(5)]
    print(f"\nValue of {len(lap2):,} lap 2 afterstates of the reference's games, by fifth of the lap done (mean share {', '.join(f'{done[fifth == k].mean():.2f}' for k in range(5))})")
    print("| Checkpoint | First fifth | Second | Third | Fourth | Last |\n|---|---:|---:|---:|---:|---:|")
    for name, row in table.items():
        print(f"| {name} | " + " | ".join(f"{x:,.0f}" for x in row) + " |")
