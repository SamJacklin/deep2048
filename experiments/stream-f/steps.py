"""Stream F: the step sizes a training checkpoint has reached. A weight's step is the rate times its coherence,
|sum of its errors| / sum of their sizes (1 with no history).
    by group of tables   weights with a history, their coherence
    a board's update     on afterstates of 200 of the checkpoint's own greedy games (seeds 610,000 on): the weights a
                         board reads and the sum of their coherences, by stage and group. One update moves the board's
                         own value by rate x that sum x its error, so the sum is the board-level step in units of the rate
From the repository root:
    uv run python experiments/stream-f/steps.py CHECKPOINT NAME      a checkpoint saved with its sums (latest.npz)"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-e")
sys.path.insert(0, "experiments/stream-f")
from common import GROUPS, group_of, spans
from e1 import trace_game
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import fill_indices
from deep_2048.game import bitboard as bb

FIRST, GAMES, ROOM = 610_000, 200, 250_000


@njit
def board_steps(lay, afters, coherence, starts, groups, reads, steps, boards):
    idx = np.zeros(128, np.int64)
    for i in range(len(afters)):
        stage = int(bb.max_exponent(afters[i]) >= 14)
        boards[stage] += 1
        for k in range(fill_indices(lay, afters[i], afters[i], idx)):
            g = group_of(idx[k], starts, groups)
            reads[stage, g] += 1
            steps[stage, g] += coherence[idx[k]]


if __name__ == "__main__":
    path, name = sys.argv[1], sys.argv[2]
    net, meta = NTupleNetwork.load(path)
    w, lay = net.weights, net.layout
    with np.load(path) as z:
        coherence, sizes = np.abs(z["coherence_errors"]), z["coherence_abs_errors"]
    seen = sizes > 0
    np.divide(coherence, sizes, out=coherence, where=seen)
    weight = sizes.astype(np.float32)
    coherence[~seen] = 1.0
    starts, groups = spans(lay)
    edges = np.append(starts, lay.n_weights)
    print(f"{name} ({path}): {meta.games_played:,} games, rate {meta.learning_rate}, {lay.n_weights:,} weights")
    print("| Group | Weights with a history | Mean coherence over them | Coherence weighted by the size of the errors | Median |\n|---|---:|---:|---:|---:|")
    for g in range(8):
        parts = [slice(edges[k], edges[k + 1]) for k in range(len(starts)) if groups[k] == g]
        if not parts:
            continue
        c = np.concatenate([coherence[p][seen[p]] for p in parts])
        s = np.concatenate([weight[p][seen[p]] for p in parts])
        if len(c):
            print(f"| {GROUPS[g]} | {len(c):,} | {c.mean():.3f} | {(c.astype(np.float64) * s).sum() / s.sum(dtype=np.float64):.3f} | {np.median(c):.3f} |")
        else:
            print(f"| {GROUPS[g]} | 0 | | | |")
    del weight, sizes, seen
    trace_game(w, lay, np.random.default_rng(0), np.zeros(4, np.uint64), np.zeros(4, np.uint64), np.zeros(4, np.float32), np.zeros(4, np.int32))

    def play(seed):
        room = (np.zeros(ROOM, np.uint64), np.zeros(ROOM, np.uint64), np.zeros(ROOM, np.float32), np.zeros(ROOM, np.int32))
        return room[1][: trace_game(w, lay, np.random.default_rng(seed), *room)][::10].copy()

    with ThreadPoolExecutor(10) as pool:
        afters = np.concatenate(list(pool.map(play, range(FIRST, FIRST + GAMES))))
    reads, steps, boards = np.zeros((2, 8)), np.zeros((2, 8)), np.zeros(2)
    board_steps(lay, afters, coherence, starts, groups, reads, steps, boards)
    print(f"a board's update, {len(afters):,} afterstates of {GAMES} greedy games ({int(boards[0]):,} earlier-stage, {int(boards[1]):,} later-stage):")
    print("| Group | Reads a board: earlier | later | Sum of coherences a board: earlier | later |\n|---|---:|---:|---:|---:|")
    cell = lambda x, s: f"{x[s] / boards[s]:.2f}" if boards[s] else ""
    for g in range(8):
        if reads[:, g].sum():
            print(f"| {GROUPS[g]} | {cell(reads[:, g], 0)} | {cell(reads[:, g], 1)} | {cell(steps[:, g], 0)} | {cell(steps[:, g], 1)} |")
    print(f"| all | {cell(reads.sum(1), 0)} | {cell(reads.sum(1), 1)} | {cell(steps.sum(1), 0)} | {cell(steps.sum(1), 1)} |")
    rate = meta.learning_rate
    print(f"    one update moves a board's own value by {' and '.join(f'{rate * steps.sum(1)[s] / boards[s]:.3f}' for s in range(2) if boards[s])} of its error (earlier and later stage), at rate {rate}")
