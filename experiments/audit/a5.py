"""A5: how far one temporal coherence update moves a board's value, by kind of board and by checkpoint of split512.

An afterstate's value is the sum of the weights it reads, a weight read m times counted m times. An update adds
rate * coherence * error to a weight at each of its m reads, so to first order the value moves by
    rate * error * sum over the different weights of m**2 * coherence
The step printed is that sum times the rate: the share of the error one update takes off. The exact step replays the
update read by read on a copy of the weights and sums read (coherence changes between the reads of one weight); no
checkpoint is written. Errors are to the target with the spawn's luck taken out (train.expected_target).

Boards: states of greedy whole games of the 6.6M checkpoint, the same boards for every checkpoint. At each, every legal
afterstate is measured; the played one is the checkpoint's own best. From the repository root:
    uv run python experiments/audit/a5.py [GAMES] [EACH]      default 40 games (seeds 0 on), 1,500 states a part"""
import sys, time
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import weight_indices
from deep_2048.agents.ntuple.search import has_two_top_tiles
from deep_2048.agents.ntuple.train import _best_move, expected_target
from deep_2048.game import bitboard as bb

FOLDER = "checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/"
CHECKPOINTS = ("games_500000", "games_1000000", "games_2000000", "stall_3300000", "stall_4600000", "stall_5600000", "stall_6600000")
PARTS = ("largest tile 1024 or less", "2048 to 8192", "16384", "32768")
TUPLE_READS = 64


@njit(nogil=True)
def greedy_states(w, lay, rng, out):
    """Play a greedy whole game with one network and write each board a move was chosen from; return how many."""
    board, n = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng), 0
    while True:
        after, _, value = _best_move(w, lay, board)
        if value == -np.inf:
            return n
        out[n] = board
        n += 1
        board = bb.spawn_tile_seeded(after, rng)
        if has_two_top_tiles(board):
            return n


@njit
def replay(inverse, errors, sizes, rate, error):
    """The update read by read on copies of the sums: each different weight's change."""
    change = np.zeros(len(errors))
    for i in inverse:
        coherence = abs(errors[i]) / sizes[i] if sizes[i] > 0 else 1.0
        change[i] += rate * coherence * error
        errors[i] += error
        sizes[i] += abs(error)
    return change


def measure(w, errors, sizes, lay, rate, state):
    """Every legal afterstate of a state: its statistics, and what updating the played one, then all, does to the rest."""
    moves = []
    for action in range(bb.NUM_ACTIONS):
        after, reward = bb.move(state, action)
        if after == state:
            continue
        after = np.uint64(after)
        indices = weight_indices(lay, after, state)
        unique, inverse, counts = np.unique(indices, return_inverse=True, return_counts=True)
        e, s = errors[unique].astype(np.float64), sizes[unique].astype(np.float64)
        coherence = np.where(s > 0, np.abs(e) / np.where(s > 0, s, 1), 1.0)
        value = float(w[indices].astype(np.float64).sum())
        error = expected_target(w, lay, after) - value
        change = replay(inverse, e.copy(), s.copy(), rate, error)
        tuples, small = coherence[inverse[:TUPLE_READS]], coherence[inverse[TUPLE_READS:]]
        moves.append(dict(reward=reward, value=value, error=error, unique=unique, counts=counts, change=change, reads=len(indices), different=len(unique), squares=int((counts ** 2).sum()),
                          first=rate * float((counts ** 2 * coherence).sum()), exact=float((counts * change).sum()) / error if error else np.nan,
                          coherence_tuples=float(tuples.mean()), coherence_small=float(small.mean()) if len(small) else np.nan, fresh=float((s == 0).mean()), fresh_reads=float((s[inverse] == 0).mean())))
    played = int(np.argmax([m["reward"] + m["value"] for m in moves]))
    for k, m in enumerate(moves):
        m["played"] = k == played
    p = moves[played]
    # the played afterstate's update alone, as TD(0) learns: what it does to the other moves' values
    for k, m in enumerate(moves):
        at = np.searchsorted(p["unique"], m["unique"]).clip(0, len(p["unique"]) - 1)
        shared = p["unique"][at] == m["unique"]
        m["shared"] = float((m["counts"] * shared).sum()) / m["reads"]
        m["moved_by_played"] = float((m["counts"] * shared * p["change"][at]).sum())
    # every legal afterstate's update in turn, as UPDATE_ALL learns, to first order (each by its own error before any)
    for m in moves:
        m["moved_by_all"] = 0.0
        for other in moves:
            at = np.searchsorted(other["unique"], m["unique"]).clip(0, len(other["unique"]) - 1)
            shared = other["unique"][at] == m["unique"]
            m["moved_by_all"] += float((m["counts"] * shared * other["change"][at]).sum())
    return moves


def spread(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return f"{np.median(x):.3f} ({np.percentile(x, 5):.3f} to {np.percentile(x, 95):.3f})" if len(x) else "none"


if __name__ == "__main__":
    games, each = (int(v) for v in (sys.argv[1:3] + ["40", "1500"][len(sys.argv) - 1:]))
    final = NTupleNetwork.load(FOLDER + "stall_6600000.npz")[0]
    out, began = np.zeros(200_000, np.uint64), time.perf_counter()
    states = np.concatenate([out[: greedy_states(final.weights, final.layout, np.random.default_rng(seed), out)].copy() for seed in range(games)])
    tops = np.array([bb.max_exponent(b) for b in states])
    part = np.where(tops <= 10, 0, np.where(tops <= 13, 1, np.where(tops == 14, 2, 3)))
    rng = np.random.default_rng(2026)
    keep = np.concatenate([rng.choice(np.flatnonzero(part == k), min(each, int((part == k).sum())), replace=False) for k in range(4)])
    states, part = states[keep], part[keep]
    print(f"{games} greedy whole games of the 6.6M checkpoint (seeds 0 on) in {time.perf_counter() - began:,.0f} s: " + ", ".join(f"{(part == k).sum():,} states with {PARTS[k]}" for k in range(4)), flush=True)
    del final

    for name in CHECKPOINTS:
        began = time.perf_counter()
        network, metadata = NTupleNetwork.load(FOLDER + name + ".npz")
        with np.load(FOLDER + name + ".npz") as z:
            errors, sizes = z["coherence_errors"], z["coherence_abs_errors"]
        w, lay, rate = network.weights, network.layout, metadata.learning_rate
        rows = []
        for state, k in zip(states, part):
            for m in measure(w, errors, sizes, lay, rate, state):
                rows.append((k, m["played"], m["reads"], m["different"], m["squares"], m["first"], m["exact"], m["coherence_tuples"], m["coherence_small"], m["fresh"], m["fresh_reads"], m["error"], m["value"], m["shared"], m["moved_by_played"], m["moved_by_all"],
                             m["first"] / rate, m["reads"] - TUPLE_READS))
        r = np.array(rows, float)
        visited = float((sizes > 0).mean())
        print(f"\n== {name}: {metadata.games_played:,} games, rate {rate}, {visited:.1%} of the weights updated since the coherence sums were last reset ({time.perf_counter() - began:,.0f} s)")
        print("| Board | Afterstate | n | Reads | Different weights | Sum of m² | Mean coherence, tuples | small tables | Reads of weights never updated | Mean error | Mean \\|error\\| | Step, first order: median (5% to 95%) | Exact step over first order, median | Step at full coherence |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for k in range(4):
            for played, label in ((1, "played"), (0, "not played")):
                m = (r[:, 0] == k) & (r[:, 1] == played)
                if m.sum() == 0:
                    continue
                x = r[m]
                print(f"| {PARTS[k]} | {label} | {m.sum():,} | {x[:, 2].mean():.1f} | {x[:, 3].mean():.1f} | {x[:, 4].mean():.1f} | {x[:, 7].mean():.3f} | {np.nanmean(x[:, 8]) if (~np.isnan(x[:, 8])).any() else float('nan'):.3f} | {x[:, 10].mean():.1%} | {x[:, 11].mean():+,.0f} | {np.abs(x[:, 11]).mean():,.0f} | {spread(x[:, 5])} | {np.nanmedian(x[:, 6] / x[:, 5]):.3f} | {rate * x[:, 4].mean():.3f} |")
        print("By the small-table weights read (all afterstates): n, sum of m², step's median (5% to 95%)")
        for low, high in ((0, 0), (1, 8), (9, 24), (25, 40)):
            m = (r[:, 17] >= low) & (r[:, 17] <= high)
            if m.sum():
                print(f"  {low} to {high}: {m.sum():,}, {r[m, 4].mean():.1f}, {spread(r[m, 5])}")
        pl, other = r[r[:, 1] == 1], r[r[:, 1] == 0]
        print(f"One update of the played afterstate (TD(0)): its value moves {np.abs(pl[:, 14]).mean():,.1f} on average; another move's value from the same board shares {other[:, 13].mean():.1%} of its reads with it and moves {np.abs(other[:, 14]).mean():,.1f} ({np.nanmean(other[:, 14]) :+,.1f} signed)")
        print(f"Every legal afterstate updated (first order, each by its error before any): the played value moves {np.abs(pl[:, 15]).mean():,.1f} ({pl[:, 15].mean():+,.1f} signed) against {np.abs(pl[:, 14]).mean():,.1f} from its own update; a move not played moves {np.abs(other[:, 15]).mean():,.1f} ({other[:, 15].mean():+,.1f} signed)", flush=True)
        for played, label in ((1, "played"), (0, "not played")):
            x = r[r[:, 1] == played]
            step, squares, coherence = x[:, 5], x[:, 4], x[:, 16] / x[:, 4]
            print(f"The step's spread, {label}: 95th over 5th percentile {np.percentile(step, 95) / np.percentile(step, 5):.1f}; above 0.25 at {(step > .25).mean():.2%}, above 0.5 at {(step > .5).mean():.2%}, above 1 at {(step > 1).mean():.3%}. "
                  f"Sum of m²: 5th to 95th percentile {np.percentile(squares, 5):.0f} to {np.percentile(squares, 95):.0f}, largest {squares.max():.0f}; mean coherence weighted by m²: {np.percentile(coherence, 5):.4f} to {np.percentile(coherence, 95):.4f}. "
                  f"Correlation of the step's logarithm with that of the sum of m² {np.corrcoef(np.log(step), np.log(squares))[0, 1]:+.2f}, with that of the coherence {np.corrcoef(np.log(step), np.log(coherence))[0, 1]:+.2f}", flush=True)
        del network, w, errors, sizes
    np.savez_compressed("experiments/audit/data/a5.npz", states=states, parts=part)
