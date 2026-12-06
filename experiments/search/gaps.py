"""Where greedy and depth 3 differ in the 16384 stage, and what each difference costs. Along depth 3's play from
first-16384 boards (the two-network greedy player's handovers), at every decision: the regret, how much more the search
values its own move than the greedy move (0 where they agree), and greedy's own margin for its move over the search's.
The whole-stage finisher (stage_finisher.py) made greedy play worse in every form; this asks what there was to teach.
    uv run python experiments/search/gaps.py LATE.npz BOARDS.npy [GAMES, default 200]
FINISHER=PATCH.npz in the environment makes the greedy player that patch on LATE; OWN=1 walks the greedy player's
own games, not the search's (the search still judges each move). BOARDS is a two_nets.py -boards.npy file (handover, last board a game). Nothing is saved (a run's rows are 100 to 200 MB
and take 3 minutes to make again). The second table splits each disagreement (regret + margin) into the two:
greedy valuing the search's move too low, which its own games never visit to correct, or its own move too high."""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import fill_indices
from deep_2048.agents.ntuple.search import _search, new_transpositions
from deep_2048.game import bitboard as bb


@njit(nogil=True)
def untrained(w, lay, after, board, idx, seen):
    """Of the weights the afterstate reads: (how many are exactly 0, never changed by training; how many no greedy game
    of the sample read (seen, from visits()); how many it reads)."""
    k, zeros, rare = fill_indices(lay, after, board, idx), 0, 0
    for j in range(k):
        zeros += w[idx[j]] == 0
        rare += seen[idx[j]] == 0
    return zeros, rare, k


@njit(nogil=True)
def visits(w, lay, board, rng, seen):
    """Greedy play from the board to a 32768 or the game's end, marking every weight its afterstates read: what
    training's own games, which are greedy, visit."""
    table, idx = new_transpositions(), np.empty(512, np.int64)
    while bb.max_exponent(board) == 14:
        values, g = _search(w, lay, board, 1, 0.0, table), -1
        for a in range(4):
            if not np.isnan(values[a]) and (g < 0 or values[a] > values[g]):
                g = a
        if g < 0:
            break
        after = bb.move(board, g)[0]
        for j in range(fill_indices(lay, after, board, idx)):
            seen[idx[j]] = 1
        board = bb.spawn_tile_seeded(after, rng)


@njit(nogil=True)
def walk(w, lay, w1, lay1, board, depth, rng, out, seen, own):
    """Depth `depth`'s play from the board to a 32768 or the game's end: (decisions, made it); out[i] = (regret, margin, the
    search's value of its move minus greedy's value of that move, the same for greedy's move)."""
    deep, shallow, n, idx = new_transpositions(), new_transpositions(), 0, np.empty(512, np.int64)
    while bb.max_exponent(board) == 14 and n < len(out):
        values, greedy = _search(w, lay, board, depth, 0.0, deep), _search(w1, lay1, board, 1, 0.0, shallow)
        t = g = -1
        for a in range(4):
            if not np.isnan(values[a]):
                if t < 0 or values[a] > values[t]:
                    t = a
                if g < 0 or greedy[a] > greedy[g]:
                    g = a
        if t < 0:
            break
        out[n, 0], out[n, 1], out[n, 2], out[n, 3] = values[t] - values[g], greedy[g] - greedy[t], values[t] - greedy[t], values[g] - greedy[g]
        out[n, 4], out[n, 5], _ = untrained(w1, lay1, bb.move(board, t)[0], board, idx, seen)
        out[n, 6], out[n, 7], _ = untrained(w1, lay1, bb.move(board, g)[0], board, idx, seen)
        n += 1
        board = bb.spawn_tile_seeded(bb.move(board, g if own else t)[0], rng)
    return n, bb.max_exponent(board) > 14


if __name__ == "__main__":
    games, patch, own = int(sys.argv[3]) if len(sys.argv) > 3 else 200, os.environ.get("FINISHER"), "OWN" in os.environ
    if patch:  # the greedy player is a finisher's patch on LATE; the search stays LATE's own (the patch's first stage)
        from deep_2048.agents.ntuple.finisher import FinisherNetwork
        fin = FinisherNetwork.load(patch)
        w, lay, w1, lay1 = fin.weights[:fin.first], fin.base_layout, fin.weights, fin.layout
    else:
        net = NTupleNetwork.load(sys.argv[1])[0]
        w, lay, w1, lay1 = net.weights, net.layout, net.weights, net.layout
    boards = np.load(sys.argv[2])[:, 0]
    boards = boards[boards != 0]
    sample, seen = boards[games:games + 4000], np.zeros(w1.size, np.uint8)  # other games' boards than the ones walked
    list(ThreadPoolExecutor(8).map(lambda i: visits(w1, lay1, sample[i], np.random.default_rng([10, i]), seen), range(len(sample))))
    print(f"{len(sample):,} greedy games from the first 16384 read {int(seen.sum()):,} different weights")
    boards, t = boards[:games], time.perf_counter()

    def one(i):
        out = np.zeros((20_000, 8))
        n, made = walk(w, lay, w1, lay1, boards[i], 3, np.random.default_rng([9, i]), out, seen, own)
        return np.column_stack([np.full(n, i), out[:n]]), made
    played = list(ThreadPoolExecutor(8).map(one, range(len(boards))))
    x = np.concatenate([p[0] for p in played])
    regret, margin = x[:, 1], x[:, 2]
    print(f"{len(boards)} games of {'the greedy player' if own else 'depth 3'} from the first 16384 ({np.mean([p[1] for p in played]):.1%} made the 32768), {len(x):,} decisions, {time.perf_counter() - t:.0f} s: "
          f"greedy's move is the search's at {(regret == 0).mean():.1%}; mean regret {regret.mean():,.0f} a decision, {regret.sum() / len(boards):,.0f} a game\n")
    print("| The search values its move above greedy's by | Share of decisions | A game | Share of all regret | Greedy's own margin for its move, median | Greedy's margin under 100 |\n|---|---|---|---|---|---|")
    edges = [0, 10, 100, 1_000, 10_000, 100_000, np.inf]
    for lo, hi in zip(edges, edges[1:]):
        m = (regret > lo) & (regret <= hi)
        if m.any():
            print(f"| {lo:,.0f} to {hi:,.0f} | {m.mean():.2%} | {m.sum() / len(boards):,.1f} | {regret[m].sum() / regret.sum():.1%} | {np.median(margin[m]):,.0f} | {(margin[m] < 100).mean():.1%} |")
    up, down, base = x[:, 3], x[:, 4], np.median(x[regret == 0, 3])
    print(f"\nWhere the two agree the search values the move {base:+,.0f} against greedy's value of it (median); below, each side less that\n")
    print("| The search values its move above greedy's by | A game | Greedy has the search's move too low by (median) | Greedy has its own move too high by (median) | Share of the disagreement from its own move |\n|---|---|---|---|---|")
    for lo, hi in zip(edges, edges[1:]):
        m = (regret > lo) & (regret <= hi)
        if m.any():
            low, high = up[m] - base, base - down[m]
            print(f"| {lo:,.0f} to {hi:,.0f} | {m.sum() / len(boards):,.1f} | {np.median(low):,.0f} | {np.median(high):,.0f} | {high.sum() / (low.sum() + high.sum()):.0%} |")
    print(f"\nWeights never trained (exactly 0) and weights no greedy game of the sample read, among the about 88 an afterstate reads. Where the two agree: {x[regret == 0, 5].mean():.2f} and {x[regret == 0, 6].mean():.2f}\n")
    print("| The search values its move above greedy's by | Never trained: the search's move | Greedy's move | Not read in the sample: the search's move | Greedy's move | The search's move reads at least one not in the sample | Greedy's |\n|---|---|---|---|---|---|---|")
    for lo, hi in zip(edges, edges[1:]):
        m = (regret > lo) & (regret <= hi)
        if m.any():
            print(f"| {lo:,.0f} to {hi:,.0f} | {x[m, 5].mean():.2f} | {x[m, 7].mean():.2f} | {x[m, 6].mean():.2f} | {x[m, 8].mean():.2f} | {(x[m, 6] > 0).mean():.1%} | {(x[m, 8] > 0).mean():.1%} |")
