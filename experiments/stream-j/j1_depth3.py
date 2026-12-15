"""Stream J, J1.5 at depth 3: what each table adds to the reference player's full-width depth-3 decisions, on a
bounded sample of the boards its own depth-3 games passed through (j1_data.py's ref-d3 source, PER boards from each
part of the game and half).

A depth-3 value is a probability-weighted sum of the rewards on the way and the network's values at the horizon,
along the moves the search itself prefers at its two inner decisions. So it splits by table exactly: each table's
share is the probability-weighted sum of what it adds at the horizon boards the search's own choices lead to.
    margin      each table's share of the best root move's lead over the second
    leave out   the search run again with the table taken off every horizon value, its inner decisions made without
                it too: how often the root move changes, and what the full search thinks the new choice loses
The eight-cell tables' reads that hold a 128 are kept apart, so they can be left out alone. The search is the
reference player's (experiments/audit/player.py: the 32768 boundary read, the halved root after a 32768), written
here without its transposition table and checked against it on every board.
These say how much the present weights lean on a table, not what a network trained without it would do.
From the repository root:    uv run python experiments/stream-j/j1_depth3.py [PER] [THREADS]
Writes experiments/stream-j/data/j1-depth3.npz."""
import sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-j")
from common import DATA, table_of, tables
from j1_tables import holds_128
from experiments.audit import player, ref
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import fill_indices
from deep_2048.agents.ntuple.search import new_transpositions
from deep_2048.game import bitboard as bb

T = 13
C = T + 2  # the tables, then the eight-cell tables' reads holding a 128 (E8-A's, E8-B's), which the tables' own parts leave out
SETS = ("E8-A and E8-B", "N9-A, N9-B and N9-C", "all five small-tile tables", "eight-cell reads holding a 128")
K = 1 + T + len(SETS)


def masks():
    """keep[k, c]: whether search k keeps part c of a horizon value. Search 0 keeps everything."""
    keep = np.ones((K, C))
    for t in range(T):
        keep[1 + t, t] = 0
    keep[1 + 8, T], keep[1 + 9, T + 1] = 0, 0
    keep[T + 1, [8, 9, T, T + 1]] = 0
    keep[T + 2, [10, 11, 12]] = 0
    keep[T + 3, [8, 9, 10, 11, 12, T, T + 1]] = 0
    keep[T + 4, [T, T + 1]] = 0
    return keep


@njit(inline="always")
def kept(keep, parts):
    """The sum of the parts a search keeps."""
    total = 0.0
    for c in range(C):
        total += keep[c] * parts[c]
    return total


@njit
def leaf(w, lay, boundary, afterstate, state, starts, out):
    rb, rs = afterstate, state
    if boundary and bb.max_exponent(afterstate) >= 15:
        rb = rs = player.halved_above_gap(afterstate)
    idx = np.zeros(160, np.int64)
    parts = np.zeros(C + 1)
    for k in range(fill_indices(lay, rb, rs, idx)):
        t = table_of(idx[k], starts)
        if (t == 8 or t == 9) and holds_128(idx[k] - starts[t]):
            parts[T + t - 8] += w[idx[k]]
        else:
            parts[t] += w[idx[k]]
    for k in range(K):
        out[k] = parts


@njit
def state1(w, lay, boundary, board, starts, keep, out):
    """The last decision: for each search, the best move's parts (rewards in the last place), 0 with no move."""
    best = np.full(K, -np.inf)
    child = np.zeros((K, C + 1))
    out[:] = 0.0
    for a in range(4):
        after, reward = bb.move(board, a)
        if after == board:
            continue
        leaf(w, lay, boundary, after, board, starts, child)
        for k in range(K):
            total = reward + child[k, C] + kept(keep[k], child[k])
            if total > best[k]:
                best[k] = total
                out[k] = child[k]
                out[k, C] += reward


@njit
def chance1(w, lay, boundary, afterstate, starts, keep, out):
    """The mean over every spawn of the last decision's parts."""
    out[:] = 0.0
    child = np.zeros((K, C + 1))
    share = 1.0 / bb.count_empty(afterstate)
    for i in range(16):
        if bb.get_cell(afterstate, i) != 0:
            continue
        for exponent, p in ((1, 0.9), (2, 0.1)):
            state1(w, lay, boundary, afterstate | (np.uint64(exponent) << np.uint64(4 * i)), starts, keep, child)
            out += share * p * child


@njit
def state2(w, lay, boundary, board, starts, keep, out):
    """The middle decision: for each search, the best move's parts."""
    best = np.full(K, -np.inf)
    child = np.zeros((K, C + 1))
    out[:] = 0.0
    for a in range(4):
        after, reward = bb.move(board, a)
        if after == board:
            continue
        chance1(w, lay, boundary, after, starts, keep, child)
        for k in range(K):
            total = reward + child[k, C] + kept(keep[k], child[k])
            if total > best[k]:
                best[k] = total
                out[k] = child[k]
                out[k, C] += reward


@njit
def chance2(w, lay, boundary, afterstate, starts, keep, out):
    """The mean over every spawn on the root move's afterstate of the middle decision's parts."""
    out[:] = 0.0
    child = np.zeros((K, C + 1))
    share = 1.0 / bb.count_empty(afterstate)
    for i in range(16):
        if bb.get_cell(afterstate, i) != 0:
            continue
        for exponent, p in ((1, 0.9), (2, 0.1)):
            state2(w, lay, boundary, afterstate | (np.uint64(exponent) << np.uint64(4 * i)), starts, keep, child)
            out += share * p * child


@njit(nogil=True)
def analyse(w0, lay0, w1, lay1, boards, group, starts, keep, acc_n, top, leave, greedy, worst):
    child = np.zeros((K, C + 1))
    parts = np.zeros((4, K, C + 1))
    for i in range(len(boards)):
        g = group[i]
        root, late, boundary = player.prepare(boards[i])
        w, lay = (w1, lay1) if late else (w0, lay0)
        legal = np.zeros(4, np.bool_)
        full, greedy_value = np.full(4, -np.inf), np.full(4, -np.inf)
        for a in range(4):
            after, reward = bb.move(root, a)
            if after == root:
                continue
            legal[a] = True
            chance2(w, lay, boundary, after, starts, keep, child)
            parts[a] = child
            parts[a, :, C] += reward
            full[a] = parts[a, 0].sum()
            leaf(w, lay, boundary, after, root, starts, child)
            greedy_value[a] = reward + child[0].sum()
        reference = player.values(w, lay, boundary, 0, root, 3, new_transpositions())
        for a in range(4):
            if legal[a]:
                worst[0] = max(worst[0], abs(full[a] - reference[a]) / max(1.0, abs(reference[a])))
        m1 = m2 = -1
        for a in range(4):
            if legal[a] and (m1 < 0 or full[a] > full[m1]):
                m1 = a
        for a in range(4):
            if legal[a] and a != m1 and (m2 < 0 or full[a] > full[m2]):
                m2 = a
        if m2 < 0:
            continue
        acc_n[g] += 1
        top[g, T, 0] += full[m1] - full[m2]
        top[g, T, 1] += parts[m1, 0, C] - parts[m2, 0, C]
        for t in range(T):
            d = parts[m1, 0, t] - parts[m2, 0, t]
            if t == 8 or t == 9:
                d += parts[m1, 0, T + t - 8] - parts[m2, 0, T + t - 8]
            top[g, t, 0] += d
            top[g, t, 1] += abs(d)
        d128 = parts[m1, 0, T] - parts[m2, 0, T] + parts[m1, 0, T + 1] - parts[m2, 0, T + 1]
        top[g, T + 1, 0] += d128
        top[g, T + 1, 1] += abs(d128)
        g1 = -1
        for a in range(4):
            if legal[a] and (g1 < 0 or greedy_value[a] > greedy_value[g1]):
                g1 = a
        greedy[g, 0] += g1 != m1
        greedy[g, 1] += full[m1] - full[g1]
        for k in range(1, K):
            best = -1
            value = -np.inf
            for a in range(4):
                if legal[a]:
                    x = parts[a, k, C] + kept(keep[k], parts[a, k])
                    if x > value:
                        best, value = a, x
            leave[g, k - 1, 0] += best != m1
            leave[g, k - 1, 1] += full[m1] - full[best]


if __name__ == "__main__":
    per = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    threads = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    z = np.load(DATA + "j1-boards.npz")
    sources, parts_of_game = [str(s) for s in z["sources"]], [str(p) for p in z["parts"]]
    rng = np.random.default_rng(1)
    at = []
    for h in range(2):
        for p in range(len(parts_of_game)):
            rows = np.flatnonzero((z["source"] == sources.index("ref-d3")) & (z["half"] == h) & (z["part"] == p))
            at.append(np.sort(rng.choice(rows, min(per, len(rows)), replace=False)))
    at = np.concatenate(at)
    boards, group = z["boards"][at], (z["half"][at].astype(np.int64) * len(parts_of_game) + z["part"][at])
    main, split = NTupleNetwork.load(ref.MAIN)[0], NTupleNetwork.load(ref.SPLIT512)[0]
    names, _, _, starts, _ = tables(split.layout)
    keep, G = masks(), 2 * len(parts_of_game)
    run = lambda b, g, out: analyse(main.weights, main.layout, split.weights, split.layout, b, g, starts, keep, *out)
    fresh = lambda: (np.zeros(G, np.int64), np.zeros((G, T + 2, 2)), np.zeros((G, K - 1, 2)), np.zeros((G, 2)), np.zeros(1))
    run(boards[:1], group[:1], fresh())
    began = time.perf_counter()
    chunks = np.array_split(np.random.default_rng(2).permutation(len(boards)), threads * 8)
    outs = [fresh() for _ in chunks]
    with ThreadPoolExecutor(threads) as pool:
        for n, _ in enumerate(pool.map(lambda job: run(boards[job[0]], group[job[0]], job[1]), zip(chunks, outs))):
            print(f"  {n + 1} of {len(chunks)} parts in {time.perf_counter() - began:,.0f} s", flush=True)
    acc_n, top, leave, greedy = (sum(o[k] for o in outs) for k in range(4))
    worst = max(float(o[4][0]) for o in outs)
    assert worst < 1e-9, worst
    np.savez_compressed(DATA + "j1-depth3.npz", acc_n=acc_n, top=top, leave=leave, greedy=greedy, names=np.array(names), sets=np.array(SETS), parts=z["parts"])
    print(f"{len(boards):,} boards ({int(acc_n.sum()):,} with two legal moves) in {time.perf_counter() - began:,.0f} s; the largest relative difference from the reference search's own values is {worst:.1e}")
