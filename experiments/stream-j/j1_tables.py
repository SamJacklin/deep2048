"""Stream J, J1.3 to J1.5 at greedy: what each of the 13 tables is read for and what it adds to a decision, on the
boards of j1_data.py. Every board is read exactly as its source's player reads it: the reference player reads boards
below a 16384 with the main network and later ones with the mature Split512, a board holding a 32768 halved above its
gap first (the player's own, external, downgrade) and a move that makes the 32768 read halved (BOUNDARY); a network
alone reads the real board. Inside the network the six-cell tables read the board downgraded by Split512's rule and
the small-tile tables read the board as it was passed in (checked here against the network's own evaluate()).

For each source, half (selection, confirmation) and part of the game, per table:
    usage       active symmetric placements on the chosen afterstate (0 to 8), distinct weights among them, how often
                one weight is read twice or more, distinct weights over the whole sample, reads on weights the network
                has barely trained (by the size of its coherence sums: only for the mature Split512, since its reset)
    value       what the table adds to the chosen afterstate's value, and to the gap between any two legal moves
    margin      what it adds to the best move's lead over the second, the correlation of that with the other tables'
    leave out   with the table's part taken off every move: how often the best move changes, and what the full
                network thinks the new choice loses. Also for both eight-cell tables together, the three nine-cell
                tables together, all five, and only the eight-cell reads that hold a 128.
The leave-out figures say how much the present weights lean on a table, not what a network trained without it would do.
From the repository root:    uv run python experiments/stream-j/j1_tables.py
Writes experiments/stream-j/data/j1-tables.npz and j1-decisions.npz (each board's two best afterstates as read)."""
import sys, time
import numpy as np
from numba import njit
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-j")
from common import DATA, table_of, tables
from experiments.audit import player, ref
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import evaluate, fill_indices
from deep_2048.game import bitboard as bb

T, SETS = 13, ("E8-A and E8-B", "N9-A, N9-B and N9-C", "all five small-tile tables", "E8-A reads holding a 128", "E8-B reads holding a 128", "eight-cell reads holding a 128")
K = T + len(SETS)
CONTROL = "checkpoints/ntuple/stream-f-control-split512-seed42/games_%d.npz"
RARE = (0.0, 10.0, 100.0)


@njit
def holds_128(index):
    """Whether a strip table's index (3 bits a cell) has a cell holding a 128."""
    for _ in range(8):
        if index & 7 == 7:
            return True
        index >>= 3
    return False


@njit
def analyse(w0, lay0, w1, lay1, composite, boards, group, starts, sums, typical, acc_n, act_hist, mult_hist, value, pair, top, corr_c, corr_d, act2, overlap, leave, rare, n128, out, reads, mismatch):
    idx = np.zeros((4, 160), np.int64)
    n_idx, c, x, v, rw = np.zeros(4, np.int64), np.zeros((4, T)), np.zeros((4, K)), np.zeros(4), np.zeros(4)
    read_boards = np.zeros(4, np.uint64)
    n_reads = 0
    for i in range(len(boards)):
        s, g = boards[i], group[i]
        root, late, boundary = s, False, False
        if composite:
            root, late, boundary = player.prepare(s)
        w, lay = (w1, lay1) if late or not composite else (w0, lay0)
        legal = np.zeros(4, np.bool_)
        for a in range(4):
            after, reward = bb.move(root, a)
            if after == root:
                continue
            legal[a] = True
            rb, rs = after, root
            if boundary and bb.max_exponent(after) >= 15:
                rb = rs = player.halved_above_gap(after)
            read_boards[a], rw[a] = rb, reward
            n_idx[a] = fill_indices(lay, rb, rs, idx[a])
            c[a, :] = 0.0
            x[a, :] = 0.0
            for k in range(n_idx[a]):
                t = table_of(idx[a, k], starts)
                c[a, t] += w[idx[a, k]]
                if (t == 8 or t == 9) and holds_128(idx[a, k] - starts[t]):
                    x[a, T + 3 + t - 8] += w[idx[a, k]]
            x[a, :T] = c[a]
            x[a, T], x[a, T + 1] = c[a, 8] + c[a, 9], c[a, 10] + c[a, 11] + c[a, 12]
            x[a, T + 2], x[a, T + 5] = x[a, T] + x[a, T + 1], x[a, T + 3] + x[a, T + 4]
            v[a] = reward + c[a].sum()
            if abs(v[a] - (reward + evaluate(w, lay, rb, rs))) > 1e-6 * max(1.0, abs(v[a])):
                mismatch[0] += 1
        m1 = m2 = -1
        for a in range(4):
            if legal[a] and (m1 < 0 or v[a] > v[m1]):
                m1 = a
        for a in range(4):
            if legal[a] and a != m1 and (m2 < 0 or v[a] > v[m2]):
                m2 = a
        if m1 < 0:
            continue
        acc_n[g, 0] += 1
        out[i, 0], out[i, 1] = read_boards[m1], read_boards[m2] if m2 >= 0 else 0
        # usage on the chosen afterstate
        for t in range(T):
            r = 0
            for k in range(n_idx[m1]):
                if table_of(idx[m1, k], starts) == t:
                    r += 1
                    first, mult = True, 0
                    for j in range(n_idx[m1]):
                        if idx[m1, j] == idx[m1, k]:
                            mult += 1
                            if j < k:
                                first = False
                    if first:
                        mult_hist[g, t, mult] += 1
                    if (t == 8 or t == 9) and holds_128(idx[m1, k] - starts[t]):
                        n128[g, t - 8] += 1
                    if late and len(sums) > 1:
                        size = sums[idx[m1, k]] / typical
                        rare[g, t, 3] += 1
                        for q in range(3):
                            if size <= RARE[q]:
                                rare[g, t, q] += 1
            act_hist[g, t, r] += 1
            value[g, t, 0] += c[m1, t]
            value[g, t, 1] += abs(c[m1, t])
            for u in range(T):
                corr_c[g, t, u] += c[m1, t] * c[m1, u]
        value[g, T, 0] += v[m1] - rw[m1]
        value[g, T, 1] += abs(v[m1] - rw[m1])
        if n_reads + n_idx[m1] <= len(reads):
            reads[n_reads: n_reads + n_idx[m1]] = idx[m1, : n_idx[m1]]
            n_reads += n_idx[m1]
        for a in range(4):
            for b in range(a + 1, 4):
                if legal[a] and legal[b]:
                    acc_n[g, 1] += 1
                    for t in range(T):
                        pair[g, t] += abs(c[a, t] - c[b, t])
                    pair[g, T] += abs(v[a] - v[b])
        if m2 < 0:
            continue
        acc_n[g, 2] += 1
        margin = v[m1] - v[m2]
        top[g, T, 0] += margin
        top[g, T, 1] += rw[m1] - rw[m2]
        for t in range(T):
            d = c[m1, t] - c[m2, t]
            top[g, t, 0] += d
            top[g, t, 1] += abs(d)
            for u in range(T):
                corr_d[g, t, u] += d * (c[m1, u] - c[m2, u])
            r1 = r2 = shared = 0
            for k in range(n_idx[m1]):
                if table_of(idx[m1, k], starts) == t:
                    r1 += 1
                    for j in range(n_idx[m2]):
                        if idx[m2, j] == idx[m1, k]:
                            shared += 1
                            break
            for j in range(n_idx[m2]):
                r2 += table_of(idx[m2, j], starts) == t
            act2[g, t, int(r1 > 0) + int(r2 > 0)] += 1
            overlap[g, t, 0] += shared
            overlap[g, t, 1] += r1
        for k in range(K):
            best = -1
            for a in range(4):
                if legal[a] and (best < 0 or v[a] - x[a, k] > v[best] - x[best, k]):
                    best = a
            leave[g, k, 0] += best != m1
            leave[g, k, 1] += v[m1] - v[best]
            leave[g, k, 2] += abs(x[m1, k] - x[m2, k])
            leave[g, k, 3] += x[m1, k] - x[m2, k]
    return n_reads


if __name__ == "__main__":
    z = np.load(DATA + "j1-boards.npz")
    sources, parts = [str(s) for s in z["sources"]], [str(p) for p in z["parts"]]
    G = len(sources) * 2 * len(parts)
    group = (z["source"].astype(np.int64) * 2 + z["half"]) * len(parts) + z["part"]
    main, split = NTupleNetwork.load(ref.MAIN)[0], NTupleNetwork.load(ref.SPLIT512)[0]
    names, cells, limits, starts, sizes = tables(split.layout)
    assert len(names) == T and (tables(main.layout)[3] == starts).all()
    with np.load(ref.SPLIT512) as saved:
        sums = saved["coherence_abs_errors"]
    acc = dict(acc_n=np.zeros((G, 3), np.int64), act_hist=np.zeros((G, T, 9), np.int64), mult_hist=np.zeros((G, T, 9), np.int64), value=np.zeros((G, T + 1, 2)), pair=np.zeros((G, T + 1)),
               top=np.zeros((G, T + 1, 2)), corr_c=np.zeros((G, T, T)), corr_d=np.zeros((G, T, T)), act2=np.zeros((G, T, 3), np.int64), overlap=np.zeros((G, T, 2), np.int64),
               leave=np.zeros((G, K, 4)), rare=np.zeros((G, T, 4), np.int64), n128=np.zeros((G, 2), np.int64))
    out, mismatch = np.zeros((len(z["boards"]), 2), np.uint64), np.zeros(1, np.int64)
    distinct = np.zeros((len(sources), T, 2), np.int64)
    # the mature Split512's typical error, for sizing its coherence sums: its mean absolute TD error in its own greedy games
    typical = 2000.0
    for s, source in enumerate(sources):
        began = time.perf_counter()
        at = np.flatnonzero(z["source"] == s)
        if source.startswith("ref"):
            nets, composite = (main, split), True
        elif source == "split512-d1":
            nets, composite = (split, split), False
        else:
            control = NTupleNetwork.load(CONTROL % (500_000 if source == "control-500k" else 1_000_000))[0]
            nets, composite = (control, control), False
        reads = np.zeros(len(at) * 110, np.int64)
        result = np.zeros((len(at), 2), np.uint64)
        n = analyse(nets[0].weights, nets[0].layout, nets[1].weights, nets[1].layout, composite, z["boards"][at], group[at], starts, sums if source != "control-500k" and source != "control-1M" else np.zeros(1, np.float32), typical,
                    acc["acc_n"], acc["act_hist"], acc["mult_hist"], acc["value"], acc["pair"], acc["top"], acc["corr_c"], acc["corr_d"], acc["act2"], acc["overlap"], acc["leave"], acc["rare"], acc["n128"], result, reads, mismatch)
        out[at] = result
        # distinct weights read over the source's sample: for the reference player the two networks' reads are told
        # apart by the board's stage, so they are counted together as (network, weight) pairs would be to within the overlap
        unique = np.unique(reads[:n])
        for t in range(T):
            inside = (reads[:n] >= starts[t]) & (reads[:n] < starts[t] + sizes[t])
            distinct[s, t] = int(inside.sum()), int(((unique >= starts[t]) & (unique < starts[t] + sizes[t])).sum())
        print(f"{source}: {len(at):,} boards in {time.perf_counter() - began:,.0f} s, {int(mismatch[0])} values differing from evaluate()", flush=True)
        del reads, unique
    assert mismatch[0] == 0
    np.savez_compressed(DATA + "j1-tables.npz", **acc, distinct=distinct, names=np.array(names), sets=np.array(SETS), sources=z["sources"], parts=z["parts"], totals=z["totals"], typical=typical)
    np.savez_compressed(DATA + "j1-decisions.npz", best=out[:, 0], second=out[:, 1])
    print("saved")
