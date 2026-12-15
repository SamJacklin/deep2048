"""Stream J, J1.6: how each table of a checkpoint is being trained. The checkpoint must hold its coherence sums; a
weights-only snapshot has no history and none is made up for it.
    weights     written (a coherence history) and not, per table
    coherence   |sum of errors| / sum of their sizes over the written weights: the multiplier on the rate, so the
                rate times it is the weight's effective learning rate
    visits      the checkpoint plays GAMES greedy whole games alone (seeds 730,000 on), as training plays its whole
                games, and every read of every weight is counted: in training each read is one update. How the
                written weights divide by visits in that window, and how many reads land on a weight with no history
                or one visited fewer than 10 times in the window
    step        for an afterstate, the first-order change of its own value from one update is
                rate x error x sum over its distinct weights of (multiplicity squared x coherence). That sum, by table
                and stage; and the same sum against the weights the next afterstate of the game reads (multiplicity
                here x multiplicity there x coherence): how far an update of one board moves the next
    errors      the TD errors of that play, by stage
    kernel      the first-order sum against the trainer's own per-weight update, run on a copy of the sums of the
                weights 2,000 boards read, repeats in the order the trainer meets them
With `tables` as a third argument only the first two are printed (no games), for the historical checkpoints.
From the repository root:    uv run python experiments/stream-j/j1_learning.py CHECKPOINT NAME [GAMES | tables]"""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-e")
sys.path.insert(0, "experiments/stream-j")
from common import DATA, table_of, tables
from e1 import trace_game
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import CoherenceTraces, _update_coherent_weight, fill_indices
from deep_2048.game import bitboard as bb

FIRST, ROOM = 730_000, 250_000
STAGES = ("below 8192", "8192", "16384", "32768")
BINS = (1, 2, 10, 100, 1000)


@njit
def stage_of(board):
    top = bb.max_exponent(board)
    return 3 if top >= 15 else 2 if top == 14 else 1 if top == 13 else 0


@njit
def stages_of(boards):
    out = np.zeros(len(boards), np.int64)
    for i in range(len(boards)):
        out[i] = stage_of(boards[i])
    return out


@njit(nogil=True)
def count_reads(lay, afters, counts):
    """Add every read of the afterstates' weights to counts."""
    idx = np.zeros(160, np.int64)
    for i in range(len(afters)):
        for k in range(fill_indices(lay, afters[i], afters[i], idx)):
            counts[idx[k]] += 1


@njit
def steps(lay, afters, coherence, written, counts, starts, own, onward, reads, fresh):
    """By stage and table: the own-value sum, the sum against the next afterstate, reads, and reads on weights with
    no history or under 10 visits in the window."""
    idx, nxt = np.zeros(160, np.int64), np.zeros(160, np.int64)
    for i in range(len(afters)):
        s = stage_of(afters[i])
        n = fill_indices(lay, afters[i], afters[i], idx)
        m = fill_indices(lay, afters[i + 1], afters[i + 1], nxt) if i + 1 < len(afters) and afters[i + 1] != 0 else 0
        for k in range(n):
            t = table_of(idx[k], starts)
            reads[s, t] += 1
            fresh[s, t, 0] += not written[idx[k]]
            fresh[s, t, 1] += counts[idx[k]] < 10
            # each read meets its weight's every read once: summed over reads this is multiplicity squared a weight
            mult = 0
            for j in range(n):
                mult += idx[j] == idx[k]
            own[s, t] += mult * coherence[idx[k]]
            there = 0
            for j in range(m):
                there += nxt[j] == idx[k]
            onward[s, t] += there * coherence[idx[k]]


@njit
def kernel_check(lay, afters, errors, abs_errors, rate, error, out):
    """For each afterstate: the first-order sum, and the change of its own value when the trainer's per-weight update
    is run over its reads in order on a copy of those weights' sums."""
    idx = np.zeros(160, np.int64)
    for i in range(len(afters)):
        n = fill_indices(lay, afters[i], afters[i], idx)
        local = np.zeros(n, np.int64)
        distinct = 0
        for k in range(n):
            local[k] = -1
            for j in range(k):
                if idx[j] == idx[k]:
                    local[k] = local[j]
                    break
            if local[k] < 0:
                local[k] = distinct
                distinct += 1
        e, a, w = np.zeros(distinct), np.zeros(distinct), np.zeros(distinct)
        first = 0.0
        for k in range(n):
            e[local[k]], a[local[k]] = errors[idx[k]], abs_errors[idx[k]]
        for q in range(distinct):
            mult = np.sum(local == q)
            first += mult * mult * (abs(e[q]) / a[q] if a[q] > 0 else 1.0)
        traces = CoherenceTraces(e, a, 1.0)
        for k in range(n):
            _update_coherent_weight(w, traces, local[k], rate, error)
        moved = 0.0
        for k in range(n):
            moved += w[local[k]]
        out[i, 0], out[i, 1] = rate * error * first, moved


if __name__ == "__main__":
    path, name = sys.argv[1], sys.argv[2]
    tables_only = len(sys.argv) > 3 and sys.argv[3] == "tables"
    games = int(sys.argv[3]) if len(sys.argv) > 3 and not tables_only else 600
    net, meta = NTupleNetwork.load(path)
    w, lay = net.weights, net.layout
    names, cells, limits, starts, sizes = tables(lay)
    T = len(names)
    with np.load(path) as z:
        assert "coherence_errors" in z.files, f"{path} holds no coherence sums"
        errors, abs_errors = z["coherence_errors"], z["coherence_abs_errors"]
    print(f"{name} ({path}): {meta.games_played:,} games, rate {meta.learning_rate}, {lay.n_weights:,} weights")
    written = abs_errors > 0
    coherence = np.ones(len(w), np.float32)
    np.divide(np.abs(errors), abs_errors, out=coherence, where=written)
    result = {"name": name, "path": path, "games_played": meta.games_played, "rate": meta.learning_rate, "tables": names, "weights": [int(x) for x in sizes]}
    print("| Table | Weights | Written | Share written | Mean coherence | Median | Weighted by the size of the errors | Effective rate (rate x weighted coherence) |\n|---|---:|---:|---:|---:|---:|---:|---:|")
    result["written"], result["coherence"] = [], []
    for t in range(T):
        x = slice(starts[t], starts[t] + sizes[t])
        c, a = coherence[x][written[x]], abs_errors[x][written[x]].astype(np.float64)
        weighted = float((c * a).sum() / a.sum()) if len(c) else float("nan")
        result["written"].append(int(len(c)))
        result["coherence"].append([float(c.mean()) if len(c) else float("nan"), float(np.median(c)) if len(c) else float("nan"), weighted])
        print(f"| {names[t]} | {sizes[t]:,} | {len(c):,} | {100 * len(c) / sizes[t]:.1f}% | {c.mean():.3f} | {np.median(c):.3f} | {weighted:.3f} | {meta.learning_rate * weighted:.5f} |")
    if tables_only:
        json.dump(result, open(f"{DATA}j1-learning-{name}.json", "w"))
        sys.exit(0)

    trace_game(w, lay, np.random.default_rng(0), np.zeros(4, np.uint64), np.zeros(4, np.uint64), np.zeros(4, np.float32), np.zeros(4, np.int32))
    counts = np.zeros(len(w), np.uint32)
    began = time.perf_counter()

    def play(seed):
        room = (np.zeros(ROOM, np.uint64), np.zeros(ROOM, np.uint64), np.zeros(ROOM, np.float32), np.zeros(ROOM, np.int32))
        n = trace_game(w, lay, np.random.default_rng(seed), *room)
        r, v = room[3][:n].astype(np.float64), room[2][:n].astype(np.float64)
        return room[1][:n].copy(), np.append(r[1:] + v[1:], 0.0) - v

    with ThreadPoolExecutor(3) as pool:
        played = list(pool.map(play, range(FIRST, FIRST + games)))
    for afters, _ in played:
        count_reads(lay, afters, counts)
    moves = sum(len(a) for a, _ in played)
    print(f"\nvisits: {games} greedy games alone, {moves:,} afterstates in {time.perf_counter() - began:,.0f} s. Written weights by visits in that window, and the share of all reads that land on each kind:")
    print("| Table | Reads a board | Written, not visited | Visited once | 2 to 9 | 10 to 99 | 100 to 999 | 1,000 or more | Visited, never written | Reads on a weight with no history | Reads on one visited under 10 times |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    result["visits"] = []
    for t in range(T):
        x = slice(starts[t], starts[t] + sizes[t])
        c, wr = counts[x], written[x]
        total = float(c.sum(dtype=np.int64))
        bands = [int(((c >= lo) & (c < hi) & wr).sum()) for lo, hi in zip(BINS, BINS[1:] + (1 << 20,))]
        row = [total / moves, int((wr & (c == 0)).sum())] + bands + [int((~wr & (c > 0)).sum()), float(c[~wr].sum(dtype=np.int64)) / max(total, 1), float(c[c < 10].sum(dtype=np.int64)) / max(total, 1)]
        result["visits"].append(row)
        print(f"| {names[t]} | {row[0]:.2f} | {row[1]:,} | " + " | ".join(f"{b:,}" for b in bands) + f" | {row[7]:,} | {100 * row[8]:.3f}% | {100 * row[9]:.2f}% |")

    own, onward, reads, fresh = np.zeros((4, T)), np.zeros((4, T)), np.zeros((4, T), np.int64), np.zeros((4, T, 2), np.int64)
    boards = np.zeros(4, np.int64)
    td = [[] for _ in range(4)]
    for afters, errs in played[:200]:
        padded = np.append(afters, np.uint64(0))
        steps(lay, padded[:-1], coherence, written, counts, starts, own, onward, reads, fresh)
        st = stages_of(afters)
        boards += np.bincount(st, minlength=4)
        for s in range(4):
            td[s].append(errs[::7][st[::7] == s])
    print(f"\nstep: {int(boards.sum()):,} afterstates of the first 200 games ({', '.join(f'{STAGES[s]} {boards[s]:,}' for s in range(4))}). Sum of multiplicity squared x coherence a board, by table (own value), "
          "and the same against the next afterstate's reads, as a share of the own-value sum:")
    print("| Table | " + " | ".join(f"Own: {s}" for s in STAGES) + " | " + " | ".join(f"Next board: {s}" for s in STAGES) + " |\n|---|" + "---:|" * 8)
    for t in range(T):
        print(f"| {names[t]} | " + " | ".join(f"{own[s, t] / boards[s]:.3f}" if boards[s] else "" for s in range(4)) + " | "
              + " | ".join(f"{100 * onward[s, t] / own[s, t]:.1f}%" if own[s, t] > 0 else "" for s in range(4)) + " |")
    print("| all | " + " | ".join(f"{own[s].sum() / boards[s]:.3f}" if boards[s] else "" for s in range(4)) + " | "
          + " | ".join(f"{100 * onward[s].sum() / own[s].sum():.1f}%" if own[s].sum() > 0 else "" for s in range(4)) + " |")
    rate = meta.learning_rate
    print("    one update moves a board's own value by " + ", ".join(f"{rate * own[s].sum() / boards[s]:.4f} ({STAGES[s]})" for s in range(4) if boards[s]) + f" of its error, at rate {rate}")
    print("    reads on weights with no history, and visited under 10 times in the window, by stage: "
          + "; ".join(f"{STAGES[s]} {100 * fresh[s, :, 0].sum() / reads[s].sum():.3f}% and {100 * fresh[s, :, 1].sum() / reads[s].sum():.2f}%" for s in range(4) if boards[s]))
    result["own"], result["onward"], result["boards"], result["reads"], result["fresh"] = (own / np.maximum(boards, 1)[:, None]).tolist(), onward.tolist(), boards.tolist(), reads.tolist(), fresh.tolist()

    print("\nerrors: TD errors of that play (every seventh afterstate):\n| Stage | Afterstates | Mean | Mean size | Median size | 90th percentile | 99th percentile |\n|---|---:|---:|---:|---:|---:|---:|")
    result["errors"] = []
    for s in range(4):
        e = np.concatenate(td[s]) if td[s] else np.zeros(0)
        if len(e) > 100:
            a = np.abs(e)
            result["errors"].append([STAGES[s], len(e), float(e.mean()), float(a.mean()), float(np.median(a)), float(np.percentile(a, 90)), float(np.percentile(a, 99))])
            print(f"| {STAGES[s]} | {len(e):,} | {e.mean():+.1f} | {a.mean():.1f} | {np.median(a):.1f} | {np.percentile(a, 90):.1f} | {np.percentile(a, 99):.1f} |")

    sample = np.concatenate([a for a, _ in played[:50]])
    sample = sample[np.random.default_rng(0).choice(len(sample), 2000, replace=False)]
    out = np.zeros((len(sample), 2))
    kernel_check(lay, sample, errors, abs_errors, rate, 100.0, out)
    ratio = out[:, 1] / out[:, 0]
    print(f"\nkernel: on 2,000 of those afterstates with an error of 100, the trainer's per-weight update moves the board's value by {out[:, 1].mean():.3f} on average against the first-order sum's {out[:, 0].mean():.3f}; "
          f"their ratio is {ratio.mean():.6f} on average, {ratio.min():.6f} to {ratio.max():.6f} (they part only where a weight is read twice: its later steps use sums that already hold the first)")
    result["kernel"] = [float(out[:, 1].mean()), float(out[:, 0].mean()), float(ratio.mean()), float(ratio.min()), float(ratio.max())]
    json.dump(result, open(f"{DATA}j1-learning-{name}.json", "w"))
