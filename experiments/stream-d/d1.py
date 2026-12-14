"""D1: what an update of an afterstate the player did not choose does to the choice. For every root of corpus.py and
every legal afterstate: value, expected target (train.expected_target, the spawn's luck taken out), reads, coherence, and
K between every pair (interfere.py). From those, for an update of one alternative alone:
    its own change, the chosen afterstate's, the other alternatives', the margins', and whether the preferred action
    changes, at the checkpoint's rate and at a set share f of the alternative's own error removed;
    the same on the boards 1, 4, 16 and 64 moves later in the game and on an unrelated board, which get no update.
Then the prediction is checked against train._learn run on the real weights and sums (put back afterwards), and on a
subset the weights are changed in place (put back afterwards) and the reference search's depth 3 values read again.
From the repository root:
    uv run python experiments/stream-d/d1.py [CHECKPOINT] [VERIFY] [DEPTH3_EACH]     default the 6.6M Split512, 2000, 250
Writes experiments/stream-d/data/d1-NAME.npz (one row an alternative)."""
import sys, time
import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-d")
import interfere as it
from corpus import LAGS, PARTS
from experiments.audit import ref
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import evaluate, load_traces
from deep_2048.agents.ntuple.search import new_transpositions
from deep_2048.agents.ntuple.train import _learn
from deep_2048.game import bitboard as bb

SOURCES, FRACTIONS, OTHERS = ("train", "d3"), (0.1, 0.5, 1.0), [f"{lag} later" for lag in LAGS] + ["unrelated"]
COLS = (["root", "source", "part", "rank", "legal", "margin", "e_x", "e_ch", "Kxx", "Kchx", "Kchch", "cos", "third", "flip_native"]
        + [f"{k}_{f}" for f in FRACTIONS for k in ("flip", "direct", "tothird")]
        + [f"{k}_{j}" for j in range(len(OTHERS)) for k in ("ov", "om", "margin")] + ["back", "top1", "top5", "small", "nshared"])
spread = lambda v: f"{np.nanmedian(v):.3f} ({np.nanpercentile(v, 5):.3f} to {np.nanpercentile(v, 95):.3f})"


def rank_of(legal, q, x):
    return int(sum(legal[a] and (q[a] > q[x] or (q[a] == q[x] and a < x)) for a in range(4)))


def flips(legal, q, change, ch):
    return it.best_two(legal, q + change)[0] != ch


def load(path):
    network, metadata = NTupleNetwork.load(path)
    traces = load_traces(path)
    return network.weights, network.layout, traces, metadata


def records(w, lay, E, A, z):
    """root_record for every root with a choice: (row in the corpus, input root, the record, chosen action)."""
    out = []
    for r in range(len(z["roots"])):
        deployed = z["source"][r] == 1
        root = np.uint64(it.input_board(np.uint64(z["roots"][r]), deployed))
        others = np.array([it.input_board(np.uint64(b), deployed) if b else 0 for b in (*z["later"][r], z["other"][r])], np.uint64)
        rec = it.root_record(w, E, A, lay, root, others)
        if rec[0].sum() >= 2:
            out.append((r, root, rec, it.best_two(rec[0], rec[1] + rec[2])[0]))
    return out


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else ref.SPLIT512
    verify, each = (int(v) for v in (sys.argv[2:4] + ["2000", "250"][max(len(sys.argv) - 2, 0):]))
    name = path.split("/")[-1].removesuffix(".npz")
    w, lay, traces, metadata = load(path)
    E, A, rate = traces.errors, traces.abs_errors, metadata.learning_rate
    z = dict(np.load("experiments/stream-d/data/roots.npz"))
    print(f"{path}: {metadata.games_played:,} games, rate {rate}; {len(z['roots']):,} roots", flush=True)

    began = time.perf_counter()
    recs, rows = records(w, lay, E, A, z), []
    for r, root, (legal, rewards, values, targets, K, S, oK, margin, afters, idx, n), ch in recs:
        q, errors = rewards + values, targets - values
        for x in range(4):
            if not legal[x] or x == ch:
                continue
            third = [K[y, x] / K[x, x] for y in range(4) if legal[y] and y not in (ch, x)]
            unit, direct = K[:, x] / K[x, x], np.zeros(4)
            direct[x] = 1.0
            row = [r, z["source"][r], z["part"][r], rank_of(legal, q, x), legal.sum(), q[ch] - q[x], errors[x], errors[ch], K[x, x], K[ch, x], K[ch, ch],
                   S[ch, x] / (S[x, x] * S[ch, ch]) ** .5, np.mean(third) if third else np.nan, flips(legal, q, rate * errors[x] * K[:, x], ch)]
            for f in FRACTIONS:
                with_leak = flips(legal, q, f * errors[x] * unit, ch)
                row += [with_leak, flips(legal, q, f * errors[x] * direct, ch), with_leak and it.best_two(legal, q + f * errors[x] * unit)[0] != x]
            for j in range(len(OTHERS)):
                row += [oK[j, x, 0] / K[x, x], (oK[j, x, 0] - oK[j, x, 1]) / K[x, x], margin[j]]
            row += [K[x, ch] / K[ch, ch], *it.concentration(idx[x], n[x], idx[ch], n[ch], E, A)]
            rows.append(row)
    d = dict(zip(COLS, np.array(rows, float).T))
    np.savez_compressed(f"experiments/stream-d/data/d1-{name}.npz", **d)
    print(f"{len(recs):,} roots with a choice, {len(rows):,} alternatives, {time.perf_counter() - began:,.0f} s\n", flush=True)
    groups = [(s, p) for s in range(2) for p in range(5) if ((d["source"] == s) & (d["part"] == p)).any()]
    label = lambda s, p: f"{SOURCES[s]}, {PARTS[p]}"
    pick = lambda s, p: (d["source"] == s) & (d["part"] == p)

    print("== 1. Errors and steps. Step: the share of its own error one update at the checkpoint's rate removes (rate * K(x, x)).")
    print("| Roots | Alternatives | Chosen: mean error | mean \\|error\\| | step, median (5% to 95%) | Alternative: mean error | mean \\|error\\| | step | margin to the chosen, median | error above the margin |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s, p in groups:
        m = pick(s, p)
        first = m & (d["rank"] == 1)  # one row a root, for the chosen afterstate's figures
        print(f"| {label(s, p)} | {m.sum():,} | {d['e_ch'][first].mean():+,.0f} | {np.abs(d['e_ch'][first]).mean():,.0f} | {spread(rate * d['Kchch'][first])} | {d['e_x'][m].mean():+,.0f} | {np.abs(d['e_x'][m]).mean():,.0f} | {spread(rate * d['Kxx'][m])} | {np.median(d['margin'][m]):,.0f} | {(d['e_x'][m] > d['margin'][m]).mean():.1%} |")

    print("\n== 2. Overlap. Of an alternative's own change, the share the chosen afterstate receives (K(chosen, x) / K(x, x)), the other alternatives receive, and the alternative receives of the chosen afterstate's own update.")
    print("| Roots | Cosine of the reads, chosen and alternative | Chosen receives: median (5% to 95%) | Other alternatives receive | Alternative receives of the chosen's update | Shared weights | Share of K(chosen, x) from its largest weight | from its five largest | from the small tables |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s, p in groups:
        m = pick(s, p)
        print(f"| {label(s, p)} | {np.nanmean(d['cos'][m]):.3f} | {spread(d['Kchx'][m] / d['Kxx'][m])} | {spread(d['third'][m])} | {spread(d['back'][m])} | {np.nanmean(d['nshared'][m]):.1f} | {np.nanmean(d['top1'][m]):.1%} | {np.nanmean(d['top5'][m]):.1%} | {np.nanmean(d['small'][m]):.1%} |")
    print("By the alternative's rank (all roots): chosen receives, median (5% to 95%); cosine; margin, median; error, mean")
    for rank in (1, 2, 3):
        m = d["rank"] == rank
        print(f"  rank {rank + 1}: {m.sum():,} alternatives, {spread(d['Kchx'][m] / d['Kxx'][m])}; {np.nanmean(d['cos'][m]):.3f}; {np.median(d['margin'][m]):,.0f}; {d['e_x'][m].mean():+,.0f}")

    print("\n== 3. The preferred action after an update of one alternative alone. f is the share of the alternative's own error removed; 'direct' counts the alternative's own change only, as if no other value moved.")
    print("| Roots | One update at the rate: margin change over the margin, median | preferred action changes | " + " | ".join(f"f={f}: changes | direct alone | differ by the overlap | to a third action" for f in FRACTIONS) + " |\n|---|---:|---:|" + "---:|" * (4 * len(FRACTIONS)))
    for s, p in groups:
        m = pick(s, p)
        native = rate * d["e_x"][m] * (d["Kchx"][m] - d["Kxx"][m]) / np.maximum(d["margin"][m], 1e-9)
        cells = [f"{d[f'flip_{f}'][m].mean():.1%} | {d[f'direct_{f}'][m].mean():.1%} | {(d[f'flip_{f}'][m] != d[f'direct_{f}'][m]).mean():.2%} | {d[f'tothird_{f}'][m].mean():.2%}" for f in FRACTIONS]
        print(f"| {label(s, p)} | {np.median(native):+.4f} | {d['flip_native'][m].mean():.2%} | " + " | ".join(cells) + " |")

    print("\n== 4. Boards that get no update: of the alternative's own change, what the board's best afterstate receives, and whether its preferred action changes when the alternative's whole error is removed (f=1).")
    print("| Roots | " + " | ".join(f"{o}: best receives, median (95th) | margin, median | preferred changes" for o in OTHERS) + " |\n|---|" + "---:|" * (3 * len(OTHERS)))
    for s, p in groups:
        m, cells = pick(s, p), []
        for j in range(len(OTHERS)):
            ok = m & np.isfinite(d[f"margin_{j}"])
            flip = d[f"margin_{j}"][ok] + d["e_x"][ok] * d[f"om_{j}"][ok] < 0
            cells.append(f"{np.median(d[f'ov_{j}'][ok]):.3f} ({np.percentile(d[f'ov_{j}'][ok], 95):.3f}) | {np.median(d[f'margin_{j}'][ok]):,.0f} | {flip.mean():.2%}")
        print(f"| {label(s, p)} | " + " | ".join(cells) + " |")

    print(f"\n== 5. The prediction against train._learn on the real weights and sums, {verify:,} updates of an alternative", flush=True)
    rng, worst, pairs = np.random.default_rng(1), 0.0, []
    for k in rng.choice(len(recs), verify):
        r, root, (legal, rewards, values, targets, K, S, oK, margin, afters, idx, n), ch = recs[k]
        x = rng.choice([a for a in range(4) if legal[a] and a != ch])
        saved = it.snapshot(w, E, A, idx[x], n[x])
        _learn(w, traces, lay, afters[x], root, targets[x], rate)
        for y in range(4):
            if legal[y]:
                pairs.append((evaluate(w, lay, afters[y], root) - values[y], rate * (targets[x] - values[x]) * K[y, x], y == x))
        it.restore(w, E, A, idx[x], n[x], saved)
        assert all(abs(evaluate(w, lay, afters[y], root) - values[y]) == 0 for y in range(4) if legal[y])
    pairs = np.array(pairs)
    own, cross = pairs[pairs[:, 2] == 1], pairs[pairs[:, 2] == 0]
    for label_, v in (("the alternative itself", own), ("the other afterstates of the root", cross)):
        big = np.abs(v[:, 1]) > 1
        print(f"  {label_}: {len(v):,} values; actual change over predicted, where the prediction is above 1 point ({big.sum():,}): median {np.median(v[big, 0] / v[big, 1]):.4f}, 5% to 95% {np.percentile(v[big, 0] / v[big, 1], 5):.4f} to {np.percentile(v[big, 0] / v[big, 1], 95):.4f}; largest difference {np.abs(v[:, 0] - v[:, 1]).max():.2f} points (weights are float32)")

    print(f"\n== 6. Depth 3 values of the root (the reference search) after an update of one afterstate alone, coherence frozen, weights put back; up to {each} d3 roots a part", flush=True)
    table, out = new_transpositions(), []
    by_row = {rec[0]: rec for rec in recs}
    for p in range(1, 5):
        at = [r for r in by_row if z["source"][r] == 1 and z["part"][r] == p]
        for r in rng.choice(at, min(each, len(at)), replace=False):
            _, root, (legal, rewards, values, targets, K, S, oK, margin, afters, idx, n), ch = by_row[r]
            boundary = 1 if bb.max_exponent(z["roots"][r]) == 14 else 0
            search = lambda: ref.dual(w, lay, w, lay, 0.0, boundary, 1.0, 0.0, root, 3, table)
            before = search()
            best = it.best_two(legal, np.where(legal, before, -np.inf))[0]
            for x in range(4):
                if not legal[x]:
                    continue
                u, phi = it.union(idx[x:x + 1], n[x:x + 1], 1)
                dw = np.array([it.coherence(E, A, i) for i in u]) * phi[0]
                for f in (0.1, 1.0):
                    held = it.add(w, u, dw, len(u), f * (targets[x] - values[x]) / K[x, x])
                    after = search()
                    it.put_back(w, u, held, len(u))
                    new = it.best_two(legal, np.where(legal, after, -np.inf))[0]
                    change = np.where(legal, after - before, np.nan)
                    second = it.best_two(legal, np.where(legal, before, -np.inf))[1]
                    out.append((p, x == ch, f, targets[x] - values[x], np.nanmean(np.abs(change)) / (f * abs(targets[x] - values[x]) + 1e-9), new != best,
                                before[best] - before[second], (after[best] - after[second]) - (before[best] - before[second]), best == ch, np.nanmax(change) - np.nanmin(change)))
            assert (search() == before)[legal].all()
    o = np.array(out, float)
    print("| Roots | Afterstate updated | f | n | Its own change, mean | Depth 3 values move, as a share of that: median (95th) | Spread of the moves across the root's actions, median | Depth 3 margin, median | margin change, mean \\|.\\| | Depth 3 preferred action changes |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for p in range(1, 5):
        for chosen in (1, 0):
            for f in (0.1, 1.0):
                m = (o[:, 0] == p) & (o[:, 1] == chosen) & (o[:, 2] == f)
                if m.sum():
                    print(f"| {PARTS[p]} | {'chosen' if chosen else 'alternative'} | {f} | {m.sum():,} | {(f * o[m, 3]).mean():+,.0f} | {np.median(o[m, 4]):.3f} ({np.percentile(o[m, 4], 95):.3f}) | {np.median(o[m, 9]):,.0f} | {np.median(o[m, 6]):,.0f} | {np.abs(o[m, 7]).mean():,.0f} | {o[m, 5].mean():.1%} |")
    print(f"greedy and depth 3 prefer the same action at {o[:, 8].mean():.1%} of these roots")
    np.savez_compressed(f"experiments/stream-d/data/d1-{name}-depth3.npz", rows=o)
