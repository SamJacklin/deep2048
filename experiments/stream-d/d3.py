"""D3: three ways to update an afterstate the player did not choose, on the same roots, targets and coherence.
    A  ordinary: delta w = s * C phi(x)
    B  capped: A times min(1, 0.5 / step), the cap of d2.py
    C  projected: delta w = s * (C phi(x) - C A' pinv(A C A') A C phi(x)), A the reads of the protected afterstates.
       To first order the protected values do not move.
The protected afterstates are the chosen one and, where there is one, the best other move within COMPETITIVE points of
it. Coherence is frozen for the update, so C is one matrix for all three and this is not the temporal coherence update
itself. Every mechanism is scaled to the same adaptation, the alternative's own value moved by its whole error (the
effects are linear in that share), so a smaller update is not counted as a better one; B at the same adaptation is A.
Measured: what is left of the direction after projecting, the size of the weight change, and what the update does to
the root's other afterstates, to the boards 1, 4, 16 and 64 moves later and an unrelated board (their best and next
best afterstates), and on a subset to the depth 3 values of the root and of the next board. Weights changed in place
are put back.     uv run python experiments/stream-d/d3.py [DEPTH3_EACH]      default 150 d3 roots a part"""
import sys, time
import numpy as np
from numba import njit
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-d")
import interfere as it
from corpus import LAGS, PARTS
from d1 import SOURCES, load
from experiments.audit import ref
from deep_2048.agents.ntuple.network import evaluate
from deep_2048.agents.ntuple.search import new_transpositions
from deep_2048.game import bitboard as bb

COMPETITIVE, BETA, KEPT_FLOOR = 1_000.0, 0.5, 0.02
OTHERS = [f"{lag} later" for lag in LAGS] + ["unrelated"]


@njit
def directions(E, A, idx, n, x, a1, a2):
    """The two weight changes that move x's value by 1: ordinary and projected off a1 (and a2 if not -1). Returns the
    weights, the two changes over them, the share of x's own step the projection keeps, and K(x, x)."""
    m = 2 if a2 < 0 else 3
    rows, counts = np.zeros((m, it.READS), np.int64), np.zeros(m, np.int64)
    which = np.array([x, a1, a2])
    for j in range(m):
        rows[j], counts[j] = idx[which[j]], n[which[j]]
    u, phi = it.union(rows, counts, m)
    size = len(u)
    c, g, kxx = np.zeros(size), np.zeros(size), 0.0
    for k in range(size):
        c[k] = it.coherence(E, A, u[k])
        g[k] = c[k] * phi[0, k]
        kxx += phi[0, k] * g[k]
    # the anchors' Gram matrix in the coherence metric and their products with the update, at most 2 by 2
    g11 = g12 = g22 = k1 = k2 = 0.0
    for k in range(size):
        g11 += phi[1, k] * c[k] * phi[1, k]
        k1 += phi[1, k] * g[k]
        if m == 3:
            g12 += phi[1, k] * c[k] * phi[2, k]
            g22 += phi[2, k] * c[k] * phi[2, k]
            k2 += phi[2, k] * g[k]
    lam1 = lam2 = 0.0
    det = g11 * g22 - g12 * g12
    if m == 3 and det > 1e-9 * g11 * g22:
        lam1, lam2 = (g22 * k1 - g12 * k2) / det, (g11 * k2 - g12 * k1) / det
    elif g11 > 0:   # one anchor, or two that read the same weights alike: the pseudoinverse's answer
        lam1 = k1 / g11
    d, own = np.zeros(size), 0.0
    for k in range(size):
        d[k] = g[k] - c[k] * (lam1 * phi[1, k] + (lam2 * phi[2, k] if m == 3 else 0.0))
        own += phi[0, k] * d[k]
    kept = own / kxx
    projected = d / own if kept > KEPT_FLOOR else np.zeros(size)
    return u, g / kxx, projected, kept, kxx


@njit
def root_moves(w, lay, root):
    afters, rewards, values = np.zeros(4, np.uint64), np.zeros(4), np.zeros(4)
    idx, n = np.zeros((4, it.READS), np.int64), np.zeros(4, np.int64)
    legal = it.moves(w, lay, root, afters, rewards, values, idx, n)
    return legal, afters, rewards, values, idx, n


@njit
def changes(u, dw, legal, idx, n):
    out = np.zeros(4)
    for a in range(4):
        if legal[a]:
            out[a] = it.value_change(u, dw, idx[a], n[a])
    return out


if __name__ == "__main__":
    each = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    w, lay, traces, metadata = load(ref.SPLIT512)
    E, A, rate = traces.errors, traces.abs_errors, metadata.learning_rate
    z = dict(np.load("experiments/stream-d/data/roots.npz"))
    rng, table, began = np.random.default_rng(3), new_transpositions(), time.perf_counter()
    deep = set()
    for p in range(1, 5):
        at = np.flatnonzero((z["source"] == 1) & (z["part"] == p))
        deep |= set(rng.choice(at, min(each, len(at)), replace=False).tolist())
    rows, deep_rows, checks = [], [], []
    for r in range(len(z["roots"])):
        deployed = z["source"][r] == 1
        board = lambda b: np.uint64(it.input_board(np.uint64(b), deployed))
        root = board(z["roots"][r])
        legal, afters, rewards, values, idx, n = root_moves(w, lay, root)
        if legal.sum() < 2:
            continue
        q = rewards + values
        ch, runner = it.best_two(legal, q)
        targets = np.array([it.expected_target(w, lay, afters[a]) if legal[a] else 0.0 for a in range(4)])
        others = [root_moves(w, lay, board(b)) if b else None for b in (*z["later"][r], z["other"][r])]
        for x in range(4):
            if not legal[x] or x == ch:
                continue
            rest = [a for a in range(4) if legal[a] and a not in (ch, x)]
            second = max(rest, key=lambda a: q[a]) if rest else -1
            a2 = second if second >= 0 and q[ch] - q[second] < COMPETITIVE else -1
            u, plain, projected, kept, kxx = directions(E, A, idx, n, x, ch, a2)
            error = targets[x] - values[x]
            row = [r, z["source"][r], z["part"][r], a2 >= 0, kept, rate * kxx, min(1.0, BETA / (rate * kxx)), error, q[ch] - q[x]]
            for dw in (plain, projected):
                dv = changes(u, dw, legal, idx, n)
                unprotected = [abs(dv[a]) for a in rest if a != a2]
                row += [np.abs(dw).sum(), (dw ** 2).sum() ** .5, np.abs(dw).max(), abs(dv[ch]), abs(dv[a2]) if a2 >= 0 else np.nan, np.mean(unprotected) if unprotected else np.nan,
                        it.best_two(legal, q + error * dv)[0] != ch]
                for o in others:
                    if o is None or o[0].sum() < 2:
                        row += [np.nan] * 3
                        continue
                    o_legal, _, o_rewards, o_values, o_idx, o_n = o
                    best, nxt = it.best_two(o_legal, o_rewards + o_values)
                    odv = changes(u, dw, o_legal, o_idx, o_n)
                    row += [abs(odv[best]), abs(odv[best] - odv[nxt]), it.best_two(o_legal, o_rewards + o_values + error * odv)[0] != best]
            rows.append(row)
            if len(checks) < 3000 and kept > KEPT_FLOOR:   # the projection checked on the real weights
                held = it.add(w, u, projected, len(u), error)
                checks.append((evaluate(w, lay, afters[x], root) - values[x] - error, evaluate(w, lay, afters[ch], root) - values[ch],
                               evaluate(w, lay, afters[a2], root) - values[a2] if a2 >= 0 else 0.0))
                it.put_back(w, u, held, len(u))
            if r in deep and kept > KEPT_FLOOR:
                boundary = 1 if bb.max_exponent(np.uint64(z["roots"][r])) == 14 else 0
                nxt_board = board(z["later"][r][0]) if z["later"][r][0] else None
                nb = 1 if nxt_board is not None and bb.max_exponent(np.uint64(z["later"][r][0])) == 14 else 0
                search = lambda b, f: ref.dual(w, lay, w, lay, 0.0, f, 1.0, 0.0, b, 3, table)
                before, before_next = search(root, boundary), search(nxt_board, nb) if nxt_board is not None else None
                rec = [z["part"][r], error]
                for dw in (plain, projected):
                    held = it.add(w, u, dw, len(u), error)
                    after, after_next = search(root, boundary), search(nxt_board, nb) if nxt_board is not None else None
                    it.put_back(w, u, held, len(u))
                    for b, a_ in ((before, after), (before_next, after_next)):
                        if b is None:
                            rec += [np.nan] * 3
                            continue
                        ok = ~np.isnan(b)
                        best = it.best_two(ok, np.where(ok, b, -np.inf))[0]
                        change = (a_ - b)[ok]
                        rec += [np.abs(change).mean(), change.max() - change.min(), it.best_two(ok, np.where(ok, a_, -np.inf))[0] != best]
                deep_rows.append(rec)
    d, deep_d, checks = np.array(rows, float), np.array(deep_rows, float), np.array(checks)
    np.savez_compressed("experiments/stream-d/data/d3.npz", rows=d, depth3=deep_d)
    print(f"{len(d):,} alternatives, {time.perf_counter() - began:,.0f} s. The cap (B) acts on {(d[:, 6] < 1).mean():.3%} of them at rate {rate}: at the same adaptation B is A.")
    print(f"The projected change on the real weights, {len(checks):,} updates: the alternative's value misses its target by at most {np.abs(checks[:, 0]).max():.2f} points; the chosen value moves at most {np.abs(checks[:, 1]).max():.3f}, the second protected value at most {np.abs(checks[:, 2]).max():.3f} (float32 weights)")
    P, Q = 9, 9 + 7 + 3 * len(OTHERS)   # where A's and C's columns start
    live = d[:, 4] > KEPT_FLOOR
    print(f"\n== 1. What the projection keeps of the alternative's own step (1 = all of it); under {KEPT_FLOOR} counts as removed and is left out below ({(~live).mean():.2%})")
    print("| Roots | Alternatives | Two protected | Kept: median (5% to 95%) | Kept under a half | Weight change for the same adaptation, C over A: sum of sizes, median | largest weight's change, median |\n|---|---:|---:|---:|---:|---:|---:|")
    groups = [(s, p) for s in range(2) for p in range(5) if ((d[:, 1] == s) & (d[:, 2] == p)).any()]
    for s, p in groups:
        m = (d[:, 1] == s) & (d[:, 2] == p)
        ml = m & live
        print(f"| {SOURCES[s]}, {PARTS[p]} | {m.sum():,} | {d[m, 3].mean():.1%} | {np.median(d[m, 4]):.3f} ({np.percentile(d[m, 4], 5):.3f} to {np.percentile(d[m, 4], 95):.3f}) | {(d[m, 4] < .5).mean():.1%} | {np.median(d[ml, Q] / d[ml, P]):.3f} | {np.median(d[ml, Q + 2] / d[ml, P + 2]):.3f} |")
    print("\n== 2. At the same adaptation (the alternative's value moved by its whole error): what else moves. Shares are of the alternative's own change, mean of sizes; 'changes' is the board's preferred action.")
    print("| Roots | Rule | Chosen | Unprotected alternatives | Root's preferred action changes | " + " | ".join(f"{o}: best | its margin | changes" for o in OTHERS) + " |\n|---|---|---:|---:|---:|" + "---:|" * (3 * len(OTHERS)))
    for s, p in groups + [(-1, -1)]:
        m = live & ((d[:, 1] == s) & (d[:, 2] == p) if s >= 0 else True)
        for name, c in (("A ordinary", P), ("C projected", Q)):
            cells = [f"{np.nanmean(d[m, c + 7 + 3 * j]):.4f} | {np.nanmean(d[m, c + 8 + 3 * j]):.4f} | {np.nanmean(d[m, c + 9 + 3 * j]):.2%}" for j in range(len(OTHERS))]
            print(f"| {'all' if s < 0 else SOURCES[s] + ', ' + PARTS[p]} | {name} | {d[m, c + 3].mean():.4f} | {np.nanmean(d[m, c + 5]):.4f} | {d[m, c + 6].mean():.2%} | " + " | ".join(cells) + " |")
    print(f"\n== 3. Depth 3 values (the reference search) at the same adaptation, {len(deep_d):,} alternatives of d3 roots: mean size of the change of the root's action values, the spread of the changes across its actions, and whether the depth 3 preferred action changes; the same for the next board in the game")
    print("| Roots | n | Own change, mean | Rule | Root: values move | spread | preferred changes | Next board: values move | spread | preferred changes |\n|---|---:|---:|---|---:|---:|---:|---:|---:|---:|")
    for p in [1, 2, 3, 4, -1]:
        m = deep_d[:, 0] == p if p > 0 else np.ones(len(deep_d), bool)
        for name, c in (("A ordinary", 2), ("C projected", 8)):
            print(f"| {'all' if p < 0 else PARTS[p]} | {m.sum():,} | {deep_d[m, 1].mean():+,.0f} | {name} | {deep_d[m, c].mean():,.0f} | {deep_d[m, c + 1].mean():,.0f} | {deep_d[m, c + 2].mean():.2%} | {np.nanmean(deep_d[m, c + 3]):,.0f} | {np.nanmean(deep_d[m, c + 4]):,.0f} | {np.nanmean(deep_d[m, c + 5]):.2%} |")
