"""Stream B, B4.3-B4.4 and B6: what the networks' depth 3 disagreements are worth when played out.
    uv run python experiments/streamb/analyze.py ROOTS.npz ROLLOUTS.npz [--features]
Network 0 in ROOTS is the reference (the network that plays the continuations should be it). For every chosen root and
every move played there, the return is averaged over the matched repetitions; pairs of moves are compared rep by rep.
Uncertainty: bootstrap over source games (all roots of a resampled game go together), 2,000 resamples.
--features: B4.4/B6, whether cheap board features (features.py) of the two afterstates predict which network's move
did better, a ridge regression fitted on even source seeds and scored on odd ones (diagnostic only)."""
import sys
import numpy as np
sys.path.insert(0, ".")
from deep_2048.game import bitboard as bb

STAGES = ["first three quarters", "last quarter", "early after 32768", "later after 32768"]
R = np.load(sys.argv[1]); O = np.load(sys.argv[2])
boards, rows, values, seeds, nets = R["boards"], R["rows"], R["values"], R["seeds"], [str(n).split("/")[-2].split("-")[-1] + "/" + str(n).split("/")[-1][:-4] for n in R["nets"]]
stage, rate = rows[:, 1].astype(int), rows[:, 3]
filled = np.where(np.isnan(values), -np.inf, values)
best = filled.argmax(axis=2)
root, action, rep, ret = O["root"], O["action"], O["rep"], O["ret"]
reps = int(O["reps"])
print(f"# {sys.argv[2]}: continuation depth {int(O['depth'])}, {reps} reps, by {str(O['cont'])}; roots {sys.argv[1]}; networks {nets}")
print(f"source games {len(np.unique(seeds[np.unique(root)]))}, roots {len(np.unique(root))}, continuations {len(ret):,}")
for s, d, n, t in O["strata"]:
    print(f"  stratum stage {s} ({STAGES[s]}), {'disagree' if d else 'agree'}: {n} available, {t} played")

table = {}  # (root, action) -> returns by rep
for i, a, r, v in zip(root, action, rep, ret):
    table.setdefault((i, a), np.full(reps, np.nan))[r] = v


def gap(i, a, b):
    return table[(i, a)] - table[(i, b)]


def boot(groups, values, stat=np.mean, n=2000, rng=np.random.default_rng(0)):
    """Mean and bootstrap se over source games."""
    groups, values = np.asarray(groups), np.asarray(values, float)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    est = []
    for _ in range(n):
        pick = rng.choice(ug, len(ug))
        est.append(stat(np.concatenate([values[idx[g]] for g in pick])))
    return stat(values), np.std(est, ddof=1)


roots_played = np.unique(root)
dis = np.array([(best[i] != best[i, 0]).any() for i in roots_played])
# 1. each network's move against the reference's, where they differ
print("\n## Each network's depth 3 move against the reference's, played out (points: its move minus the reference's)")
print("| Network | Stage | Roots where it differs | Realised gap (± se, games clustered) | Reference's predicted gap | Its own predicted gap | It was right |")
print("|---|---|---|---|---|---|---|")
per_net = {}
for k in range(1, len(nets)):
    for s in list(range(4)) + [None]:
        sel = [i for i in roots_played if best[i, k] != best[i, 0] and (s is None or stage[i] == s) and (i, best[i, k]) in table and (i, best[i, 0]) in table]
        if not sel:
            continue
        real = np.array([np.nanmean(gap(i, best[i, k], best[i, 0])) for i in sel])
        pred0 = np.array([values[i, 0, best[i, k]] - values[i, 0, best[i, 0]] for i in sel])
        predk = np.array([values[i, k, best[i, k]] - values[i, k, best[i, 0]] for i in sel])
        m, e = boot(seeds[sel], real)
        per_net[(k, s)] = (sel, real)
        print(f"| {nets[k]} | {'all' if s is None else STAGES[s]} | {len(sel)} | {m:+,.0f} ± {e:,.0f} | {pred0.mean():+,.0f} | {predk.mean():+,.0f} | {np.mean(real > 0):.0%} |")

# 2. calibration of every network's predicted gaps on every played pair
print("\n## Calibration: realised gap between two moves against each network's predicted gap (all played pairs, first move = reference's or best-ranked)")
pairs = []
for i in roots_played:
    acts = sorted({a for (j, a) in table if j == i})
    first = best[i, 0] if best[i, 0] in acts else acts[0]
    for b in acts:
        if b != first:
            pairs.append((i, first, b))
real = np.array([np.nanmean(gap(i, a, b)) for i, a, b in pairs])
noise = np.array([np.nanstd(gap(i, a, b), ddof=1) / np.sqrt(reps) for i, a, b in pairs])
ps = seeds[[p[0] for p in pairs]]
pst = stage[[p[0] for p in pairs]]
print(f"{len(pairs)} pairs; mean realised gap {real.mean():+,.0f}; median per-pair noise (se of its {reps} reps) {np.median(noise):,.0f}")
print("| Network | Stage | Mean predicted gap | Mean realised gap | Slope (realised on predicted, ± se) | Sign agrees | Sign agrees where realised gap > 2 se |")
print("|---|---|---|---|---|---|---|")
for k in range(len(nets)):
    pred = np.array([values[i, k, a] - values[i, k, b] for i, a, b in pairs])
    for s in list(range(4)) + [None]:
        m = np.ones(len(pairs), bool) if s is None else pst == s
        if m.sum() < 5:
            continue
        slope = lambda idx: np.polyfit(pred[idx], real[idx], 1)[0] if np.ptp(pred[idx]) > 0 else np.nan
        mi = np.flatnonzero(m)
        sl, se_sl = boot(ps[mi], mi, stat=lambda ix: slope(ix.astype(int)))
        clear = m & (np.abs(real) > 2 * noise)
        print(f"| {nets[k]} | {'all' if s is None else STAGES[s]} | {pred[m].mean():+,.0f} | {real[m].mean():+,.0f} | {sl:.2f} ± {se_sl:.2f} | "
              f"{np.mean(np.sign(pred[m]) == np.sign(real[m])):.0%} | {np.mean(np.sign(pred[clear]) == np.sign(real[clear])) if clear.any() else np.nan:.0%} ({clear.sum()}) |")

# 3. margin bins for the reference
print("\n## By the reference's predicted margin between the two moves (all pairs)")
pred0 = np.array([values[i, 0, a] - values[i, 0, b] for i, a, b in pairs])
for lo, hi in ((0, 100), (100, 500), (500, 2000), (2000, 10000), (10000, np.inf)):
    m = (np.abs(pred0) >= lo) & (np.abs(pred0) < hi)
    if m.sum() >= 3:
        mm, ee = boot(ps[m], real[m])
        print(f"  |predicted| {lo:,}-{hi:,}: {m.sum()} pairs, predicted {pred0[m].mean():+,.0f}, realised {mm:+,.0f} ± {ee:,.0f}, sign agrees {np.mean(np.sign(pred0[m]) == np.sign(real[m])):.0%}")

# 4. how often the networks differ (a realised gap above is a whole-game effect of one move; such effects do not add
# up over a game's disagreements, so no per-game total is formed)
print("\n## Moves per game in each stage and how often each network's depth 3 move differs from the reference's")
n_games = len(np.unique(R["final_seeds"]))
for k in range(1, len(nets)):
    parts = []
    for s in range(4):
        m = stage == s
        parts.append(f"{STAGES[s]}: {m.sum() / R['rates'][s] / n_games:,.0f} moves, differs at {np.mean(best[m, k] != best[m, 0]):.1%}")
    print(f"  {nets[k]}: " + "; ".join(parts))

if "--features" in sys.argv:
    from experiments.streamb.features import NAMES, features
    print("\n## B4.4/B6: do features of the two afterstates predict which network's move did better? (ridge, fit even seeds, score odd)")
    X, y, g, st = [], [], [], []
    for k in range(1, len(nets)):
        for s in range(4):
            if (k, s) not in per_net:
                continue
            sel, rl = per_net[(k, s)]
            for i, v in zip(sel, rl):
                b0 = np.uint64(boards[i]); root_b = b0
                fa = features(bb.move(root_b, int(best[i, k]))[0]); fb = features(bb.move(root_b, int(best[i, 0]))[0])
                root_f = features(root_b)
                margin = values[i, 0, best[i, 0]] - values[i, 0, best[i, k]]
                agree = np.sum(best[i] == best[i, k])
                X.append(np.concatenate([fa - fb, root_f, [margin / 1000, agree, s == 0, s == 1, s == 2, s == 3]]))
                y.append(v); g.append(seeds[i]); st.append(s)
    X, y, g = np.array(X), np.array(y), np.array(g)
    names = [f"d_{n}" for n in NAMES] + [f"root_{n}" for n in NAMES] + ["ref_margin_k", "nets_agreeing", "s0", "s1", "s2", "s3"]
    tr, te = g % 2 == 0, g % 2 == 1
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
    Z = (X - mu) / sd
    for lam in (1.0, 10.0, 100.0):
        A = Z[tr]; w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (y[tr] - y[tr].mean()))
        p = Z[te] @ w + y[tr].mean()
        r = np.corrcoef(p, y[te])[0, 1]
        hit = np.mean(np.sign(p) == np.sign(y[te]))
        base = max(np.mean(y[te] > 0), np.mean(y[te] <= 0))
        gain = np.mean(np.where(p > 0, y[te], 0))
        print(f"  lambda {lam:>5}: {tr.sum()} train, {te.sum()} test rows; out-of-sample r {r:+.3f}; sign right {hit:.0%} (always-the-majority {base:.0%}); "
              f"points a disagreement if the other move were taken when predicted better {gain:+,.0f} (always {y[te].mean():+,.0f})")
        top = np.argsort(-np.abs(w))[:6]
        print("    largest weights: " + ", ".join(f"{names[j]} {w[j]:+,.0f}" for j in top))
