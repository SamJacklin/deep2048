"""Stream C3/C5: does the probability-weighted horizon (g) say more than the immediate afterstate (f) about which move
does better, beyond the reference's depth 3 margin?
    uv run python experiments/stream-c/fit.py DATA.npz [OUT.npz]
Rows: (root, alternative a, reference move b). Splits by source seed (all rows of a root, and all roots of a game, in
one split): seed % 5 in {0, 1, 2} training, 3 validation, 4 held out (diagnostic; these games were already looked at in
B6, so this is development evidence).
Targets (mean over the matched repetitions):
  score       y = return after a - return after b (Stream B's convention: rewards to the first 32768 + 262,827 if made)
  conversion  y = kappa * (P(32768 | a) - P(32768 | b)), kappa = the mean return of continuations that made the 32768
              less those that did not, on training rows only (a calibrated score scale, so the same residual form fits)
Models, all antisymmetric (swapping a and b negates the prediction; no intercept, features scaled but not centred):
  M0  the reference: predicted y = gap = Q3(a) - Q3(b)                 (theta = 0)
  M1  gap + theta . (f_a - f_b)       immediate-afterstate features
  M2  gap + theta . (g_a - g_b)       probability-weighted horizon features (the residual's exact local effect)
  M12 both
Fit: Huber (delta = 1.345 x the training MAD of y - gap) of (gap + theta . z - y) + lambda ||theta||^2 (per row, on
the delta scale), lambda from {1e-3, 1e-2, 1e-1, 1} by validation loss; 'ordinary' or 'uncertainty' weighting (each
row 1 / its repetition variance, normalised to median 1 and clipped to [0.2, 5]). Reported on held-out rows: loss
against M0, sign agreement, and the rows whose preference the model flips (gap + theta . z > 0): how many, and what
they realised (score and conversion), clustered over source games (2,000 bootstrap resamples)."""
import sys
import numpy as np

D = np.load(sys.argv[1])
seed = D["seed"]
split = np.where(seed % 5 <= 2, 0, np.where(seed % 5 == 3, 1, 2))
gap = D["qa"] - D["qb"]
ys = np.nanmean(D["ret_a"] - D["ret_b"], axis=1)
yc_raw = np.nanmean(D["made_a"] - D["made_b"], axis=1)
reps = D["ret_a"].shape[1]
var_s = np.nanvar(D["ret_a"] - D["ret_b"], axis=1, ddof=1) / reps
tr = split == 0
ret_all = np.concatenate([D["ret_a"][tr].ravel(), D["ret_b"][tr].ravel()])
made_all = np.concatenate([D["made_a"][tr].ravel(), D["made_b"][tr].ravel()]).astype(bool)
kappa = ret_all[made_all].mean() - ret_all[~made_all].mean()
yc = kappa * yc_raw
var_c = kappa ** 2 * np.nanvar(D["made_a"] - D["made_b"], axis=1, ddof=1) / reps
Zf, Zg = D["fa"] - D["fb"], D["ga"] - D["gb"]
names = list(D["names"])
MODELS = {"M1": (Zf, [f"f.{n}" for n in names]), "M2": (Zg, [f"g.{n}" for n in names]),
          "M12": (np.hstack([Zf, Zg]), [f"f.{n}" for n in names] + [f"g.{n}" for n in names])}
print(f"# {sys.argv[1]}: {len(ys)} rows, {len(np.unique(seed))} source games; split rows {np.bincount(split).tolist()} (train, validation, held out)")
print(f"kappa (training): a made 32768 is worth {kappa:,.0f} more than a continuation that dies; mean y_score {ys.mean():+,.0f}, "
      f"mean y_conversion {yc_raw.mean():+.3f}; median per-row se of y_score {np.sqrt(np.median(var_s)):,.0f}")
print(f"free-slope diagnostic (training): y_score on gap slope {np.polyfit(gap[tr], ys[tr], 1)[0]:.2f}, y_conv(points) on gap {np.polyfit(gap[tr], yc[tr], 1)[0]:.2f}")


def huber(r):
    a = np.abs(r)
    return np.where(a <= 1, 0.5 * r * r, a - 0.5)


def fit(Z, c, wts, lam, iters=50):
    """theta' minimising mean w * huber(c + Z theta') + lam |theta'|^2 (c = (gap - y) / delta), by IRLS."""
    th = np.zeros(Z.shape[1])
    n = len(c)
    for _ in range(iters):
        r = c + Z @ th
        hw = np.where(np.abs(r) <= 1, 1.0, 1.0 / np.maximum(np.abs(r), 1e-12)) * wts
        A = Z.T @ (hw[:, None] * Z) / n + lam * np.eye(Z.shape[1])
        new = np.linalg.solve(A, -Z.T @ (hw * c) / n)
        if np.max(np.abs(new - th)) < 1e-10:
            th = new
            break
        th = new
    return th


def boot(groups, vals, n=2000, rng=np.random.default_rng(0)):
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    est = [np.mean(np.concatenate([vals[idx[g]] for g in rng.choice(ug, len(ug))])) for _ in range(n)]
    return np.mean(vals), np.std(est, ddof=1)


saved = {}
for tname, y, var in (("score", ys, var_s), ("conversion", yc, var_c)):
    delta = 1.345 * np.median(np.abs((y - gap)[tr] - np.median((y - gap)[tr])))
    c = (gap - y) / delta
    print(f"\n## Target: {tname} (Huber delta {delta:,.0f})")
    print("| Model | Weighting | lambda | Held-out loss vs M0 (± se) | Held-out sign agrees (M0) | Rows flipped (held out) | Flipped rows' realised score gap (± se) | Their conversion gap (points ± se) | Validation loss vs M0 |")
    print("|---|---|---|---|---|---|---|---|---|")
    te, va = split == 2, split == 1
    base_te = huber(c[te])
    m_all, e_all = boot(seed[te], ys[te]); c_all, ce_all = boot(seed[te], 100 * yc_raw[te])
    print(f"held-out rows: all {te.sum()}, realised score gap {m_all:+,.0f} ± {e_all:,.0f}, conversion gap {c_all:+.1f} ± {ce_all:.1f} points (flipping every row)")
    for wname in ("ordinary", "uncertainty"):
        if wname == "ordinary":
            wts = np.ones(len(y))
        else:
            u = 1.0 / np.maximum(var, 1e-9)
            u = np.clip(u / np.median(u[tr]), 0.2, 5.0)
            wts = u
        for mname, (Z, zn) in MODELS.items():
            sd = Z[tr].std(axis=0) + 1e-9
            Zs = Z / sd
            best = None
            for lam in (1e-3, 1e-2, 1e-1, 1.0):
                th = fit(Zs[tr], c[tr], wts[tr], lam)
                vloss = np.mean(huber(c[va] + Zs[va] @ th)) - np.mean(huber(c[va]))
                if best is None or vloss < best[0]:
                    best = (vloss, lam, th)
            vloss, lam, th = best
            pred = gap + delta * (Zs @ th)
            d = huber(c[te] + Zs[te] @ th) - base_te
            m, e = boot(seed[te], d)
            nz = y[te] != 0
            agree = np.mean(np.sign(pred[te][nz]) == np.sign(y[te][nz]))
            agree0 = np.mean(np.sign(gap[te][nz]) == np.sign(y[te][nz]))
            flip = te & (pred > 0)
            if flip.sum() >= 2:
                fs, fse = boot(seed[flip], ys[flip]); fc, fce = boot(seed[flip], 100 * yc_raw[flip])
                # discrimination: flipped rows' realised gap less the unflipped rows', clustered by game
                ug = np.unique(seed[te]); rng = np.random.default_rng(1); est = []
                for _ in range(2000):
                    pick = rng.choice(ug, len(ug)); sel = np.concatenate([np.flatnonzero(te & (seed == g)) for g in pick])
                    fl_, nf_ = sel[pred[sel] > 0], sel[pred[sel] <= 0]
                    if len(fl_) and len(nf_):
                        est.append(ys[fl_].mean() - ys[nf_].mean())
                dd = ys[flip].mean() - ys[te & (pred <= 0)].mean()
                fl = f"{fs:+,.0f} ± {fse:,.0f} (minus unflipped {dd:+,.0f} ± {np.std(est, ddof=1):,.0f}) | {fc:+.1f} ± {fce:.1f}"
            else:
                fl = "— | —"
            print(f"| {mname} | {wname} | {lam:g} | {m:+.4f} ± {e:.4f} | {agree:.1%} ({agree0:.1%}) | {flip.sum()} of {te.sum()} | {fl} | {vloss:+.4f} |")
            saved[(tname, wname, mname)] = dict(theta=th * delta / sd, lam=lam, names=zn)
            if mname == "M2" and wname == "ordinary":
                top = np.argsort(-np.abs(th))[:5]
                print(f"|  | largest scaled weights: " + ", ".join(f"{zn[j]} {th[j] * delta:+,.0f}" for j in top) + " | | | | | | | |")
if len(sys.argv) > 2:
    np.savez(sys.argv[2], **{f"{t}-{w}-{m}": v["theta"] for (t, w, m), v in saved.items()},
             **{f"{t}-{w}-{m}-lambda": v["lam"] for (t, w, m), v in saved.items()}, names=np.array(names))
    print(f"\nwrote {sys.argv[2]} (theta in points per raw feature unit; M2 thetas are the residual's coefficients)")
