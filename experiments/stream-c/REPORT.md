# Stream C: focused search-aware learning

Branch `exp/tower-b8-c-g`. Run on the tower on 14 December 2026, 18:55 to 19:20. ± is one standard error, clustered
over source games (2,000 bootstrap resamples). The evaluator was not changed: Split512 seed 42 at 6.6M
(`stall_6600000.npz`, sha256 `a9668d82…da5118`) was read only. No benchmark board or outcome was used for fitting,
and the final evaluation seeds were not touched.

## Answers

- **Is weighted horizon feature extraction correct? Yes.** `horizon.py` returns the reference's depth 3 values bit
  for bit, and beside each one the probability-weighted features of the leaves its maximising choices select.
  Checks: 400 of 400 roots bit-exact against the saved `core.late_values` values (200 in the last quarter, 200 after
  the 32768), identical with the residual switched on at θ = 0. 924 of 924 numerical derivatives of the whole search
  equal the extracted features (worst relative error 7e-10). A plain uncached recursive search in Python with a random
  residual agrees on values and features at 3 of 3 roots.
- **Does it outperform immediate-afterstate features? No.** On held-out source games the horizon model (M2) is no
  better than the immediate-afterstate model (M1), and neither is reliably better than the reference's own margin (M0).
- **Are conversion targets more informative than continuation-score targets? No.** On the calibrated score scale
  they rank the models the same way and give the same (absent) signal. 39% of the rows have no conversion difference
  at all in their four repetitions.
- **Can a conservative residual improve actual gameplay? Not tested, by the assignment's gate.** C6 builds a
  candidate only if C5 finds a signal beyond the immediate-feature baseline, and it found none. A diagnostic shows why
  a fitted residual would also be hard to keep conservative. At full strength it changes seed 42's move at 43% of
  representative last-quarter roots. At 1% strength it already changes 3.0%, with an inner maximising choice changing
  at 55% of roots.
- **Is further search-aware learning justified? Not on this evidence.** With about 1,000 played pairs of four
  repetitions each, a per-pair noise of about 83,000 points and true preference gaps of a few thousand, no
  compact model can be told from M0. Many more labels would be needed, and the assignment rules out generating
  millions more noisy continuations. Stream C is closed and its implementation kept.

The answers are about offline prediction. No policy was built or played, so nothing here is evidence about gameplay
beyond the diagnostic of how many moves a residual would change.

## C1 Data (`data.py`, `logs/data.log`)

The source is Stream B's last-quarter depth 3 rollouts (`roots-q4ref42.npz`, `roll-q4ref42-d3.npz`, checked in B8.0
with no label needing correction). Source games are seeds 300 to 999 from `prefix-main-d3-4000-from0.pkl`, roots
sampled in the last quarter at a uniform rate, and every disagreement of the three networks plus 100 agreements played
out four times at depth 3 by seed 42. A row is (root, an alternative move a, seed 42's move b). The target is the
matched-repetition mean of return(a) − return(b), where a return is the rewards to the first 32768 or death plus
Stream B's fixed 262,827 if the 32768 is made (that convention, not play to the end). The data has **1,068 rows at 1,036
roots from 499 source games**, 968 of them at disagreement roots. Mean gap Q3(a) − Q3(b) is −2,131 (median
−46), mean realised gap +5,492, and median per-row standard error of the realised gap 82,609.

The split is by source seed: seed mod 5 ∈ {0, 1, 2} for training (648 rows), 3 for validation (224), 4 held out (196).
All rows of a root and all roots of a game are in one split. Stream B's B6 already looked at these games (even/odd),
so this is development evidence.

## C2 to C3 The horizon features (`horizon.py`)

V_new(x) = V(x) + θ·f(x) at the horizon leaves. For each root move a, g_a = Σ_leaf p_leaf f(leaf) over the leaves the
tree's two inner maximising choices select. Chance probabilities are exact, and a state with no legal move contributes
reward and nothing else; its probability is not redistributed, as in the reference. Ties keep the first action, as
`core._state` does. f is read from exactly the board the evaluator reads: the afterstate, halved above its gap where
BOUNDARY applies, and under a halved root after a 32768. While no inner choice changes, Q3_new(a) − Q3_new(b) =
gap + θ·(g_a − g_b) exactly. The residual is stage-gated: in the diagnostic it is switched on for the whole tree of a
real last-quarter root and nowhere else.

There are 14 features, each unchanged by the board's eight symmetries, computed in numba from the 16 cells with no
allocation beyond a few small arrays:
- empty cells;
- the length of the descending chain from the top tile, how many of its consecutive pairs are adjacent, and their
  summed distance (each capped at 6);
- top tile in a corner or on an edge;
- tiles of 1024 or more in the four central cells;
- the largest working area (4-connected cells below 512) and the number of such areas;
- adjacent equal pairs (merges);
- counts of 64-512 tiles and of tiles below 64;
- duplicated tiles of 256 or more;
- mass outside the top tile / 16384.

They are a subset of Stream B's B6 and Stream E's families, not all 48 of Stream E.

**C4 checks** (`check.py`, `logs/check.log`): see the answers above. **Cost**, one thread: `late_values` 1,324 root
decisions a second, `horizon` without a residual 1,109, with a residual 1,157. Feature extraction costs about 16%.
The table adds 18 bits × 14 doubles (29 MB) per search thread. Peak memory is 1.5 GB with one network.

## C5 Fits (`fit.py`, `logs/fit.log`)

All models are antisymmetric: there is no intercept, and features are scaled but not centred, so swapping a and b
negates the prediction. M0: predicted gap = Q3(a) − Q3(b). M1: + θ·(f_a − f_b) on the immediate afterstates. M2:
+ θ·(g_a − g_b) on the horizon. M12: both. The loss is Huber (δ = 1.345 × training MAD of the residual from M0, about
110,000) plus λ‖θ‖², with λ ∈ {0.001, 0.01, 0.1, 1} picked on validation. Weighting is either ordinary or by
uncertainty: 1 / the row's repetition variance, normalised to median 1 and clipped to [0.2, 5]. The conversion target
is κ × (P(32768 | a) − P(32768 | b)), with κ = 330,961 = the mean return of continuations that made the 32768 less
those that did not, on training rows only. That puts it on the score scale so the same residual form applies.

Free-slope check on training rows: the realised gap regresses on the predicted gap with slope 1.06 (score) and 1.01
(conversion). M0 is calibrated on average; its error is noise, not scale.

Held out (196 rows, 39 games). If every held-out row were flipped to the alternative, the realised gap would be
+7,091 ± 7,051 (conversion +2.2 ± 2.0 points). "Flipped" rows are those where the model prefers a. "Minus unflipped"
compares their realised gap with that of the rows it leaves alone, which is the model's discrimination.

| Target | Model | Weighting | λ | Held-out loss vs M0 | Sign right (M0) | Rows flipped | Flipped rows' realised gap | Minus unflipped | Validation loss vs M0 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| score | M1 | ordinary | 1 | −0.0017 ± 0.0015 | 57.1% (49.7%) | 83 | +16,848 ± 10,193 | +16,924 ± 13,451 | +0.0032 |
| score | M2 | ordinary | 0.01 | +0.0041 ± 0.0025 | 48.7% (49.7%) | 94 | −200 ± 9,808 | −14,009 ± 14,736 | −0.0042 |
| score | M12 | ordinary | 1 | −0.0006 ± 0.0017 | 56.0% | 92 | +13,432 ± 8,903 | +11,951 ± 14,252 | +0.0012 |
| score | M1 | uncertainty | 1 | +0.0014 ± 0.0014 | 51.8% | 76 | +11,905 ± 9,388 | +7,864 ± 13,943 | +0.0050 |
| score | M2 | uncertainty | 0.001 | +0.0102 ± 0.0080 | 55.0% | 77 | +17,240 ± 10,728 | +16,717 ± 13,716 | −0.0055 |
| score | M12 | uncertainty | 1 | +0.0020 ± 0.0014 | 49.7% | 82 | +9,907 ± 9,543 | +4,843 ± 14,421 | +0.0027 |
| conversion | M1 | ordinary | 1 | −0.0016 ± 0.0014 | 55.2% (45.6%) | 83 | +16,848 ± 10,005 | +16,924 ± 13,451 | +0.0032 |
| conversion | M2 | ordinary | 0.01 | +0.0041 ± 0.0025 | 48.8% | 94 | +3,410 ± 8,958 | −7,072 ± 13,348 | −0.0045 |
| conversion | M12 | ordinary | 1 | −0.0006 ± 0.0016 | 55.2% | 93 | +14,176 ± 8,863 | +13,482 ± 14,383 | +0.0010 |
| conversion | M1 | uncertainty | 1 | +0.0017 ± 0.0014 | 50.4% | 75 | +10,930 ± 9,987 | +6,219 ± 13,981 | +0.0052 |
| conversion | M2 | uncertainty | 0.001 | +0.0097 ± 0.0074 | 52.8% | 76 | +19,639 ± 10,622 | +20,496 ± 13,672 | −0.0061 |
| conversion | M12 | uncertainty | 1 | +0.0020 ± 0.0014 | 49.6% | 82 | +10,909 ± 9,439 | +6,565 ± 13,672 | +0.0029 |

Loss is in units of δ, per row. Every held-out loss difference is within two standard errors of zero. Every
discrimination estimate is within 1.5 standard errors of zero, with signs that change between weightings. Validation
and held-out losses disagree in sign for every M2 fit, the pattern of fitting noise. The flipped rows' realised
gains are not distinguishable from flipping rows at random, because the alternatives in this sample are on average
better than seed 42's move (Stream B's +6,000 to +8,000), and B8 shows that average does not survive as a prospective
policy. On held-out sign agreement M0 sits near a coin flip (49.7%): these are near-ties, decided by noise four
repetitions cannot remove.

**Changed decisions.** With M2 (score, ordinary), 94 of 196 held-out rows flip. Their realised gap is −200 ± 9,808 and
their conversion difference +0.0 ± 3.0 points. Per changed root and as a fraction: see the table. No game-level
total is formed.

## C6 Diagnostic only (`recompute.py`, `logs/recompute.log`)

No gameplay candidate was built. To document how a fitted residual behaves in the real search, the full depth 3
search was recomputed with s × θ (M2, score, ordinary) at all 4,481 last-quarter roots of `roots-q4ref42.npz`, which
sample the reference's last-quarter positions uniformly:

| Strength s | Seed 42's move changed | Local prediction picks the recomputed move | An inner maximising choice changed | Median max \|local − recomputed\| |
|---:|---:|---:|---:|---:|
| 0.01 | 3.0% | 99.2% | 55.4% | 0.1 |
| 0.03 | 7.6% | 97.7% | 76.9% | 11.9 |
| 0.1 | 15.8% | 91.6% | 90.6% | 487 |
| 0.3 | 24.8% | 84.9% | 96.3% | 10,404 |
| 1 | 43.2% | 62.2% | 98.7% | 90,166 |

The fitted coefficients are large (up to 204,000 points per unit of `top_edge`), because the differences they act on
are small and noisy. At their fitted scale they would rewrite almost half the last-quarter policy, and the local linear
picture fails, as the piecewise-linear analysis warns. A residual changing 1-3% of moves needs s ≈ 0.01. At that
strength any effect would be smaller still and has no offline support.

## Compute

No training and no gameplay. Data: 1,036 horizon searches. Checks: about 30,000 searches. Diagnostic: 6 × 4,481
searches. About 6 CPU-minutes in all, single-threaded, peak 1.5 GB. The rollouts reused were Stream B's (8,416
continuations at depth 3). No new continuations were generated.

## Reproduce

    uv run python experiments/stream-c/check.py 200 20 3
    uv run python experiments/stream-c/data.py experiments/streamb/b4/roots-q4ref42.npz experiments/stream-b8/roll-q4ref42-d3-corrected.npz experiments/stream-c/data/q4ref42-d3.npz
    uv run python experiments/stream-c/fit.py experiments/stream-c/data/q4ref42-d3.npz experiments/stream-c/data/theta-q4ref42.npz
    uv run python experiments/stream-c/recompute.py experiments/stream-c/data/theta-q4ref42.npz score-ordinary-M2

Reference: Baxter, Tridgell and Weaver, TDLeaf(λ) (arXiv cs/9901001). This is not TDLeaf: it is counterfactual
action-gap regression through the search's selected leaves, a stochastic analogue of TDLeaf's principal leaf.
