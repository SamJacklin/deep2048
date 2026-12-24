# Stream L, L1: can the first disagreement say when to use Split64?

24 December 2026. Written before any L2 or L3 result. Everything here comes from Stream K's committed games; no new
game was played except the 64-game online check at the end. Scores are full-width fixed depth-3 play, capped as
the reference's are.

## Verdict

**No learned gate goes forward, and the margin rule stays a diagnostic only.**

- **Learned gates.** Predicted on games they were not fitted to, the ridge gate gains +225 points an arrival
  [-3,111, +3,561] and the boosting gate +1,015 [-2,519, +4,549]. Neither is positive in both transfer directions
  and both are below the margin rule. The plan's rule for going forward is not met.
- **Margin rule.** +2,345 points an arrival [-1,630, +6,320] and +48 hits over 7,211 arrivals. It was found on
  these same two panels after other rules were looked at, so this is not a replication; its interval spans zero;
  and on the one other window available (K2's, from M = 32,256) it gains nothing: -282 [-4,547, +3,984].
- **Reading.** What is known at the first disagreement does not identify the games Split64 helps. A matched random
  switch does as well as the ridge gate. L2 tests the margin rule's choices on new futures.

## The intervention scored

Follow K0 below M = 32,000. Inside the window search with both networks until their moves first differ. There
choose once, for the rest of the window, between K0 (Split512) and K1 (Split64), the deciding move included. Until
that move the two games are the same game, so Stream K's pair of outcomes is exactly what each choice would have
got. It says nothing about repeated gating, a single overridden move or any other handback.

A gate's gain is the mean over **every** quarter arrival of (uses K1) × (K1 − K0): an arrival with no
disagreement, or one left with K0, counts zero.

| | A | B | Pooled |
|---|---:|---:|---:|
| Quarter arrivals | 3,585 | 3,626 | 7,211 |
| With a first disagreement (the rows models are fitted to) | 3,255 | 3,277 | 6,532 |
| Distinct decision boards, up to rotation and reflection | | | 2,267 |
| K0 / K1 final score | 598,387 / 599,633 | 596,500 / 595,196 | 597,438 / 597,402 |

The 6,532 decisions fall on only 2,267 distinct boards, so rows that share a board are always kept in the same
fold.

## Gates, scored on games they were not fitted to

Out-of-fold predictions from five grouped folds; the setting (feature set and ridge penalty or tree depth) is chosen
inside each training fold by policy gain. Intervals are mean ± 1.96 standard errors over arrivals; the bootstrap
resamples whole boards with all their games. Both ignore the refitting and are descriptive.

**Pooled, 7,211 arrivals**

| Gate | Chooses K1 | Score gain per arrival [95% CI] | Cluster bootstrap | Net hits (rescues − losses) | Hit gain, pp [95% CI] | Gain per source game |
|---|---:|---:|---:|---:|---:|---:|
| always K0 | 0 | 0 | | 0 | 0 | 0 |
| always K1 | 6,532 | -36 [-4,910, +4,837] | [-4,913, +4,841] | +3 (1,215 − 1,212) | +0.04 [-1.30, +1.38] | -33 |
| margin rule (post hoc) | 4,384 | +2,345 [-1,630, +6,320] | [-1,954, +6,507] | +48 (831 − 783) | +0.67 [-0.43, +1.76] | +2,114 |
| ridge, out of fold | 3,021 | +225 [-3,111, +3,561] | [-3,260, +3,503] | +23 (573 − 550) | +0.32 [-0.59, +1.23] | +203 |
| boosting, out of fold | 3,472 | +1,015 [-2,519, +4,549] | [-2,578, +4,684] | +26 (642 − 616) | +0.36 [-0.60, +1.32] | +915 |
| random at the ridge gate's rate | 3,053 | -63 [-3,364, +3,237] | [-3,530, +3,404] | -5 (553 − 558) | -0.07 [-0.98, +0.84] | -57 |

**By panel**

| Gate | A: chooses K1 | A: score gain [95% CI] | A: net hits | B: chooses K1 | B: score gain [95% CI] | B: net hits |
|---|---:|---:|---:|---:|---:|---:|
| always K1 | 3,255 | +1,246 [-5,731, +8,222] | +22 | 3,277 | -1,304 [-8,112, +5,504] | -19 |
| margin rule (post hoc) | 2,184 | +2,445 [-3,223, +8,112] | +32 | 2,200 | +2,247 [-3,330, +7,823] | +16 |
| ridge, out of fold | 1,503 | +330 [-4,430, +5,091] | +18 | 1,518 | +121 [-4,555, +4,797] | +5 |
| boosting, out of fold | 1,761 | +1,865 [-3,207, +6,936] | +20 | 1,711 | +175 [-4,752, +5,101] | +6 |
| random at the ridge gate's rate | 1,537 | +1,681 [-3,116, +6,479] | +13 | 1,516 | -1,788 [-6,324, +2,749] | -18 |

- **Against the margin rule, pooled:** ridge -2,120 [-5,140, +900], boosting -1,330 [-4,327, +1,666].
- **Where the margin rule's gain sits:** +461 of its +2,345 is before the first 32768 and +1,885 after it, that is,
  mostly in a few more games reaching the long tail after the tile.
- **Settings chosen:** ridge took the heaviest penalty (10,000) in four folds of five and the board features in
  four; boosting split between depths 2 and 3 and all three feature sets. The inner choice is itself unstable.
- **Neural comparison:** not run. The plan allows it only if a simpler gate gains in both transfer directions.

## Transfer between panels

Fitted on one panel and scored on the other, nothing tuned on the destination. Training rows whose board also
appears in the destination panel are removed first, as the plan requires. That removes two thirds of them, because
the same decision boards recur across panels.

| Fitted on → scored on | Training rows kept (removed) | Model | Feature set, setting | Chooses K1 | Score gain per arrival [95% CI] | Net hits | Minus the margin rule [95% CI] |
|---|---:|---|---|---:|---:|---:|---:|
| A → B | 1,015 (2,240) | ridge | 1, 10,000 | 7 | +232 [-26, +491] | +1 | -2,014 [-7,585, +3,556] |
| A → B | 1,015 (2,240) | boosting | 2, depth 3 | 1,162 | -35 [-4,073, +4,002] | -1 | -2,282 [-7,210, +2,646] |
| B → A | 1,016 (2,261) | ridge | 3, 10,000 | 110 | -413 [-1,612, +785] | -2 | -2,858 [-8,476, +2,760] |
| B → A | 1,016 (2,261) | boosting | 3, depth 3 | 1,222 | +212 [-4,162, +4,586] | +11 | -2,233 [-7,341, +2,876] |

The ridge gate shrinks to almost never switching (7 and 110 games). Each family is positive one way and negative
the other. B is the panel Split512 supplied; there ridge's +232 is seven games and boosting is -35.

## Calibration

Rows sorted by predicted gain (out of fold) into fifths; the mean realised K1 − K0 in each, ± about 6,100.

| Fifth | Ridge: predicted | Ridge: realised | Boosting: predicted | Boosting: realised | Margin difference (m64 − m512) | Realised |
|---|---:|---:|---:|---:|---:|---:|
| lowest | -14,733 | +1,092 | -27,160 | -10,283 | -757 | -10,523 |
| 2 | -5,308 | +964 | -6,934 | +5,652 | -14 | +1,574 |
| 3 | -618 | -124 | +1,727 | +2,241 | +70 | -7,782 |
| 4 | +4,294 | -5,219 | +11,355 | +12,709 | +180 | +8,792 |
| highest | +16,030 | +3,084 | +27,048 | -10,516 | +938 | +7,745 |

Neither model's predictions order the realised gains. The margin difference is the only one with a visible trend,
and its fifths are within two standard errors of each other.

## Cost of a two-network gate

- **Extra searches.** Both networks search each window board until the first disagreement: 9.7 boards on average.
  Only 5 arrivals enter the window and never disagree.
- **Memory.** Both late networks resident with Main: three checkpoints of 3.47 GB each on disk.
- **Not compact.** A gate of this kind is a two-expert player and is never the compact player of L3.

## The other window (exploratory)

The margin rule on K2's first disagreements (Split64 only from M = 32,256, panel A, 3,176 disagreements): it sends
1,348 games to Split64, for +8 hits and -282 points an arrival [-4,547, +3,984]. Always switching there was -3,102.

## Online check

The margin gate played online from the quarter arrival, in 64 games (per panel the first 12 by seed it sends to
Split64, the first 12 it leaves with Split512 and the first 8 with no disagreement), equals the historical path it
chooses in **64 of 64**: every stop, generator state and final board, and the same first disagreement with the same
value vectors. `data/l1-gate-replay.json`.

## Files

`gates.py` reproduces every table (`uv run python experiments/stream-l/gates.py`, about ten minutes on one thread,
no checkpoint). `data/l1.json` holds the figures, `data/l1_predictions.npz` each row's fold, margin and
out-of-fold and transfer predictions.
