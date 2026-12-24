# Stream L: learning from disagreements at depth 3

24 December 2026. Frozen checkpoints throughout; the only thing trained is a correction of 8,388,608 weights kept
apart from P7. Every figure is full-width fixed depth-3 play, capped as the reference's are. The plan was frozen in
`plan.json` at `16c5e98`, before any gate was fitted or any new game played. Commands are in `README.md`, inputs
and seeds in `MANIFEST.md`, the dated log in `PROGRESS.md`.

## Verdict

**No. Nothing learned from the disagreements improves depth-3 play, and no candidate advances. Keep Split512.**

- **Recommendation.** No gate, no switching rule and no correction goes forward. L4 was not run and no
  confirmation is proposed. No checkpoint was changed or promoted.
- **L1.** No learned gate at the first disagreement gains out of fold (ridge +225 points an arrival [-3,111,
  +3,561], boosting +1,015 [-2,519, +4,549]) or transfers between panels.
- **L2.** Under new spawns Split64's single move is the worst arm (-2.25 points of conversion against Split512,
  [-5.53, +1.04]) and Split64 for the whole window is +2.34 [-1.28, +5.97] with a negative full-score estimate.
  Which network won a game in Stream K does not predict which wins on new spawns (correlation -0.04).
- **L3.** All three corrections to frozen P7 convert less than P7 from 512 natural gate arrivals (P7 69.5%):
  TD -5.1 points, model-based replay -2.7, search-aware preference -4.1. The one arm inside the viability rule,
  model-based replay, gets worse with more data: -5.7 at 50,000 continuations and -7.8 [-13.5, -2.1] at 100,000.
- **By-product.** From P7's own gate arrivals P7 and Split512 are level: 72.1% against 72.0% conversion over 1,052
  arrivals, and final scores within 3,500 points either way. P7 does that with 23.6 million fewer late weights.
- **Compute.** About 4.5 hours of wall time on the MacBook (Apple M4, 10 threads), mostly with two or three jobs
  sharing the threads: 0.8 for the L2 pilot, 2.2 for the natural positions, 1.1 for baselines and screens, 0.4 for
  training and tests. The 7 hours held for L4 were not spent.
- **Largest remaining uncertainty.** 512 arrivals resolve conversion to about ±5.5 points. On the 3,129 chain512
  boards (±2 points) the two smallest corrections are level with P7 (+0.1 and +0.6), so a gain below about 2
  points is not excluded for them. Nothing points to one, and the trend with training size is downward.

## L0: Stream K's records

`dataset.py` loads Stream K's run files only if their sha256 is the committed one, joins K0 (Split512 throughout)
and K1 (Split64 for 32,000 ≤ M < 32,512) game for game, and reproduces every figure on record. No checkpoint.

| | A | B | Pooled |
|---|---:|---:|---:|
| Quarter arrivals | 3,585 | 3,626 | 7,211 |
| With a first disagreement | 3,255 | 3,277 | 6,532 |
| K0 / K1 make the 32768 | 2,313 / 2,335 | 2,357 / 2,338 | 4,670 / 4,673 |
| K1 − K0 final score | +1,246 | -1,304 | -36 |
| Margin rule: sent to Split64 | 2,184 | 2,200 | 4,384 |
| Margin rule: net hits, score gain per arrival | +32, +2,445 | +16, +2,247 | +48, +2,345 |

- The 679 arrivals with no disagreement have identical outcomes under K0 and K1.
- The 6,532 first disagreements fall on 2,267 distinct boards up to rotation and reflection, so rows that share a
  board are kept in one fold everywhere.
- Stream K's Split64 finish (D566) starts from K1's 3,042 exits exactly: board, score, move count, generator state.

## L1: a gate at the first disagreement

**No learned gate goes forward. The margin rule stays a diagnostic.** Full tables: `L1_REPORT.md`.

A gate chooses once, at the first move where the two networks part, between K0 and K1 for the rest of the window.
Stream K's pair of outcomes is exactly what each choice would have got. Gain is the mean over every arrival of
(uses K1) × (K1 − K0), pooled over 7,211 arrivals:

| Gate | Chooses K1 | Score gain per arrival [95% CI] | Net hits |
|---|---:|---:|---:|
| always K1 | 6,532 | -36 [-4,910, +4,837] | +3 |
| margin rule (found post hoc on these panels) | 4,384 | +2,345 [-1,630, +6,320] | +48 |
| ridge, out of fold | 3,021 | +225 [-3,111, +3,561] | +23 |
| boosting, out of fold | 3,472 | +1,015 [-2,519, +4,549] | +26 |
| random switch at ridge's rate | 3,053 | -63 [-3,364, +3,237] | -5 |

- **Transfer.** Fitted on one panel and scored on the other: ridge +232 (A→B, 7 games switched) and -413 (B→A);
  boosting -35 and +212. Neither is positive both ways.
- **Calibration.** Predicted gain does not order realised gain for either model.
- **Margin rule elsewhere.** On K2's window (from M = 32,256) it gains -282 [-4,547, +3,984].
- **Online.** The margin gate played live equals the historical path it chooses in 64 of 64 games.
- **Cost.** A gate needs both late networks resident and 9.7 double searches a game. It is never the compact player.

## L2: the disagreement under new spawns

**The original outcomes were spawn luck. No arm is ahead of Split512, and the pilot is not expanded.**

128 roots (64 a panel, distinct boards, drawn without reading an outcome). Each is restored to its recorded first
disagreement: board, mass and both value vectors equal the record in 128 of 128, and the game's own future replays
Stream K's result under both arms in 128 of 128. Then 8 new futures, the same spawns for every arm; futures 0 and
1 are played to the end of the game. 4,096 branches.

| Arm | Split64's moves | Makes the 32768 | Alive at M ≥ 32,512 | Score gained to the first 32768 or the end | Score gained to the end (2 futures) |
|---|---:|---:|---:|---:|---:|
| R0: Split512 throughout | 0 | 70.0% | 91.2% | 51,100 | 251,900 |
| R1: Split64's move, then Split512 | 1 | 67.8% | 89.8% | 49,589 | 230,668 |
| R8: Split64 for eight moves | 8 | 69.6% | 91.9% | 50,867 | 241,572 |
| RW: Split64 to M ≥ 32,512 | 217 | 72.4% | 93.5% | 52,698 | 243,129 |

Paired against R0, a root's futures averaged first; mean [95% CI over roots]:

| Contrast | Panel | Makes the 32768, pp | Score to the first 32768 or the end | Score to the end (2 futures) |
|---|---|---:|---:|---:|
| R1 − R0 | A | -4.10 [-8.70, +0.50] | -2,700 [-5,783, +382] | -25,453 [-51,593, +686] |
| | B | -0.39 [-5.08, +4.30] | -322 [-3,456, +2,812] | -17,012 [-46,642, +12,619] |
| | pooled | -2.25 [-5.53, +1.04] | -1,511 [-3,710, +687] | -21,232 [-40,925, -1,540] |
| R8 − R0 | A | -1.95 [-6.59, +2.68] | -1,245 [-4,334, +1,843] | -9,136 [-41,175, +22,903] |
| | B | +1.17 [-3.35, +5.70] | +779 [-2,229, +3,787] | -11,520 [-42,880, +19,840] |
| | pooled | -0.39 [-3.63, +2.85] | -233 [-2,388, +1,921] | -10,328 [-32,657, +12,001] |
| RW − R0 | A | +3.71 [-0.97, +8.39] | +2,513 [-629, +5,655] | +14,211 [-17,769, +46,191] |
| | B | +0.98 [-4.57, +6.52] | +683 [-3,013, +4,379] | -31,753 [-69,302, +5,796] |
| | pooled | +2.34 [-1.28, +5.97] | +1,598 [-823, +4,019] | -8,771 [-33,658, +16,116] |

- **One move is not it.** Split64's single move followed by Split512 is the worst arm on both panels.
- **Duration.** Conversion rises with how long Split64 stays (R1 -2.25, R8 -0.39, RW +2.34 points), but no step is
  clear of zero and RW's full-score estimate is negative.
- **The original futures do not carry over.** Where K1 alone made the tile in Stream K (23 roots), new futures
  give RW +1.6 points over R0; where K0 alone did (23 roots), +4.3. Correlation over roots: -0.04.
- **No stable preference a root.** The better of R0 and RW named on half a root's futures gains -0.39 points
  [-3.51, +2.73] on the other half; the best of four arms -2.34.
- **Gates on new futures.** As (uses Split64) × (RW − R0): margin rule +1.27 points [-1.57, +4.10], ridge +1.07,
  boosting +1.37; each is positive on A and negative on B.
- **Not expanded.** The rule asked for a conversion gain on both panels and a pooled full-score difference that is
  not negative. R1 and R8 are negative pooled; RW's full-score estimate is -8,771.
- **Reading, as the plan fixed it.** "Unstable": the disagreement data are kept for diagnosis, L3 leans on
  model-based targets from natural P7 play, and L3-C is a single-action ablation.

## L3: a correction to frozen P7

**No arm improves on P7. Only model-based replay passes the 10,000-continuation screen, and it then gets worse
with size. None advances.**

**Set-up.** V(x) = V_P7(x) + R(x) at the leaves of the depth-3 search, only at real roots whose largest tile is
16384 with M ≥ 31,744, never at a leaf holding a 32768 and never after the first 32768. R is eight hashed tables
of 2^20 float32 read from the real afterstate: 8,388,608 weights (32 MiB), so P7 plus the correction is
273,645,198 late weights against Split512's 288,832,981. P7's file and arrays hash the same before and after
every training run.

**Parity.** With a table of zeros the corrected player equals unmodified P7 on every start tried:

| Benchmark | Starts equal | Corrected searches | Compared with |
|---|---:|---:|---|
| Gate arrivals (development) | 128 of 128 | 57,050 | the uncorrected search from the same arrivals |
| Chain512 boards | 128 of 128 | 27,629 | Stream J's saved P7 results |
| Rare chain512 positions | 45 of 45 | 1,757 | Stream J's saved P7 results |
| Whole games from the deal (the L4 path) | 16 of 16 | 6,018 | Stream J's saved P7 whole games |

**Natural positions.** Main then frozen P7 at depth 3 from the deal to the gate arrival, on seeds nothing else
uses: 1,298 training arrivals (1,536 games), 217 held-out (256), 542 development (640; the first 512 are the
fixed development set) and 540 in the second block (640). Mean score at the arrival 378,230.

**Baselines.** Every arm starts from the same arrivals with each arrival's own board, score and generator state.

| Block | Arrivals | Late network | Makes the 32768 | Score at the first 32768 or the end | Final, finished by Split512 | Final, finished by P7 |
|---|---:|---|---:|---:|---:|---:|
| Development | 512 | P7 | 69.5% | 432,277 | 608,049 | 611,295 |
| | | Split512 | 69.1% | 432,212 | 614,743 | |
| Second | 540 | P7 | 74.6% | 435,786 | 632,652 | 631,521 |
| | | Split512 | 74.6% | 435,826 | 631,045 | |

- P7 minus Split512 in conversion: +0.4 points [-5.1, +5.9] on development, 0.0 [-5.2, +5.2] on the second block.
- Compact player (P7 before and after the tile) minus Split512 in final score: -3,448 [-23,610, +16,710] and +476
  [-18,680, +19,630].
- Diagnostic player (both finished by Split512): -6,694 [-26,890, +13,500] and +1,607 [-17,010, +20,230].
- This agrees with Stream J's 2,000 whole games (P7 -4,113 ± 5,447 against Split512).

**The three arms.** Each starts from zeros and the same 1,298 training arrivals.

| Arm | Trained on | Training time | What training showed |
|---|---|---:|---|
| A: TD(0) on the correction, temporal-coherence steps, rate 0.02 | 10,000 greedy continuations | 19 s | greedy conversion flat near 59%; mean TD error 1,923 → 2,102, not falling; 812,168 cells touched |
| B: model-based replay, two rounds | 10,000 continuations, 2.73 million afterstates | 43 s | held-out error of its own target halves (9,353 against 16,689 for no correction); greedy play under round 1's correction converts 55.2% against 60.8% without |
| B at 50,000 | 7.42 million afterstates | 176 s | held-out error 10,051 against 16,701; greedy 54.0% against 60.9% |
| B at 100,000 | 11.41 million afterstates | 320 s | held-out error 10,948 against 16,838; greedy 52.3% against 60.4% |
| C: preference between the top two depth-3 moves | 1,024 roots, 16 common futures a move | 1,020 s to label, 44 s to fit | below |

**Screens.** Development: 512 gate arrivals to the first 32768 or the end, paired with P7. Chain512: the 3,129
live boards from Split512's own play, paired with Stream J's P7 results.

| Arm | Conversion | Minus P7, pp [95% CI] | Score to the first 32768 or the end | Minus P7 [95% CI] | Viable | Chain512 conversion | Minus P7, pp [95% CI] | Rare positions |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| P7 (control) | 69.5% | | 432,277 | | | 73.4% | | 0 of 45 |
| Split512 (reference) | 69.1% | -0.4 [-5.9, +5.1] | 432,212 | -65 [-3,775, +3,646] | | 75.3% | +1.9 [-0.0, +3.9] | 33 of 45 |
| A, 10,000 | 64.5% | -5.1 [-10.7, +0.5] | 428,844 | -3,433 [-7,190, +324] | no | 73.5% | +0.1 [-1.9, +2.1] | 0 of 45 |
| B, 10,000 | 66.8% | -2.7 [-8.2, +2.7] | 430,387 | -1,889 [-5,550, +1,772] | yes | 74.0% | +0.6 [-1.4, +2.6] | 0 of 45 |
| B, 50,000 | 63.9% | -5.7 [-11.3, -0.0] | 428,473 | -3,803 [-7,603, -4] | no | not run | | |
| B, 100,000 | 61.7% | -7.8 [-13.5, -2.1] | 426,880 | -5,397 [-9,243, -1,551] | no | 71.0% | -2.3 [-4.4, -0.3] | 0 of 45 |
| C, 1,024 roots | 65.4% | -4.1 [-9.5, +1.3] | 429,456 | -2,821 [-6,434, +792] | no | 72.2% | -1.2 [-3.2, +0.8] | 0 of 45 |

Viable means conversion no more than 3 points below P7's and score no more than 2 standard errors below, as the
plan fixed. The advance rule (above P7 in both blocks and not below Split512) is met by nothing.

**What arm C's labels say.** 1,024 roots along P7's own depth-3 continuations (578,518 decisions), half uniform
and half with a top-two gap below the median of 1,091. Each of the top two moves is forced and P7 continues on
the same 16 new futures.

| Roots by P7's top-two gap | Roots | P7's first move minus its second, realised return |
|---|---:|---:|
| below 104 | 256 | +453 ± 3,315 |
| 104 to 366 | 256 | +1,265 ± 3,257 |
| 366 to 1,287 | 256 | +132 ± 2,975 |
| 1,287 and above | 256 | +76,498 ± 8,053 |

- Where P7 sees a large gap its first move is far better; where it sees a small one the two moves are equal.
- Where 8 futures name the second move as better (476 roots), the other 8 give it -3,000 ± 3,256; with the halves
  swapped (457 roots), +1,806 ± 3,253. A preference for P7's second move does not repeat.
- So at this size there is no single-move error in P7's ordering to learn, which matches L2's R1.

**Why the corrections hurt (measured, then my reading).** At the 512 development arrivals P7's top two moves are
a median 3,037 points apart. The corrections shift a board's moves relative to each other by about as much:

| Correction | First move changed | Median spread of the shift across a board's moves |
|---|---:|---:|
| A, 10,000 | 5.3% | 43,648 |
| B, 10,000 | 30.3% | 2,847 |
| B, 50,000 | 14.1% | 3,590 |
| B, 100,000 | 13.5% | 4,179 |
| C, 1,024 roots | 6.6% | 7,043 |

My reading: the targets are dominated by which spawns a visited game happened to get, so the fitted correction
is noise of the same size as P7's margins and it flips moves P7 had right. B fits its own target on held-out
states and still plays worse, so the fault is in the target, not the fit. This is the failure earlier residual
work met; training under the player's own gate and search did not avoid it.

**Not run, and why.**

- A at 50,000 and 100,000 and C at 2,048 and 4,096 roots: neither passed the first screen.
- Finishers and the second block for the corrections: no arm was above P7 on development.
- Chain512 for B at 50,000: the 10,000 and 100,000 tables bracket it.
- A first run of arm C diverged (one step divided by a vanishing direction). The step is now skipped when the two
  moves rest on the same leaves and capped at 500 a cell; the labels were not redrawn (`02fb85a`).
- B's sweeps stop at the plan's cap of 48 without reaching its 1-point tolerance (last change 2,759 to 9,622).

## L4: whole games

Not run. The plan allows one frozen candidate only if it is above P7 in conversion and final score on both
development blocks and not below Split512; no arm is above P7 on the first. Seeds 6,500,000 to 6,501,999 stay
unused. The path such a screen would take, a whole game from the deal through `residual.play`, is checked: with a
table of zeros it equals Stream J's saved P7 games in 16 of 16.

## Reproduction

- **Commands.** `README.md`; the L3 steps in the order they were run are in `queue.sh`. L0 and L1 need no
  checkpoint.
- **Tests.** Stream L's 30 pass (`uv run pytest experiments/stream-l -q`, 168 s): `test_data.py` 14 (no
  checkpoint), `test_replay.py` 8, `test_residual.py` 8. The repository's 346 pass (`uv run pytest`, 645 s).
- **Aggregates.** `data/l0.json`, `l1.json`, `l1-gate-replay.json`, `l2-pilot.json`, `l3.json`, `l3-parity.json`,
  `l3-shift.json`, and one `residual-NAME.json` a correction with its sha256 and training curve.
- **Not in git.** The corrections' tables (`data/residuals/*.npy`, 32 MiB each) and the shards; `train.py`
  regenerates each table from the committed arrivals in the time shown above.
- **Checkpoints.** The four inputs hash to the digests in `MANIFEST.md`; none was written to.
- **Deviations from the plan.** All are in `PROGRESS.md`: the arm C fix above; the second block was used for the
  two baselines only; both blocks' baselines were finished to the end of the game, the corrections were not.
