# Roadmap to 400k greedy

Written 2026-11-26, while the 12-tuple run was training. The goal is greedy play (no search at play time) above 400,000, inside 20M training games. Results are in [README.md](README.md); this file says what to do next and in what order.

## Where we are

| Player (50,000 paired games) | Score | ≥16384 | ≥32768 | Training games |
|---|---:|---:|---:|---:|
| 8×6 at 6.4M | 336,910 | 79.8% | 12.9% | 6.4M |
| 8×6 at 6.65M with expected backups | 341,704 | 80.9% | 13.3% | 6.65M |
| The same with both finishers | 351,390 | 81.8% | 17.9% | 6.65M |
| The same, halving repeatedly after a 32768 (A1) | 361,332 | 81.8% | 17.9% | 6.65M |
| **The same, with the finisher also working after a 32768 (A2)** | **362,514** | 81.8% | 17.9% | 6.65M |

The last two rows were measured from scratch scripts on 2026-11-26. Neither is in the repo's code yet.

Guei's networks, for comparison (thesis tables 7 to 13, checked against the PDF):

| Guei, 8×6 | Score | ≥16384 | ≥32768 | Training games |
|---|---:|---:|---:|---:|
| One stage | 370,194 | 85.3% | 22.2% | 100M |
| Two stages | 404,288 | 85.4% | 30.2% | 200M |
| Two stages, downgrading at play | 412,785 | 85.4% | 30.2% | 200M |
| Three stages | 412,492 | 85.3% | 33.6% | not stated |
| One stage, reset every 1M, snapshots averaged | 415,945 | 85.0% | 30.4% | 400M |

- **We're far ahead at equal games.** His curves sit at 224–285k between 10M and 20M games. We're at 362k after 6.65M.
- **His 16384 rate never moves.** It's 85.3–85.4% in every configuration. Everything he gains past 370k comes after 16384.
- **400k in 20M games would be a new result,** not a reproduction: his cheapest route to it took 200M.

## What 400k needs

Average score by the largest tile reached, for the best player:

| Largest tile | Share of games | Average score |
|---|---:|---:|
| Under 8192 | 4.1% | 55,042 |
| 8192 | 14.1% | 162,802 |
| 16384 | 63.9% | 352,574 |
| 32768 | 17.9% | 626,524 |

- **One more point of games reaching 16384 is worth about 1.9k.**
- **One more point reaching 32768 is worth about 2.7k.**

What different rates would score, with these averages:

| Reaching 16384 | Converting to 32768 | Reaching 32768 | Score |
|---:|---:|---:|---:|
| 81.8% (now) | 21.9% (now) | 17.9% | 362.5k |
| 85% | 21.9% | 18.6% | 370.7k |
| 85% | 30% | 25.5% | 389.5k |
| **85%** | **35%** | **29.8%** | **401.2k** |
| 88% | 30% | 26.4% | 398.9k |

So 400k is Guei's two rates. The reach to 16384 is worth about 8k and the conversion about 30k.

## What works, and what doesn't

**What works**

| Change | Gain | Evidence |
|---|---:|---|
| 8 tuples instead of 4 | +33% at 200k games | Network screen |
| Downgrading with late starts | +21.6k ± 4.5k | 3 seeds, 4×6 |
| Resetting the TC sums at a stall | +17.8k ± 10.3k | 1,000 games |
| Moving on at each stall | 335k at 4.6M against 327k at 8M | 5,000 games |
| Halving repeatedly after a 32768 | +9.9k ± 0.2k | 50,000 paired |
| The 32768 finisher with a work-area table | +7.9k ± 0.3k | 40,000 paired |
| Expected backups on crowded boards | about +2.5k | 50,000 paired |
| The 16384-window finisher | +1.6k ± 0.7k | 50,000 paired |
| The finisher after a 32768 | +1.2k ± 0.1k | 50,000 paired |

**What doesn't work well**

- **The 16384 stage leaks everywhere.**
  - From a first 16384, about 60% get the chain down to 2048 (derived, not measured directly).
  - Each of the next four steps keeps 86–91%.
  - The last stretch keeps 49%, or 64% with the finisher.
  - The same pattern now shows after a 32768: most of those games die with the chain rebuilt to the top.
- **Search only teaches in the last 64 moves.** Depth 3 on the current network is worse than greedy at the window's edge (43.8% against 49.4%), and worse over the whole stage (−9.5k). Depth 8 helps only at the very end.
- **The finisher is near its teacher.** 63.9% against the teacher's 68.1%, and stronger teachers added nothing.
- **More of anything on the same network is flat:** more games, a dedicated network for the 16384 stage, more late starts.
- **Sharing between stages doesn't transfer for free.** Halving from 8192 at play, without training for it, costs 78k (3,000 games). It worked after a 32768 only because that stretch plays exactly like the 16384 stage.

Put together, the leak is ordinary play quality on a crowded board, and neither more data nor a teacher fixes it. That leaves what the network can represent.

## What we had overlooked

1. **Positions the network reads with weights it never trained.** Play after a 32768 was one, worth 11k in total. Checked for others: boards with no gap are too rare to matter, and nothing else was found.
2. **Evaluation resolution.** Most early decisions were made on 1,000 games, which resolves about ±10k. Gains of 2–5k were invisible, so some "no gain" verdicts aren't safe. The cheap ones are retested in track A.
3. **Selection on the reporting seeds.** The 6.65M base was picked as the best of several snapshots on the same 50,000 seeds we report on, and snapshots wander by about ±2k. The headline needs seeds that were never used to choose anything.
4. **Large tuples over small tiles.** The work-area table is an 8-cell tuple that only sees tiles up to 128. It's the size of one 6-tuple, it gave the finisher most of its extra gain, and it has never been tried in the base network. Published 7-tuples are worth +12–13% at greedy but cost 16 times the memory. This is the cheap version of the same idea (experiment B2).
5. **One seed.** Every network descends from seed 42. A 2026 abstract from Matsuzaki's group reports that seeds settle into different styles, and that the difference shows in the 16384 to 32768 stretch.
6. **Late starts were never rechecked.** They were worth +21.6k at 300k games. Published results say starting games late costs greedy play.

## The plan

Rules for every experiment:

1. One change against a matched control.
2. 50,000 paired games before any claim under 5k.
3. The prediction and the pass mark are written down before it runs.
4. No edits to `deep_2048/` while a training run is live, because each 100k session re-imports the code.
5. Headline numbers are reported on seeds 100,000–149,999, which are used for nothing else.

### Track A: quick wins and one-hour tests

No training:

| | What | Status | Gain |
|---|---|---|---:|
| A1 | Halve repeatedly after a 32768 | In the repo: `downgrade_repeat` on a layout (`NTUPLE_DOWNGRADE_REPEAT` to train with it, `with_repeated_halving` to play a network trained without it), with tests. It replays the scratch script's 7,139 checked games exactly. | +9.9k ± 0.2k |
| A2 | Choose the finisher's window from the board halved once, so it opens while a second 16384 is built | In the repo under the same setting. A second 16384 is built in 21.3% of those games, up from 15.7%. The base with both finishers replays the scratch script's 9,437 checked games exactly (362,514 over the 50,000). | +1.2k ± 0.1k |

One hour of training each. All branch from the 6.4M network for 500k games at 0.005 with the sums kept, against the existing run with those settings (`expected-6.4m-e0`), on 50,000 paired games:

| | Question | Change | Pass mark | Prediction |
|---|---|---|---|---|
| A3 | Does training with the repeated halving help the 16384 stage? | Repeated halving in training | +2k, or +1 point of conversion | 0 to +3k. It adds about a sixth more 16384-stage games, and it gives the move that makes a 32768 a well-trained value to learn towards. |
| A4 | Do late starts still pay once 16384 is common? | No late starts | 2k either way decides it | Uncertain |
| A5 | Does TD(λ) help at a low rate? It lost at 0.08, the only rate tried, and both Jaśkowski and Stochastic MuZero use λ = 0.5. | λ = 0.5 over 3 moves | +2k | No gain. Our late values are over-scaled, but rescaling them didn't change greedy play. |

Results (2026-11-26), on 50,000 paired games against the control at the same games, with the average over each run's own 500k training games beside them. A3 is compared with the control playing with repeated halving, so the difference is the training alone.

| | Paired at 6.65M | Paired at 6.9M | Training games, 6.4M to 6.9M | Verdict |
|---|---|---|---|---|
| Control | 336,911 (344,243 with repeated halving at play) | 338,291 (345,838) | 337,827, 16384 in 80.07%, 32768 in 12.88% | — |
| A3 | 340,252, −3,991 ± 892 | 341,149, −4,689 ± 907, with 16384 −0.8 ± 0.3 points and 32768 −0.8 ± 0.2 | 16384 −0.53 points, 32768 −0.31 | **Fails.** Repeated halving is for play only. |
| A4 | 338,781, +1,871 ± 808 | 341,223, +2,931 ± 806, with 16384 +0.9 ± 0.3 points and 32768 −0.1 ± 0.2 | 339,772, +1,946, 16384 +0.42 points | **Passes at the mark.** No late starts in the last phase. |
| A5 | 338,822, +1,911 ± 808 | 339,303, +1,012 ± 810, with 16384 +0.3 ± 0.3 points and 32768 +0.5 ± 0.2 | 338,775, +948, 32768 +0.57 points (+0.86 in the second half) | **Under the mark.** A small, steady gain in conversion (16.9% against 16.3%). It can't be combined with expected backups, which are worth more. |

Snapshots of one run differ by more than the paired error suggests. Expected backups (e8) against the same control are +4,794 ± 805 at 6.65M and +356 ± 806 at 6.9M, while their training average is steady at +2.6k and +2.8k over the two halves. So a test of this size is read from both snapshots and the training average, not from one snapshot.

A4 goes into the final base's last phase, with expected backups. A3 and A5 don't.

### Track B: the base network

| | Question | Design | Cost | Pass mark | Prediction |
|---|---|---|---|---|---|
| B1 | Does a larger network have a higher ceiling? | The 12-tuple run on the stall schedule (running). Compared with the 8-tuple run at 2.4M and at each matching stall. | Overnight | +5k adopts it. Within ±2k means size isn't the lever. | **Passed at 2.4M: 317,336 against 305,681, +11,655 on 50,000 paired games** (± 870 on the 40,000). 16384 reached in 76.9% against 73.3%; the conversion to 32768 is unchanged (10.1% against 9.9%). **The lead was gone by the second stall:** 12 tuples at 3.7M against 8 tuples at 3.6M is 323,692 against 324,374, −682 on 50,000 paired games (± 863 on the 40,000), with 16384 reached in 79.2% against 77.3% but 32768 in 7.0% against 10.6%. The 8-tuple network's 32768 rate rose by 3 points in the reset phase and this one's didn't. Third stall (4.7M against 4.6M): 331,396 against 334,115, −2,720, with 16384 in 80.8% against 79.1% and 32768 in 8.2% against 12.5%. Fourth and last stall (5.7M against 5.6M): 328,917 against 330,357, −1,440, with 16384 in 80.4% against 78.6% and 32768 in 7.7% against 11.7%. So the 12-tuple network trained from scratch is not adopted. **Why:** the loss is all in play after a 16384 (the 8-tuple network playing on from the 12-tuple network's first 16384 makes a 32768 as often as it does alone, 10.8% against 10.9%). The two networks build the chain's second row differently. The 8-tuple network snakes back under the 2048 in 87% of games. The 12-tuple network starts the second row under the 16384 in 56% and misplaces the 1024 in another 20%, which converts at about 6%. The habit is learned one stage earlier: under an 8192 the 12-tuple network already starts the second row under the top tile in 96% of games, and there it converts as well as the snake (93.4% against 92.6%). It only costs under a 16384, which reads the same weights through halving. It was there at 2.5M and hasn't moved by 4.7M. Three 8-tuple networks trained from scratch on different schedules (the fixed path, scratch-scale, scratch-stall) all snake in 93–95% of games, so the layout looks like a consequence of the four extra shapes and not the luck of a run. A second 12-tuple run from scratch (seed 43, stopped at 500k) also goes under the top tile under an 8192 (81%), though at 500k it still snakes under a 16384 (82%), so how the 16384-stage habit forms is open. **Grown instead of from scratch:** the 8-tuple network at its 2.4M stall with the four shapes added at zero, then the rest of the schedule. It stalled at 3.4M. Against the 8 tuples at their 3.6M stall on 50,000 paired games: 324,933 against 324,374, +559 ± 794, with 16384 in 78.0% against 77.3% (+0.7 ± 0.3) and 32768 in 9.6% against 10.6% (−1.1 ± 0.2). It kept its parent's snake (96% under 8192, 90% under 16384) and still converts less often (12.2% against 13.8%), so the layout isn't the whole reason extra tuples cost conversions. Its training average sat at about 330k for the 500k games after the rate drop, level with the 8 tuples. Not adopted either: four more 6-tuples aren't the lever, from scratch or grown. |
| B2 | Do large tuples over small tiles help the base? | The 8 tuples plus two 8-cell tables for tiles up to 128: an edge strip and the middle strip. Read wherever every cell qualifies, and trained with everything else from the first game. | The code is in (`NTUPLE_SMALL_TABLES`, tested; training is about 18% slower with it). Then overnight: `methods-8x6-scratch-stall-small`, matched to the 8-tuple run | +5k over the same network without them at the same stall, read at the second stall as well as the first (B1's lead at the first stall didn't last) | Uncertain, and the most interesting test here. The same table failed when it learned alone beside a frozen network, which is a different setting. |
| B3 | Do full-range 7-tuples help? | The winner so far plus two 7-tuples (cells 0–6 and 4–10, the pair in Guei's code). About 8 GB in memory with the TC sums. | Overnight | +5k at the same stall | Smaller than B2. These tables fill slowly, and one abstract reports unstable learning with larger tuples. |
| B4 | Does a longer first phase lift where the later phases end? | Branch the 8-tuple run at its 2.4M stall, hold the first phase to 3.6M, then the same reset and cut. Compare with 4.6M (335k) and 6.4M (338.5k). | 3.4M games, 5 hours | +3k over the 4.6M network | No gain. The earlier jumps came from a new tile, and there isn't one left. |
| B5 | The final base | The winning network on the stall schedule, a second reset, expected backups in the last phase, and whatever passed in track A. | About 7–10M games | Beats 341.7k by the margins measured above | — |
| B6 | Is the result the seed? | B5's first phase again from another seed, compared at its first stall. | About 2.5M games | Within 3k means the seed doesn't matter | Unknown. It has never been measured at the plateau. |

**B2 at its first stall (27 November).** The run stalled at 3.6M games, against 2.4M for the 8 tuples, and carried on into the reset phase. Over 50,000 paired games, greedy, no finishers:

| Player | Avg score | ≥16384 | ≥32768 | 16384→32768 | Small-tile first stall minus it (± 1 se) |
|---|---|---|---|---|---|
| **8 tuples + small-tile tables, first stall (3.6M)** | **356,756** | 81.5% | 20.1% | 24.6% | — |
| **The same, halving repeatedly at play** | **370,221** | 81.5% | 20.1% | 24.6% | −13,465 ± 211 |
| 8 tuples, first stall (2.4M) | 305,681 | 73.3% | 7.3% | 10.0% | +51,075 ± 834 |
| 8 tuples at the same games (3.6M, second stall) | 324,374 | 77.3% | 10.6% | 13.8% | +32,383 ± 851 |
| 8 tuples, finished control base (6.65M) | 336,911 | 79.9% | 12.7% | 15.9% | +19,846 ± 849 |
| 8 tuples, finished base with expected backups (6.65M) | 341,704 | 80.9% | 13.3% | 16.4% | +15,052 ± 847 |
| That base with both finishers | 351,390 | 81.8% | 17.9% | 21.9% | +5,366 ± 870 |

- **It passes at the first stall** by ten times the +5k mark, stall against stall, and by six times at matched games. The second stall is still to come.
- **With repeated halving at play it scores 370,221**, above the previous best player's 362,514 (the 6.65M base with both finishers and A1 and A2; different players' games, not paired here). No finisher is involved.
- **The gain is conversion:** 24.6% against 10.0% at the first stalls, with 16384 reached in 8.3 points more games.
- An earlier copy of the run at 2.47M scored 347,469 over 10,000 games (+41,436 ± 1,846 on the 8 tuples' first stall).

**B2 at its second stall (27 November).** The reset phase ran from 3.6M to a stall at 4.8M (the 8 tuples: 2.4M to 3.6M), and the run went on to the 0.005 phase. Over the same 50,000 paired games:

| Player | Avg score | ≥16384 | ≥32768 | 16384→32768 | Small-tile second stall minus it (± 1 se) |
|---|---|---|---|---|---|
| **8 tuples + small-tile tables, second stall (4.8M)** | **362,729** | 82.8% | 21.1% | 25.4% | — |
| **The same, halving repeatedly at play** | **377,252** | 82.8% | 21.1% | 25.4% | −14,523 |
| Its own first stall (3.6M) | 356,756 | 81.5% | 20.1% | 24.6% | +5,973 ± 882 |
| 8 tuples, second stall (3.6M) | 324,374 | 77.3% | 10.6% | 13.8% | +38,355 ± 838 |
| 8 tuples, nearest in games (4.6M, third stall) | 334,115 | 79.2% | 12.5% | 15.7% | +28,614 ± 842 |
| 8 tuples, finished base with expected backups (6.65M) | 341,704 | 80.9% | 13.3% | 16.4% | +21,024 ± 840 |
| That base with both finishers | 351,390 | 81.8% | 17.9% | 21.9% | +11,338 ± 861 |

- **B2 passes at the second stall too:** +38k stall against stall and +29k at the nearest game count, against a +5k mark. B1's lead had gone by this point; this one has not.
- **The lead is smaller than at the first stall** (+51k stall against stall there). The reset phase added 6.0k to this network and 18.7k to the 8 tuples, whose first phase was 1.2M games shorter.
- **377,252 with repeated halving at play** is the best greedy player so far, with no finisher: +7,030 ± 1,037 on its own first stall played the same way.

**B2 at its third stall (27 November).** The 0.005 phase ran from 4.8M to a stall at 5.8M (the 8 tuples: 3.6M to 4.6M), and the run went on to its last phase at 0.00125. Over the same 50,000 paired games:

| Player | Avg score | ≥16384 | ≥32768 | 16384→32768 | Small-tile third stall minus it (± 1 se) |
|---|---|---|---|---|---|
| **8 tuples + small-tile tables, third stall (5.8M)** | **370,992** | 84.5% | 22.3% | 26.5% | — |
| **The same, halving repeatedly at play** | **386,505** | 84.5% | 22.3% | 26.5% | −15,513 |
| Its own second stall (4.8M) | 362,729 | 82.8% | 21.1% | 25.4% | +8,264 ± 873 |
| 8 tuples, third stall (4.6M) | 334,115 | 79.2% | 12.5% | 15.7% | +36,878 ± 841 |
| 8 tuples, nearest in games (5.6M, its fourth stall) | 330,357 | 78.6% | 11.7% | 14.9% | +40,635 ± 840 |
| 8 tuples, finished base with expected backups (6.65M) | 341,704 | 80.9% | 13.3% | 16.4% | +29,288 ± 838 |
| That base with both finishers | 351,390 | 81.8% | 17.9% | 21.9% | +19,602 ± 861 |

- **The lead holds through the lower rate:** +37k stall against stall, the same as at the second stall (+38k). The 0.005 phase added 8.3k to this network and 9.7k to the 8 tuples.
- **386,505 with repeated halving at play** is the best greedy player so far, with no finisher: +9,253 ± 1,036 on its own second stall played the same way.
- **Against 400k:** 16384 in 84.5% of games is at the roughly 85% needed; conversion is 26.5% against roughly 35%. Games that reach 32768 average 639,620 and games that stop at 16384 average 357,026.

**B2 finished (27 November).** The 0.00125 phase ran from 5.8M to a stall at 7.0M and the run ended there, 3M games under its budget (the 8 tuples ended at 5.6M). Over the same 50,000 paired games:

| Player | Avg score | ≥16384 | ≥32768 | 16384→32768 | Small-tile final minus it (± 1 se) |
|---|---|---|---|---|---|
| **8 tuples + small-tile tables, final (7.0M)** | **370,749** | 84.0% | 22.8% | 27.1% | — |
| **The same, halving repeatedly at play** | **386,652** | 84.0% | 22.8% | 27.1% | −15,903 |
| Its own third stall (5.8M) | 370,992 | 84.5% | 22.3% | 26.5% | −244 ± 871 |
| Its own first stall (3.6M) | 356,756 | 81.5% | 20.1% | 24.6% | +13,993 ± 887 |
| 8 tuples, final stall (5.6M) | 330,357 | 78.6% | 11.7% | 14.9% | +40,392 ± 848 |
| 8 tuples, best stall (4.6M) | 334,115 | 79.2% | 12.5% | 15.7% | +36,634 ± 846 |
| 8 tuples, after the second reset (6.4M) | 336,910 | 79.8% | 12.9% | 16.1% | +33,839 ± 843 |
| 8 tuples, finished base with expected backups (6.65M) | 341,704 | 80.9% | 13.3% | 16.4% | +29,044 ± 842 |
| That base with both finishers | 351,390 | 81.8% | 17.9% | 21.9% | +19,358 ± 862 |

- **B2 passes:** +40k at the end of the schedule and +37k against the 8 tuples' best stall, with no finisher and no expected backups.
- **The last phase added nothing:** −244 ± 871 on the third stall, and +147 ± 1,040 with repeated halving (386,652 against 386,505). The 8 tuples lost 3.8k in the same phase. The base to carry forward is either checkpoint; 5.8M costs 1.2M fewer games.
- **Against 400k:** 16384 in 84.0% of games and conversion 27.1%, against roughly 85% and 35%. With repeated halving, games that reach 32768 average 639,845 and games that stop at 16384 average 356,619.
- **Still one seed**, and the finishers and expected backups have not been tried on this base: the finishers need a code change to accept the small-tile tables.

**Finishers on B2 (27 November).** Both finishers were fitted on the 7.0M network with the 8 tuples' settings (40,000 attempts each), without the work-area table: each window now has its own copy of the small-tile tables, and the first of those reads the same 8 cells. Over the same 50,000 paired games:

| Player | Avg score | ≥16384 | ≥32768 | 16384→32768 | Minus the base played the same way (± 1 se) |
|---|---|---|---|---|---|
| Small-tile 7.0M | 370,749 | 84.0% | 22.8% | 27.1% | — |
| + 32768 finisher | 373,422 | 84.0% | 24.3% | 29.0% | +2,673 ± 285 |
| + 16384 finisher | 371,952 | 84.6% | 22.9% | 27.0% | +1,203 ± 694 |
| + both | 374,998 | 84.6% | 24.4% | 28.9% | +4,249 ± 705 |
| Small-tile 7.0M, repeated halving | 386,652 | 84.0% | 22.8% | 27.1% | — |
| + 32768 finisher, repeated halving | 390,878 | 84.0% | 24.3% | 29.0% | +4,226 ± 429 |
| **+ both, repeated halving** | **392,364** | 84.6% | 24.4% | 28.9% | +5,712 ± 892 |

- **The finishers add about half what they added to the 8 tuples** (+5.7k here, +13.3k there with repeated halving). From the 32768 window's edge this base already makes the tile in 65.4% of attempts against its depth-8 search's 73.3%; the 8 tuples' gap was 49.4% against 68.1%. The finisher closes about half of the smaller gap (69.4%).
- **392,364 is the best greedy player so far**, 7.6k short of 400k. With repeated halving the 16384 finisher adds +1,486 ± 897 to the 32768 finisher.
- Patches: `checkpoints/ntuple/finisher-small-7m/m64-d8-r0.01-natural-mistakes.npz` and `checkpoints/ntuple/finisher-small-7m-16384/m1024-d3-r0.01-natural-mistakes-rollout10.npz`.

**Where B2 still loses, and what wider small-tile reads would see (27 November).** Two measurements on the 7.0M network, no training. Chain survival: 64,000 greedy continuations from 2,000 arrival positions ([arrival-test-small-7m/report.md](arrival-test-small-7m/report.md)), against the 8 tuples at 6.4M. Strip count: every legal move of 2,000 greedy games, 27.6M decisions ([overflow-count-small-7m/report.md](overflow-count-small-7m/report.md)); each position has 16 strip reads (8 symmetries, top two rows and middle two rows), and a read counts by how many of its 8 cells hold a tile above 128. The small-tile tables read the strips with none.

| From a well-placed arrival, chain ran to at least | 8 tuples 6.4M | Small-tile 7.0M | Step survival, small-tile | Reads a position while on this step: none above 128 | exactly one | exactly two |
|---|---|---|---|---|---|---|
| 2048 (arrival) | 100% | 100% | — | 2.28 | 1.73 | 6.41 |
| 1024 | 91.1% | 92.9% | 92.9% | 1.51 | 1.70 | 5.45 |
| 512 | 78.7% | 82.8% | 89.1% | 1.49 | 0.21 | 4.76 |
| 256 | 69.3% | 74.9% | 90.5% | 1.43 | 0.18 | 0.21 |
| 128 | 60.6% | 67.1% | 89.6% | 1.41 | 0.25 | 0.22 |
| a 32768 | 29.4% | 42.7% | 63.6% | — | — | — |

- **The small-tile tables helped every step, most of all the last** (49% to 64%); the four steps before it each gained 2 to 3 points.
- **Of 100 well-placed arrivals, 57 fail:** 17 in the first two steps, 16 in the next two, 24 in the last. Before the arrival, about 31% of games that make a 16384 end without reaching it (27.1% conversion over 39.1% from an arrival; an estimate across two sets of games).
- **Strips with one large tile** add about 2 reads a position up to a chain of five tiles, then almost none. **Strips with two** add 5 to 7 reads a position up to a chain of six, then almost none: they are mostly the strips that cross the chain. Over the whole 16384 stage a position has 4.1 reads with none, 2.1 with one and 6.5 with two.
- **Neither reaches the last two steps**, where 32 of the 57 failures happen: with seven or more large tiles only the free half of the board has fewer than three, and it is already read (about 71% of positions; in the rest it holds a large tile of its own, and a single-overflow read covers about 4 in 10 of those).
- The count says where the reads would be, not that they would help. Nothing here was trained.

**Expected backups on B2 (27 November): no gain at 5.5M, paused at 5.59M.** The 0.005 phase was replayed from the second stall (4.8M) with expected backups at 8 empty cells and every other setting the same (`small-4.8m-e8`), so the original run's 5.5M checkpoint is the control over the same games. 50,000 paired games each.

| Player at 5.5M | Avg score | ≥16384 | ≥32768 | 16384→32768 | Minus the original run played the same way (± 1 se) |
|---|---|---|---|---|---|
| Original run | 371,587 | 84.2% | 23.1% | 27.4% | — |
| Expected backups | 372,338 | 84.5% | 22.8% | 27.0% | +751 ± 880 |
| Original run, repeated halving | 388,050 | 84.2% | 23.1% | 27.4% | — |
| Expected backups, repeated halving | 387,970 | 84.5% | 22.8% | 27.0% | −80 ± 1,051 |

- Training games over 4.8M to 5.46M averaged +2,467 ± 275 over the original run's, but the paired games don't show it: 16384 is reached slightly more often (+0.3 ± 0.2 points) and 32768 slightly less (−0.3 ± 0.3).
- It trains at about 45 games/s against 159. The arm was stopped at 5.59M with one snapshot measured, so this is one point, not a closed question; `checkpoints/ntuple/small-4.8m-e8/latest.npz` resumes it.

**No late starts on B2 (27 November): passes, about +2.9k.** The 0.005 phase was replayed from the second stall (4.8M) to 5.8M with no late starts and every other setting the same (`small-4.8m-nolate`), so the original run's checkpoints at 5.5M and 5.8M are the controls over the same games. 50,000 paired games each.

| Player | Avg score | ≥16384 | ≥32768 | 16384→32768 | Minus the original run at the same games, played the same way (± 1 se) |
|---|---|---|---|---|---|
| Original run, 5.5M | 371,587 | 84.2% | 23.1% | 27.4% | — |
| No late starts, 5.5M | 374,503 | 84.8% | 23.4% | 27.5% | +2,917 ± 878 |
| Original run, 5.8M | 370,992 | 84.5% | 22.3% | 26.5% | — |
| **No late starts, 5.8M** | **373,935** | 84.9% | 23.1% | 27.3% | +2,943 ± 870 |
| Original run, 5.5M, repeated halving | 388,050 | 84.2% | 23.1% | 27.4% | — |
| No late starts, 5.5M, repeated halving | 390,303 | 84.8% | 23.4% | 27.5% | +2,253 ± 1,050 |
| Original run, 5.8M, repeated halving | 386,505 | 84.5% | 22.3% | 26.5% | — |
| **No late starts, 5.8M, repeated halving** | **389,991** | 84.9% | 23.1% | 27.3% | +3,485 ± 1,040 |

- Both snapshots agree, so this isn't one lucky checkpoint: the two differences average +2,930 ± 619 played plainly and +2,869 ± 739 with repeated halving. It is the size the 8 tuples showed (+2.9k).
- Against the finished 7.0M network the 5.8M one is +3,187 ± 877, and +3,339 ± 1,048 with repeated halving. 5.8M to 5.5M is flat (−568 ± 877), as the original run's last phase was.
- Training games over the phase averaged +2.4k over the original run's, and here the paired games agree (expected backups' did not).
- The run was stopped at 5.8M; `nolate-small.sh` in the session's scratchpad would carry it through the 0.00125 phase to 7.0M.

**Finishers on the no-late-starts 5.8M network (27 November): 394,400, the best greedy player so far.** Both finishers were fitted on `small-4.8m-nolate/games_5800000.npz` exactly as on the 7.0M network (40,000 attempts each). From the 32768 window's edge the base makes the tile in 63.5%, its depth-8 search in 72.4% and the finisher in 67.5% (+4.0); from the 16384 window's edge the base makes it in 91.1% and the finisher in 92.2% (+1.0). 50,000 paired games each.

| Player | Avg score | ≥16384 | ≥32768 | 16384→32768 | Minus the base played the same way (± 1 se) |
|---|---|---|---|---|---|
| No late starts 5.8M | 373,935 | 84.9% | 23.1% | 27.3% | — |
| + 32768 finisher | 376,530 | 84.9% | 24.5% | 28.9% | +2,594 ± 291 |
| + 16384 finisher | 374,780 | 85.3% | 22.9% | 26.9% | +845 ± 690 |
| + both | 377,323 | 85.3% | 24.3% | 28.5% | +3,387 ± 699 |
| No late starts 5.8M, repeated halving | 389,991 | 84.9% | 23.1% | 27.3% | — |
| + 32768 finisher, repeated halving | 393,925 | 84.9% | 24.6% | 28.9% | +3,934 ± 441 |
| **+ both, repeated halving** | **394,400** | 85.3% | 24.3% | 28.5% | +4,409 ± 886 |

- **+2,035 ± 1,069 over the 7.0M network with both finishers (392,364)**, and +7,747 ± 1,056 over the 7.0M network alone, both with repeated halving. No late starts and the finishers stack.
- **The 16384 finisher adds +475 ± 892 to the 32768 finisher** with repeated halving: nothing measurable. It was +1,486 ± 897 on the 7.0M network.
- Strata of the best player: below 8192 3.5% (54,995); 8192 11.2% (164,281); 16384 61.0% (356,799); 32768 24.3% (642,754). It is 5.6k short of 400k.
- Patches: `checkpoints/ntuple/finisher-small-nolate-5.8m/m64-d8-r0.01-natural-mistakes.npz` and `checkpoints/ntuple/finisher-small-nolate-5.8m-16384/m1024-d3-r0.01-natural-mistakes-rollout10.npz`.

**C2, a rollout teacher in the middle of the chain (27 November): about +2.4 points, under the +3 mark.** From the no-late-starts 5.8M network's 2,000 arrival boards, each game was played on to the edge of the 32768 finisher's window (tiles within 64 of 32768) by greedy play and by the rollout teacher at three rollout lengths (32 rollouts a move, overriding greedy above 2 standard errors), on the same spawns ([middle-chain-nolate-5.8m/report.md](middle-chain-nolate-5.8m/report.md), `paired-games/middle.py`).

| Player | Enters the window | Minus greedy (± 1 se) | Chain ran to 1024 | 512 | 256 | 128 | Moves differing from greedy |
|---|---|---|---|---|---|---|---|
| Greedy | 61.1% | — | 85.9% | 75.4% | 68.4% | 58.8% | — |
| Teacher, 10-move rollouts | 63.3% | +2.3 ± 1.4 | 87.8% | 77.8% | 70.3% | 59.6% | 3.2% |
| Teacher, 30-move rollouts | 63.7% | +2.6 ± 1.4 | 89.0% | 79.0% | 71.2% | 59.0% | 1.7% |
| Teacher, 100-move rollouts | 63.2% | +2.2 ± 1.4 | 87.6% | 77.8% | 70.0% | 60.0% | 1.1% |

- Longer rollouts don't help: all three sit at the same gain, so the teacher isn't limited by how far it looks.
- The gain is 2 to 3 points through the chain reaching 256 and mostly gone by 128. A finisher has kept a quarter to a half of its teacher's gain, so one fitted here would be worth about 1k of score at best. Not fitted.

**No late starts from the first stall, 3.6M (28 November): no gain over dropping them at 4.8M.** The small-tile run was branched at its first stall (`stall_3600000.npz`) and its reset 0.02 phase to 4.8M and 0.005 phase to 5.8M replayed with `NTUPLE_LATE_START_FRACTION=0`, every other setting the run's (`checkpoints/ntuple/small-3.6m-nolate/`). 50,000 paired games each.

| Player | Avg score | ≥16384 | ≥32768 | Minus the original run at the same games (± 1 se) | Minus no late starts from 4.8M (± 1 se) |
|---|---|---|---|---|---|
| From 3.6M, at 4.8M | 365,674 | 83.5% | 21.8% | +2,945 ± 871 | — |
| From 3.6M, at 5.5M | 373,495 | 84.9% | 23.3% | +1,908 ± 875 | −1,009 ± 873 |
| From 3.6M, at 5.8M | 372,243 | 84.4% | 23.3% | +1,250 ± 874 | −1,693 ± 874 |
| From 3.6M, at 4.8M, repeated halving | 381,706 | 83.5% | 21.8% | +4,454 ± 1,038 | — |
| From 3.6M, at 5.5M, repeated halving | 390,572 | 84.9% | 23.3% | +2,522 ± 1,053 | +269 ± 1,048 |
| From 3.6M, at 5.8M, repeated halving | 389,471 | 84.4% | 23.3% | +2,966 ± 1,050 | −520 ± 1,052 |

- Dropping late starts earlier gives a head start at 4.8M (+2.9k, +4.5k with repeated halving) that is gone by 5.5M: the two no-late-starts runs end level. The bar was +2k over the current base; it is not met.
- The base stays `small-4.8m-nolate/games_5800000.npz` and the best greedy player stays 394,400. No finisher was fitted here.
- With the first no-late-starts run this makes the effect of late starts in the late phases about +3k whenever they are dropped, and no more for dropping them sooner.

**A 9-cell small-tile table (28 to 29 November): +34k plain, +43k with repeated halving, the first greedy player above 400k.** Code on branch `feat/overflow-tables` (worktree `deep2048-overflow`): `NTUPLE_SMALL_NINTH` adds a third small-tile table to B2's two strips, the far two rows and the end cell of the third row (9 cells, read when all are 128 or less, 8^9 = 134M entries; 302M weights in all, 6.0 GB while training). `NTUPLE_SMALL_SHAPES` reads any cells up to any tile the same way.

One-hour screens first (`experiments/table-screen/`): each design from zero to 500k games on scratch-stall's first phase, read on training games 400k to 500k. Two seeds of B2 differ by 3.4k of score and 0.8 points of conversion.

| Design (training games 400k to 500k) | Entries added to B2 | Avg score | ≥16384 | 16384→32768 | Minus B2's two-seed average |
|---|---|---|---|---|---|
| B2 (two seeds) | — | 294,723 | 67.9% | 14.5% | — |
| Strips exact to 256 | 152M | 298,095 | 69.0% | 13.9% | +3.4k |
| A copy of the strips per chain end (4) | 101M | 296,196 | 68.4% | 14.0% | +1.5k |
| Strips with up to two large tiles, new entries at 0.1 of the rate | — | 302,819 | 69.9% | 15.0% | +8.1k |
| The same at 0.05 | — | 302,811 | — | — | +8.1k |
| Three more 8-cell shapes | 50M | 301,146 | 72.7% | 11.1% | +6.4k |
| 9 cells, end cell, up to 128 | 134M | 327,460 | 75.1% | 19.9% | +32.7k |
| 9 cells, end cell, up to 64 | 40M | 324,144 | 74.5% | 19.0% | +29.4k |
| 9 cells, end cell, up to 32 | 10M | 321,804 | 74.0% | 18.1% | +27.1k |
| 9 cells, middle cell of the third row, up to 128 | 134M | 316,041 | 73.1% | 17.1% | +21.3k |
| 10 cells up to 32 | 60M | 318,757 | 73.8% | 16.6% | +24.0k |

- The gain is the shape, not the size: 10M entries get +27k. The end cell of the third row is worth about 11k over the middle cell, a tenth cell nothing, and each halving of the tile limit costs about 3k.
- The two-large-tile strips, which took the network over at the full rate (0.9% conversion), are worth +8k with their new entries slowed.

The full run of the 9-cell design up to 128 followed the base's path: scratch-stall from zero (stalls at 3.0M and 4.4M games; B2's were 3.6M and 4.8M), then 1M games at 0.005 with no late starts from the second stall (`checkpoints/ntuple/small-ninth-nolate/latest.npz`, 5.4M games). In training it led B2 by 31k at 500k games and 35k to 39k from 1.4M on. 50,000 paired games against the base (`small-4.8m-nolate/games_5800000.npz`):

| Player | Avg score | ≥8192 | ≥16384 | ≥32768 | 16384→32768 | Minus the base, same play (± 1 se) |
|---|---|---|---|---|---|---|
| Base, greedy | 373,935 | 96.5% | 84.9% | 23.1% | 27.3% | — |
| Base, repeated halving | 389,991 | 96.5% | 84.9% | 23.1% | 27.3% | — |
| 9-cell at 5.4M, greedy | 408,157 | 97.5% | 88.9% | 32.1% | 36.1% | +34,221 ± 888 |
| 9-cell at 5.4M, repeated halving | 433,454 | 97.5% | 88.9% | 32.1% | 36.1% | +43,463 ± 1,090 |

- The early lead lasted through the whole schedule, and repeated halving adds more on this network (+25,297 ± 282) than on the base (+16k).
- 433,454 is 39k above the best player before it (394,400, the base with both finishers) with no finisher fitted, and above the best published greedy scores (Guei: 412,785 after 200M games in two stages with downgrading; 415,945 after 400M with weight averaging), after 5.4M games.
- The new base is `small-ninth-nolate/latest.npz`. Not yet done: finishers on it; combinations of the 9-cell table with a second 9-cell shape, the slowed two-large-tile strips and a 4×6 in place of the 8×6 (screens running 29 November).

**Three 9-cell tables read up to 64 (29 to 30 November): +9.8k more, 443,256, the best greedy player.** The design chosen from the screens: the end-cell, middle-cell and 3×3-corner 9-cell tables beside the 8×6, each read when its cells are 64 or less (`NTUPLE_SMALL_SHAPES=0-1-2-3-4-5-6-7-8@64,0-1-2-3-4-5-6-7-9@64,0-1-2-4-5-6-8-9-10@64`, 288,832,981 weights). Same schedule from zero: stalls at 2.0M and 3.8M games, then 1M at 0.005 with no late starts (`checkpoints/ntuple/small-three-nolate/latest.npz`, 4.8M games). 50,000 paired games against the 9-cell network:

| Player | Avg score | ≥8192 | ≥16384 | ≥32768 | 16384→32768 | Minus the 9-cell network, same play (± 1 se) |
|---|---|---|---|---|---|---|
| 9-cell at 5.4M, greedy | 408,157 | 97.5% | 88.9% | 32.1% | 36.1% | — |
| 9-cell at 5.4M, repeated halving | 433,454 | 97.5% | 88.9% | 32.1% | 36.1% | — |
| Three tables at 4.8M, greedy | 416,913 | 97.8% | 90.3% | 33.5% | 37.1% | +8,757 ± 893 |
| **Three tables at 4.8M, repeated halving** | **443,256** | 97.8% | 90.3% | 33.5% | 37.1% | **+9,802 ± 1,131** |

- 0.6M fewer training games than the 9-cell network, and 13M fewer weights. One run of each.
- This is the project's main network from here on. Not yet done: finishers on it, a second seed, the plain 8×6 on the identical schedule.

B2 and B3 run whether or not B1 passes: tuple count, tuple size and small-tile tables are separate questions. If B1 to B4 all fail, the base is at its ceiling for this design.

### Track C: the late game on the final base

| | Question | Design | Cost | Pass mark | Prediction |
|---|---|---|---|---|---|
| C1 | Refit both finishers | The existing recipes on the new base, with A2's windows. | 3 hours | +9k over the base | It carries over. It did from 6.4M to 6.65M. |
| C2 | Can a rollout teacher help in the middle of the 16384 stage? | No training first. From 2,000 boards with the chain at 2048, measure the rollout teacher's reach to the last 64 against greedy. | 1 hour | +3 points, then train a finisher there | Uncertain. Depth 8 adds nothing there, but the rollout teacher did work before 16384 where depth 8 failed to teach. |
| C3 | Does the work-area table matter in the 16384 window? | The matched run without the table. | 80 minutes | A difference of 1k | Small |

### Track D: the spare budget

| | Question | Design | Cost | Pass mark |
|---|---|---|---|---|
| D1 | Do further reset cycles pay once the finishers are refitted? | A third reset on the final base, with the finishers refitted on both. | 1.8M games | +3k with finishers on both. The second reset's gain disappeared under that test. |

Guei's reset-and-average result used 400 cycles. We can afford perhaps seven, so D1 is a small bet.

### Order

1. **Done:** B1 (not adopted, from scratch or grown), and A1 and A2 in the repo.
2. **Done:** A3 fails, A4 passes, A5 is under the mark (`track-a-a3-repeat`, `track-a-a4-no-late-starts`, `track-a-a5-lambda`).
3. **Done:** the code for B2.
4. **Next, overnight:** B2.
5. **The night after:** B3 or B4, whichever B2's result makes more useful.
6. **Two nights:** B5, the final base. B6 alongside if the machine allows.
7. **After B5:** C1, then C2 and C3.
8. **Last:** D1 if games remain, then the headline on the held-out seeds.

### Where the gains could come from

| Step | Score after it | Basis |
|---|---:|---|
| Today, with A1 and A2 | 362.5k | Measured |
| Track A's training tests | about 364k | A4 measured at +2k to +3k on the base; untested with expected backups and the finishers |
| A better base, with 16384 reached in 85% | about 375k | Needs B1 or B2 to pass. B1 led by 11.7k at 2.4M, all of it from reaching 16384 more often, but was level by the second stall, and the same shapes grown onto the 8-tuple network were level too (+559 ± 794). |
| Conversion from 22% to 30% | about 390k | Needs the base to lift the whole 16384 stage |
| Conversion to 35% | about 401k | Guei's two-stage level |

Only the first row is measured. About 375k looks reachable with what we know. The last 25k needs the conversion to rise by half, and nothing we have tested does that. B2 is the experiment aimed at it; B1 may contribute.

## Search at play time (29 November)

Greedy play stays the headline, but other authors report depth 3 and depth 6, so the 9-cell network (`small-ninth-nolate/latest.npz`, 5.4M games, repeated halving) was measured with search. The full account, with the scripts and games, is `experiments/search/README.md` on the `feat/overflow-tables` branch.

| Player | Games | Score | ≥16384 | 16384→32768 | Minus greedy, same seeds (± 1 se) |
|---|---:|---:|---:|---:|---:|
| Greedy | 50,000 | 433,454 | 88.9% | 36.1% | — |
| Greedy, seeds 0 to 999 | 1,000 | 438,425 | 89.7% | 36.7% | — |
| Depth 3 | 1,000 | 469,960 | 95.9% | 36.9% | +31,535 ± 7,678 |
| Depth 3 with the link correction | 1,000 | 485,685 | 95.9% | 43.4% | +47,260 ± 7,809 |
| Guei, depth 3, one stage, 100M games | — | 475,126 | — | — | — |
| Guei, depth 3, two stages and downgrading, 200M games | 10,000 | 563,316 | — | — | — |

- **Search gains by reaching 16384, not by converting it.** The same holds on four checkpoints of the strips network, with no trend from 3.6M to 7.0M games.
- **The link correction is worth +15,725 ± 6,298 over plain depth 3.** When a small tile joins the chain after 16384 it is halved, and the value falls by 13k to 34k. Adding the measured fall back at the end of the search repairs it. It costs greedy play about 3k, so it is a search setting only.
- **The whole shortfall is the last stretch of the 16384 stage.** Share of the games entering each stretch that die in it:

| Stretch after 16384 | Greedy (10,000) | Depth 3 (1,000) | Depth 3, link correction (1,000) | Depth 4 (200) |
|---|---:|---:|---:|---:|
| 16384 alone | 8.1% | 3.3% | 3.3% | 4.7% |
| 8192 built | 8.4% | 3.5% | 3.2% | 3.3% |
| 4096 built | 12.8% | 12.7% | 7.7% | 15.8% |
| 2048 built, to the 32768 | 50.9% | 54.7% | 49.8% | 62.4% |

- **Deaths on a long chain build over tens of moves,** and the network marks those boards down late (145k at 16 moves before a death, against a stage average of 288k). Three or four moves of search add little there. Depth 3's moves are not worse than greedy's, it does not stall, and the network's error does not depend on how crowded the board is.
- **The small-tile tables are what moves the last stretch.** At greedy it loses 71.6% on the plain 8×6, 58.5% with the strips and 50.9% with the 9-cell table.

**30 November: the fault is the values after 16384, and weights that read the real tiles there help the search.**

- **Guei's released 8×6 network** (a 2019 baseline, 372,714 at greedy in our code; a measuring tool, never a teacher) carried on from our last-stretch boards makes the 32768 in 58.3% at depth 3. Ours makes it in 44.8% at greedy and 46.1% at depth 3 with the link correction. One stage earlier the two networks search alike. So the positions and the search are sound and our halved values after 16384 are what the search cannot use.
- **Search weights** (`experiments/search/leaf.py`): the network is frozen, and a plain 8×6 that reads the real tiles (134M weights) learns a correction to its value on boards with a 16384, from 1M of the greedy player's own games. Only the search reads it, so greedy play is unchanged.

| Depth 3 on the 9-cell network, seeds 0 to 999 | Score | ≥16384 | ≥32768 | Minus the link correction (± 1 se) |
|---|---:|---:|---:|---:|
| Link correction | 485,685 | 95.9% | 41.6% | — |
| Search weights from the first 16384 on | 369,254 | 95.9% | 15.0% | −116,431 ± 5,563 |
| **Search weights in the last stretch only** | **508,194** | 95.9% | 47.8% | **+22,509 ± 6,077** |
| Search weights in the last stretch and after a 32768 | 473,580 | 95.9% | 47.8% | −12,105 ± 5,283 |

- Where to switch the weights on was chosen on these seeds; seeds 1,000 to 1,999 are being played.
- **The three-table network is level with the 9-cell network at depth 3:** 486,207 against 485,685 with the link correction (+522 ± 7,473, seeds 0 to 999), though it is 9.8k ahead at greedy.
- **Next:** the search weights on the three-table network (`leaf-three`, 1M games, the rate a quarter after 600,000, a copy kept every round; started 30 November). Then small-tile tables inside the search weights, and depth 6.

**1 to 3 December: a second network for the 16384 stage reaches about 520,000 at depth 3; nothing tried since has added to it.**

Depth 3 on the three-table network (`small-three-nolate/latest.npz`, 4.8M games), seeds 0 to 999 unless marked:

| Player | Score | ≥32768 | 16384→32768 | Difference, same seeds (± 1 se) |
|---|---:|---:|---:|---:|
| Link correction, 2,000 seeds | 485,116 | 40.9% | | — |
| Search weights in the last stretch, tile-downgrading at the root after a 32768, 2,000 seeds | 508,619 | 46.3% | | +23,503 ± 4,023 on the link correction |
| Two networks: the second (below) from the first 16384, at 6M games | 528,270 | 51.2% | 53.4% | |
| The same, seeds 1,000 to 1,999 | 527,931 | | 53.0% | |
| The same, second network at 6.3M | 519,664 | 48.6% | 50.7% | −8,605 ± 8,019 on 6M |
| **The same, second network at 7.3M (its finished schedule)** | **520,264** | 48.0% | 50.1% | −8,005 ± 7,398 on 6M |
| Guei, two stages and downgrading, 200M games | 563,316 | 57.9% | 59.8% | |

- **The second network** (`methods-8x6-scratch-stall-small-three-from64/latest.npz`) is the three-table design trained from scratch on the same schedule, reading boards with a 16384 with every tile from 64 up halved. That reading does not change as the chain grows. It is 65k behind at greedy (about 380,000) and gains from search where the main network does not: from its own last-stretch boards, greedy 46.2%, depth 3 58.2%.
- **Its training has stopped paying at depth 3.** Six snapshots from 3.2M to 7.3M score between 514,530 and 528,270. The 6M file was overwritten when the run went on, so its 528,100 over 2,000 seeds stands as saved games only, and the player that can be replayed scores about 520,000.
- **Two other readings were worse:** large tiles named by their place below the largest (never makes a 32768, stopped at 1M), and every tile halved with a 2 staying a 2 (59k behind at greedy at 2M).
- **Closed without a gain, all on the 6M player:** scoring moves with both networks (−33k to −317k), a later handover (−22,838 ± 7,422), the main network after the 32768 (−27,609 ± 5,091 a 32768 game), depth 4 and depth 5 in the last stretch (+0.4 and −0.3 points ± 1.9), and carrying the second network on in the 16384 stage alone, with or without a fixed value for the 32768 (−30,412 ± 7,567; its greedy conversion fell from 33% to 21% in 200,000 games).
- **Predictions against played-out games** (`calibrate.py`): the main network sees nearly twice the difference there is between boards a spawn apart, the second 1.4 times, Guei's 1.1 times. The measure does not follow play, so it is not a stand-in for games.
- **Games of the 16384 stage mixed into training are safe and add nothing** (`pool_mix.py`, from the 7.3M network, 150,000 games from first-16384 boards). Half from those boards and half whole games: the boards make the 32768 as often as before (32.8% against 32.1%), whole games lose about 4,000, and depth 3 is level (519,695, −569 ± 7,767). From those boards alone, whole games lose 30,000 and reach the 16384 in 73.9% against 82.3%: the entries the stages share drift when one stage stops being trained. The fall in the stage's own play seen from the 6M network did not repeat from the 7.3M one, and why is not known.
- **Mixed training from boards the depth 3 player itself reaches is flat too** (519,866 ± 5,926, −398 ± 7,636).

**4 to 6 December: telling the 32 and the 64 apart gives 546,000 at depth 3 and 465,000 greedy.** The work is on branch `feat/overflow-tables`; the full tables are in `experiments/search/README.md` there.

Under the from-64 reading a real 64 and a real 32 both read as a 32 once the board holds a 16384. One spare symbol separates them at no cost in table size (`NTUPLE_DOWNGRADE_RULE=split64`: the 64 reads as it). Depth 3 is the two-network player on 4,000 seeds, differences paired; the held-out seeds (100,000 on) chose nothing.

| Second network | Games | Development seeds | Held-out seeds | 16384→32768 |
|---|---|---|---|---|
| From-64 | 7.3M | 522,060 ± 2,977 | 521,912 ± 2,974 | 50.6% / 51.5% |
| From-64 repaired (300k games under `split64`) | 7.6M | 535,242 ± 3,035 (+13,182 ± 3,905) | 536,345 ± 3,021 (+14,433 ± 3,831) | 53.8% / 54.8% |
| **`split64` from scratch, same schedule** | **6.4M** | **546,120 ± 3,032 (+24,060 ± 3,843)** | **546,158 ± 3,056 (+24,246 ± 3,848)** | 56.7% / 56.4% |

- **Greedy, the same handover with no search:** 465,361 ± 1,916 against the main network's 446,636 on seeds 0 to 9,999 (+18,725 ± 2,157), and 461,538 against 440,639 on held-out seeds (+20,899 ± 2,149). The two networks cost 11.2M training games.
- **The cause is the collision, not the stage having entries of its own:** an arm that gave the stage its own entries and left the two tiles reading alike lost 13,210 ± 3,790 to a control with the same 300,000 games. The control itself was flat.
- **Repair recovers half of it.** The repaired network stopped gaining after 300,000 games; the network that never had the collision ran 40,000 ahead in training from 0.5M games on and finished 0.9M games sooner.
- **One network is not enough:** the new network for the whole game scores 536,507 at depth 3 (−9,613 ± 4,307) and 414,823 greedy. It converts as well and reaches the 16384 less often (93.0% against 95.8%), so what it lacks is the main network's early game.
- **Guei's 563,316 is 17,000 away.**

## Closed: don't revisit

Each of these has been tested and lost. The README has the numbers.

- **Learning rules:** plain TD from scratch, TD then a TC finish, TC forgetting, AutoStep TIDBD, a constant rate after TC, optimistic weights in every form.
- **Second stages trained by TD:** about a dozen designs, on the 1.5M, 2M and 10M networks. All matched their base or lost. Guei's own second stage needs 9–15M of its own games before it first makes a 32768, and 100M in all. Tried once more on the 9-cell network for the sake of search (29 November): an exact copy trained on whole games lost 49,623 ± 3,458 at greedy and 44,881 ± 10,544 at depth 3 within 500k games.
- **Search-side fixes for the last stretch of the 16384 stage:** depth 4, reading every board by the first board's halving, and further tuning of the link correction.
- **Real tiles after 16384:** never learn to make a 32768.
- **Search as a teacher outside the last 64 moves:** stage 5, the offline fit, teaching depth 3 into the base's weights.
- **Averaging:** two independent runs, one lineage's snapshots, a constant-rate tail.
- **Small tuples:** added to a trained network or from scratch.
- **More of the same:** more games at a fixed rate, a larger share of late starts, a further rate cut, a dedicated network for the 16384 stage.
- **Halving from 8192 at play:** −78k without training for it.
- **Ruled out by choice:** search at play time as the headline, solved sub-games, optimistic initial weights.

One caution on this list. Most of these were judged on 1,000 games. A gain of 2–5k would have been invisible, so "lost" means "no large gain".

## What the literature adds

Checked on 2026-11-26 from the papers themselves, except where marked. Sources are in [RELATED_WORK.md](RELATED_WORK.md) or named below.

- **Nobody has clearly beaten Guei at greedy play.**
  - Stochastic MuZero's policy alone is level with him: about 415k at 1 simulation a move, read from its Fig. 2b. That took 10¹⁰ frames at 100 simulations each and a ResNet.
  - The best value network without search is a CNN at 364,083 (Wang, PhD thesis, Kochi University of Technology, 2025), the best of many checkpoints on about 300 games each. Our 362k on 50,000 games is level with it.
- **More tuples gives diminishing returns.**
  - Guei, 100M games: 6, 7 and 8 six-tuples score 338k, 360k and 371k.
  - Oka and Matsuzaki (2017), 5M games of plain TD: 5 tuples 214.5k, 6 tuples 212.4k, 8 tuples 230.5k (read from page images of a reprint; the 5- and 8-tuple figures were checked against its text).
  - Nothing is published for more than 8 six-tuples chosen with care, so B1 is new ground.
- **Larger tuples help at greedy.** Jaśkowski's five 7-tuples score 284,657 against 251,033 for five 6-tuples at 4×10¹⁰ actions. Matsuzaki's 8×7 scores 255,198 against 226,958 for his 8×6 (budgets not stated). This is B2 and B3.
- **Starting games from late positions costs greedy play elsewhere.** Matsuzaki's restart is about −10% at greedy and +30% at depth 3 (read from his figures). Jaśkowski's carousel shaping is "consistently slightly negative" at greedy. This is A4.
- **Multi-stage networks pay late and need help.** Matsuzaki's stages beat one stage at greedy only from 2×10¹⁰ actions. Jaśkowski's 16 stages lose to one stage without weight promotion (226k against 251k). Yeh's three stages lowered greedy play at equal total games. This agrees with our closed list.
- **Search-chosen moves in training hurt greedy play.** Matsuzaki (2018): 238k with greedy training, 210k with a quarter of moves from 2-ply search, 141k with three quarters. Guei's MCTS targets do the same. This agrees with our stage 5, and with the finisher working only as a narrow correction.
- **Averaging over every spawn is the one published target that helped a greedy player:** 248,575 to 337,167 on Wang's CNN. Ours gave about +2.5k on a network that was already at 337k.
- **Play after a 32768 in Guei's work.**
  - His tables stop at the 32768 rate. Nothing is published on how often greedy games build a 16384 beside a 32768.
  - His downgrading halves once, from the move that makes the 32768. His second stage trained on real 16384 boards, so one halving is enough for him. Ours trains on halved boards, which is why we halve again.
  - His gain is +8.5k over all games, about +28k a game that reaches 32768 (derived from his table 9). Ours is +11.1k with A2, about +62k a game, from a lower starting point.

## Budget

| Use | Games |
|---|---:|
| Best lineage so far | 6.65M |
| Cap | 20M |
| B5 as planned | 7–10M |
| B6, if it counts | 2.5M |

Test branches (track A, B1 to B4) don't count unless their network is adopted.

## Still unknown

- **Tuples beyond Matsuzaki's first eight.** His ranked list past eight and his 7-tuple ranking aren't available: the papers are paywalled, and his open papers reprint only the eight we already use. The four extra tuples in B1 were chosen by shape.
- **Whether small-tile tables can learn by TD in the base.** B2 is the test.
- **How much of any result is the seed.** B6 is the test.
