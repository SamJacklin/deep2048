# Stream E: representation

Branch `exp/stream-de-learning-representation`, after Stream D ([its report](../stream-d/REPORT.md)). Run on the laptop
(Apple M4, 10 cores, 16 GB) from 10:52 on 14 December. Everything is in `experiments/stream-e/`; each figure names its
log under `logs/`. ± is one standard error. Commands, hashes and seeds are in [MANIFEST.md](MANIFEST.md).

The evaluator studied is Split512 seed 42 at 6.6M games (`stall_6600000.npz`, sha256 `a9668d82…da5118`), the second
network of the reference player. The reference player and the deployed champion were not changed, no reference
checkpoint was written to, and the final evaluation seeds were not touched.

Words used throughout. A **lap** is told by a board's real largest tile: lap 1 below 16384, lap 2 with a 16384, lap 3
with a 32768. Split512 reads a board of lap 2 with every tile above 256 one size smaller and a real 512 as a symbol of
its own, so a lap 2 board with no 512 on it reads exactly as a lap 1 board: its **mirror**, the same board with every
tile above 256 halved. The **full chain** is the 16384, 8192, 4096, 2048 and 1024 all on the board. The **training
policy** is Split512 alone playing greedy whole games on real boards, as it trains. The **deployed policy** is the
reference player: the main network to the first 16384, Split512 after it, BOUNDARY, full-width depth 3.

## Summary

Streams D and E together, in the order the assignment asks.

- **Learning interference (Stream D).** One update of the mature network barely touches its own root: the chosen move's
  value takes 1 to 2.5% of an alternative's correction, and the preferred move changes at 0.00 to 0.04% of roots. A full
  correction changes it at 6 to 11%, and reaches further than its root: about 0.4 of the next 64 boards change their
  preferred move, against 0.09 at the root itself. Where a one-move-lookahead correction changes the move, depth 3
  agrees with the change 58% of the time. A cap on relative change never binds on the finished network, and an update
  projected to leave the chosen move's value alone keeps 99.8% of its step and changes later boards as often as the
  ordinary one (3.2% against 3.3%). No learning run was justified.
- **Representation (Stream E).** The lap alias is real and large in value and invisible in play. A lap 2 board with no
  512 and the lap 1 board it reads as have one value and differ by **117,000 to 148,000** in what play goes on to
  collect (± 1,500 to 1,900), on 35.8% of lap 2's boards exactly and on 82.6% of its tuple reads. No ranking error
  comes with it: the network's first choice beats its second in every class, the shared entries' pull does not predict a
  worse choice (+549 ± 384), the 512 boundary carries no bias, and at depth 3 the search ranks mirrors as well as boards
  with a 512 (+6.9 ± 1.4 against +8.5 ± 1.5 points).
- **Giving lap 2 tuple tables of its own destroyed the late game.** With exact parity at the start and a matched
  control, the lap arm at +100,000 games makes the 32768 from **0.5%** of full-chain boards against the control's 67.5%
  (−66.9 ± 0.8 points) and scores −128,863 ± 2,515 in greedy play; at +300,000 it is worse. The second copy's values fall
  from the end of the lap backwards, so progress reads as a loss, and a gap opens at the first 16384 between the two
  copies.
- **Whole-board features** (48, in four families) add 0.12 ± 0.05% to what the value explains on held-out games, and
  what they add on competing moves (2 to 5%) does not turn into a better choice (−741 ± 580 a root). None was trained.
- **Gameplay improvement: none**, from either stream. Nothing is promoted; the reference player and the champion are
  unchanged, and its ancestry stays at 11.4M games.
- **Recommended next step.** Keep Split512's sharing across laps exactly as it is for the final run, and spend no part
  of that run on lap tables or these features. Neither stream found a learning or representation change to adopt, so
  the remaining candidate is the tower's search-aware learning (Stream C); the laptop is free to replicate whatever
  passes there. One thing seen in passing and not followed up: the original lineage at 4.6M games is already level with
  the 6.6M reference on the last stretch (chain −0.09 ± 1.05 points, chain512 −1.09 ± 1.03, greedy −5,748 ± 3,591), so
  its last 2M low-rate games may be worth less than their share of the ancestry; a whole-game depth-3 comparison of the
  two would say, and was outside this assignment.

## Experiments

| Experiment | Status | Result | Uncertainty | Recommendation |
|---|---|---|---|---|
| D0 The two learning rules | Done | Tabulated from the code: ordinary TD(0) and the every-afterstate rule differ in targets, order of reads and effective rate | — | Reference for D1 to D3 |
| D1 Interference kernel | Done | The chosen afterstate takes 1 to 2.5% of an alternative's change (median), 75 to 83% of it through five weights; a full correction changes the preferred move at 5.9 to 11.1% of roots and at 1.7 to 3.9% of next boards | Prediction against the production update: ratio 1.0000 | The damage is on other boards, not at the root |
| D1 Are the changes harmful | Done | Depth 3 agrees with a changed preference 58.0% (n 1,940); 35.9% for changes through overlap alone (n 499); base rate 12.4% | Binomial, n as given | One-move-lookahead corrections are weak teachers |
| D2 Cap on relative change | Done | Acts on 0.00% of updates at 6.6M and 5.6M, at most 0.35% from 2M on, 4.99% of unchosen at 0.5M | Six checkpoints | Not a mechanism; closed |
| D3 Projected update | Done | Keeps 99.8% of its step; next board's preferred move changes at 3.23% against 3.33%; depth-3 root 4.31% against 4.51% | 18,000 roots | Gate not met |
| D4 Learning run | Skipped | D3's gate not met | — | — |
| D5 Close | Done | No learning change proposed | — | — |
| E0 Hypotheses | Done | E-LAP and E-GLOBAL stated | — | — |
| E1.1 Feature sharing | Done | 35.8% of lap 2's afterstates read a board lap 1 reads; 82.6% of its tuple reads on shared weights; errors oppose, correlation −0.84 | 2,000 games; halves agree +0.72 to +0.80 | The alias is widespread |
| E1.2 Continuation values | Done | A board and its mirror: lap 1 collects 117,000 to 148,000 more; board-specific part 13,000 to 28,000 | ± 1,500 to 1,900 over source games | The values conflict for real |
| E1.2 Rankings, training policy | Done | First choice ahead in every class; pull of shared entries +549 a standard deviation; 512 boundary: value lean −3,335 | ± 384; ± about 2,700 | No ranking error found |
| E1.2 Rankings, deployed policy | Done | First choice +7.73 points over the second; mirrors +6.93, boards with a 512 +8.52 | ± 1.02; ± 1.41 and 1.47 | The search ranks mirrors as well |
| E1.3 Elsewhere | Done | Main network: the same level conflict (lap 2 +141,000 to +159,000), weaker by weight (−0.69). Laps 2 and 3: no conflict. Same at 3.3M, 4.6M and 6.6M | ± 3,500 to 4,000 | A property of sharing, not of one checkpoint |
| E2 Lap tables | Done | Second copy of the tuple tables by the evaluated board's own lap; 423,050,709 weights; 0 value differences on every reading; 7 tests | Exact | Sound as a representation at the start |
| E2 Compact alternative | Not built | A lap constant cannot change rankings; spatial corrections on this family have lost | — | — |
| E3.3 Features against the value's errors | Done | All four families add +0.12% of squared error over lap and progress; nothing inside lap 1 or 2; +1.14% in lap 3 | ± 0.05%; ± 0.29% | No information |
| E3.4 Features on competing moves | Done | Chain family +2.2 to +5.3% of what the margin leaves; switching on the model −741 a root | ± 0.75 to 1.23%; ± 580 | Magnitude, not choice |
| E3.5 Global-feature architecture | Closed | None selected | — | Do not train |
| E4 Choice | Done | Candidate L, on the value evidence, with the ranking evidence against it stated first | — | — |
| E5 Control, +100,000 | Done | Retraces the original lineage (375,520 against 373,951 in training); chain 67.5%, chain512 74.4% | ± 0.8 | A valid control |
| E5 Lap, +100,000 | Failed | chain −66.94 points, chain512 −16.55, greedy in the reference player −128,863, against the control | ± 0.82, ± 1.11, ± 2,515 | Stop |
| E5 Lap, +300,000 | Failed, closed | chain 0.5%, chain512 47.4% (−27.96 against the reference), greedy 299,616 | ± 0.1, ± 1.13, ± 987 | Not a transient within 300,000 games |
| E5 Lap, +500,000 and +1M; control past +100,000 | Skipped | Failure criteria met at the first checkpoint | — | — |
| Candidate G training | Not run | E3 closed it | — | — |
| E6 Confirmation | Done | No promotion. Closing screens of both arms at +100,000: lap less control −59.27 points on quarter and −200,411 a whole game at depth 3; the control −2.62 points and −23,351 against the reference | ± 0.86, ± 10,443 (300 games); ± 1.12, ± 13,450 | Keep the reference |

## E0. The two hypotheses

- **E-LAP.** The evaluator gives one value to positions of different laps that share a representation, and that costs
  play. Tested in E1 (how much is shared, what play really collects from each side, whether move rankings suffer), E2
  (a representation that tells the laps apart) and E5 (training it).
- **E-GLOBAL.** Sums of local tuple entries cannot express whole-board relationships that matter. Tested in E3 (do
  compact whole-board features predict what the evaluator misses, on held-out games, and do they separate competing
  moves).
- The n-tuple network stays the reference. No new neural architecture, no optimistic initialisation, no solver, no
  endgame policy, no deeper or adaptive search.

## E1. The lap alias

### E1.1 What the laps share (`logs/e1-split512.log`)

2,000 greedy whole games of the training policy, seeds 500,000 to 501,999: 31,122,600 chosen afterstates, score
426,144 ± 3,304, a 16384 in 88.3% of games and a 32768 in 37.5%. For every afterstate: the real board, the board the
tuples read, every weight index read (64 tuple reads and the small-table reads), its value, its TD error and the rewards
the game went on to collect.

- **Whole boards.** Lap 1's 14.6M afterstates read 5,368,302 different boards (smallest of the eight symmetries) and lap
  2's 12.6M read 4,828,676. **1,187,460 boards are read in both laps**: 35.2% of lap 1's afterstates and **35.8% of lap
  2's** read a board the other lap also reads in these games. Laps 2 and 3 share none (the 32768 reads as a symbol lap 2
  never holds). The small tables read the real board's cells holding 128 or less (64 for the nine-cell shapes), which a
  board and its mirror have alike, so a collision is of every weight read, not only the tuples'.
- **Weights.**

  | Laps | Weights both visit | at least 20 times each | Share of the earlier lap's reads on those | of the later lap's | Tuple tables alone: earlier | later |
  |---|---:|---:|---:|---:|---:|---:|
  | 1 and 2 | 2,409,349 | 848,361 | 93.3% | 84.7% | 92.8% | 82.6% |
  | 2 and 3 | 2,318,902 | 636,808 | 73.9% | 69.6% | 70.6% | 66.4% |
  | 1 and 3 | 2,143,815 | 577,455 | 81.7% | 62.5% | 79.9% | 58.1% |

  Lap 1 visits 4.08M weights, lap 2 4.21M, lap 3 5.50M, of 288.8M.

  | Lap 2 afterstates | Tuple reads on weights lap 1 visits 20 times or more | Small-table reads a board | of them on such weights |
  |---|---:|---:|---:|
  | No 512, before the full chain | 98.2% | 13.4 | 96.9% |
  | No 512, full chain | 97.5% | 4.5 | 95.8% |
  | A 512, before the full chain | 67.7% | 9.3 | 98.0% |
  | A 512, full chain | 40.4% | 3.0 | 88.9% |

  The 512's own symbol takes a board's tuples off the shared entries only where a tuple covers the 512: two thirds of a
  512 board's tuple reads before the full chain are still lap 1's entries.
- **TD errors on shared weights** (halves A and B are the games with even and odd seeds, which share no game; a weight
  counts with 20 visits or more from each lap):

  | | Laps 1 and 2, all | tuple tables | small tables | Laps 2 and 3, all | Noise alone |
  |---|---:|---:|---:|---:|---:|
  | Weights | 846,141 | 503,381 | 342,760 | 635,142 | |
  | Later lap's visits on weights whose laps' mean errors oppose, with the same signs in both halves | 24.5% | 24.3% | 25.4% | 17.9% | 12.5% |
  | Agree, the same in both halves | 18.4% | 18.0% | 20.1% | 21.1% | 12.5% |
  | Share of the two laps' error sums that cancels | 49.1% | 51.4% | 36.0% | 22.1% | |
  | Correlation of a weight's mean error in one lap with the other lap's, across halves | −0.627 | −0.652 | −0.057 | −0.020 | 0 |
  | The same within a lap (reliability) | +0.779, +0.723 | +0.800, +0.761 | +0.096, +0.081 | +0.084, +0.066 | |
  | Correlation with the noise removed | **−0.84** | −0.84 | not measurable | not measurable | |

  The mean error an update is +13.78 in lap 1, −9.02 in lap 2 and −17.32 in lap 3 (absolute: 225, 342, 557). Laps 1 and
  2 pull the tuple entries they share in opposite directions, weight by weight and repeatably; laps 2 and 3 do not. The
  split64 network measured on 11 December gave −0.86 on 20,000 games; fewer games here make the sign test weaker (24.5%
  against its 52.2%) and leave the correlation where it was.

### E1.2 What play really collects from each side

**Calibration on the training policy** (`logs/e1-split512.log`; each game's mean, ± over games):

| Afterstates | Share of updates | Games | Value | Rewards collected afterwards | Value less rewards | Mean TD error |
|---|---:|---:|---:|---:|---:|---:|
| Lap 1, largest below 4096 | 12.4% | 2,000 | 397,129 | 408,269 | −11,140 ± 3,298 | +0.91 |
| Lap 1, a 4096 | 11.5% | 1,981 | 372,696 | 367,036 | +5,660 ± 3,200 | +15.19 |
| Lap 1, an 8192, before 8192 to 512 are all there | 21.7% | 1,953 | 314,274 | 300,846 | +13,428 ± 3,083 | +6.57 |
| Lap 1, 8192 to 512 all there (mirror of the full chain) | 1.4% | 1,866 | 286,760 | 272,214 | +14,545 ± 2,841 | +230.91 |
| Lap 2, no 512, before the full chain | 19.7% | 1,767 | 314,064 | 173,570 | **+140,494 ± 2,539** | −8.31 |
| Lap 2, no 512, full chain | 1.0% | 1,309 | 282,185 | 123,704 | **+158,481 ± 2,655** | −251.12 |
| Lap 2, a 512, before the full chain | 18.9% | 1,767 | 311,492 | 169,683 | **+141,809 ± 2,530** | +0.97 |
| Lap 2, a 512, full chain | 0.8% | 1,226 | 251,916 | 128,196 | **+123,720 ± 2,466** | +26.75 |
| Lap 3 | 12.6% | 750 | 164,868 | 66,354 | +98,514 ± 1,132 | −17.32 |

- The values are lap 1's. A lap 1 board with an 8192 and a lap 2 board with no 512 have the same mean value (314,274
  and 314,064); play collects 300,846 from the first and 173,570 from the second.
- On the 1,187,460 boards read in both laps: lap 1 value 313,075 and rewards afterwards 302,373; lap 2 value 314,039
  and rewards afterwards 180,007. Genuine boards of both laps, one representation, **122,000 apart in what follows**.
- The 512's own entries move a full-chain board 35,000 nearer (123,720 against 158,481), the difference the follow-up of
  Stream A saw as +46,422 and −7,467 under the deployed policy.

**Exact pairs, played out** (`logs/e1_alias.log`). 6,000 pairs of one genuine afterstate from those games and its
mirror in the other lap, constructed (a legal board, not one sampled from play); each pair reads the same weights and
has the same value, checked. Both members played on by the training policy to the end of the game, 8 times each, the two
members on the same random streams: 96,000 continuations, 698M moves. ± over source games.

| Genuine member | Pairs | Value of both | Lap 1 member collects | Lap 2 member collects | Lap 1 less lap 2 | Value less lap 1 | Value less lap 2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lap 1, an 8192, before 8192 to 512 | 1,500 | 314,013 | 300,262 | 179,454 | +121,137 ± 1,736 | +14,064 ± 1,302 | +135,202 ± 1,173 |
| Lap 1, 8192 to 512 | 1,500 | 287,406 | 272,624 | 124,047 | +147,851 ± 1,524 | +15,257 ± 1,284 | +163,108 ± 1,078 |
| Lap 2, no 512, before the full chain | 1,500 | 312,987 | 295,407 | 178,913 | +116,699 ± 1,880 | +16,564 ± 1,478 | +133,263 ± 1,217 |
| Lap 2, no 512, full chain | 1,500 | 284,070 | 270,812 | 122,776 | +147,268 ± 1,546 | +13,724 ± 1,412 | +160,992 ± 1,150 |

- **The true values of two boards the network cannot tell apart differ by 117,000 to 148,000**, measured, not inferred
  from TD residuals. The lap 1 member makes its 16384 from 90 to 96%; the lap 2 member makes its 32768 from 43 to 58%.
- **After the lap and progress are accounted for.** The difference is not one constant: 117,000 to 121,000 before the
  chain is complete and 147,000 to 148,000 with it. Within a row, the difference varies from pair to pair with a
  standard deviation of 53,400 to 66,100, of which the 8 repetitions' noise is 51,600 to 60,500; what is left for the
  boards themselves is **13,000 to 28,000** (12,700, 13,900, 15,900 and 28,200 by row). So besides a level for the lap
  and a slope with progress there is a board-specific disagreement of that size, which shared entries cannot hold.
- Both members' rewards rise with the shared value (slopes 0.56 to 0.82 for lap 1's and 0.56 to 1.40 for lap 2's;
  correlations +0.39 to +0.60 and +0.44 to +0.72), so within a lap the shared value still orders boards.

**Do rankings within a lap suffer?** (`logs/e1_rank.log`). 7,211 genuine boards of the same games; two moves of each
played on by the training policy to the end of the game, 16 times each on shared streams: 230,752 continuations, 1.63
billion moves. First move less second, ± over roots.

| Roots | n | Median margin in value | Rewards to the end of the game | Making the next largest tile, points |
|---|---:|---:|---:|---:|
| Lap 1, an 8192: first and second choices | 2,000 | 210 | +9,086 ± 1,220 | +2.81 ± 0.34 |
| Lap 2, no move leaves a 512 (every afterstate a mirror): first and second | 2,000 | 223 | +4,796 ± 865 | +1.21 ± 0.36 |
| Lap 2, every move leaves a 512: first and second | 2,000 | 313 | +9,562 ± 928 | +3.03 ± 0.37 |
| Lap 2: the best move leaving a 512 and the best leaving none, the network's choice first | 1,211 | 2,534 | +13,124 ± 1,290 | +4.21 ± 0.53 |

- The network's choice is the better move in every class. In the two closer thirds of margin it is level with the second
  choice everywhere (−1,834 ± 1,481 to +2,122 ± 1,481); the lead is in the widest third: +26,997 ± 2,881 (lap 1),
  +15,182 ± 1,921 (lap 2, mirrors), +27,207 ± 2,162 (lap 2, a 512).
- On pure mirrors the lead is the smallest: +4,796 against +9,086 and +9,562. Part of that is the stake, not the
  ranking: play has 174,000 left to collect on such a board and 301,000 on lap 1's, and +15,182 of 174,000 is the same
  share as +26,997 of 301,000 (8.7% and 9.0%). In points of making the next tile it is half (+4.11 ± 0.75 against
  +8.61 ± 0.89 in the widest third), on a different tile. Not settled by this test.
- **The 512 boundary carries no bias in the choice.** Where one move leaves a 512 and another none, the network takes
  the 512 move at 56.5%. The 512 move less the other: value −4,502 ± 2,335, rewards collected −1,167 ± 1,343, making the
  32768 −0.68 ± 0.55 points. The value's lean against the 512 move is −3,335 with a standard error near 2,700: nothing
  like the 35,000 between the cells' calibrations. Its choice is the better one whichever it takes (+10,585 ± 1,748
  where it takes the 512 move, +16,421 ± 1,899 where it takes the other).
- **The shared entries' pull does not mislead.** A decision's pull is how far the entries shared with lap 1 favour the
  first move: lap 1's mean error less lap 2's on every shared weight an afterstate reads, first move less second. If
  the conflict cost play, the first move would do worse where the pull favours it. Over the 5,211 lap 2 roots, rewards
  (first less second) regressed on margin and pull, each in standard deviations: margin +24,554 ± 739, **pull +549 ±
  384**. At like margins the highest third of pull is level with the lowest in the closer two thirds and ahead of it in
  the widest (+20,273 ± 3,476 against +10,596 ± 3,124 on mirrors).

**Under the deployed policy** (`logs/e1_d3.log`), kept apart: another policy and another reading of the horizon. 600
boards of the reference player's own depth-3 games (Stream D's roots, seeds 400,000 on; 300 of the last quarter before
the full chain and 300 of the full chain), its first and second choices at depth 3 each played on at depth 3 to the
first 32768 or the end, 8 times on shared streams (9,600 continuations).

| Roots | n | Median margin at depth 3 | First choice makes the 32768 | Second | Difference, points | Rewards to there |
|---|---:|---:|---:|---:|---:|---:|
| Last quarter before the full chain | 300 | 145 | 67.1% | 60.6% | +6.46 ± 1.39 | +5,185 ± 1,061 |
| Full chain | 300 | 1,137 | 76.5% | 67.5% | +9.00 ± 1.49 | +6,205 ± 1,011 |
| Neither move leaves a 512 | 294 | 189 | 69.6% | 62.7% | +6.93 ± 1.41 | +5,248 ± 1,015 |
| Both leave a 512 | 305 | 841 | 73.9% | 65.3% | +8.52 ± 1.47 | +6,145 ± 1,059 |

- The search's first choice is worth 7.7 ± 1.0 points of making the 32768 over its second, three times the greedy
  network's lead, and as much on mirrors (+6.93 ± 1.41) as on boards with a 512 (+8.52 ± 1.47): difference 1.6 ± 2.0.
  One root of 600 had a 512 move against a move leaving none.
- Calibration under the deployed policy is the follow-up of Stream A's: value less the score that followed +46,422 ±
  2,793 on full-chain boards with no 512 and −7,467 ± 2,784 with one. Depth 3 collects 238,000 from a full-chain board
  where the training policy collects 124,000, so the same values that are 158,000 too high for the policy that trained
  them are 46,000 too high for the policy that uses them.

### E1.3 How widespread

- **Other laps of Split512.** Laps 2 and 3 share 66 to 70% of their reads and their errors on the shared weights do not
  oppose (17.9% against 21.1% agreeing; correlation −0.02). Lap 3's values are 98,514 ± 1,132 too high for the training
  policy.
- **Other tile milestones.** Below 16384 nothing is halved, so no two milestones share a reading; the value is within
  15,000 of the rewards collected at every stage of lap 1.
- **The main network** (`logs/e1-main.log`; its own greedy games, 1,000, seeds 520,000 on, score 419,919 ± 4,397). It
  halves above the largest gap, so lap 2 collides more: 76.1% of its lap 2 afterstates read a board lap 1 also reads and
  98.1% of lap 2's tuple reads are on weights lap 1 visits 20 times or more. Value less rewards: +21,174 ± 4,186 and
  +27,025 ± 4,035 with an 8192 in lap 1; +140,725 ± 3,568, +159,072 ± 3,995, +143,759 ± 3,536 and +140,371 ± 3,821 in
  lap 2's four cells; +106,559 ± 1,623 in lap 3. On boards read in both laps: lap 1 collects 289,960 and lap 2 167,679.
  Errors on shared weights: opposed 17.7%, agreeing 27.1%, correlation with the noise removed −0.69. The same conflict in
  level, a weaker one weight by weight. The deployed player does not use the main network after the first 16384.
- **Earlier checkpoints of Split512** (`logs/baselines.log`, 1,000 games each): lap 2's value less rewards is +146,721 ±
  3,711 at 3.3M games, +147,698 ± 3,583 at 4.6M and +146,094 ± 3,586 at 6.6M. Training does not move it.
- **After the 32768, as deployed.** The reference player searches a board with a 32768 halved above its largest gap, so
  every read after the 32768 is of lap 2's entries: by construction it shares all of them. What that costs was measured
  on 11 December (the 16384 boards of a game after its 32768 convert as lap 2's do: 57.9% and 56.7%) and is not
  remeasured here.

### E1 in one paragraph

The alias is real, large and everywhere in lap 2: a third of lap 2's boards and five sixths of its reads are lap 1's,
and the two laps' true values on one representation differ by 117,000 to 148,000, with a board-specific part of 13,000
to 28,000. What it does to play is not found: the network's first choice beats its second in every class, the 512
boundary carries no bias in the choice, the shared entries' pull does not predict a worse first move (+549 ± 384), and
at depth 3 the search ranks mirrors as well as it ranks boards with a 512. The value conflict supports E-LAP; the ranking
measurements do not.

## E2. A permanent lap context

**The design (`NTUPLE_LAP_TILE=16384`, `deep_2048/agents/ntuple/network.py`).** A second copy of the eight tuple tables,
read by every afterstate whose own largest tile is 16384 or more; afterstates below it read the first copy. The small
tables are not copied: every lap reads the same ones. `experiments/stream-e/add_lap.py` makes the second copy from the
first, so every board starts at exactly the value it had. Nothing is reset or initialised optimistically.

- **Parameters.** 288,832,981 weights become 423,050,709: 134,217,728 more (8 × 16⁶), all tuple weights. The second
  copy starts at weight 288,832,981; the small tables stay at 134,217,728.
- **The compact alternative**, a shared value plus a lap-specific correction, was not built. A lap constant cannot
  change a ranking between two afterstates of one lap. A correction with spatial content needs tables of its own, and
  the earlier corrections of that kind on this family (a constant and four 5-tuples from the first 16384: −93,200; a
  correction read from the first 16384: −116,431; read only in the last stretch: +9,956 ± 4,202) say the gain, if any,
  is in a window the full copy also covers. One architecture was to be trained, and the copy is the one that separates
  the updates the addendum asks about.

**When the context changes.** The lap is that of the board the tuples are asked to read (the evaluator's input
afterstate), not of the board the move was made from, and not of the root.

| Reading | Evaluator's input board | Its largest tile | Tables read |
|---|---|---|---|
| Training, lap 1 | The real afterstate | Below 16384 | First copy, the board as it is |
| Training, the move that makes the first 16384 | The real afterstate holding the new 16384 | 16384 | **Second copy**, halved. The moves it is compared with read the first copy; the board before learns towards it |
| Training, lap 2, with or without a 512 | The real afterstate | 16384 | Second copy, halved; a real 512 as its own symbol |
| Training, the move that makes the first 32768, and lap 3 | The real afterstate | 32768 | Second copy, halved, the 32768 as the symbol above the 16384's (as before the change) |
| Reference player before the first 16384 | — | — | Split512 is not read: the main network plays |
| Reference player, lap 2, root and every afterstate of its search | The real afterstate | 16384 or more | Second copy |
| Reference player, an afterstate at the horizon holding a new 32768 (BOUNDARY) | That afterstate halved above its own largest gap | 16384, or 32768 with no gap | Second copy |
| Reference player after the 32768 | The root halved above its largest gap, and its afterstates | 16384, or 32768 with no gap | Second copy |

- The second copy holds exactly the entries read halved, and the first exactly those read as they are: with the lap
  tile at the halving tile, "which copy" and "which reading" are one test. No board reads the first copy halved, which
  the existing second stage (`NTUPLE_STAGE_TILE`, chosen by the board the move was made from) does for the move that
  makes the 16384.
- The context does not depend on a 512: a lap 2 board with none reads the second copy.
- The reference player reads only the second copy and the small tables from Split512. The first copy matters to it
  only through training: it plays lap 1 of the training games and sets the boards lap 2 starts from.
- Lap 3 stays with lap 2 in the second copy, as it is in the network now; E1.3 found no conflict between them.

**Parity (`logs/parity.log`, `tests/test_lap_table.py`).** The reference Split512 against its copy with the second
tables, on genuine boards:

| Boards | n | Values that differ |
|---|---:|---:|
| Afterstates of lap 1, 2 and 3 as training reads them | 315,973, 226,894 and 57,133 | 0 |
| Boards where the chosen move makes the first 16384: every move's value, greedy and at depth 3 | 352 | 0 |
| Boards where the chosen move makes the first 32768: the same | 149 | 0 |
| Full-chain boards without and with a 512, and lap 3: every move's value at depth 3 | 2,000 each | 0 |
| The reference player's own boards at depth 3 (BOUNDARY, halved root): the 16384 stage's first three quarters, its last quarter, the full chain, after the 32768 | 1,000 each | 0 |

- One update of a lap 2 afterstate changes 64 weights of the second copy, 7 of the small tables and none of the first
  copy; one of a lap 1 afterstate 64 of the first, 7 small and none of the second.
- Seven unit tests cover the layout, which copy each kind of board reads, the lap being the evaluated board's own, value
  parity after copying and updates staying in their copy. The other 55 network and stage tests pass unchanged.
- Greedy play is as fast with the second copy as without (494,000 to 558,000 moves a second on one thread without,
  518,000 to 529,000 with).

**Memory.** One more float32 copy is 0.54 GB and its two float64 coherence sums 2.15 GB, in theory 8.46 GB for the
trainer (1.69 GB of weights, 6.77 GB of sums) against 5.78 GB. Measured in E5: peak resident memory 5.19 and 5.36 GB for the lap arm's trainer against 4.29 GB for the control's, so the
sums are far from fully resident in either; the lap arm's checkpoint with its sums is 5.08 GB on disk against 3.47 GB.

## E3. Whole-board geometry

**Features (`geometry.py`).** 48 numbers a board, in four families; a large tile is a 512 or more and a working cell is
empty or holds less. Each is a count, a size or a distance, so a board's eight symmetries give the same numbers (checked
on 20,000 afterstates: largest difference 0), each is cheap, defined on every real or halved board, and none carries a
tuned weight.

| Family | Features |
|---|---|
| Occupancy (10) | Large cells, working cells, empty cells, the largest 4-connected working region, the number of working regions, working cells outside the largest, the number of large regions, the largest tile in a corner, large tiles on the edge, empty cells beside a large tile |
| Merges (9) | Adjacent equal pairs (all, small, large), equal pairs in line across empty cells, equal pairs in line with tiles between, sizes held twice or more (all, large), legal moves, working regions holding an adjacent equal pair |
| Chain (9) | Links of the chain adjacent from the top, sizes present from the top down to 512, the largest missing size (and counted from the top), the distance from the largest tile to the next size and from that to the one after, the large tiles' bounding box less their number, monotone rows and columns, roughness between neighbours |
| Inventory (20) | Tiles of each size (15), small-tile mass, the share of the lap done, and working cells, largest working region and empty cells each times that share |

On the training policy's boards the working area is never cut in two (one working region on all 20,000), so the
fragmentation features carry nothing here.

**E3.3 Do they explain what the value misses?** (`logs/e3.log`). 216,161 afterstates from the first 8192 on, from 1,953
source games. Ridge regression (strength 10; each feature as itself and, with 17 levels or fewer, one indicator a level),
fitted on four fifths of the source games and scored on the rest, five ways round. The control is the value, the cell of
the game (lap, 512, full chain), empty cells, small-tile mass, share of the lap done, largest missing size and tile sum.
Share of the control's held-out squared error removed by adding a family, ± over source games:

| Target, afterstates | n | Control alone removes | Occupancy | Merges | Chain | Inventory | All four |
|---|---:|---:|---:|---:|---:|---:|---:|
| To the end of the lap, all | 216,161 | 16.59 ± 1.26% | +0.02 ± 0.01% | −0.02 ± 0.01% | +0.10 ± 0.05% | +0.06 ± 0.02% | +0.12 ± 0.05% |
| To the end of the lap, lap 1 with an 8192 | 74,141 | 0.60 ± 0.15% | −0.09 ± 0.06% | −0.00 ± 0.03% | +0.04 ± 0.12% | −0.04 ± 0.02% | −0.12 ± 0.14% |
| To the end of the lap, lap 2 | 113,441 | 0.89 ± 0.12% | +0.01 ± 0.02% | −0.05 ± 0.01% | +0.04 ± 0.03% | −0.02 ± 0.02% | −0.04 ± 0.04% |
| To the end of the lap, lap 2 full chain | 4,554 | 2.64 ± 0.45% | −0.58 ± 0.15% | −0.49 ± 0.17% | −0.94 ± 0.37% | −0.48 ± 0.27% | −2.47 ± 0.57% |
| Lap 3 | 28,579 | 20.54 ± 1.30% | +0.21 ± 0.16% | −0.14 ± 0.06% | +0.10 ± 0.07% | +1.14 ± 0.21% | +1.14 ± 0.29% |
| To the end of the game, all | 216,161 | 14.30 ± 0.89% | +0.01 ± 0.01% | −0.01 ± 0.01% | +0.07 ± 0.04% | +0.02 ± 0.01% | +0.07 ± 0.04% |
| To the end of the game, lap 2 | 113,441 | 2.63 ± 0.24% | +0.02 ± 0.02% | −0.04 ± 0.01% | +0.05 ± 0.03% | −0.02 ± 0.02% | −0.03 ± 0.04% |

The lap target is the rewards to the end of the lap, plus the value there if the lap is completed, less the value; the
game target the rewards to the end of the game less the value. The lap and progress (the control) explain a sixth of
what the value misses, which is E1's calibration. Past that the features add 0.1% over all boards and nothing inside
lap 1 or lap 2; in lap 3 the tile counts add 1.1%.

**E3.4 Do they separate competing moves?** The 7,211 pairs of moves of E1's ranking test; first less second. The control
is the margin in value, its signed logarithm, the difference in reward and the kind of root; the features enter as the
difference between the two afterstates.

| Target, roots | n | Control alone removes | Occupancy | Merges | Chain | Inventory | All four |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rewards to the end of the game, all | 7,211 | 33.46 ± 1.54% | +2.87 ± 0.89% | −0.04 ± 0.37% | +2.22 ± 0.75% | +0.38 ± 0.42% | +2.18 ± 1.15% |
| Rewards to the end of the game, lap 2 | 5,211 | 35.25 ± 1.79% | +2.28 ± 0.99% | −0.50 ± 0.44% | +2.71 ± 0.90% | +0.37 ± 0.48% | +1.23 ± 1.30% |
| Rewards to the end of the lap, all | 7,211 | 41.85 ± 1.54% | +3.01 ± 1.14% | −0.23 ± 0.42% | +4.87 ± 1.23% | −0.19 ± 0.25% | +4.73 ± 1.72% |
| Making the next largest tile, all | 7,211 | 27.27 ± 1.63% | +1.49 ± 0.86% | −0.32 ± 0.31% | +5.30 ± 0.97% | +1.88 ± 0.61% | +4.65 ± 1.26% |
| Making the next largest tile, lap 2 | 5,211 | 21.93 ± 1.66% | +0.08 ± 0.79% | −1.01 ± 0.35% | +4.48 ± 0.97% | +1.63 ± 0.62% | +2.12 ± 1.18% |

- The chain family adds 2 to 5% of the squared error the margin leaves, and occupancy up to 3%; merges and inventory
  add nothing consistent.
- **It is information about how much, not about which.** Taking the second move wherever the held-out model predicts it
  the better (2,849 of the 7,211 roots) loses 741 ± 580 a root with the features and 178 ± 560 with the control alone.
  The features tell when the first move's lead is larger than its margin says; they do not find roots where the
  network's choice is wrong.

**E3.5 Selection.** No global-feature architecture is selected and none is trained. The features do not predict the
value's errors on held-out games beyond the lap and progress, and what they add on competing moves does not turn into a
better choice. E-GLOBAL is closed for these four families, on the greedy policy's boards and with a linear model; that
is its limit, not a proof that no whole-board feature could help.

## E4. Which experiment

**Candidate L, the lap copy.** By the assignment's own conditions:

| Condition | Met? | Evidence |
|---|---|---|
| Conflicts are widespread | Yes | 35.8% of lap 2's boards and 82.6% of its tuple reads are lap 1's; opposed errors on the shared tuple entries, correlation −0.84 |
| Continuation estimates support stage-specific predictions | Yes for values | 117,000 to 148,000 between a board and its mirror, with a board-specific part of 13,000 to 28,000 |
| | Not for rankings | No bias at the 512 boundary; pull +549 ± 384; depth 3 ranks mirrors as well as boards with a 512 |
| Exact initial parity | Yes | 0 differences on every reading (E2) |
| Feasible in memory and time | Yes | Peak resident 5.4 GB of 16; +1M games for two arms inside the budget |

- Candidate G is not trained: E3 found nothing for it to learn that changes a choice.
- **What speaks against L, said before it ran.** Every earlier split of this family into per-stage copies lost (six
  runs, −11,546 to −62,463 greedy and −18,521 ± 8,044 at depth 3 among them), on networks halved above the gap, most from
  finished networks at low rates. None was a split-rule network with its small tables shared, started from a checkpoint
  before the first rate reduction with a matched control. E1 gives no ranking error for the copy to remove; what it can
  offer is values of lap 2's own, which the search uses for more than rankings among siblings (deaths at 0, rewards
  against values). The run is a test of that with the control beside it, not an expected gain.
- **Stopping rule, set before the run.** Both arms to +100,000 and +300,000 games. Stop L there if it is behind the
  control on chain, chain512 and greedy play together; otherwise on to +500,000 and +1,000,000.

## E5. The training experiment

**What ran (`train.sh`, `logs/train.log`).** Both arms start from Split512's 3.3M checkpoint (`stall_3300000.npz`,
before its first rate reduction) and replay the original run's second phase: TC rate 0.02, the coherence sums reset (as
the original run reset them at 3.3M), ordinary TD(0), a fifth of the games started late from an 8192, 8 threads. No
all-afterstate learning and no projected update.

- **Lap.** `add_lap.py` copies the tuple tables into the second copy (parity as in E2); the sums start at zero in every
  table, as the control's do; the small tables are untouched.
- **Control.** The same checkpoint without the copy: a fresh, matched replay of the original lineage, not its
  historical checkpoints. It retraces the original run closely (below), which is what makes it a control.
- 400,000 training games in all, 300,000 for the lap arm and 100,000 for the control. None enters any adopted network.

**Training means** (each run's own `training_history.csv`; the original lineage's is historical, on other hardware
settings but the same recipe):

| Games | Original lineage: score, 16384, 32768 | Control | Lap |
|---|---:|---:|---:|
| 3.30 to 3.35M | 358,112, 78.4%, 23.9% | 360,480, 78.7%, 24.7% | 298,821, 73.7%, 4.5% |
| 3.35 to 3.40M | 389,790, 84.0%, 30.6% | 390,560, 84.1%, 30.8% | 285,034, 76.3%, 0.3% |
| 3.40 to 3.45M | 396,914, 85.1%, 32.1% | | 275,483, 72.6%, 0.2% |
| 3.45 to 3.50M | 400,460, 85.2%, 33.4% | | 260,587, 61.3%, 0.0% |
| 3.50 to 3.55M | 406,250, 86.2%, 34.3% | | 247,616, 51.1%, 0.0% |
| 3.55 to 3.60M | 408,045, 86.5%, 34.6% | | 246,005, 49.9%, 0.0% |

Resetting the sums costs both arms at first (the original run's log has 419,000 at 3.3M). The control and the
original climb back together; the lap arm stops making the 32768 within 50,000 games and then loses the 16384 as well.

**Checkpoints.** Greedy play is 4,000 games on seeds 600,000 on (`monitor.py`): the checkpoint alone as it trains, and
as the second network of the reference player at depth 1. Chain and chain512 are the last-stretch boards at depth 3
(`screen.py`); they share source games, so they are two views of one sample, not two confirmations.

| Checkpoint | Alone, greedy | 16384, 32768 | In the reference player, greedy | chain (3,303 boards) | chain512 (3,129) |
|---|---:|---:|---:|---:|---:|
| Reference (6.6M) | 421,392 ± 2,325 | 88.2%, 35.9% | 477,660 ± 3,095 | 71.4% ± 0.8 | 75.3% ± 0.8 |
| Original lineage, 3.3M (the start) | 412,791 ± 2,435 | 86.6%, 36.7% | 452,728 ± 2,948 | 68.8% ± 0.8 | 73.7% ± 0.8 |
| Original lineage, 4.6M (+1.3M) | 419,819 ± 2,338 | 88.4%, 36.8% | 471,912 ± 3,055 | 71.3% ± 0.8 | 74.2% ± 0.8 |
| **Control, +100,000** | 396,198 ± 2,432 | 84.5%, 32.6% | 436,025 ± 2,785 | 67.5% ± 0.8 | 74.4% ± 0.8 |
| **Lap, +100,000** | 283,867 ± 1,328 | 76.8%, 0.4% | 307,162 ± 1,075 | 0.5% ± 0.1 | 57.9% ± 0.9 |
| **Lap, +300,000** | 244,222 ± 1,273 | 50.7%, 0.0% | 299,616 ± 987 | 0.5% ± 0.1 | 47.4% ± 0.9 |

| Paired, same seeds or boards | Alone, greedy | In the reference player, greedy | chain, points | chain512, points |
|---|---:|---:|---:|---:|
| Lap less control, +100,000 | −112,330 ± 2,778 | **−128,863 ± 2,515** | **−66.94 ± 0.82** | **−16.55 ± 1.11** |
| Lap +300,000 less the reference | −177,171 ± 2,668 | −178,044 ± 2,769 | −70.91 ± 0.80 | −27.96 ± 1.13 |
| Control +100,000 less the 3.3M start | −16,593 ± 3,410 | −16,704 ± 3,365 | −1.30 ± 1.09 | +0.70 ± 1.04 |
| Lap +300,000 less lap +100,000 | −39,646 ± 1,850 | −7,545 ± 822 | −0.06 ± 0.11 | −10.51 ± 1.19 |
| Original 4.6M less the 3.3M start | +7,028 ± 3,382 | +19,184 ± 3,514 | +2.51 ± 1.07 | +0.51 ± 1.04 |
| Original 4.6M less the reference | −1,573 ± 3,325 | −5,748 ± 3,591 | −0.09 ± 1.05 | −1.09 ± 1.03 |

- **The lap arm fails every criterion at the first checkpoint and is worse at the second.** It was run on to +300,000
  only to see whether the fall was a transient; it was not, within 300,000 games. The control was not run past +100,000:
  the lap arm is 67 points behind it there, and the original lineage's history stands in for it after that.
- No promotion signal anywhere, so nothing went to independent arrivals for confirmation beyond E6's closing screens.

**Why it fails** (`monitor.py` in `logs/train.log`, `logs/e5_boundary-3600000.log`, `logs/steps.log`).

| | Original 3.3M | Control +100,000 | Lap +100,000 | Lap +300,000 |
|---|---:|---:|---:|---:|
| Value of fixed lap 2 boards (56,724 afterstates of the reference's games), first fifth of the lap | 348,114 | 337,249 | 261,775 | 186,799 |
| … middle fifth | 313,931 | 300,321 | 196,061 | 132,437 |
| … last fifth | 281,858 | 273,852 | 60,935 | 11,388 |
| Fall in value from the first fifth to the last | 66,256 | 63,397 | 200,840 | 175,411 |
| Lap 2 afterstates without a 512 (its own games): value less their mirror's | 0 | 0 | −106,881 (sd 32,246) | −121,875 (sd 19,198) |
| Lap 2, its own games: value less rewards collected | +150,971 ± 1,841 | +148,961 ± 1,812 | +154,399 ± 704 | +91,945 ± 759 |
| Lap 1, its own games: value less rewards collected | +23,367 ± 2,379 | +29,935 ± 2,373 | +160,539 ± 1,238 | +153,864 ± 1,247 |
| Boards where the reference's move makes the first 16384 (352): takes a move that makes it | 99.4% | 99.4% | 73.0% | 51.1% |
| … that move's value less the best other's | +79,768 ± 1,100 | +79,170 ± 1,107 | +8,894 ± 862 | +468 ± 783 |
| Lap 2 boards holding no 512 where a move makes one (525): takes it | 91.8% | 90.5% | 71.6% | 60.8% |
| Mean TD error an update, lap 2; mean absolute | −9.10; 377 | −10.41; 450 | −31.95; 853 | −22.92; 714 |
| Weights lap 2 reads in the tuple tables (4,000 games) | | 4,111,516 (shared) | 6,562,628 (second copy) | 5,513,221 |

- **The second copy's values fall, as they should, but not together.** Freed from lap 1, lap 2's entries move towards
  what lap 2 really collects. TD(0) moves them from the end of the game backwards: after 100,000 games a board in the
  last fifth of the lap has lost 213,000 and one in the first fifth 75,000. The drop in value across the lap goes from
  63,000 to 201,000 while the rewards for crossing it have not changed.
- **So progress reads as a loss, and play stops making it.** The network no longer completes the chain (0.5% of
  full-chain boards without a 512 make the 32768, at depth 3), returns fall, and the values follow them down: by +300,000
  the last fifth of the lap is valued at 11,388.
- **A new discontinuity at the first 16384**, the thing E2's semantics were meant to avoid and parity could not test:
  the move that makes the 16384 is read from the second copy and its rivals from the first. With the second copy
  107,000 to 122,000 below the mirrors, that move's lead goes from +79,000 to +8,894 and then +468, and the network
  declines it on 27% and then 49% of the boards where every other checkpoint takes it. Lap 1 then fails too: the 16384
  in 50.7% of its own games against 86.6%.
- **The conflict itself does go away, and that is all that goes right.** The mirror gap is exactly what separation was
  for (0 by construction before, −107,000 after), and lap 2's value less rewards falls from +151,000 to +92,000. It
  falls because the returns collapsed with the values, not because the values found the old returns.
- **Step sizes** at the last checkpoints: coherence weighted by the size of the errors is 0.050 in the second copy
  against 0.028 in the first and 0.026 in the control's tables, so the second copy is still taking steps twice the
  size, its errors still mostly of one sign. Mean coherence over weights is alike (0.45 to 0.48).
- **Memory and speed.** Peak resident memory of the trainer: 5.19 and 5.36 GB for the lap arm's two sessions, 4.29 GB
  for the control (the trainer's own figure and `/usr/bin/time -l` agree). Training: 1.05M moves a second for the lap
  arm against 0.97M for the control, 8 threads; the lap arm's games a second are higher only because its games are
  shorter. Its checkpoint with sums is 5.08 GB against 3.47 GB. Disk free went from 73 to 59 GiB.

**What this does and does not show.** It shows that copying the tuple tables by lap from a trained network and training
on by TD(0) at this rate destroys the late game within 100,000 games and does not recover in 300,000, on a split-rule
network with a matched control: the seventh loss for a per-stage copy on this family and the largest. It does not show
that lap-specific values are useless: the failure is in getting from the shared values to the separate ones (an uneven
fall and a boundary that opens between the copies), and no checkpoint here ever held a settled second copy. One run, one
seed, one rate. No second run was made, as instructed.

## E6. Closing

No candidate is promoted. For the record, both arms at +100,000 games in the reference player at depth 3 on the
benchmarks that share no source game with chain and chain512 (`logs/e6.log`):

| Depth 3 in the reference player | Reference | Control, +100,000 | Lap, +100,000 | Lap less control, paired |
|---|---:|---:|---:|---:|
| quarter (3,585 boards): makes the 32768 | 64.5% | 61.9% ± 0.8 | 2.6% ± 0.3 | **−59.27 ± 0.86 points** |
| … against the reference, paired | | −2.62 ± 1.12 points | −61.90 ± 0.85 points | |
| quarter: rewards to the 32768 or the end | 76,855 | 75,048 ± 575 | 14,945 ± 277 | −60,103 ± 640 |
| … against the reference, paired | | −1,807 ± 794 | −61,910 ± 631 | |
| post-32768 (2,313 boards): points added | 262,827 | not run | 126,721 ± 837 | |
| … against the reference, paired | | | −136,106 ± 1,962 | |
| Whole games (300, seeds 0 to 299) | 559,793 | 536,441 ± 10,694 | 336,030 ± 3,567 | **−200,411 ± 10,443** |
| … against the reference, paired | | −23,351 ± 13,450 | −223,762 ± 10,830 | |

- Quarter, post-32768 and the whole games come from the same seeds (0 on), so they are three views of one set of games,
  independent of chain and chain512 (seeds 300,000 on) and not of each other.
- **The lap arm loses everywhere it is read**, including after the 32768, where the board is read halved above its
  gap and the second copy is still the one in use.
- **The control is a little behind the reference**, as a network 3.2M games younger and 100,000 games past a reset of
  its sums should be: −2.62 ± 1.12 points on quarter, −23,351 ± 13,450 over 300 whole games. 300 games show a collapse;
  they do not rank healthy candidates.
- The control's post-32768 screen was not run: 18 minutes that could decide nothing.
- Inference speed was measured in greedy play only (E2: no difference). The screens' times here differ because the lap
  arm's games are shorter, not because its reads are faster.
- Ancestry: nothing adopted, so the reference player's stays at 11.4M games. Experimental training in Stream E: 400,000
  games (300,000 lap, 100,000 control), 78 minutes of wall-clock and 9.3 CPU-hours, kept in
  `checkpoints/ntuple/stream-e-lap-from3.3M/` (`start.npz`, `games_3400000.npz`, `games_3600000.npz`, `latest.npz` with
  its sums) and `checkpoints/ntuple/stream-e-control-from3.3M/` (`games_3400000.npz`, `latest.npz`).
- The reference player, its two checkpoints and the champion are as they were. Nothing was merged.
