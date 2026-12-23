# Stream J: systematic n-tuple architecture optimisation

Final status at 15:27 GMT on 16 December 2026, 23 hours 33 minutes into a 24-hour budget; every run has finished and nothing is running. The diagnostics (J1, J2), the configurable trainer (J3), five removal arms (J4), all eight factorial cells (J5) and two allocation candidates (J6) are done to 500,000 games, and the leading candidate (P1) to 1M with a whole-game depth-3 comparison. Nothing is promoted and the reference player is unchanged.

Resumed on 19 December 2026 for an architectural exploration phase (section 10): F3 carried on to 1M games, then two new arms, P7 and P8, to 500,000 games. Sections 1 to 9 are as they stood at the end of the first budget; section 10 and the verdict's last part report the new phase, finished at 13:57 on 19 December.

P7's maturity runs followed on request from 21 to 23 December (sections 11 to 13): P7 trained on from 1M through the original Split512 run's four phases, changing phase by that run's own stall rule, and ended at 6.4M at 04:35 on 23 December. The verdict's last part reports them.

Three kinds of statement are kept apart throughout:

- **Measured**: a number read off the existing weights, the boards or a trained arm.
- **Interpretation**: what I take the measurements to mean.
- **Open**: a hypothesis the measurements suggest and do not test.

## Verdict

Every figure below is at 500,000 training games unless it says 1M, on one training seed an arm, against arms of the same age. Nothing is established about maturity.

Diagnostics (measured on the reference weights):

- The 13 tables are what the assignment says they are: 288,832,981 weights, checked in code, in both reference checkpoints and in the original manifests.
- The eight six-cell tables carry the player. The five small-tile tables together supply about 3% of a board's value.
- Among the small-tile tables the outer eight (E8-A) matters most and the 3x3 square nine (N9-C) and the central eight (E8-B) least, at greedy and at depth 3.

Removal arms (section 4):

- N9-C can go: 14.0% fewer weights, level with the control in the reference player and in both conversions; 6,445 ± 3,253 lower in greedy score alone.
- The central eight can go: 5.8% fewer weights, level in conversion and in greedy score alone; 6,167 ± 2,620 lower in the reference player, the size of the yardstick below.
- The outer eight should stay: kept, it is worth 5.07 ± 0.84 points of chain conversion averaged over the central eight's presence.
- Removing both eights is the only removal behind the control on every measure.

Factorial (section 5):

- Reading an added table to 128 instead of 64 is the one effect with the same sign on three measures at 300,000 and at 500,000 games: +4,469 ± 1,392 of greedy score in the reference player and +2.21 ± 0.60 points of chain conversion over all eight cells.
- That conversion gain comes through eight-cell tables (+4.50 ± 0.84 points) and not nine-cell ones (-0.08 ± 0.82).
- Nine cells raise greedy score alone (+5,566 ± 1,669) and not conversion; to 128 they are 3.44 ± 0.83 points of chain conversion behind eight cells with six times the table's weights.
- Geometry is second-order: the staircase is 3.71 ± 0.85 points of chain conversion behind geometry A when read to 64 and level with it to 128. The coverage measure ranked the staircase first.
- The best single cell on balance is F3 (R1 plus geometry A's eight to 128): 60.0% chain conversion and 340,578 alone against the control's 58.1% and 336,720, with 8.2% fewer weights. Each of its gaps to the control is inside the yardstick.

How much to trust a difference:

- Two trainings of the same architecture and seed differ by up to 5,600 of greedy score in the reference player and about 1 point of conversion (section 4). Several effects here change sign between 300,000 and 500,000 games. A single arm's lead of that size is not evidence; an effect that keeps its sign across ages or repeats in separately trained arms is.
- Coverage is a screen. It predicted the tile limit's direction and the redundancy of N9-C and the central eight, and mis-ranked the shapes.

Allocation candidates (section 6):

- P1 (N9-C replaced by both eights to 128, 2.4% fewer weights than the control) is ahead of the control on all four measures: +9,502 ± 3,288 of greedy score alone, +6,945 ± 2,782 in the reference player, +1.21 ± 1.16 and +0.54 ± 1.11 points of conversion. It has the highest greedy score in the reference player of any arm (391,741) and the joint highest alone (346,222). The two greedy leads are beyond the yardstick's; the conversion leads are not.
- The second eight to 128 adds greedy score (about 4,000 to 8,000 over F3 or F4) and no conversion beyond the first's.

- P3 (N9-C removed and the central eight replaced by geometry A's eight to 128, 14.0% fewer weights) does not preserve the control's strength: level in greedy score alone (+12 ± 3,314), in the reference player (-42 ± 2,700) and in chain512 conversion (+0.93 ± 1.11 points), and 4.63 ± 1.18 points behind in chain conversion. Against F3, which differs only in keeping the central eight, it is 6.54 ± 1.20 points behind.
- So the central eight is not free to remove once N9-C is gone, though each was free to remove alone.

R5, both removed and nothing added (section 4):

- R5 (19.8% fewer weights) is behind the control by 7.21 ± 1.18 points of chain conversion and 11,981 ± 3,250 of greedy score alone. The two removals alone cost 1.03 and -0.30 points; together they cost 6.48 ± 1.64 points more than their sum. The removals interact.
- P3's replacement eight is worth +11,993 ± 3,259 of greedy score alone and +2.57 ± 1.20 points of chain conversion over R5, the same as it was worth over R1 in F3 (+10,303 ± 3,254, +2.94 ± 1.16). It recovers the greedy score and under half of the chain conversion the double removal loses.

P1 at 1M games (section 6):

- Against the control at 1M: +18,522 ± 3,390 of greedy score alone (397,907 against 379,385), +6,512 ± 3,210 in the reference player, +0.70 ± 1.12 and -0.83 ± 1.06 points of conversion. The lead in greedy score alone doubled from 500,000 games and is thirteen times the yardstick at that age; conversion stayed level.
- Whole games at depth 3 in the reference player, 700 on the same seeds, do not show that lead: P1 at 1M scores 509,163 ± 7,051 against the control's 523,522 ± 7,268, a paired difference of -14,359 ± 9,384 (1.5 standard errors against P1), and reaches a 32768 in 46.6% of games against 49.4% (-2.86 ± 2.64 points).
- So P1 is the better greedy player and is not shown to be a better second network at depth 3. It deserves a longer run and a second seed as a candidate, not as a replacement: on the measure the reference player is judged by, it is level at best.

Exploration phase, 19 December (section 10):

- F3 at 1M is level with the control on every measure (greedy alone +2,289 ± 3,401, in the reference player −4,252 ± 3,138, chain conversion +0.06 ± 1.13 points), with 8.2% fewer weights. Its chain lead at 500,000 games did not last.
- P7 (R5's tables plus A8 and B8 to 128: N9-C and the central eight out, 8.2% fewer weights than the control) is the strongest arm at 500,000 games in the reference player: +11,170 ± 2,784 against the control, +8,418 ± 2,785 against F3 at the same weights, +4,225 ± 2,791 against P1 with 6% fewer weights. Its chain conversion is level with the control (+0.70 ± 1.18 points). The staircase eight to 128 recovers all of R5's chain loss (+7.90 ± 1.15 points over R5).
- P8 (P7 plus a third eight to 128, chosen by coverage) is level with P1 at the same weights and adds nothing to P7. Coverage mis-ranked the shape again.
- P7 at 1M (run on request): the best greedy player in the reference player of any arm (433,011, +9,470 ± 3,215 over the control), and level with the control in 700 whole games at depth 3 (517,174 against 523,522, −6,348 ± 9,117; 32768s −0.43 ± 2.65 points). It ties the control at depth 3 with 8.2% fewer weights; it does not beat it.

P7's maturity, 21 to 23 December (sections 11 to 13), against the original Split512 run (the same recipe and seed, the 13 tables):

- P7 ends level with the original. Its final network (6.4M, ended by the stall rule) less the reference player's second network (the original at 6.6M) in 2,000 whole games at depth 3: −4,113 ± 5,447 (560,376 against 564,489; a 32768 in 57.9% against 58.9%). Greedy on the same seeds −655 ± 5,071, search uplift −3,458 ± 7,456. It does this with 8.2% fewer weights and 200,000 fewer games.
- It never beat the original at depth 3 at any age (500,000 to 6.4M). Its greedy lead in the reference player was real at 3.3M (+8,549 ± 3,537), lost in phase 2, regained in phase 3 (+3,757 ± 3,637 at the phase-3 ends) and within the noise at the end (−1,197 ± 3,675).
- P7 is not a tangible improvement on the reference player. Nothing is promoted or merged; a second seed was not run.

## The eleven questions

| # | Question | Answer | Basis |
|---|---|---|---|
| 1 | Which existing tables are distinctive? | All eight six-cell tables, then E8-A, N9-A and N9-B. E8-B and N9-C are the least distinctive | Measured on the present weights (section 1.3 to 1.5) |
| 2 | Are the eight-cell tables redundant? | E8-A is not: it is read where the nines are not, and an arm trained without it converts 6 points fewer chain boards at 500,000 games. E8-B nearly is: it covers little that is its own, is unread in the final chain, and an arm trained without it matches the control's conversion at 500,000 games (+0.30 ± 1.18 points) while scoring 6,167 ± 2,620 lower in the reference player, the yardstick's size. With both removed the arm is behind on every measure (3.36 points of each conversion). Over the four combinations, the outer eight kept is worth +5.07 ± 0.84 points of chain conversion and the central eight -1.71 ± 0.83. E8-B is redundant only while N9-C is present: with N9-C gone, removing it costs 6.18 ± 1.17 points of chain conversion (R5 against R1) | Measured coverage; R2 to R5 trained, one seed each |
| 3 | Are the nine-cell tables redundant? | N9-A and N9-B are not (7.6% and 4.7% of late cell pairs are theirs alone). N9-C nearly is (0.65%), and an arm trained without it matches the control at 500,000 games in the reference player (-136 ± 2,693) and in chain conversion (-1.03 ± 1.16 points); alone it scores 6,445 ± 3,253 lower. N9-C is redundant only while the central eight is present: with that gone, removing N9-C costs 7.51 ± 1.17 points of chain conversion (R5 against R3) | Measured coverage; R1, R3, R5 trained, one seed each |
| 4 | How important is support for the 128 tile? | In the present weights, modest and early: the eight-cell reads that hold a 128 decide 13% of greedy moves below the 8192 and 0.1% in the final chain. In training it is the clearest lever found: an added table read to 128 instead of 64 is worth +2.21 ± 0.60 points of chain conversion and +4,469 ± 1,392 of greedy score in the reference player over all eight cells, and +4.50 ± 0.84 points in the eight-cell tables | Measured; all eight cells trained, one seed a cell (section 5) |
| 5 | Does the best geometry depend on the tile limit? | In coverage, yes between 64 and 128 (rank correlation +0.61 and +0.69), no between 32 and 64 (+0.98 and +0.99). In training, not established: geometry A beats the staircase in chain conversion to 64 (3.71 ± 0.85 points) and not to 128 (0.83 ± 0.82), but the interaction (+1.44 ± 0.59) had the opposite sign at 300,000 games | Measured coverage; all eight cells trained |
| 6 | Does it depend on tuple length? | In coverage, partly: an eight-cell shape's rank and its best nine-cell extension's correlate +0.56 to +0.75. In training, no: the geometry by length interaction is -0.02 ± 0.59 points of chain conversion and clears no threshold on any measure. What does depend on length is the tile limit's worth: +4.50 ± 0.84 points of chain conversion at eight cells, -0.08 ± 0.82 at nine | Measured coverage; all eight cells trained |
| 7 | Which new geometries are complementary? | The staircase family at both lengths, and at 128 the strip with a three-cell second row and a tail (0-1-2-3-4-5-6-9 and its nine-cell extension) | Measured coverage (section 2) |
| 8 | Equivalent strength with fewer weights? | Yes at 500,000 games for one removal at a time: without N9-C (R1, 14.0% fewer) or without the central eight (R3, 5.8% fewer) conversion is level, with small greedy deficits near the yardstick. F3 and F4 (8.2% fewer) are level or ahead on every measure. Not for both removals together: P3 (14.0% fewer, N9-C and the central eight out, an eight to 128 in) loses 4.63 ± 1.18 points of chain conversion, and R4 (both eights out) is behind on everything. R5 (19.8% fewer, both out, nothing in) loses 7.21 ± 1.18 points: the two removals interact, 6.48 ± 1.64 points beyond their sum | R1 to R5, F3, F4, P3 trained, one seed each, 500,000 games |
| 9 | Stronger at similar memory? | In greedy play yes, at depth 3 no. P1 (N9-C replaced by two eights to 128, 2.4% fewer weights) against the control: +18,522 ± 3,390 of greedy score alone and +6,512 ± 3,210 in the reference player at 1M; chain and chain512 conversion level at 500,000 games and at 1M; whole games at depth 3 in the reference player -14,359 ± 9,384 over 700 games. At the control's own count the staircase nine (F6) gains greedy score and loses 4.06 ± 1.19 points of chain conversion. A third more weights (F7, F8) buy no conversion | P1 at 500,000 and 1M; all eight cells at 500,000; one seed |
| 10 | Which architecture deserves maturity training? | No tested architecture has earned the control's place at depth 3. Two deserve a longer run and a second seed beside the control. P1 (the eight six-cell tables, both original eights, N9-A, N9-B and two eights read to 128, 282,033,806 weights): the clear greedy leader, level in depth-3 conversion, not ahead in whole games at depth 3. F3 (one eight to 128, 265,256,590): the best chain conversion at 500,000 games and 8.2% fewer weights, untested past 500,000. Not P3 or R5. If only the present composite's depth-3 strength matters, the evidence so far favours keeping the present architecture, or R1 for 14.0% fewer weights at equal conversion | Interpretation of sections 4 to 6 |
| 11 | Do the learning dynamics suggest a principled learning-rate experiment? | Not one driven by architecture: across 11 to 14 tables the board-level step differs by a few per cent (16% at the extreme) at equal age, against a 30% fall within a run from 500,000 to 1M games. One that is not about architecture: the step after the 32768 is 1.5 to 2 times the step before it in every checkpoint, so holding the board-level step constant across stages is a single-factor test on a fixed architecture. Not run here | Measured on every arm (section 7); interpretation |

## 1. The existing architecture (J1)

### 1.1 The 13 tables

![The 13 tables](figures/existing-tables.png)

| Family | Tables | Cells each | Tiles read | Weights each | Weights |
|---|---:|---:|---|---:|---:|
| Six-cell | 8 | 6 | all, on Split512's board | 16,777,216 | 134,217,728 |
| Eight-cell | 2 | 8 | to 128, else the placement is unread | 16,777,216 | 33,554,432 |
| Nine-cell | 3 | 9 | to 64, else the placement is unread | 40,353,607 | 121,060,821 |
| All | 13 | | | | 288,832,981 |

Measured (`logs/j1-patterns.log`, `logs/j1-reading.log`):

- The cells, limits, sizes and offsets in the code, in the main network's checkpoint, in the mature Split512's checkpoint and in both original manifests agree with the assignment.
- The small-tile tables read the board the evaluator is given, not Split512's renamed board: on 3,000 of 3,000 boards holding a 16384 the indices read cell by cell from the input board equal the network's. Split512's rule only renames tiles of 512 and above, which no small-tile table reads.
- The reference player halves the tiles above the gap once a 32768 is on the board. On 16,000 such boards that changed a cell a small-tile table can read on none.

### 1.2 The boards

399,528 decision boards from five players, up to 8,000 for each player and part of the game, split by source game into a selection half and a confirmation half (`logs/j1-data.log`).

| Player | Games | Boards played | Boards kept |
|---|---:|---:|---:|
| Reference player, greedy | 400 | 6.84M | 83,260 |
| Reference player, depth 3 | 64 | 1.23M | 80,660 |
| Mature Split512 alone, greedy | Stream E's sample | 0.60M | 73,068 |
| Control at 500,000 games, greedy | 300 | 3.79M | 80,920 |
| Control at 1,000,000 games, greedy | 300 | 4.17M | 81,620 |

The game is cut into 11 parts (below 2048; 2048 or 4096; 8192; four quarters of the 16384 stage; the full chain; the chain with a 512; the 20 moves before the 32768; after the 32768), reported as five stages. A stage's figure weights its parts by how many boards of each the games played. The selection and confirmation halves agree on every table below to within a point or two; the tables show the selection half.

### 1.3 How much each table is used

Measured on the reference player's greedy boards (`logs/j1-report.log`).

| Table | Read at all: below 8192 | 8192 | 16384 before the chain | Full chain to the 32768 | After the 32768 | Placements active a board (of 8), 16384 | Mean size of its part of a value, 16384 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Six-cell, each | 100% | 100% | 100% | 100% | 100% | 8.00 | 19,984 to 73,009 |
| E8-A | 100% | 99.9% | 99.9% | 99.3% | 99.7% | 2.29 | 3,896 |
| E8-B | 92.8% | 80.3% | 70.5% | 0.7% | 62.1% | 2.92 | 993 |
| N9-A | 100% | 99.8% | 99.7% | 88.8% | 98.8% | 1.68 | 1,888 |
| N9-B | 99.7% | 97.4% | 95.9% | 53.9% | 92.7% | 1.89 | 1,673 |
| N9-C | 88.9% | 80.1% | 77.8% | 14.0% | 71.9% | 2.68 | 1,249 |

- A board's value at the 16384 stage is about 314,000; the five small-tile tables together are about 9,700 of it in size, 3%.
- A table rarely reads the same weight twice for one board (under 0.5% of reads).
- The reference player almost never reads a weight that training barely touched: 0.00% to 0.03% of reads land on a weight whose summed error sizes are under 10 typical errors.

### 1.4 Redundancy

![Redundancy](figures/redundancy.png)

Measured (`logs/j1-redundancy.log`, `logs/j2-report.log`):

| Table | Late cell pairs only it reads | Late decisions only it can tell apart | Boards where it is the only small-tile table read |
|---|---:|---:|---:|
| E8-A | 3.18% | 2.46% | 3.02% |
| E8-B | 2.04% | 0.01% | 0.03% |
| N9-A | 7.61% | 0.00% | 0.00% |
| N9-B | 4.69% | 0.00% | 0.00% |
| N9-C | 0.65% | 0.03% | 0.04% |

A cell pair is two cells that both hold 128 or less; a table reads the pair when one of its active placements holds both. Late is the plain mean over the four stages from the 8192 on.

- Each placement of E8-A lies inside the same placement of N9-A and of N9-B. Before the chain the nine is read on about three quarters of E8-A's active placements. In the chain with a 512 it is read on 40% (N9-A) and 15% (N9-B).
- Where the nine is not read, the cause is almost always a tile above 64 in the ninth cell (60% and 84% of E8-A's placements in the chain with a 512), not a 128 among the shared eight cells (under 1% there).
- In the chain with a 512 E8-A is the only small-tile table read on 20.9% of boards, and on 29.9% in the 20 moves before the 32768.

Interpretation: the outer eight earns its place by being shorter, not by reading the 128. The nines fail where a large tile sits next to the strip, which is exactly the final chain.

### 1.5 What each table decides

![Sensitivity](figures/sensitivity.png)

Leave-one-table-out on the present weights: the table's reads are dropped from every value and the move chosen again. Measured on about 16,000 greedy boards a stage and, at depth 3 with the inner decisions made again, on 200 to 800 boards a stage. The cost is what the full network thinks the new move loses, averaged over all decisions.

| Left out | Greedy moves changed, 16384 before the chain | Cost a decision | In the full chain: moves changed | Cost | Depth 3, 16384: moves changed | Cost | Depth 3, chain: cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| S6-A | 54.7% | 595 | 35.3% | 891 | 48.5% | 168 | 271 |
| S6-C | 49.1% | 567 | 33.6% | 1,013 | 52.0% | 256 | 1,114 |
| S6-H | 47.3% | 372 | 31.2% | 759 | 45.9% | 158 | 210 |
| Other six-cell, each | 44.5% to 45.8% | 233 to 264 | 27.5% to 28.4% | 347 to 415 | 39.2% to 44.9% | 79 to 94 | 124 to 175 |
| E8-A | 40.2% | 191 | 22.7% | 280 | 41.1% | 62 | 127 |
| E8-B | 27.0% | 70 | 0.1% | 2 | 27.5% | 23 | 0 |
| N9-A | 38.4% | 127 | 16.1% | 96 | 40.3% | 71 | 37 |
| N9-B | 36.8% | 107 | 12.9% | 67 | 35.7% | 47 | 33 |
| N9-C | 30.0% | 71 | 3.6% | 15 | 29.0% | 33 | 6 |
| All five small-tile tables | 43.3% | 279 | 25.3% | 337 | 43.2% | 77 | 72 |
| Eight-cell reads holding a 128 | 8.2% | 18 | 0.1% | 2 | 9.4% | 7 | 0 |

- Depth 3 ranks the small-tile tables as greedy does. N9-C is the lowest nine and E8-B the lowest of all.
- What each table adds to the best move's lead is nearly uncorrelated between small-tile tables (+0.03 to +0.28 before the chain), against +0.36 to +0.44 between six-cell tables.
- The 128: eight-cell reads holding one are 6% (E8-A) and 23% (E8-B) of those tables' reads at the 16384 stage and under 1% in the chain. Leaving just those reads out costs 18 a decision at the 16384 stage, against 208 for leaving both eight-cell tables out.

These are sensitivities of weights that were trained with every table present. A network trained without a table would move what that table knew into the others, so a large sensitivity does not show that removal costs strength, and a small one does not show it is free. The removal arms measure that.

### 1.6 How the tables are being trained

![Learning](figures/learning.png)

Measured on checkpoints that hold their coherence sums (`logs/j1-learning-*.log`). Coherence is the size of a weight's summed errors over the sum of their sizes; the rate times it is the weight's effective learning rate.

| Measure | Six-cell tables | E8-A | E8-B | Nine-cell tables |
|---|---:|---:|---:|---:|
| Weights ever written, control at 1M games | 36% to 43% | 10.6% | 15.0% | 5.4% to 7.3% |
| Mean coherence of the written weights | 0.40 to 0.45 | 0.58 | 0.52 | 0.57 to 0.59 |
| Coherence weighted by error size | 0.020 to 0.022 | 0.013 | 0.019 | 0.018 to 0.021 |
| Reads a board | 8.00 | 2.43 | 3.26 | 1.81 to 2.97 |
| Reads on a weight visited under 10 times in 600 games | 0.9% to 1.3% | 1.2% | 2.8% | 2.0% to 2.2% |

| Board-level update, control at 1M games, rate 0.02 | Below 8192 | 8192 | 16384 | After the 32768 |
|---|---:|---:|---:|---:|
| Sum over a board's weights of multiplicity squared times coherence | 0.758 | 0.653 | 0.672 | 1.229 |
| Share of one update's error that the board's own value moves by | 1.52% | 1.31% | 1.34% | 2.46% |
| Small-tile tables' share of that sum | 18% | 16% | 13% | 10% |
| Share carried to the next board of the game | 26% | 25% | 27% | 33% |
| Mean size of a TD error | 268 | 351 | 442 | 646 |

- The first-order sum matches the trainer's own update: ratio 1.000000 on 2,000 boards (0.999997 to 1.000002).
- The mature Split512 at rate 0.00125 moves a board's value by 0.04% to 0.09% of its error; its mean absolute TD error is 205, 228, 343 and 540 by stage.
- Coherence history exists only for checkpoints saved with their sums. None was made up for weights-only snapshots.

Interpretation: one small-tile table is 2% to 5% of a board's update. Removing or swapping one changes the effective step by that much, so the removal and factorial comparisons at a common per-weight rate are not materially confounded by step size.

Open: the step after the 32768 is nearly double the step before it, with errors more than twice as large. Whether a smaller rate there would help is a learning-rate question this stream was told not to test.

## 2. Every connected shape (J2)

Measured (`logs/j2-shapes.log`, `logs/j2-coverage.log`, `logs/j2-report.log`, `data/j2-rankings.csv`):

- 1,474 orthogonally connected sets of eight cells fall into 195 classes under the board's eight symmetries; 2,032 sets of nine cells into 261. A brute-force count agrees.
- Each of the 456 shapes was scored at largest tiles of 32, 64 and 128 on the same boards, with a 16-bit mask of eligible cells a board and limit. 7,200 activity counts were checked against a cell-by-cell reading; all equal.

![Coverage by stage](figures/coverage-by-stage.png)

![Tile limit](figures/tile-limit.png)

| Finding | Figures |
|---|---|
| The selection half's ranking holds on the confirmation half | rank correlation +0.999 at every size and limit |
| It holds on other players' boards | +0.96 to +0.995 against the mature Split512 alone and the control at 1M |
| A ranking at 32 holds at 64 | +0.99 (eight cells), +0.98 (nine cells) |
| A ranking at 64 does not hold at 128 | +0.61 (eight cells), +0.69 (nine cells); 0 or 1 of the ten leaders shared |
| Length: an eight-cell shape's score against its best nine-cell extension's | +0.56, +0.61, +0.75 at 32, 64, 128 |
| What the best new table adds to the present five | to 64: 1.48% (eight cells), 1.47% (nine); to 128: 4.75% and 4.81% |
| Decisions a new table could tell apart that the five cannot | at most 0.1% for any shape |

- Shapes that hold the board's four centre cells (the square, the staircase and their eight-cell subsets) are active on the same boards to within 0.1 of a point: 89%, 81%, 79%, 14% and 72% by stage at a limit of 64. They differ in which pairs of cells they add, not in how often they are read.
- By family, staircases lead at both lengths at 32 and 64. At 128 the leaders are a strip with a second row of three and a tail (0-1-2-3-4-5-6-9, 4.75%) and its nine-cell extension (0-1-2-3-4-5-6-8-9, 4.81%).

Interpretation: at a limit of 64 the present five tables already read nearly everything a small-tile table can. The room is at 128, where a tile of 128 next to the working region no longer switches a placement off.

### The factorial's two geometries

![Candidates](figures/candidate-tables.png)

Fixed before any factorial arm trained (`logs/j5-select.log`, `choices.sh`). Scores are late cell pairs added to R1's collection (the two eights and the two strip-and-a-cell nines).

| Geometry | Cells | To 64 | To 128 |
|---|---|---:|---:|
| A, nine cells: the 3x3 square (N9-C) | 0-1-2-4-5-6-8-9-10 | 0.65% | 2.99% |
| A, eight cells: the square less cell 8 | 0-1-2-4-5-6-9-10 | 0.66% | 3.51% |
| B, nine cells: the staircase | 0-1-2-5-6-7-9-10-11 | 1.67% | 5.32% |
| B, eight cells: the staircase less cell 2 | 0-1-5-6-7-9-10-11 | 1.76% | 5.28% |

How often a table's patterns recur, measured at the 16384 stage before the chain: of the confirmation half's reads, the share that land on an index the selection half's games also read. A higher share means fewer distinct patterns to learn and less that the table can tell apart.

| Table | Weights | Reads landing on an index seen in the other half | In the full chain |
|---|---:|---:|---:|
| E8-A (to 128) | 16,777,216 | 91.8% | 87.6% |
| N9-A, N9-B (to 64) | 40,353,607 | 83.5%, 84.4% | 62.9%, 59.1% |
| N9-C = A9 to 64 | 40,353,607 | 75.8% | 39.4% |
| A8 to 64, to 128 | 5,764,801, 16,777,216 | 84.6%, 82.3% | 50.9%, 56.6% |
| B8 to 64, to 128 | 5,764,801, 16,777,216 | 76.6%, 74.1% | 37.5%, 45.4% |
| B9 to 64, to 128 | 40,353,607, 134,217,728 | 70.0%, 66.4% | 31.4%, 38.2% |
| A9 to 128 | 134,217,728 | 73.0% | 44.5% |

Interpretation: geometry B sees more varied patterns than geometry A at every size and limit, so it has more to learn and each weight is visited less often. Coverage favours B; sample efficiency favours A. The factorial decides between them.

B was chosen among 1,145 nested pairs as the one closest to the best score in all four cells at once (99.9% of the best on average). The confirmation half picks the same subset of A and the same pair for B.

## 3. The configurable trainer (J3)

- `NTUPLE_SMALL_STRIPS` (`both`, `top`, `middle`, `none`) removes either default eight-cell table independently. Arbitrary eight- and nine-cell shapes with their own tile limits already existed as `NTUPLE_SMALL_SHAPES`; nine-cell tables are removed by leaving them out of that list.
- 12 new tests: the weight count of every architecture in the assignment, reads against an independent reference for each option, update multiplicities, the optimised strip against the same cells declared as a general shape (identical values and identical weights after updates), save and load, and the refusals. The whole suite passes (346).
- Existing checkpoints load, play and save byte for byte as before: the new setting is recorded only when it is not `both`.
- Preflight of all eleven arms: every weight count equals the assignment's, every weight and coherence sum starts at zero, and the only settings that differ from the original run's are the small-tile tables' own.
- Smoke runs (2,000 games, save, resume to 3,000): R2, R3 and R4 pass; R1, F2 and F8 run at the head of the queue.

Inference speed, one thread, each architecture filled with noise so that only its shape is timed (`logs/throughput.log`, run from 14:11 to 14:15 on 16 December with nothing else running; the control, timed first, in the middle and last, gives 1,515, 1,516 and 1,501 decisions a second):

| Architecture | Weights | Tables | Afterstate values a second | Depth-3 decisions a second | Against the control |
|---|---:|---:|---:|---:|---:|
| Control | 288,832,981 | 13 | 2.27M | 1,515 | |
| Control, its two eights declared as general shapes | 288,832,981 | 13 | 2.22M | 1,489 | -2% |
| R1 | 248,479,374 | 12 | 2.58M | 1,585 | +5% |
| R2 | 272,055,765 | 12 | 2.51M | 1,570 | +4% |
| R3 | 272,055,765 | 12 | 2.55M | 1,561 | +3% |
| R4 | 255,278,549 | 11 | 2.72M | 1,631 | +8% |
| R5 | 231,702,158 | 11 | 2.85M | 1,658 | +9% |
| F1, F2 | 254,244,175 | 13 | 2.33M, 2.36M | 1,505, 1,525 | -1%, +1% |
| F3, F4 | 265,256,590 | 13 | 2.29M, 2.32M | 1,511, 1,495 | 0%, -1% |
| F6 | 288,832,981 | 13 | 2.38M | 1,515 | 0% |
| F7, F8 | 382,697,102 | 13 | 2.12M, 2.25M | 1,481, 1,474 | -2%, -3% |
| P1 | 282,033,806 | 14 | 2.03M | 1,435 | -5% |
| P3 | 248,479,374 | 12 | 2.56M | 1,544 | +2% |

- Speed follows the number of tables, not their size: each table removed is worth 3% to 5% of depth-3 decisions a second, and P1's fourteenth table costs 5%. A third more weights (F7, F8) cost 2% to 3%.
- The optimised strip tables are 2% faster than the same cells declared as general shapes.
- An earlier run beside training (`logs/throughput-under-load.log`) is kept and marked not comparable: there the control timed 872 and 1,189.
- Training throughput is in section 9: 0.88M to 1.08M transitions a second for every arm at 500,000 games, with no ordering by architecture that exceeds the run-to-run spread.

## 4. Removal arms (J4)

Each arm trains from zero on the original recipe and is compared with the control (the original 13 tables, Stream F's run) of the same age, on the same 4,000 evaluation seeds and the same benchmark boards. Differences are the arm less the control, ± one standard error over the games or boards. One training seed an arm.

| Arm | Weights | Games | Greedy alone | Greedy in the reference player | Chain conversion, points | Chain512 conversion, points |
|---|---:|---:|---:|---:|---:|---:|
| R2: outer eight removed | 272,055,765 (5.8% fewer) | 100,000 | -4,171 ± 1,906 | -5,988 ± 1,016 | | |
| | | 300,000 | -13,551 ± 2,868 | -5,671 ± 2,129 | -5.72 ± 1.15 | -0.22 ± 1.15 |
| | | 500,000 | -2,998 ± 3,297 | -6,583 ± 2,650 | -6.48 ± 1.18 | -0.51 ± 1.10 |
| R3: central eight removed | 272,055,765 (5.8% fewer) | 100,000 | -405 ± 1,915 | +320 ± 1,034 | | |
| | | 300,000 | -7,526 ± 2,916 | -7,365 ± 2,115 | -1.48 ± 1.16 | -0.58 ± 1.14 |
| | | 500,000 | -1,061 ± 3,294 | -6,167 ± 2,620 | +0.30 ± 1.18 | +0.19 ± 1.09 |
| R4: both eights removed | 255,278,549 (11.6% fewer) | 100,000 | -1,468 ± 1,942 | -4,312 ± 1,002 | | |
| | | 300,000 | -9,623 ± 2,918 | -5,174 ± 2,127 | -3.88 ± 1.17 | -1.28 ± 1.18 |
| | | 500,000 | -7,381 ± 3,277 | -8,299 ± 2,622 | -3.36 ± 1.18 | -3.36 ± 1.12 |
| R1: N9-C removed | 248,479,374 (14.0% fewer) | 100,000 | -1,991 ± 1,945 | -7,593 ± 1,008 | | |
| | | 300,000 | -14,070 ± 2,978 | -5,561 ± 2,123 | +0.70 ± 1.17 | +2.14 ± 1.14 |
| | | 500,000 | -6,445 ± 3,253 | -136 ± 2,693 | -1.03 ± 1.16 | -1.02 ± 1.12 |

The control's own figures at 500,000 games: greedy alone 336,720 ± 2,345, greedy in the reference player 384,796 ± 2,292, chain 58.1% ± 0.9, chain512 66.8% ± 0.8. Conversion is the share of benchmark boards the reference player, with the arm as its second network, carries on to a 32768 at depth 3: the chain boards start at the full chain, the chain512 boards later, with a 512 in place.

Yardstick, measured (`logs/results.log`): the control less the original Split512 run of the same age. The two share architecture, recipe and seed and differ only in how eight unlocked threads interleaved after the first 10,000 games, so this is the least that two trainings of one architecture differ by. It is one pair, not a distribution.

| Games | Greedy alone | Greedy in the reference player | Chain conversion, points | Chain512 conversion, points |
|---:|---:|---:|---:|---:|
| 500,000 | +2,763 ± 3,303 | +5,637 ± 2,653 | -1.15 ± 1.17 | -0.80 ± 1.10 |
| 1,000,000 | +1,420 ± 3,409 | +383 ± 3,121 | -0.91 ± 1.12 | +1.25 ± 1.05 |

Measured: without the outer eight the arm converts about 6 points fewer chain boards at both 300,000 and 500,000 games (five standard errors each), and scores about 6,000 lower as the reference player's second network at all three ages. Its greedy score alone is 13,551 lower at 300,000 games and not distinguishable from the control's at 500,000. Chain512 conversion is unchanged.

Interpretation: the outer eight is worth keeping. The cost of removing it shows where the diagnostics said it would, in reaching the 32768 from the start of the chain, at two ages, and at five to six times the yardstick's conversion difference. Its 6,583 deficit in the reference player's greedy score is the size of the yardstick's own (5,637) and is not evidence on its own.

Measured, R1: without N9-C the arm is level with the control at 500,000 games as the reference player's second network (-136 ± 2,693) and in both conversion benchmarks (about -1.0 ± 1.2 points each). Its greedy score alone is 6,445 ± 3,253 lower, with a 95% interval of -12,821 to -70. Earlier it trails as R2 does: about 14,000 alone at 300,000 games and 5,600 to 7,600 in the reference player at 100,000 and 300,000.

Measured, R1 against R2 at 500,000 games, both with 12 tables: R1 converts 5.45 ± 1.18 points more chain boards and scores 6,446 ± 2,626 more in the reference player, with 23.6 million fewer weights.

Interpretation: N9-C is the table to drop if one is dropped. The network without it is the cheapest of the three so far and the one that loses least; the remaining deficit in greedy score alone is about two standard errors on one seed, one of eight comparisons made at this age, so it is not secure in either direction. Both removal arms trail the control by about 14,000 alone at 300,000 games and recover most of it by 500,000: either fewer small-tile tables slow early learning a little, or the control's seed was favourable at that age. One seed an arm cannot separate the two.

Measured, R3: without the central eight the arm is level with the control at 500,000 games in greedy score alone (-1,061 ± 3,294) and in both conversion benchmarks (+0.30 ± 1.18 and +0.19 ± 1.09 points). As the reference player's second network it scores 6,167 ± 2,620 lower, and 7,365 ± 2,115 lower at 300,000 games. Against R2, which has the same weight count with the other eight removed, it converts 6.78 ± 1.18 points more chain boards.

Interpretation, R3: the two eight-cell tables are not alike. Removing the outer one costs 6 points of chain conversion; removing the central one costs none. This is the order the diagnostics gave (the central eight is unread in the final chain and adds little of its own). The deficit in the reference player's greedy score is the yardstick's size at 500,000 games; it appears at both 300,000 and 500,000 games, in R2 as well, so a small real cost there is not excluded.

Measured, R4: without either eight the arm is behind the control on all four measures at 500,000 games: 7,381 ± 3,277 alone, 8,299 ± 2,622 in the reference player, 3.36 ± 1.18 points of chain conversion and 3.36 ± 1.12 of chain512. It is the only arm behind on chain512.

The control, R3, R2 and R4 keep or remove each eight in every combination, so each table's worth can be read with and without the other (`logs/results.log`), at 500,000 games:

| Effect | Greedy alone | Greedy in the reference player | Chain conversion, points | Chain512 conversion, points |
|---|---:|---:|---:|---:|
| The outer eight kept, with the central eight (control less R2) | +2,998 ± 3,297 | +6,583 ± 2,650 | +6.48 ± 1.18 | +0.51 ± 1.10 |
| The outer eight kept, without the central eight (R3 less R4) | +6,321 ± 3,239 | +2,132 ± 2,507 | +3.66 ± 1.19 | +3.55 ± 1.11 |
| The outer eight kept, averaged | +4,659 ± 2,312 | +4,357 ± 1,817 | +5.07 ± 0.84 | +2.03 ± 0.79 |
| The central eight kept, with the outer eight (control less R3) | +1,061 ± 3,294 | +6,167 ± 2,620 | -0.30 ± 1.18 | -0.19 ± 1.09 |
| The central eight kept, without the outer eight (R2 less R4) | +4,383 ± 3,231 | +1,717 ± 2,575 | -3.12 ± 1.18 | +2.84 ± 1.12 |
| The central eight kept, averaged | +2,722 ± 2,304 | +3,942 ± 1,843 | -1.71 ± 0.83 | +1.33 ± 0.79 |
| Interaction: what the outer eight adds with the central eight less without | -3,322 ± 4,620 | +4,451 ± 3,662 | +2.82 ± 1.69 | -3.04 ± 1.54 |

Interpretation, the two eights together:

- The outer eight earns its place: 5.07 ± 0.84 points of chain conversion averaged over the central eight's presence, six standard errors, positive both with it and without it, and 4.06 ± 0.84 at 300,000 games. This is the firmest removal result.
- The central eight does not, in chain conversion: -1.71 ± 0.83 points averaged. In chain512 conversion it matters only when the outer eight is gone (+2.84 ± 1.12): either eight is enough there, and losing both costs 3.4 points. So the central eight is a spare for the outer one, not a contributor beside it.
- R2 on its own looked worse (6.48 points) than R4, which removes more (3.36). The two differ by 3.12 ± 1.18 in the unexpected direction, which is the size of the swings seen between milestones of one run; the averaged effect is the better estimate of what the outer eight is worth.

Measured, learning step at 500,000 games (`logs/results.log`): R1 and R2 have the same board-level step to within 4% at every stage (1.08, 0.92, 0.99, 1.66 against 1.08, 0.89, 0.95, 1.69), so the difference between them is not a difference in effective learning rate.

### R5: N9-C and the central eight both removed (added at the user's request, 16 December 07:50)

R5 keeps the eight six-cell tables, the outer eight to 128 and N9-A and N9-B to 64: 231,702,158 weights, 19.8% fewer than the control. From zero on the same recipe, seed, milestones and benchmarks as every other arm; trained 10:59 to 12:07 on 16 December (1.12 h, 4.26B transitions, 7.5 GB at peak), evaluated by 12:16. It is not promoted and not extended past 500,000 games.

R5's own figures at 500,000 games: greedy alone 324,740 ± 2,298 (a 16384 in 72.9% of games, a 32768 in 14.5%), greedy in the reference player 378,893 ± 2,241, chain conversion 50.9% ± 0.9, chain512 66.0% ± 0.8.

| R5 less, at 500,000 games | Greedy alone | Greedy in the reference player | Chain conversion, points | Chain512 conversion, points |
|---|---:|---:|---:|---:|
| R0, the control (both tables kept) | -11,981 ± 3,250 | -5,903 ± 2,672 | -7.21 ± 1.18 | -0.86 ± 1.12 |
| R1 (N9-C removed): the central eight removed from R1 | -5,536 ± 3,250 | -5,767 ± 2,612 | -6.18 ± 1.17 | +0.16 ± 1.10 |
| R3 (the central eight removed): N9-C removed from R3 | -10,920 ± 3,183 | +264 ± 2,570 | -7.51 ± 1.17 | -1.05 ± 1.11 |
| P3 (R5 plus A8 to 128) | -11,993 ± 3,259 | -5,860 ± 2,672 | -2.57 ± 1.20 | -1.79 ± 1.11 |

At 300,000 games R5 less the control was -19,105 ± 2,893 alone, -10,902 ± 2,082 in the reference player, -2.33 ± 1.17 and -2.91 ± 1.16 points of conversion.

**Do the two removals interact?** The control, R3, R1 and R5 keep or remove N9-C and the central eight in every combination (`logs/results.log`), at 500,000 games:

| Effect | Greedy alone | Greedy in the reference player | Chain conversion, points | Chain512 conversion, points |
|---|---:|---:|---:|---:|
| N9-C kept, with the central eight (control less R1) | +6,445 ± 3,253 | +136 ± 2,693 | +1.03 ± 1.16 | +1.02 ± 1.12 |
| N9-C kept, without the central eight (R3 less R5) | +10,920 ± 3,183 | -264 ± 2,570 | +7.51 ± 1.17 | +1.05 ± 1.11 |
| The central eight kept, with N9-C (control less R3) | +1,061 ± 3,294 | +6,167 ± 2,620 | -0.30 ± 1.18 | -0.19 ± 1.09 |
| The central eight kept, without N9-C (R1 less R5) | +5,536 ± 3,250 | +5,767 ± 2,612 | +6.18 ± 1.17 | -0.16 ± 1.10 |
| Interaction: what N9-C adds with the central eight less without | -4,475 ± 4,593 | +401 ± 3,667 | -6.48 ± 1.64 | -0.03 ± 1.54 |

Measured:

- In chain conversion the removals interact: each table is worth about nothing while the other is present (+1.03 ± 1.16 and -0.30 ± 1.18 points) and 6 to 7.5 points once the other is gone. The combined removal costs 7.21 points where the two separate costs sum to 0.73; the excess, 6.48 ± 1.64, is four standard errors and six times the yardstick. At 300,000 games the same interaction was -1.54 ± 1.64, the same sign and smaller.
- In greedy score alone the two costs roughly add (6,445 and 1,061 separately, 11,981 together; interaction -4,475 ± 4,593). In the reference player's greedy score and in chain512 conversion there is no interaction at 500,000 games.
- **P3's replacement eight**, isolated as P3 less R5: +11,993 ± 3,259 of greedy score alone, +5,860 ± 2,672 in the reference player, +2.57 ± 1.20 points of chain conversion, +1.79 ± 1.11 of chain512. The same table added to R1 (F3 less R1) was worth +10,303 ± 3,254, +2,888 ± 2,697, +2.94 ± 1.16 and +1.60 ± 1.12: the two estimates agree on every measure.

Interpretation:

- N9-C and the central eight are substitutes. They share the cells 4-5-6 and 8-9-10, and with both gone no small-tile table reads the third row's cells together. Either one alone covers what the other would; the diagnostics, which judged each table against all the others present, could only see each as redundant.
- So the 19.8% saving is not available: R5 is the weakest arm trained in chain conversion (50.9%), level with R2, which lacks the outer eight. Of the two, N9-C costs 40.4 million weights and the central eight 16.8 million, so the central eight is the cheaper one to keep; that is R1, which holds the control's conversion with 14.0% fewer weights.
- The eight to 128 is worth the same wherever it is added (two separate pairs of runs agree), and it does not stand in for the third-row cover: P3 gets back the greedy score R5 loses and 2.6 of the 7.2 points of chain conversion.
- One seed an arm at 500,000 games. The interaction rests on four runs and repeats in a fifth and sixth (P3 against F3, 6.54 ± 1.20 points for the same removal), which is what makes it firmer than a single contrast.



## 5. The factorial (J5)

All eight cells have trained to 500,000 games. Each adds one table to R1's twelve: geometry A (the 3x3 square, and for eight cells the square less a corner) or B (the staircase), eight or nine cells, read to 64 or to 128. F5 is the control, Stream F's run. One training seed a cell. F7 and F8 (nine cells to 128, 382,697,102 weights) peaked at 7.4 GB in training on this 16 GB machine; their resumable checkpoints are 4.59 GB before compression.

### 5.1 The cells at 500,000 games

| Cell | Geometry | Cells | Tiles to | Weights | Greedy alone | Greedy in the reference player | Chain conversion | Chain512 conversion |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| R1 (background) | none | | | 248,479,374 | 330,275 ± 2,301 | 384,660 ± 2,277 | 57.1% ± 0.9 | 65.8% ± 0.8 |
| F1 | A | 8 | 64 | 254,244,175 | 331,722 ± 2,274 | 386,463 ± 2,312 | 56.6% ± 0.9 | 66.9% ± 0.8 |
| F2 | B | 8 | 64 | 254,244,175 | 333,589 ± 2,294 | 379,045 ± 2,248 | 53.3% ± 0.9 | 66.0% ± 0.8 |
| F3 | A | 8 | 128 | 265,256,590 | 340,578 ± 2,301 | 387,547 ± 2,313 | 60.0% ± 0.9 | 67.4% ± 0.8 |
| F4 | B | 8 | 128 | 265,256,590 | 338,331 ± 2,343 | 387,489 ± 2,296 | 58.9% ± 0.9 | 66.9% ± 0.8 |
| F5 (control) | A | 9 | 64 | 288,832,981 | 336,720 ± 2,345 | 384,796 ± 2,292 | 58.1% ± 0.9 | 66.8% ± 0.8 |
| F6 | B | 9 | 64 | 288,832,981 | 346,264 ± 2,391 | 387,550 ± 2,323 | 54.0% ± 0.9 | 66.5% ± 0.8 |
| F7 | A | 9 | 128 | 382,697,102 | 343,279 ± 2,340 | 389,822 ± 2,358 | 56.3% ± 0.9 | 65.9% ± 0.8 |
| F8 | B | 9 | 128 | 382,697,102 | 340,220 ± 2,379 | 390,871 ± 2,364 | 55.7% ± 0.9 | 65.3% ± 0.9 |

Each cell less R1 of the same age, game for game and board for board: what the added table is worth.

| Cell | Games | Greedy alone | Greedy in the reference player | Chain conversion, points | Chain512 conversion, points |
|---|---:|---:|---:|---:|---:|
| F1 | 100,000 | +8,489 ± 1,958 | +5,853 ± 992 |  |  |
|  | 300,000 | +8,186 ± 2,864 | +433 ± 2,081 | -5.03 ± 1.19 | -3.20 ± 1.17 |
|  | 500,000 | +1,447 ± 3,221 | +1,804 ± 2,699 | -0.45 ± 1.19 | +1.09 ± 1.10 |
| F2 | 100,000 | -3,918 ± 1,899 | +5,925 ± 986 |  |  |
|  | 300,000 | -3,683 ± 2,881 | -6,184 ± 1,973 | -4.09 ± 1.18 | -4.38 ± 1.15 |
|  | 500,000 | +3,314 ± 3,287 | -5,615 ± 2,678 | -3.81 ± 1.19 | +0.16 ± 1.12 |
| F3 | 100,000 | +4,021 ± 1,989 | +5,949 ± 994 |  |  |
|  | 300,000 | +13,615 ± 2,951 | +1,392 ± 2,067 | -0.18 ± 1.18 | -1.63 ± 1.16 |
|  | 500,000 | +10,303 ± 3,254 | +2,888 ± 2,697 | +2.94 ± 1.16 | +1.60 ± 1.12 |
| F4 | 100,000 | +5,486 ± 1,980 | +5,956 ± 973 |  |  |
|  | 300,000 | +10,493 ± 2,899 | +660 ± 2,049 | -5.54 ± 1.15 | -2.94 ± 1.15 |
|  | 500,000 | +8,056 ± 3,308 | +2,830 ± 2,671 | +1.79 ± 1.17 | +1.09 ± 1.12 |
| F5 (control) | 100,000 | +1,991 ± 1,945 | +7,593 ± 1,008 |  |  |
|  | 300,000 | +14,070 ± 2,978 | +5,561 ± 2,123 | -0.70 ± 1.17 | -2.14 ± 1.14 |
|  | 500,000 | +6,445 ± 3,253 | +136 ± 2,693 | +1.03 ± 1.16 | +1.02 ± 1.11 |
| F6 | 100,000 | -1,341 ± 1,927 | +5,762 ± 990 |  |  |
|  | 300,000 | +10,711 ± 2,928 | +3,867 ± 2,127 | -0.48 ± 1.17 | -1.31 ± 1.15 |
|  | 500,000 | +15,989 ± 3,304 | +2,891 ± 2,712 | -3.03 ± 1.20 | +0.67 ± 1.10 |
| F7 | 100,000 | +1,942 ± 1,921 | +9,863 ± 996 |  |  |
|  | 300,000 | +10,678 ± 2,894 | +5,159 ± 2,099 | -0.57 ± 1.18 | -2.91 ± 1.15 |
|  | 500,000 | +13,003 ± 3,267 | +5,163 ± 2,707 | -0.82 ± 1.17 | +0.06 ± 1.12 |
| F8 | 100,000 | +4,070 ± 1,973 | +5,258 ± 995 |  |  |
|  | 300,000 | +13,157 ± 2,972 | +4,820 ± 2,120 | -1.06 ± 1.16 | -2.40 ± 1.15 |
|  | 500,000 | +9,945 ± 3,301 | +6,211 ± 2,741 | -1.33 ± 1.16 | -0.51 ± 1.11 |

### 5.2 Effects and interactions (J5.4)

An effect is the mean over the four cells at a factor's higher level less the four at its lower, paired game for game and board for board; an interaction is half the difference between a factor's effect at the other's two levels. One star marks an effect beyond 1.96 standard errors, two stars one that also clears the Bonferroni threshold for the 37 effects computed for its column at that age (`logs/results.log`, `data/contrasts.csv`). The standard errors are over evaluation games and boards. They do not include the difference between two trainings of one architecture, which the yardstick of section 4 puts at up to 5,600 of greedy score in the reference player and about 1 point of conversion for a single pair of runs; an effect over four cells against four averages that down by about half.

At 300,000 games:

| Effect over all eight cells | Greedy alone | Greedy in the reference player | Chain conversion, points | Chain512 conversion, points |
|---|---:|---:|---:|---:|
| Geometry: staircase less A | -3,968 ± 1,442* | -2,345 ± 1,050* | -1.17 ± 0.60* | -0.29 ± 0.58 |
| Tile limit: 128 less 64 | +4,665 ± 1,453** | +2,089 ± 1,059* | +0.73 ± 0.59 | +0.29 ± 0.60 |
| Length: nine less eight cells | +5,001 ± 1,456** | +5,776 ± 1,037** | +3.00 ± 0.59** | +0.85 ± 0.60 |
| Geometry by tile limit | +3,646 ± 1,417* | +1,810 ± 1,031 | -1.75 ± 0.59* | -0.11 ± 0.58 |
| Geometry by length | +3,527 ± 1,433* | +1,329 ± 1,024 | +1.04 ± 0.56 | +0.96 ± 0.58 |
| Tile limit by length | -5,138 ± 1,458** | -1,813 ± 1,049 | -0.96 ± 0.60 | -1.21 ± 0.58* |
| All three | -727 ± 1,437 | -1,132 ± 1,062 | +1.40 ± 0.58* | -0.05 ± 0.58 |

At 500,000 games:

| Effect over all eight cells | Greedy alone | Greedy in the reference player | Chain conversion, points | Chain512 conversion, points |
|---|---:|---:|---:|---:|
| Geometry: staircase less A | +1,526 ± 1,626 | -918 ± 1,353 | -2.27 ± 0.59** | -0.59 ± 0.56 |
| Tile limit: 128 less 64 | +3,528 ± 1,626* | +4,469 ± 1,392** | +2.21 ± 0.60** | -0.18 ± 0.55 |
| Length: nine less eight cells | +5,566 ± 1,669** | +3,124 ± 1,358* | -1.15 ± 0.58* | -0.67 ± 0.56 |
| Geometry by tile limit | -4,179 ± 1,641* | +1,414 ± 1,369 | +1.44 ± 0.59* | +0.05 ± 0.56 |
| Geometry by length | +1,716 ± 1,667 | +2,820 ± 1,349* | -0.02 ± 0.59 | +0.13 ± 0.55 |
| Tile limit by length | -3,271 ± 1,655* | -296 ± 1,363 | -2.29 ± 0.58** | -0.89 ± 0.55 |
| All three | -2,122 ± 1,644 | -2,267 ± 1,377 | +0.33 ± 0.60 | -0.16 ± 0.57 |

The same effects inside each half of the design, at 500,000 games:

| Within | Effect | Greedy alone | Greedy in the reference player | Chain conversion, points | Chain512 conversion, points |
|---|---|---:|---:|---:|---:|
| eight cells | tile limit, 128 less 64 | +6,799 ± 2,255* | +4,765 ± 1,922* | +4.50 ± 0.84** | +0.72 ± 0.79 |
| eight cells | geometry, B less A | -190 ± 2,294 | -3,738 ± 1,890* | -2.26 ± 0.84* | -0.72 ± 0.79 |
| nine cells | tile limit, 128 less 64 | +257 ± 2,384 | +4,173 ± 1,975* | -0.08 ± 0.82 | -1.07 ± 0.78 |
| nine cells | geometry, B less A | +3,242 ± 2,363 | +1,902 ± 1,932 | -2.29 ± 0.83* | -0.46 ± 0.78 |
| to 64 | length, 9 less 8 cells | +8,837 ± 2,358** | +3,419 ± 1,914 | +1.14 ± 0.81 | +0.22 ± 0.79 |
| to 64 | geometry, B less A | +5,705 ± 2,261* | -2,332 ± 1,898 | -3.71 ± 0.85** | -0.64 ± 0.79 |
| to 128 | length, 9 less 8 cells | +2,295 ± 2,343 | +2,828 ± 1,935 | -3.44 ± 0.83** | -1.57 ± 0.79* |
| to 128 | geometry, B less A | -2,652 ± 2,357 | +495 ± 1,952 | -0.83 ± 0.82 | -0.54 ± 0.79 |
| geometry A | tile limit, 128 less 64 | +7,707 ± 2,269** | +3,055 ± 1,961 | +0.77 ± 0.84 | -0.22 ± 0.79 |
| geometry A | length, 9 less 8 cells | +3,850 ± 2,345 | +304 ± 1,915 | -1.14 ± 0.82 | -0.80 ± 0.78 |
| geometry B | tile limit, 128 less 64 | -651 ± 2,350 | +5,883 ± 1,944* | +3.65 ± 0.84** | -0.13 ± 0.79 |
| geometry B | length, 9 less 8 cells | +7,282 ± 2,374* | +5,944 ± 1,914* | -1.17 ± 0.85 | -0.54 ± 0.79 |

![Score against memory](figures/score-vs-memory.png)

### 5.3 What the factorial shows

Measured:

- **Tile limit.** Reading to 128 instead of 64 is positive on greedy score alone, greedy score in the reference player and chain conversion at both ages, and at 500,000 games is +4,469 ± 1,392 in the reference player and +2.21 ± 0.60 points of chain conversion, both through the Bonferroni threshold. It is the only factor whose effect has one sign on three measures at both ages.
- **Tile limit by length.** The limit's gain in chain conversion is in the eight-cell tables (+4.50 ± 0.84 points) and absent in the nine-cell ones (-0.08 ± 0.82): an interaction of -2.29 ± 0.58, through the threshold at 500,000 games and of the same sign at 300,000 (-0.96 ± 0.60). On greedy score alone the interaction is negative at both ages too (-5,138 ± 1,458, -3,271 ± 1,655).
- **Length.** Nine cells score more alone than eight at both ages (+5,001 ± 1,456, +5,566 ± 1,669). In chain conversion nine cells were ahead at 300,000 games (+3.00 ± 0.59) and behind at 500,000 (-1.15 ± 0.58): the sign changes. To 128, nine cells are 3.44 ± 0.83 points of chain conversion behind eight at 500,000 games.
- **Geometry.** The staircase converts fewer chain boards than geometry A at both ages (-1.17 ± 0.60, -2.27 ± 0.59), and at 500,000 games the difference is in the tables to 64 (-3.71 ± 0.85) and not in those to 128 (-0.83 ± 0.82). On greedy score alone its sign changes between the ages.
- **Geometry by tile limit, geometry by length, the three-way term.** None is stable: geometry by tile limit changes sign between 300,000 and 500,000 games on greedy score alone (+3,646, -4,179) and on chain conversion (-1.75, +1.44); the others clear no threshold.
- **Chain512 conversion** moves with no factor: no effect on it clears the threshold at either age.
- **Best cells.** In chain conversion: F3 (A, eight cells, to 128) 60.0%, F4 (B, eight, to 128) 58.9%, the control 58.1%. In greedy score alone: F6 (B, nine, to 64) 346,264, F7 (A, nine, to 128) 343,279, F3 340,578. F3 is the only cell in the first three of both lists, and of the eight it has the third fewest weights.

Interpretation:

- Support for the 128 tile is the one clear lever, and it works through eight-cell tables. An eight to 128 costs 16.8 million weights and is worth 3 to 6 points of chain conversion over the same eight to 64; a nine to 128 costs 100.4 million and is worth none over the nine to 64.
- A nine-cell table buys greedy score alone and not conversion. The three nines added to R1 (the control's, F6's, F7's) and F8 raise greedy score alone by 6,000 to 16,000 and leave chain conversion level or lower. In the reference player the arm plays from the first 16384 on, where conversion is what it is for; in a player built from one network the greedy gain would count for more. Which the final run needs depends on how it will be used.
- Geometry is a second-order choice. The staircase is worse than geometry A in chain conversion when read to 64 and level when read to 128. The coverage measure ranked the staircase first at both limits; it got the tile limit's direction right and the shape's wrong.
- Effects that change sign between 300,000 and 500,000 games (length on chain conversion, geometry on greedy score, geometry by tile limit) are of a size the paired standard errors call significant at one age or the other. That is the training-run noise the standard errors leave out, seen directly: at this budget only an effect of one sign at both ages, or one repeated in separately trained arms, should be believed.
- Open: nine cells to 128 may be slower, not worse. A table of 9^9 entries is written more thinly over the same games (4.8% and 4.9% of small-tile weights written in F7 and F8 against 7.3% and 7.4% in F3 and F4), and nine cells were ahead in chain conversion at 300,000 games before falling behind at 500,000. 500,000 games cannot settle it.
- Open: why the staircase to 64 costs chain conversion (F2 and F6, two separate runs, 3 to 4 points each) while raising greedy score in nine cells. Its cells (0-1-2, 5-6-7, 9-10-11) leave the first column below the corner unread where geometry A reads the corner block. No measurement here tests an explanation.

## 6. Allocation candidates (J6)

Two candidates were chosen at 04:10 on 16 December, from the arms trained by then, and queued to 500,000 games behind F7 and F8. Both have trained.

| Candidate | Small-tile tables | Weights | What it asks | Evidence for choosing it |
|---|---|---:|---|---|
| P1: N9-C replaced by two eights to 128 | E8-A, E8-B, N9-A, N9-B, A8 to 128, B8 to 128 | 282,033,806 (2.4% fewer than the control) | Do the gains of F3 and F4 add? Stronger at similar memory? | Each eight to 128 is worth about 3 points of chain conversion and 8,000 to 10,000 of greedy score alone over R1 (section 5) |
| P3 on R1's tables: N9-C removed, the central eight replaced by A8 to 128 | E8-A, N9-A, N9-B, A8 to 128 | 248,479,374 (14.0% fewer, R1's count) | Equivalent strength with fewer weights? A same-memory change of one table's shape against R1 | N9-C and the central eight can each be removed without a conversion cost (R1, R3); A8 to 128 is the best single addition (F3) |

### P1 at 500,000 games

| P1 less | Greedy alone | Greedy in the reference player | Chain conversion, points | Chain512 conversion, points |
|---|---:|---:|---:|---:|
| the control (6.8 million more weights, N9-C in place of the two eights) | +9,502 ± 3,288 | +6,945 ± 2,782 | +1.21 ± 1.16 | +0.54 ± 1.11 |
| R1 (neither eight to 128) | +15,947 ± 3,244 | +7,081 ± 2,710 | +2.24 ± 1.19 | +1.57 ± 1.12 |
| F3 (A8 to 128 only): what B8 to 128 adds | +5,645 ± 3,301 | +4,193 ± 2,716 | -0.70 ± 1.15 | -0.03 ± 1.11 |
| F4 (B8 to 128 only): what A8 to 128 adds | +7,891 ± 3,358 | +4,251 ± 2,732 | +0.45 ± 1.17 | +0.48 ± 1.12 |

P1's own figures: greedy alone 346,222 ± 2,330 (a 16384 in 77.2% of games, a 32768 in 17.9%), greedy in the reference player 391,741 ± 2,346, chain conversion 59.3% ± 0.9, chain512 67.4% ± 0.8. At 300,000 games it was level with the control on every measure (-1,905 ± 2,928 alone, -1.67 ± 1.18 points of chain conversion). Training took 1.26 h and 7.3 GB at peak.

Measured: P1 is ahead of the control on all four measures at 500,000 games with 2.4% fewer weights. Its lead in greedy score alone is 2.9 standard errors and three times the yardstick's largest (2,763); its lead in the reference player is 2.5 standard errors and a little over the yardstick's (5,637). Its conversion leads are inside one standard error or so.

Interpretation:

- The two eights' gains add in greedy score and not in conversion. Each alone was worth 8,000 to 10,000 of greedy score over R1 and together they are worth 15,947; each alone was worth 2 to 3 points of chain conversion and together 2.24. The first eight to 128 takes the conversion there is to take; the second buys greedy play.
- P1 is the first arm that is better than the control beyond the yardstick on a measure without being worse on another (F6 and F7 had the greedy lead and lost conversion). On this evidence it answers "stronger at similar memory" with a provisional yes for greedy score and "no worse" for conversion.
- It is one seed at one age, and at 300,000 games the same run was level with the control. A second seed, or the 1M checkpoint, is what would turn this into a result.

### P1 at 1M games

P1 was carried on from its own 500,000-game checkpoint in the same sessions of 100,000 games (12:17 to 13:59 on 16 December; 3.06 h of training in all, 10.91B transitions, 7.3 GB at peak) and compared with the control's 1M checkpoint.

| | Greedy alone | 16384, 32768 alone | Greedy in the reference player | Chain conversion | Chain512 conversion |
|---|---:|---:|---:|---:|---:|
| P1 at 1M | 397,907 ± 2,401 | 85.6%, 30.6% | 430,053 ± 2,727 | 65.2% ± 0.8 | 70.6% ± 0.8 |
| Control at 1M | 379,385 ± 2,406 | 82.8%, 26.7% | 423,541 ± 2,665 | 64.5% ± 0.8 | 71.5% ± 0.8 |
| P1 less the control, paired | +18,522 ± 3,390 | | +6,512 ± 3,210 | +0.70 ± 1.12 points | -0.83 ± 1.06 points |
| Yardstick at 1M: the control less the original run | +1,420 ± 3,409 | | +383 ± 3,121 | -0.91 ± 1.12 points | +1.25 ± 1.05 points |
| P1 less the control at 500,000 games | +9,502 ± 3,288 | | +6,945 ± 2,782 | +1.21 ± 1.16 points | +0.54 ± 1.11 points |

Measured:

- P1's lead in greedy score alone grew from 9,502 to 18,522 between 500,000 and 1M games: 5.5 standard errors, with a 95% interval of +11,878 to +25,166, against a yardstick of 1,420 at this age. P1 reaches a 32768 in 30.6% of greedy games against the control's 26.7%.
- Its lead in the reference player's greedy score held (+6,512 ± 3,210, two standard errors).
- Conversion is level at both ages: no difference in chain or chain512 conversion exceeds one standard error at 1M.
- Against the reference (6.6M games) P1 at 1M is 6.21 ± 1.09 points of chain conversion and 4.70 ± 1.05 of chain512 behind (`logs/eval-p1.log`); the control at 1M converts 64.5% and 71.5% against the reference's 71.4% and 75.3%. Neither is near the reference at this age, as expected.

Interpretation:

- P1 is a better greedy player than the control at equal training, by a margin that grew and is well outside every noise measure here, on 2.4% fewer weights. This is the stream's one positive architecture result that survived a second milestone.
- It is not a better converter. The reference player uses the second network for conversion from the 16384 on, so on the measure that matters most to the present composite P1 is "no worse", not "better". Its gain would show most in a player that uses one network throughout, or in the first network's seat, which this stream did not test.
- Still one training seed. The lead's size against the yardstick (thirteen times) and its growth make seed luck an unlikely whole explanation, but a second seed is the proper test before any promotion.

### P1 at 1M games, whole games at depth 3

The assignment reserves whole-game depth 3 for a promising candidate at 1M. 700 whole games in the reference player (the main network to the first 16384, the arm after it, full-width depth 3, seeds 0 to 699) with the control at 1M and with P1 at 1M as the second network (`logs/whole-1000000.log`; 25 and 43 minutes).

| Second network | Score | Reaches a 16384 | Reaches a 32768 |
|---|---:|---:|---:|
| Control at 1M | 523,522 ± 7,268 | 95.7% | 49.4% ± 1.9 |
| P1 at 1M | 509,163 ± 7,051 | 95.7% | 46.6% ± 1.9 |
| P1 less the control, game for game | -14,359 ± 9,384 | | -2.86 ± 2.64 points |
| The reference (6.6M games) on the same seeds | 558,802 | | |

Measured: at depth 3 over whole games P1 is not ahead of the control. The paired difference is 1.5 standard errors in the control's favour in score and one in the share of games reaching a 32768; neither is distinguishable from zero. Both are behind the reference, by 35,279 ± 9,526 (control) and 49,639 ± 9,113 (P1). The two players' games are identical in 4.3% of seeds, those that end before the first 16384.

Interpretation:

- P1's greedy lead does not carry to depth-3 play in the second network's seat. This agrees with the depth-3 conversion screens (level at 500,000 games and at 1M) and not with the greedy scores. What P1 learns better, a three-ply search over the control's values already supplies, or it lies before the 16384 where the second network does not play.
- With 700 games the comparison can see a difference of about 19,000 (two standard errors). A real deficit of the size measured is not excluded, nor is a small real lead.
- The greedy measures and the depth-3 measures have now disagreed for every arm that gained greedy score (F6, F7, F8, P1). For a second network judged at depth 3, greedy score alone is not a sufficient screen; chain conversion was the better guide here.

### P3 at 500,000 games

| P3 less | Greedy alone | Greedy in the reference player | Chain conversion, points | Chain512 conversion, points |
|---|---:|---:|---:|---:|
| the control (40.4 million more weights) | +12 ± 3,314 | -42 ± 2,700 | -4.63 ± 1.18 | +0.93 ± 1.11 |
| R1 (the same weight count: the central eight in place of A8 to 128) | +6,457 ± 3,265 | +94 ± 2,677 | -3.60 ± 1.18 | +1.95 ± 1.09 |
| F3 (P3 with the central eight kept) | -3,845 ± 3,225 | -2,794 ± 2,772 | -6.54 ± 1.20 | +0.35 ± 1.09 |

P3's own figures: greedy alone 336,732 ± 2,307 (a 16384 in 75.4% of games, a 32768 in 16.7%), greedy in the reference player 384,753 ± 2,284, chain conversion 53.5% ± 0.9, chain512 67.8% ± 0.8. At 300,000 games it was behind the control in greedy score (-9,653 ± 2,905 alone, -8,626 ± 2,092 in the reference player) and level in conversion. Training took 1.14 h and 6.9 GB at peak.

Measured: with 14.0% fewer weights P3 equals the control in greedy score alone, in the reference player and in chain512 conversion at 500,000 games, and converts 4.63 ± 1.18 points fewer chain boards. The same table swap at the same weight count (P3 against R1) gains 6,457 ± 3,265 of greedy score alone and loses 3.60 ± 1.18 points of chain conversion. Removing the central eight from F3 costs 6.54 ± 1.20 points of chain conversion; removing it from the control (R3) cost none (+0.30 ± 1.18).

Interpretation:

- P3 does not answer "equivalent strength with fewer weights": it holds the greedy measures and loses chain conversion, by four standard errors and four times the yardstick. On one seed that is a strong hint of a real loss, not a proof.
- The central eight's worth depends on what else is there. With N9-C present its removal cost nothing (R3); with N9-C gone its removal costs 6.5 points (P3 against F3). N9-C (0-1-2-4-5-6-8-9-10) and the central eight (4 to 11) share six cells, 4-5-6 and 8-9-10; with both gone, no small-tile table reads the third row's cells together. The diagnostics measured each table's redundancy against all the others present, so they saw each as removable and could not see that the two are each other's cover.
- This is the interaction the assignment warned about ("Do not assume that these factors are independent"), and it is why P3 was a candidate and not a recommendation. R5 (both removed, nothing added) measures it without the replacement eight in the way.
- Open: whether the loss is in chain conversion only because the third row matters there, and whether a second eight to 128 placed on the third row would recover it at 16.8 million weights. Neither is tested.

### Choosing the candidates

Decisions and their limits:

- The shapes are the two the factorial trained, not the ones the coverage measure names below. The trained arms showed the measure ranks the tile limit correctly and the shape wrongly (section 5), so a shape with a trained result behind it is the better-supported choice.
- The assignment's P3 keeps all three nines (288,832,981 weights). The version queued also leaves out N9-C, since R1 showed that table adds nothing measurable; it has R1's weight count, so R1 is its same-memory comparison.
- P2 and P5 (a further nine to 64) are not chosen: coverage gives them a third of an eight to 128's gain at 2.4 times the weights, and the staircase nine to 64 (F6) lost chain conversion. P4 (an eight to 128 added to all 13) is P1 with N9-C kept, and N9-C is the table R1 showed to be dead weight. P6 (many short tables to 32) has no trained evidence for or against, and no max-32 arm is trained: nothing measured gives the specific support the assignment asks for (J5.5).

What the coverage measure names for each option (`logs/j2-collections.log`); it does not say any of them plays better.

| Option | Start | Table the coverage measure adds | Late cell pairs added | Pairs held after (present five: 89.98%) |
|---|---|---|---:|---:|
| P1: N9-C replaced by two eights to 128 | two eights, N9-A, N9-B | 0-1-2-5-6-9-10-11@128, then 0-1-2-3-4-5-8-9@128 | 5.29%, then 2.21% | 96.82% |
| P2: both eights replaced by a nine to 64 | three nines | 0-1-2-5-6-9-10-13-14@64 | 1.96% | 86.70% |
| P3: the central eight's shape replaced | E8-A, three nines | 0-1-5-6-9-10-13-14@128 | 5.87% | 93.81% |
| P3: the outer eight's shape replaced | E8-B, three nines | 0-1-2-3-4-5-6-9@128 | 5.72% | 92.51% |
| P4: an eight to 128 added | the five | 0-1-2-3-4-5-6-9@128 | 4.75% | 94.72% |
| P5: a nine to 64 added | the five | 0-1-2-4-5-9-13-14-15@64 | 1.47% | 91.45% |
| P6: mixed limits, by pairs added per weight | none | ten tables: five eights to 32, three to 64, two to 128 | | 96.84% in 59,246,915 small-tile weights (present: 154,615,253) |

Interpretation: the options that add an eight-cell table to 128 (P1, P3, P4) gain three to four times what the options that add a nine to 64 gain (P2, P5), at 40% of the weights. P6 says the pairs the present five hold could be held in under two fifths of their weights; it is the least tested claim here, since a pair held by a short table to 32 carries far less than the same pair held by a nine to 64.

## 7. Learning dynamics across the arms (J7.1)

![Learning curves](figures/learning-curves.png)

![Score against transitions](figures/score-vs-transitions.png)

Each arm's 500,000-game checkpoint, and P1's and the control's at 1M, on the checkpoint's own greedy play (`logs/learning-*.log`, summarised in `logs/results.log`). The step is the sum over a board's weights of multiplicity squared times coherence; the rate (0.02) times it is the share of a TD error that one update moves the board's own value by. Stages: below the 8192, 8192, 16384, after the 32768.

| Checkpoint | Tables | Weights read a board | Step by stage | Small-tile tables' share of the step | Mean coherence: six-cell, small-tile | Small-tile weights written | Mean size of a TD error by stage |
|---|---:|---|---|---|---:|---:|---|
| R5 at 500,000 | 11 | 71.1, 70.1, 69.7, 69.8 | 1.023, 0.908, 0.954, 1.726 | 9%, 7%, 6%, 4% | 0.454, 0.604 | 5.7% | 306, 389, 449, 639 |
| R4 at 500,000 | 11 | 71.9, 70.7, 70.1, 70.2 | 0.999, 0.864, 0.904, 1.598 | 10%, 9%, 8%, 6% | 0.458, 0.605 | 5.2% | 307, 382, 438, 645 |
| R1 at 500,000 | 12 | 74.6, 73.5, 72.5, 72.7 | 1.076, 0.923, 0.990, 1.657 | 12%, 12%, 10%, 7% | 0.457, 0.590 | 6.5% | 334, 386, 467, 629 |
| R2 at 500,000 | 12 | 75.8, 74.3, 73.1, 73.1 | 1.076, 0.892, 0.946, 1.691 | 14%, 14%, 11%, 8% | 0.457, 0.592 | 5.9% | 309, 364, 446, 650 |
| R3 at 500,000 | 12 | 75.4, 73.1, 72.3, 72.6 | 1.080, 0.915, 0.987, 1.768 | 13%, 11%, 9%, 6% | 0.455, 0.600 | 5.6% | 313, 389, 472, 658 |
| P3 at 500,000 | 12 | 76.2, 74.1, 73.3, 73.5 | 1.092, 0.932, 0.983, 1.787 | 13%, 12%, 10%, 7% | 0.454, 0.596 | 6.4% | 300, 377, 445, 658 |
| F1 at 500,000 | 13 | 78.7, 76.9, 75.5, 75.5 | 1.063, 0.933, 0.948, 1.879 | 15%, 15%, 13%, 9% | 0.455, 0.578 | 7.1% | 312, 367, 442, 706 |
| F2 at 500,000 | 13 | 78.4, 75.3, 74.2, 73.9 | 1.140, 0.926, 1.016, 1.890 | 16%, 15%, 12%, 8% | 0.453, 0.576 | 7.1% | 311, 360, 454, 684 |
| F3 at 500,000 | 13 | 79.2, 77.5, 76.1, 76.2 | 1.088, 0.968, 0.996, 1.743 | 16%, 16%, 14%, 10% | 0.457, 0.582 | 7.3% | 318, 396, 462, 673 |
| F4 at 500,000 | 13 | 78.0, 76.1, 74.7, 74.9 | 1.086, 0.907, 0.986, 1.734 | 16%, 16%, 13%, 10% | 0.458, 0.580 | 7.4% | 311, 348, 459, 691 |
| F6 at 500,000 | 13 | 77.4, 75.3, 74.2, 74.3 | 1.097, 0.951, 0.959, 1.588 | 16%, 14%, 12%, 9% | 0.457, 0.589 | 6.4% | 306, 376, 421, 588 |
| F7 at 500,000 | 13 | 79.2, 77.2, 75.8, 76.0 | 1.107, 0.937, 0.980, 1.641 | 17%, 16%, 13%, 10% | 0.455, 0.599 | 4.8% | 312, 381, 449, 601 |
| F8 at 500,000 | 13 | 78.0, 76.0, 74.7, 75.0 | 1.091, 0.912, 0.969, 1.692 | 17%, 17%, 13%, 10% | 0.459, 0.603 | 4.9% | 311, 340, 438, 631 |
| P1 at 500,000 | 14 | 82.7, 79.9, 78.3, 78.5 | 1.161, 1.008, 0.988, 1.743 | 20%, 19%, 16%, 12% | 0.457, 0.581 | 7.7% | 289, 379, 417, 638 |
| P1 at 1M | 14 | 82.8, 80.1, 78.1, 78.3 | 0.804, 0.663, 0.707, 1.299 | 22%, 21%, 16%, 12% | 0.421, 0.559 | 9.3% | 260, 289, 421, 701 |
| Control at 1M | 13 | 78.5, 76.8, 75.2, 75.2 | 0.758, 0.653, 0.672, 1.229 | 18%, 16%, 13%, 10% | 0.420, 0.566 | 7.7% | 268, 351, 442, 646 |

The control's sums were not kept at 500,000 games, so the arms at that age are compared with each other, and P1 with the control at 1M.

Measured:

- Across fourteen architectures of 11 to 14 tables at 500,000 games the step before the 32768 runs from 0.86 to 1.16: the widest pair differs by 16% below the 8192 (R4 against P1) and most differ by under 5%. Adding a table raises the step by about its share of a board's reads.
- At equal age the step tracks the table count and not the tables' size: F7 and F8 (nines to 128) have the step of F3 and F4 (eights to 128) to within 4% before the 32768.
- P1 against the control at 1M: 6% more step below the 8192 (0.804 against 0.758), 2% to 6% more later.
- The step falls by about 30% from 500,000 to 1M games in the same run (P1: 1.161 to 0.804) as coherence decays (0.457 to 0.421 in the six-cell tables). Age moves the step about twice as much as the widest architecture difference here.
- In every checkpoint the step after the 32768 is about 1.5 to 2 times the step before it, and TD errors there are the largest of any stage (1.4 to 2.7 times the earlier stages').
- Six-cell coherence is the same in every arm of an age (0.453 to 0.459 at 500,000 games); small-tile coherence is higher where the small tables are fewer or larger (0.576 to 0.605).
- Learning was stable in every run: the mean training score rose in every 100,000-game session of all fourteen runs, every milestone's weights are finite (checked when each is kept), and no run stopped early (`training_history.csv` of each run, `logs/train-*.log`).

Interpretation:

- The comparisons in sections 4 to 6 were made at a common per-weight rate, and the board-level step that follows differs between arms by a few per cent, 16% at the extreme. That is small beside the 30% drift within a run, so differences in effective learning rate are not a material confound of the architecture results, and no arm needs a compensating rate.
- An architecture-driven learning-rate experiment is therefore not indicated: nothing here suggests P1 or F3 is held back or helped by its step.
- One principled experiment is indicated, and it is not about architecture: the step is nearly double after the 32768, where errors are also largest. Holding the board-level step constant across stages (a rate scaled by the inverse of the measured step, changing only boards after the 32768) is a single-factor test on a fixed architecture. This stream was told not to run rate experiments and did not.

## 8. Not established, and negative and incomplete results

Not established:

- Maturity. Every comparison is at 500,000 games, and one at 1M. The reference is 6.6M games; an ordering at 500,000 games need not hold there, and several effects here changed sign between 300,000 and 500,000.
- Seed. Every arm trained once on seed 42. The paired standard errors measure evaluation games and boards, not the difference between two trainings; the one same-architecture pair available puts that at up to 5,600 of greedy score in the reference player and about 1 point of conversion at 500,000 games.
- Whole-game depth 3 for any arm but P1 at 1M, and for P1 beyond 700 games: that comparison resolves differences of about 19,000 points, and found -14,359 ± 9,384.
- Whether P1's greedy lead carries into the reference player's first-network seat or a single-network player. It was evaluated alone and as the second network only.
- Whether nine cells to 128 are worse than eight or only slower to fill.
- Why the staircase to 64 loses chain conversion; why N9-C and the central eight substitute for each other (the shared third-row cells are an explanation offered, not tested).
- Sensitivity on the present weights is not a training ablation (section 1.5).

Negative results:

- The coverage measure did not rank shapes usefully: its first choice, the staircase, was no better than geometry A to 128 and worse to 64.
- The diagnostics' one-table-at-a-time redundancy did not predict the double removal: N9-C and the central eight each looked removable and together cost 7.21 ± 1.18 points of chain conversion (R5).
- No architecture tested converts chain or chain512 boards better than the control beyond the yardstick. The best, F3, is +1.91 ± 1.15 points.
- P1's greedy lead at 1M (+18,522 ± 3,390 alone) does not appear in whole games at depth 3 in the reference player (-14,359 ± 9,384 over 700 games).
- The compact candidate (P3, 14.0% fewer weights) and the smallest network (R5, 19.8% fewer) both lose chain conversion.
- Nine-cell tables to 128 (F7, F8), at a third more weights than the control, add no conversion.
- An eight-cell table to 64 added to R1 gains nothing (F1) or loses chain conversion (F2).

Incomplete:

- No arm but P1 reached 1M games; none reached 2M. Every run is resumable from its parked `latest.npz` (weights and coherence sums) with `bash experiments/stream-j/train.sh ARM STOP`.
- P2, P4, P5, P6 and any max-32 arm were not trained (section 6 gives the reasons).
- J1's learning dynamics for the control exist at 1M only, so the control is missing from the 500,000-game comparison of section 7.

## 9. Resources used

| Item | Figure |
|---|---|
| Wall-clock | 15:54 on 15 December to 15:25 on 16 December, of a 24-hour budget ending 15:54: training and its evaluation to 14:11, then the throughput timing and 68 minutes of whole-game depth 3 |
| Training runs | 14 from zero (R1 to R5, F1 to F4, F6 to F8, P1, P3), one process at a time, eight threads; the control was reused |
| Training time | 19.1 h in all: 1.12 to 1.40 h for each run to 500,000 games, 3.06 h for P1 to 1M |
| Environment transitions | 67.9 billion in all: 4.26B to 4.49B a run to 500,000 games, 10.91B for P1 to 1M |
| Training throughput | 0.88M to 1.08M transitions a second at 500,000 games (99 to 123 games a second), falling as games lengthen; P1 to 1M averaged 0.99M |
| Peak memory in training | 6.9 to 7.7 GB resident for every arm, the 382.7 million weight arms included (7.4 GB) |
| Evaluation | about 10 minutes an arm for three milestones: 4,000 greedy games alone and in the reference player, and from 300,000 games the chain and chain512 screens at depth 3 |
| Disk | 17 GB of checkpoints kept under `checkpoints/ntuple/stream-j-*` (not in git): each run's milestone weights and its resumable `latest.npz`, compressed to 0.65 to 0.89 GB; 18 GiB free at the end |
| Evaluation seeds | greedy games 600,000 on; benchmark boards from seeds 300,000 on. Seeds 200,000 to 209,999 and anything derived from them were not read |

Per-run figures are in `logs/results.log` and `data/results.csv`; checkpoints, their hashes and the commands are in `MANIFEST.md`.

## 10. Architectural exploration (resumed 19 December 2026)

Requested on 19 December: F3 carried on to 1M games and compared with the control at 1M; then two new arms from zero to 500,000 games on the unchanged recipe, seed, milestones and benchmarks. Second seeds, 2M extensions, learning-rate changes and merging are deferred until these results are reviewed. Every existing checkpoint is kept, and seeds 200,000 to 209,999 are not used.

| Arm | Small-tile tables | Weights | Compared with, at the same age |
|---|---|---:|---|
| F3, carried on | E8-A, E8-B, N9-A, N9-B, A8 to 128 | 265,256,590 | the control at 1M |
| P7: R5 + A8 and B8 to 128 | E8-A, N9-A, N9-B, A8 to 128, B8 to 128 | 265,256,590 | F3: the same weight count, B8 to 128 in place of the central eight |
| P8: P7 + a third eight to 128 | E8-A, N9-A, N9-B, A8, B8 and 0-1-2-3-4-5-8-9, each to 128 | 282,033,806 | P1: the same weight count, the third eight in place of the central eight |

### 10.1 P8's third eight, chosen before P8 trained

`p8_select.py` (`logs/p8-select.log`) scores every connected eight-cell shape read to 128 by the late cell pairs it adds to P7's five small-tile tables, on the selection half of the reference player's boards, and reads it again on the confirmation half. Shapes that are already in P7, and the central eight (with which P8 would be P1), are left out.

| Rank | Shape to 128 | Late pairs added: selection, confirmation |
|---:|---|---:|
| 1, chosen | 0-1-2-3-4-5-8-9 (the top row and the 2x2 block below the corner) | 2.06%, 2.01% |
| 2 | 0-1-2-3-5-6-8-9 | 2.03%, 1.97% |
| 3 | 0-1-2-3-4-6-8-9 | 2.03%, 1.97% |
| 94 | the central eight, 4 to 11 (left out) | 0.88%, 0.88% |

```
 # # # .     # # . .     # # # #
 # # # .     . # # #     # # . .
 . # # .     . # # #     # # . .
 . . . .     . . . .     . . . .
 A8           B8           P8's third eight
```

- The same shape was the coverage measure's second pick for P1 in J2 (`logs/j2-collections.log`). It reads the first column below the corner, which neither the staircase nor geometry A's eight reads in full.
- The first three shapes are within 0.03% of each other, so the measure does not separate them; the first is taken as the rule says. In J5 this measure ranked the tile limit correctly and shapes wrongly, so the choice is a principled default, not a prediction.
- With P7's tables the central eight adds 0.88% of late pairs, under half of the chosen shape's 2.06%. P8 against P1 therefore asks whether a table that covers more beats the one it replaces.

### 10.2 Results

Paired contrasts, ± one standard error. Conversion is the share of benchmark boards carried on to the 32768 at depth 3 in the reference player, in points. The yardstick is the control less the original Split512 run of the same architecture and seed, the size of a difference between two runs that should be equal.

**F3 at 1M against the control at 1M** (`logs/eval-f3.log`). F3 trained from 500,000 games 08:46 to 10:44 on 19 December, and was evaluated by 10:49.

| At 1M | Greedy alone | Greedy in the reference player | Chain conversion | Chain512 conversion |
|---|---:|---:|---:|---:|
| Control | 379,385 ± 2,406 | 423,541 ± 2,665 | 64.5% | 71.5% |
| F3 | 381,673 ± 2,403 | 419,289 ± 2,649 | 64.5% | 72.4% |
| F3 less the control | +2,289 ± 3,401 | −4,252 ± 3,138 | +0.06 ± 1.13 | +0.93 ± 1.06 |
| P1 less F3 | +16,234 ± 3,383 | +10,765 ± 3,135 | +0.64 ± 1.11 | −1.76 ± 1.05 |
| Yardstick at 1M | +1,420 ± 3,409 | +383 ± 3,121 | −0.91 ± 1.12 | +1.25 ± 1.05 |

- F3 is level with the control at 1M on every outcome, with 8.2% fewer weights. Its lead in chain conversion at 500,000 games (+1.91 ± 1.15) has gone. No whole-game depth-3 comparison was run, as the plan required a chain lead for one.
- P1, F3 plus B8 to 128, leads F3 by +16,234 greedy alone at 1M. The second eight helps greedy play, but as with P1 against the control it does not carry to chain conversion.

**P7 at 500,000 games** (R5's tables, A8 and B8 to 128; F3's weight count). Smoke run passed (3,000 games, peak 5.43 GB); trained 10:52 to 12:11, evaluated by 12:21.

| P7 less | Games | Greedy alone | Greedy in the reference player | Chain conversion | Chain512 conversion |
|---|---:|---:|---:|---:|---:|
| F3: B8 to 128 in place of the central eight | 100,000 | +3,950 ± 1,954 | +1,953 ± 993 | | |
| | 300,000 | +4,292 ± 2,931 | +11,357 ± 2,183 | +3.24 ± 1.19 | −0.51 ± 1.16 |
| | 500,000 | +8,379 ± 3,278 | +8,418 ± 2,785 | −1.21 ± 1.17 | +0.22 ± 1.11 |
| the control | 500,000 | +12,236 ± 3,307 | +11,170 ± 2,784 | +0.70 ± 1.18 | +0.80 ± 1.10 |
| R5: the two eights to 128 | 500,000 | +24,217 ± 3,269 | +17,072 ± 2,753 | +7.90 ± 1.15 | +1.66 ± 1.10 |
| P3: B8 to 128 | 500,000 | +12,224 ± 3,289 | +11,212 ± 2,801 | +5.33 ± 1.19 | −0.13 ± 1.10 |
| Yardstick | 500,000 | +2,763 ± 3,303 | +5,637 ± 2,653 | −1.15 ± 1.17 | −0.80 ± 1.10 |

- P7 is the strongest arm at 500,000 games on greedy play: 348,957 alone and 395,965 in the reference player, against P1's 346,222 and 391,741, with 6% fewer weights than P1 and 8.2% fewer than the control. Its lead over the control in the reference player is four standard errors and twice the yardstick.
- Against F3, at the same weight count, swapping the central eight for B8 to 128 is worth +8,418 ± 2,785 in the reference player. Chain conversion does not move: P7 is level with the control and F3 there.
- R5's loss of chain conversion (−7.21 against the control) is fully recovered by the two eights to 128 (+7.90 against R5). B8 to 128 is what does it: P3, with A8 alone, stayed 4.63 points behind the control.
- Caution: P1 also led the control greedily at 500,000 and 1M but lost to it in whole games at depth 3 (−14,359 ± 9,384). A greedy lead is not yet a depth-3 lead.

**Tuple utilisation** (`logs/learning-*.log`; reads are the average number of tables' weights a board reads from each table, and written is the share of the table's weights trained at least once).

| Table in P7 at 500,000 | Written | Reads a board | Mean coherence |
|---|---:|---:|---:|
| Eight six-cell tables | 29% to 36% | 8.00 each | 0.43 to 0.49 |
| E8-A | 9.2% | 2.43 | 0.598 |
| N9-A, N9-B | 4.5%, 5.0% | 1.81, 2.02 | 0.608, 0.599 |
| A8 to 128 | 12.0% | 3.85 | 0.576 |
| B8 to 128 | 13.4% | 2.61 | 0.561 |

| Checkpoint | Tables | Step: below 8192, 8192, 16384, 32768 | Small-tile share of the step | Small-tile weights written |
|---|---:|---|---|---:|
| F3 at 500,000 | 13 | 1.088, 0.968, 0.996, 1.743 | 16%, 16%, 14%, 10% | 7.3% |
| P7 at 500,000 | 13 | 1.087, 0.942, 0.958, 1.644 | 16%, 16%, 14%, 10% | 7.3% |
| R5 at 500,000 | 11 | 1.023, 0.908, 0.954, 1.726 | 9%, 7%, 6%, 4% | 5.7% |
| F3 at 1M | 13 | 0.767, 0.667, 0.662, 1.309 | 17%, 17%, 14%, 10% | 8.8% |
| Control at 1M | 13 | 0.758, 0.653, 0.672, 1.229 | 18%, 16%, 13%, 10% | 7.7% |

- P7 and F3 share their table count and weight count, and their learning steps match within 6%. P7's gain is not a larger effective step; its two eights to 128 are read often (A8 3.85 a board) and written more widely than the tables they replace.

**Training resources** (session totals; speed varied with what else ran on the laptop).

| Arm | Games | Transitions | Training time | Peak memory | Transitions a second |
|---|---:|---:|---:|---:|---:|
| Control | 500,000 | 4.44B | 1.56 h | 5.7 GB | 790,205 |
| F3 | 500,000 | 4.45B | 1.25 h | 7.1 GB | 986,640 |
| P7 | 500,000 | 4.57B | 1.30 h | 6.2 GB | 978,641 |
| P1 | 500,000 | 4.49B | 1.26 h | 7.3 GB | 986,965 |
| F3 | 1,000,000 | 10.67B | 3.19 h | 7.1 GB | 929,539 |
| Control | 1,000,000 | 10.66B | 3.20 h | 7.6 GB | 926,625 |

**P8 at 500,000 games** (P7 plus 0-1-2-3-4-5-8-9 to 128; P1's weight count). Smoke run passed (3,000 games, peak 5.95 GB); trained 12:21 to 13:47, evaluated by 13:57.

| P8 less | Games | Greedy alone | Greedy in the reference player | Chain conversion | Chain512 conversion |
|---|---:|---:|---:|---:|---:|
| P1: the third eight in place of the central eight | 100,000 | +10,360 ± 1,952 | +2,278 ± 980 | | |
| | 300,000 | +4,565 ± 2,830 | −317 ± 2,052 | +0.94 ± 1.17 | +0.64 ± 1.15 |
| | 500,000 | +2,925 ± 3,280 | +791 ± 2,741 | +1.00 ± 1.15 | −2.21 ± 1.11 |
| P7: the third eight to 128 | 300,000 | −1,176 ± 2,950 | −8,986 ± 2,183 | −4.48 ± 1.21 | +0.19 ± 1.17 |
| | 500,000 | +191 ± 3,272 | −3,433 ± 2,833 | +1.51 ± 1.17 | −2.46 ± 1.11 |
| the control | 500,000 | +12,427 ± 3,291 | +7,736 ± 2,758 | +2.21 ± 1.17 | −1.66 ± 1.13 |
| F3 | 500,000 | +8,570 ± 3,205 | +4,985 ± 2,748 | +0.30 ± 1.16 | −2.24 ± 1.10 |

| P7 less P1 | Games | Greedy alone | Greedy in the reference player | Chain conversion | Chain512 conversion |
|---|---:|---:|---:|---:|---:|
| 6% fewer weights: N9-C and the central eight out | 100,000 | +5,185 ± 1,979 | +2,763 ± 993 | | |
| | 300,000 | +5,741 ± 2,946 | +8,669 ± 2,192 | +5.42 ± 1.19 | +0.45 ± 1.16 |
| | 500,000 | +2,734 ± 3,299 | +4,225 ± 2,791 | −0.51 ± 1.15 | +0.26 ± 1.09 |

- P8 is level with P1 at the same weight count on every outcome at 500,000 games. The third eight, chosen for covering 2.3 times as many late cell pairs as the central eight, does no better than the central eight.
- P8 adds nothing to P7: level greedily, −3,433 ± 2,833 in the reference player, and 6% more weights. P7 also takes P1's place: level with or ahead of P1 at every milestone, with 6% fewer weights.
- The third eight is the least used of P8's three eights to 128: read 2.49 times a board and 9.6% of its weights written, against A8's 3.86 and 12.1% and B8's 2.64 and 13.6%. It is read about as often as the outer eight it overlaps (E8-A, 2.45).
- Coverage, the J2 measure, again ranked a shape above one that played as well. It is not a guide to which eight-cell table to add.

| Table in P8 at 500,000 | Written | Reads a board | Mean coherence |
|---|---:|---:|---:|
| E8-A | 8.9% | 2.45 | 0.598 |
| N9-A, N9-B | 4.3%, 4.9% | | 0.605, 0.597 |
| A8 to 128 | 12.1% | 3.86 | 0.575 |
| B8 to 128 | 13.6% | 2.64 | 0.556 |
| 0-1-2-3-4-5-8-9 to 128 | 9.6% | 2.49 | 0.601 |

| Checkpoint | Tables | Step: below 8192, 8192, 16384, 32768 | Small-tile share of the step | Small-tile weights written |
|---|---:|---|---|---:|
| P1 at 500,000 | 14 | 1.161, 1.008, 0.988, 1.743 | 20%, 19%, 16%, 12% | 7.7% |
| P8 at 500,000 | 14 | 1.117, 0.932, 0.961, 1.808 | 20%, 18%, 15%, 11% | 7.5% |

P8 trained in 1.40 h (4.53B transitions, 901,610 a second) with a peak of 6.1 GB, against P1's 1.26 h and 7.3 GB; the laptop was less quiet during P8.

**Inference speed** (`logs/throughput-phase10.log`, timed from 13:58 on 19 December with nothing else running; one thread; the control first, in the middle and last).

| Architecture | Weights | Tables | Afterstate values a second | Depth-3 decisions a second | Against the control's mean |
|---|---:|---:|---:|---:|---:|
| Control | 288,832,981 | 13 | 2.24M to 2.45M | 1,508, 1,551, 1,541 | 1,533 |
| F3 | 265,256,590 | 13 | 2.36M | 1,596 | +4.1% |
| P7 | 265,256,590 | 13 | 2.31M | 1,572 | +2.5% |
| P1 | 282,033,806 | 14 | 2.16M | 1,532 | −0.1% |
| P8 | 282,033,806 | 14 | 2.19M | 1,510 | −1.5% |

The control's three timings spread by 2.8%, so only F3's gain is clearly beyond the noise. P7 searches at least as fast as the control.

**P7 at 1M games and whole games at depth 3** (requested 20 December). P7 trained from 500,000 games 21:35 to 23:27 on 20 December, was evaluated by 23:31, and played 700 whole games in the reference player at depth 3 on the control's and P1's seeds (0 on) by 00:15 on 21 December (`logs/whole-1000000.log`, `data/screen-whole-p7-1000000.npy`).

| At 1M | Greedy alone | Greedy in the reference player | Chain conversion | Chain512 conversion |
|---|---:|---:|---:|---:|
| P7 | 393,268 ± 2,409 | 433,011 ± 2,784 | 64.3% | 69.6% |
| P7 less the control | +13,883 ± 3,340 | +9,470 ± 3,215 | −0.18 ± 1.14 | −1.89 ± 1.07 |
| P7 less F3 | +11,595 ± 3,453 | +13,723 ± 3,263 | −0.24 ± 1.14 | −2.81 ± 1.06 |
| P7 less P1 | −4,639 ± 3,399 | +2,958 ± 3,336 | −0.88 ± 1.13 | −1.05 ± 1.08 |

| Whole games at depth 3, second network at 1M, 700 games | Score | Reaches a 32768 |
|---|---:|---:|
| Control | 523,522 ± 7,268 | 49.4% |
| P1 | 509,163 ± 7,051 | 46.6% |
| P7 | 517,174 ± 6,981 | 49.0% |
| P7 less the control | −6,348 ± 9,117 | −0.43 ± 2.65 points |
| P7 less P1 | +8,011 ± 8,819 | +2.43 ± 2.57 points |

- P7 has the highest greedy score in the reference player of any arm at 1M (433,011), +9,470 ± 3,215 over the control with 8.2% fewer weights. Its greedy lead held from 500,000 games to 1M.
- In whole games at depth 3 it is level with the control: −6,348 ± 9,117 and −0.43 points of 32768s, under one standard error. Chain conversion predicted this: level at both ages, and chain512 1.89 ± 1.07 points behind at 1M.
- So P7 matches the control at depth 3 with 8.2% fewer weights, and plays better greedily. It is not shown to be a better second network at depth 3. It does better than P1 there (+8,011 ± 8,819), though not by a margin these 700 games can resolve.
- Learning step at 1M: 0.766, 0.659, 0.634, 1.239 (control 0.758, 0.653, 0.672, 1.229); small-tile weights written 8.8%. A8 and B8 to 128 are read 3.84 and 2.58 times a board and 14.4% and 16.5% written. Training to 1M took 3.14 h (10.96B transitions) with a peak of 6.2 GB, against the control's 3.20 h and 7.6 GB.

**Where the exploration leaves the candidates** (500,000 games unless stated; one training seed each).

| Arm | Weights | Greedy in the reference player, less the control | Chain conversion, less the control |
|---|---:|---:|---:|
| P7 | 265,256,590 (−8.2%) | +11,170 ± 2,784 | +0.70 ± 1.18 |
| P8 | 282,033,806 (−2.4%) | +7,736 ± 2,758 | +2.21 ± 1.17 |
| P1 | 282,033,806 (−2.4%) | +6,945 ± 2,782 | +1.21 ± 1.16 |
| F3 | 265,256,590 (−8.2%) | +2,751 ± 2,733 | +1.91 ± 1.15 |
| F3 at 1M | | −4,252 ± 3,138 | +0.06 ± 1.13 |
| P1 at 1M | | +6,512 ± 3,210 | +0.70 ± 1.12 |

P7 is the best candidate: the most greedy play in the reference player at 500,000 games and at 1M, with 8.2% fewer weights. At 1M it is level with the control in whole games at depth 3 (−6,348 ± 9,117), which chain conversion predicted. It is a smaller network of equal depth-3 strength and better greedy strength, not a stronger second network. Second seeds wait for review.

## 11. P7's maturity run to 2M (21 December 2026)

Requested on 21 December: P7 carried on from 1M to 2M on the unchanged recipe, evaluated at 1.5M and 2M against the original Split512 run of the same age (the same 13 tables, recipe and seed; its checkpoints exist at 500,000, 1M, 2M and 3.3M, not 1.5M), with Stream F's fresh control as a further reference where it exists (to 1M); 1,000 whole games at depth 3 at 2M; and the search uplift on identical seeds. No second seed, no change of rate, P8 not extended, nothing merged. P7 trained from 1M 14:51 to 18:47 on 21 December; the whole games and uplift ended at 20:32 (`logs/eval-p7.log`, `logs/eval-historical.log`, `logs/whole-2000000.log`, `logs/uplift.log`).

Definitions. Greedy scores are 4,000 games from seeds 600,000 on, alone and in the reference player. The depth-3 search columns take the chain benchmark's 3,303 boards (from games in which the reference player has made a 16384 and not yet a 32768) and play on from each in the reference player at depth 3: the depth-3 search score is the points added, and the conversion the share of boards from which it makes a 32768 (chain512: the 3,129 boards of the variant with a 512 made). Search uplift is the reference player's depth-3 whole-game score less its greedy score on the same seeds (0 on), game for game (`uplift.py`).

**Each run's own figures, by training age.**

| Run | Games | Greedy score alone | Greedy score in the reference player | Depth-3 search score | Boards reaching 32768 at depth 3: chain | chain512 |
|---|---:|---:|---:|---:|---:|---:|
| Fresh control | 300,000 | 294,638 | 354,026 | 33,104 | 41.6% | 60.9% |
| P7 | 300,000 | 298,475 | 361,215 | 35,688 | 45.4% | 60.9% |
| Original Split512 | 500,000 | 333,957 | 379,159 | 45,200 | 59.2% | 67.6% |
| Fresh control | 500,000 | 336,720 | 384,796 | 44,363 | 58.1% | 66.8% |
| P7 | 500,000 | 348,957 | 395,965 | 44,889 | 58.8% | 67.6% |
| Original Split512 | 1,000,000 | 377,964 | 423,158 | 49,296 | 65.4% | 70.2% |
| Fresh control | 1,000,000 | 379,385 | 423,541 | 48,698 | 64.5% | 71.5% |
| P7 | 1,000,000 | 393,268 | 433,011 | 48,582 | 64.3% | 69.6% |
| P7 | 1,500,000 | 403,206 | 439,541 | 50,612 | 67.3% | 72.8% |
| Original Split512 | 2,000,000 | 401,078 | 439,602 | 50,054 | 66.5% | 71.7% |
| P7 | 2,000,000 | 408,751 | 443,948 | 50,504 | 67.2% | 72.0% |

**P7 less the original Split512 run of the same age** (paired on the same games and boards).

| Games | Greedy score alone | Greedy score in the reference player | Depth-3 search score | Chain | Chain512 |
|---:|---:|---:|---:|---:|---:|
| 500,000 | +14,999 ± 3,287 | +16,807 ± 2,760 | −311 ± 772 | −0.45 ± 1.15 | +0.00 ± 1.13 |
| 1,000,000 | +15,303 ± 3,406 | +9,854 ± 3,246 | −714 ± 737 | −1.09 ± 1.10 | −0.64 ± 1.08 |
| 1.5M against the original at 2M | +2,128 ± 3,390 | −61 ± 3,369 | +557 ± 735 | +0.85 ± 1.10 | +1.02 ± 1.04 |
| 2,000,000 | +7,674 ± 3,393 | +4,347 ± 3,389 | +450 ± 725 | +0.70 ± 1.08 | +0.26 ± 1.05 |

**Whole games at depth 3 and search uplift** (the reference player, seeds 0 on; 700 games at 1M, 1,000 at 2M).

| Second network | Games | Greedy score, same seeds | Depth-3 score | Reaches a 32768 at depth 3 | Search uplift |
|---|---:|---:|---:|---:|---:|
| Reference (Split512 at 6.6M) | 1,000 | 471,477 ± 6,061 | 561,258 ± 6,161 | 58.3% | +89,780 ± 8,532 |
| Fresh control at 1M | 700 | 422,110 ± 6,306 | 523,522 ± 7,268 | 49.4% | +101,412 ± 9,371 |
| P1 at 1M | 700 | 443,288 ± 6,792 | 509,163 ± 7,051 | 46.6% | +65,875 ± 9,706 |
| P7 at 1M | 700 | 431,834 ± 6,635 | 517,174 ± 6,981 | 49.0% | +85,340 ± 9,799 |
| Original Split512 at 2M | 1,000 | 445,912 ± 5,740 | 535,031 ± 6,024 | 52.7% | +89,119 ± 8,258 |
| P7 at 2M | 1,000 | 441,839 ± 5,604 | 538,643 ± 6,100 | 52.7% | +96,804 ± 8,434 |

| Paired | Games | Greedy, same seeds | Depth-3 score | Search uplift |
|---|---:|---:|---:|---:|
| P7 less the original at 2M | 1,000 | −4,073 ± 6,670 | +3,613 ± 7,758 | +7,685 ± 10,249 |
| P7 less the fresh control at 1M | 700 | +9,724 ± 7,673 | −6,348 ± 9,117 | −16,072 ± 11,737 |
| P1 less the fresh control at 1M | 700 | +21,178 ± 7,864 | −14,359 ± 9,384 | −35,538 ± 11,822 |
| P7 at 2M less P7 at 1M | 700 | +9,265 ± 7,777 | | +10,967 ± 12,138 |

**Tuple utilisation and learning step** (`logs/learning-p7-*.log`).

| Checkpoint | Step: below 8192, 8192, 16384, 32768 | Small-tile share of the step | Mean coherence: six-cell, small-tile | Small-tile weights written |
|---|---|---|---|---:|
| P7 at 500,000 | 1.087, 0.942, 0.958, 1.644 | 16%, 16%, 14%, 10% | 0.459, 0.587 | 7.3% |
| P7 at 1M | 0.766, 0.659, 0.634, 1.239 | 18%, 16%, 14%, 10% | 0.422, 0.565 | 8.8% |
| P7 at 1.5M | 0.621, 0.504, 0.502, 1.081 | 18%, 17%, 14%, 10% | 0.397, 0.550 | 9.9% |
| P7 at 2M | 0.513, 0.450, 0.424, 0.877 | 19%, 17%, 15%, 11% | 0.379, 0.541 | 10.8% |
| Fresh control at 1M | 0.758, 0.653, 0.672, 1.229 | 18%, 16%, 13%, 10% | 0.420, 0.566 | 7.7% |

**Training resources.** P7 to 2M: 24.57B transitions in 6.94 h of training, peak 6.2 GB; the original run to 2M: 23.98B in 5.77 h, peak 6.6 GB (on another machine state; the throughput table in section 10 is the like-for-like speed).

**What the maturity run shows.**

- P7's greedy lead over the original run of the same age is largest early and narrows with training: about +15,000 alone at 500,000 and 1M, +7,674 ± 3,393 at 2M; in the reference player +16,807, +9,854, then +4,347 ± 3,389.
- Its depth-3 strength is level with the original at every age measured: the depth-3 search score and both conversions are within one standard error at 500,000, 1M and 2M, and the whole games at 2M are level (+3,613 ± 7,758; a 32768 in 52.7% of games for both).
- The search uplift gap that P7 showed against the control at 1M (−16,072 ± 11,737) is gone at 2M (+7,685 ± 10,249 against the original). Its greedy lead no longer comes with a smaller gain from search. Neither difference is beyond the noise.
- So at 2M P7 matches the original Split512 run at depth 3 with 8.2% fewer weights and slightly better greedy play. It does not yet beat it. It also reached the original's 2M strength by 1.5M on every evaluated measure.
- The learning step falls with age as in every run (0.513 at 2M against 0.766 at 1M), and the small-tile tables' share of it holds at 15% to 19%.
- On request after these results, P7 carried on to 3.3M, the original run's next checkpoint and the last age at which its recipe is P7's (section 12).

## 12. P7 to 3.3M (21 to 22 December 2026)

Requested on 21 December, if the 2M result held (it did): P7 carried on from 2M to 3.3M on the unchanged recipe, against the original Split512 run at 3.3M (`stall_3300000.npz`, the end of its first phase, after which its recipe changed). The same evaluation as at 2M (`maturity33.sh`). The original was evaluated 20:32 to 22:08 on 21 December (slow: the laptop slept in the seconds between the 2M and 3.3M scripts and ran it in background wakes until woken; the figures are unaffected); P7 trained from 22:08 to 03:05, and the whole games and uplift ended at 04:28 on 22 December.

**Each run's own figures at 3.3M, with P7 at 2M.**

| Run | Games | Greedy score alone | Greedy score in the reference player | Depth-3 search score | Boards reaching 32768 at depth 3: chain | chain512 |
|---|---:|---:|---:|---:|---:|---:|
| P7 | 2,000,000 | 408,751 | 443,948 | 50,504 | 67.2% | 72.0% |
| Original Split512 | 3,300,000 | 412,791 | 452,728 | 51,716 | 68.8% | 73.7% |
| P7 | 3,300,000 | 414,722 | 461,277 | 51,963 | 69.2% | 74.4% |
| P7 less the original at 3.3M | | +1,931 ± 3,374 | +8,549 ± 3,537 | +247 ± 732 | +0.45 ± 1.09 | +0.64 ± 1.04 |
| P7 at 3.3M less P7 at 2M | | +5,971 ± 3,313 | +17,329 ± 3,495 | +1,459 ± 743 | +2.03 ± 1.11 | +2.36 ± 1.03 |

**Whole games at depth 3 and search uplift at 3.3M** (1,000 games, seeds 0 on, the reference player).

| Second network | Greedy score, same seeds | Depth-3 score | Reaches a 32768 at depth 3 | Search uplift |
|---|---:|---:|---:|---:|
| Reference (Split512 at 6.6M) | 471,477 ± 6,061 | 561,258 ± 6,161 | 58.3% | +89,780 ± 8,532 |
| Original Split512 at 3.3M | 453,797 ± 5,821 | 552,834 ± 6,180 | 56.3% | +99,038 ± 8,456 |
| P7 at 3.3M | 454,777 ± 5,923 | 547,803 ± 5,975 | 56.5% | +93,026 ± 8,364 |
| P7 less the original | +980 ± 6,943 | −5,032 ± 7,573 | +0.20 ± 2.08 points | −6,011 ± 10,331 |

**Learning at 3.3M.** Step 0.394, 0.300, 0.311, 0.768 (2M: 0.513, 0.450, 0.424, 0.877); small-tile share 20%, 20%, 17%, 11%; small-tile weights written 12.5%. A8 and B8 to 128 now have 20.4% and 24.4% of their weights written, E8-A 14.0%, the nines 7.6% and 8.6%. Training to 3.3M: 42.69B transitions in 11.89 h, peak 6.2 GB; the original 41.87B in 10.36 h, peak 6.6 GB.

**What the run to 3.3M shows.**

- P7 at 3.3M is the strongest greedy player in the stream: 461,277 in the reference player, +8,549 ± 3,537 over the original of the same age (2.4 standard errors).
- At depth 3 it is level with the original at 3.3M, as at 2M: on the chain boards (+247 ± 732 points, +0.45 points of conversion) and in 1,000 whole games (−5,032 ± 7,573; a 32768 in 56.5% against 56.3%).
- On the seeds of the whole games the two greedy players are level (+980 ± 6,943), so the reference player's 8,549 greedy lead on seeds 600,000 on does not show on seeds 0 to 999; the uplift difference (−6,011 ± 10,331) is within the noise.
- Across 500,000, 1M, 2M and 3.3M, P7 has matched the original Split512 run at depth 3 at every age, with 8.2% fewer weights and a greedy lead that is real at most ages. It has not beaten it at depth 3 at any age. Both reach about 98% of the reference player's depth-3 score at 3.3M, against its second network's 6.6M games and four-phase recipe.
- Stopped for review. Nothing is promoted, merged or extended further; no second seed, rate change or P8 extension.

## 13. P7 through the later phases by the original's stall rule (22 to 23 December 2026)

Requested on 22 December: P7 carried on through the original Split512 run's later phases, which change phase by that run's own stall rule, not at fixed ages (`stall.py`, from scripts/methods.py: every 100,000 games, a gain under 3,000 in score and under 0.5 points in the 32768 rate over 500,000 games, each smoothed over 50,000; floors 1.5M then 1M; a stall in the last phase ends the run). Replayed on the original's history the rule gives its stalls exactly: 3.3M, 4.6M, 5.6M, the end at 6.6M, and would-have points at 5.2M and 6.1M. P7 had trained to 3.3M at 0.02, 100,000 games past its rule-based stall at 3.2M, so its second phase starts at 3.3M, the original's own start. `maturity_stall.sh` ran from 11:49 on 22 December to 04:35 on 23 December; P7 trained 3.3M to 6.4M in 13.18 h, peak 5.5 GB.

**Phase changes.** P7 left each phase earlier than the original. In both later phases P7's 32768 gain fell under the threshold first and its score gain followed.

| Phase (rate) | Original: start to stall | P7: start to stall | P7: would-have points |
|---|---|---|---|
| 2 (0.02, coherence sums reset) | 3.3M to 4.6M | 3.3M to 4.4M | 3.8M (the reset dip inside the window) |
| 3 (0.005) | 4.6M to 5.6M (would have at 5.2M) | 4.4M to 5.4M | 5.0M, 5.1M, 5.2M, 5.3M |
| 4 (0.00125) | 5.6M to 6.6M, the end (would have at 6.1M) | 5.4M to 6.4M, the end | 5.9M, 6.0M, 6.1M, 6.2M, 6.3M |

**Training games.** P7 has reached a 32768 in fewer of its own training games than the original of the same age at every check from 3.8M, and from 4.3M by 2 to 4 points (50,000-game means, about 7 to 13 standard errors), while its score is level within about 2,000. This does not carry over to the reference player (below).

**Each run's own figures** (4,000 greedy games from seeds 600,000; depth 3 from the chain and chain512 boards).

| Run | Games | Greedy score alone | Greedy score in the reference player | Depth-3 search score | Boards reaching 32768 at depth 3: chain | chain512 |
|---|---:|---:|---:|---:|---:|---:|
| P7, end of phase 1 | 3,300,000 | 414,722 | 461,277 | 51,963 | 69.2% | 74.4% |
| P7, end of phase 2 | 4,400,000 | 424,237 | 469,085 | 52,208 | 69.6% | 72.5% |
| P7 | 4,600,000 | 424,591 | 478,277 | 52,143 | 69.5% | 75.0% |
| P7, end of phase 3 | 5,400,000 | 425,190 | 481,684 | 52,889 | 70.7% | 74.3% |
| P7 | 5,600,000 | 423,145 | 475,993 | 52,253 | 69.8% | 75.1% |
| P7, the end | 6,400,000 | 423,828 | 476,463 | 53,196 | 71.1% | 73.4% |
| Original, end of phase 1 | 3,300,000 | 412,791 | 452,728 | 51,716 | 68.8% | 73.7% |
| Original, end of phase 2 | 4,600,000 | 419,819 | 471,912 | 53,433 | 71.3% | 74.2% |
| Original, would have ended phase 3 | 5,200,000 | 427,885 | 472,445 | 53,623 | 71.6% | 76.2% |
| Original, end of phase 3 | 5,600,000 | 429,747 | 477,927 | 52,777 | 70.4% | 75.0% |
| Original, would have ended phase 4 | 6,100,000 | 428,244 | 470,416 | 53,392 | 71.3% | 74.8% |
| Original, the end (the reference player's second network) | 6,600,000 | 421,392 | 477,660 | 53,501 | 71.4% | 75.3% |

**P7 less the original, game for game** (± one standard error; conversions in points).

| Comparison | Greedy alone | In the reference player | Depth-3 search score | Chain | Chain512 |
|---|---:|---:|---:|---:|---:|
| Same age, 4.6M | +4,772 ± 3,241 | +6,364 ± 3,619 | −1,290 ± 716 | −1.82 ± 1.07 | +0.77 ± 1.04 |
| Same age, 5.6M | −6,602 ± 3,190 | −1,934 ± 3,610 | −524 ± 725 | −0.61 ± 1.08 | +0.06 ± 1.01 |
| Phase-2 ends: 4.4M less 4.6M | +4,418 ± 3,219 | −2,828 ± 3,575 | −1,225 ± 714 | −1.70 ± 1.07 | −1.76 ± 1.04 |
| Phase-3 ends: 5.4M less 5.6M | −4,557 ± 3,180 | +3,757 ± 3,637 | +112 ± 722 | +0.30 ± 1.08 | −0.77 ± 1.04 |
| Would-have points: 5.4M less 5.2M | −2,695 ± 3,252 | +9,239 ± 3,665 | −734 ± 715 | −0.94 ± 1.07 | −1.89 ± 1.01 |
| Would-have points: 6.4M less 6.1M | −4,416 ± 3,182 | +6,047 ± 3,612 | −196 ± 710 | −0.12 ± 1.06 | −1.44 ± 1.03 |
| The ends: 6.4M less 6.6M | +2,435 ± 3,203 | −1,197 ± 3,675 | −305 ± 698 | −0.21 ± 1.04 | −1.95 ± 1.01 |
| P7's phase 2: 4.4M less 3.3M | +9,515 ± 3,158 | +7,808 ± 3,525 | +245 ± 720 | +0.36 ± 1.07 | −1.89 ± 1.03 |
| P7's phase 3: 5.4M less 4.4M | +953 ± 3,154 | +12,600 ± 3,572 | +681 ± 714 | +1.09 ± 1.07 | +1.79 ± 1.02 |
| P7's phase 4: 6.4M less 5.4M | −1,362 | −5,221 | +307 | +0.4 | −0.9 |

(The last row is the difference of the figures above, without a paired error.)

**Whole games at depth 3 and search uplift at the end** (2,000 games, seeds 0 on, the reference player).

| Second network | Greedy score, same seeds | Depth-3 score | Reaches a 32768 at depth 3 | Search uplift |
|---|---:|---:|---:|---:|
| Reference (the original at 6.6M) | 474,733 ± 4,365 | 564,489 ± 4,350 | 58.9% | +89,756 ± 6,068 |
| P7 at 6.4M | 474,078 ± 4,344 | 560,376 ± 4,349 | 57.9% | +86,298 ± 6,260 |
| P7 less the reference | −655 ± 5,071 | −4,113 ± 5,447 | −1.0 points | −3,458 ± 7,456 |

On the first 1,000 seeds the reference's figures are 561,258 and 58.3% (sections 11 and 12); over 2,000 they are 564,489 and 58.9%.

**Learning.** The effective step, one update's move of a board's own value as a share of its error, falls with each rate cut: 0.0061, 0.0047, 0.0054 and 0.0142 (below 8192, 8192, 16384, 32768) at 4.4M and rate 0.02; 0.0016, 0.0013, 0.0016 and 0.0036 at 5.4M and 0.005; 0.0005, 0.0005, 0.0005 and 0.0010 at 6.4M and 0.00125. Section 12's step by stage (below 8192, 8192, 16384, 32768): 0.307, 0.237, 0.269, 0.712 at 4.4M; 0.322, 0.267, 0.317, 0.725 at 5.4M; 0.415, 0.362, 0.384, 0.767 at 6.4M; the small-tile tables' share of it 25% to 36% throughout.

**What the later phases show.**

- P7 ends level with the original Split512 run: in 2,000 whole games at depth 3 −4,113 ± 5,447 against the reference player (57.9% of games reaching 32768 against 58.9%), greedy on the same seeds −655 ± 5,071, uplift −3,458 ± 7,456. Every difference is within one standard error. It gets there with 8.2% fewer weights and 200,000 fewer training games.
- It is not a tangible improvement. P7 does not replace the reference player's second network.
- The two runs reach the same place by different routes. The original made its depth-3 gain in phase 2 (+1,717 in depth-3 search score, 3.3M to 4.6M) and none after. P7 gained little at depth 3 in phase 2, losing its 3.3M lead in the reference player (−2,828 ± 3,575 at the phase-2 ends), and made it up in phase 3 (+12,600 ± 3,572 in the reference player, +681 ± 714 in depth-3 search score).
- P7's best network is its phase-3 end (5.4M): 481,684 in the reference player, +4,024 ± 3,604 over the reference player's second network (1.1 standard errors), with depth 3 level (−612 ± 709). Phase 4 added nothing measurable to either run.
- P7's lower 32768 rate in its own training games sits in standalone play. In the reference player, where the main network plays to the first 16384, it does not show. That fits P7's standalone deficit at the phase-3 ends (−4,557 ± 3,180) beside its lead in the reference player (+3,757 ± 3,637).
- Across every age and phase, P7 has matched the original Split512 run at depth 3 and never beaten it. Its greedy lead in the reference player was real at 3.3M (2.4 standard errors) and is within the noise at the end.
- Nothing is promoted, merged or extended; no second seed. Every checkpoint is kept: P7 at 4.4M, 4.6M, 5.4M, 5.6M and 6.4M as `games_G.npz`, and `latest.npz` at 6.4M with its coherence sums.
