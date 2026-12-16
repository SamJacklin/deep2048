# Stream J: systematic n-tuple architecture optimisation

Status at 06:50 GMT on 16 December 2026, 14 hours 55 minutes into a 24-hour budget. The diagnostics (J1, J2), the configurable trainer (J3) and the choice of geometries are finished. All four removal arms and six factorial arms (every cell but F8, the staircase nine to 128) have trained to 500,000 games and been evaluated; F8 and two allocation candidates are queued, so most answers that depend on training are still pending. Nothing is promoted and the reference player is unchanged.

Three kinds of statement are kept apart throughout:

- **Measured**: a number read off the existing weights, the boards or a trained arm.
- **Interpretation**: what I take the measurements to mean.
- **Open**: a hypothesis the measurements suggest and do not test.

## Verdict so far

- The 13 tables are what the assignment says they are: 288,832,981 weights, checked in code, in both reference checkpoints and in the original manifests.
- The eight six-cell tables carry the player. The five small-tile tables together supply about 3% of a board's value, and leaving all five out changes fewer moves than leaving out one six-cell table.
- Among the small-tile tables the outer eight (E8-A) matters most and the 3x3 square nine (N9-C) and the central eight (E8-B) matter least, on every measure, at greedy and at depth 3. N9-C is the nine removed in arm R1.
- The outer eight is not redundant with the two nines that contain it. In the last stretch before a 32768 it is the only small-tile table read on 21% to 30% of boards, because the nines' ninth cell holds a tile above 64 there.
- Which new shape covers most depends on the tile limit between 64 and 128 and not between 32 and 64. At a limit of 64 the present five tables leave almost nothing uncovered: the best new table adds 1.5% of late cell pairs, against 4.8% at a limit of 128.
- First trained result: removing the outer eight costs about 6 points of chain conversion at 300,000 and at 500,000 games, as the diagnostics predicted.
- Second: removing N9-C, 14% of the weights, costs nothing measurable at 500,000 games in the reference player or in either conversion benchmark, also as predicted. Its greedy score alone is 6,445 ± 3,253 lower, about two standard errors.
- The central eight (R3) can go as N9-C can: without it the arm is level with the control at 500,000 games in greedy score alone (-1,061 ± 3,294) and in both conversions (+0.30 ± 1.18 and +0.19 ± 1.09 points). Its 6,167 deficit in the reference player's greedy score is the size of the yardstick's own.
- Removing both eights (R4) is the only removal behind the control on every measure at 500,000 games: 3.36 points of each conversion and about 8,000 of greedy score. Over the four arms that keep or remove each eight, keeping the outer one is worth 5.07 ± 0.84 points of chain conversion and keeping the central one -1.71 ± 0.83.
- Third: an eight-cell table to 64 added back to that 12-table network does not help at 500,000 games in either geometry. Geometry A's (F1) is level with R1; the staircase's (F2) converts 3.8 ± 1.2 points fewer chain boards than R1, the opposite of what its coverage score suggested.
- Fourth: the same geometry-A eight read to 128 instead of 64 (F3) is the first addition that helps. At 500,000 games it scores 10,303 ± 3,254 more alone than R1 and converts 2.94 ± 1.16 points more chain boards, and against the same table to 64 it is +8,856 ± 3,195 and +3.39 ± 1.18 points. It is level with or slightly ahead of the control on all four measures with 8.2% fewer weights.
- Fifth: the staircase eight gains from 128 too (F4). Over both geometries, reading an eight-cell table to 128 instead of 64 is worth +6,799 ± 2,255 of greedy score alone and +4.50 ± 0.84 points of chain conversion at 500,000 games. To 128 the two geometries are level, and the geometry by tile-limit interaction is not distinguishable from zero.
- Sixth: the staircase nine to 64 in N9-C's place (F6, the control's weight count) has the highest greedy score alone of any arm at 500,000 games (346,264, +9,543 ± 3,299 on the control, +15,989 ± 3,304 on R1) and converts 4.06 ± 1.19 points fewer chain boards than the control. Both staircase tables to 64 (F2, F6) lose 3 to 4 points of chain conversion against their geometry-A counterparts: -3.71 ± 0.85 averaged, which clears the multiple-comparison threshold.
- Seventh: geometry A's nine read to 128 (F7, 382.7 million weights, a third more than the control) scores 13,003 ± 3,267 more alone than R1 at 500,000 games and converts no more chain boards (-0.82 ± 1.17 points). Against the eight-cell version to 128 (F3), with 117 million more weights, it is 3.75 ± 1.18 points of chain conversion behind. The nine-cell additions raise greedy score alone; only the eights to 128 raise conversion too.
- Two trainings of the same architecture and seed differ by up to 5,600 points of greedy score in the reference player and about 1 point of conversion (section 4). Differences of that size between arms are not evidence of anything.
- Coverage is a screen. Whether a new table changes playing strength is what the factorial arms measure, and none has reported yet.

## The eleven questions

| # | Question | Answer so far | Basis |
|---|---|---|---|
| 1 | Which existing tables are distinctive? | All eight six-cell tables, then E8-A, N9-A and N9-B. E8-B and N9-C are the least distinctive | Measured on the present weights (section 1.3 to 1.5) |
| 2 | Are the eight-cell tables redundant? | E8-A is not: it is read where the nines are not, and an arm trained without it converts 6 points fewer chain boards at 500,000 games. E8-B nearly is: it covers little that is its own, is unread in the final chain, and an arm trained without it matches the control's conversion at 500,000 games (+0.30 ± 1.18 points) while scoring 6,167 ± 2,620 lower in the reference player, the yardstick's size. With both removed the arm is behind on every measure (3.36 points of each conversion). Over the four combinations, the outer eight kept is worth +5.07 ± 0.84 points of chain conversion and the central eight -1.71 ± 0.83 | Measured coverage; R2, R3, R4 trained, one seed each |
| 3 | Are the nine-cell tables redundant? | N9-A and N9-B are not (7.6% and 4.7% of late cell pairs are theirs alone). N9-C nearly is (0.65%), and an arm trained without it matches the control at 500,000 games in the reference player (-136 ± 2,693) and in chain conversion (-1.03 ± 1.16 points); alone it scores 6,445 ± 3,253 lower | Measured coverage; R1 trained |
| 4 | How important is support for the 128 tile? | In the present weights, modest and early: the eight-cell reads that hold a 128 decide 13% of greedy moves below the 8192 and 0.1% in the final chain. For a new table the limit matters more than the shape: 128 roughly triples what it adds. In training, an eight-cell table read to 128 instead of 64 is worth +6,799 ± 2,255 of greedy score alone and +4.50 ± 0.84 points of chain conversion at 500,000 games, averaged over two geometries, and positive in each. At nine cells in geometry A the limit raises greedy score alone (+6,558 ± 3,287) and not chain conversion (-1.85 ± 1.18). F8 pending | Measured; F1 to F4, F7 trained, one seed a cell |
| 5 | Does the best geometry depend on the tile limit? | In coverage, yes between 64 and 128 (rank correlation +0.61 and +0.69), no between 32 and 64 (+0.98 and +0.99). In training, no: at eight cells the geometry by limit interaction is +2.21 ± 1.65 points of chain conversion at 500,000 games and changes sign between 300,000 and 500,000. Nine cells: pending | Measured coverage; F1 to F4 trained |
| 6 | Does it depend on tuple length? | In coverage, partly: an eight-cell shape's rank and its best nine-cell extension's correlate +0.56 to +0.75. In training, to 64, not established: the geometry by length interaction is +7,676 ± 4,683 of greedy score alone and -0.70 ± 1.68 points of chain conversion at 500,000 games. To 128 in geometry A, nine cells are 3.75 ± 1.18 points of chain conversion behind eight. Geometry B to 128: pending (F8) | Measured coverage; F1, F2, F3, F6, F7 and the control trained |
| 7 | Which new geometries are complementary? | The staircase family at both lengths, and at 128 the strip with a three-cell second row and a tail (0-1-2-3-4-5-6-9 and its nine-cell extension) | Measured coverage (section 2) |
| 8 | Equivalent strength with fewer weights? | So far yes at 500,000 games for the 12 tables without N9-C (14% fewer weights) on every measure but greedy score alone, where it trails by about two standard errors. The same holds without the central eight (R3, 5.8% fewer), which is level on conversion and greedy score alone and 6,167 ± 2,620 behind in the reference player. Not without both eights (R4, 11.6% fewer): behind on every measure. Not established beyond 500,000 games | R1, R3, R4 trained, one seed each |
| 9 | Stronger at similar memory? | Not established. At the control's own weight count, the staircase nine in N9-C's place (F6) scores 9,543 ± 3,299 more alone at 500,000 games and converts 4.06 ± 1.19 points fewer chain boards: stronger on one measure, weaker on another. The two arms with an eight to 128 in place of N9-C (F3, F4) are ahead of the control on all four measures with 8.2% fewer weights, each inside the yardstick. F7, F8 pending | F1 to F4, F6 trained, one seed |
| 10 | Which architecture deserves maturity training? | Pending | |
| 11 | Do the learning dynamics suggest a principled learning-rate experiment? | Not for these arms: removing or swapping one small-tile table moves the size of a board's update by 2% to 5%. One would be justified for a collection with many more small tables (section 1.6) | Measured; interpretation |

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

Throughput: pending (`logs/throughput.log`, and the training logs).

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

| Arm | Small-tile tables | Weights | State |
|---|---|---:|---|
| R5 | E8-A, N9-A, N9-B | 231,702,158 (19.8% fewer than the control) | queued to 500,000 games behind P1 and P3, after a smoke run; preflight passes |

R5 is from zero on the same recipe, seed and milestones as every other arm, with the same benchmarks and checkpoints kept. What it is for:

- **Do the two removals interact?** The control, R3, R1 and R5 keep or remove N9-C and the central eight in every combination. The interaction is what N9-C adds with the central eight less without it (the control less R1, less R3 less R5); `results.py` prints it with each table's worth with and without the other.
- **What does P3's replacement eight add?** P3 is R5 with geometry A's eight to 128 added (248,479,374 weights), so P3 less R5 isolates that table, as F3 less R1 does on R1's tables.
- Direct comparisons with R0, R1, R3 and P3 of the same age, game for game and board for board.

R5 is not promoted and not extended past 500,000 games until the allocation results have been reviewed.

Pending, each to 500,000 games: F8, then the two allocation candidates, then R5.

## 5. The factorial (J5)

F5 is the control, already trained, and R1 is the background every cell is measured against. F8's 3,000-game smoke run peaked at 8.0 GB, so F7 and F8 (nine cells to 128, 382,697,102 weights) fit in 16 GB and are queued after the other arms. The effects and interactions (J5.4) need at least two cells that differ in one factor; `results.py` prints them as the cells report.

What the added table is worth: each cell less R1 of the same age, game for game and board for board, ± one standard error. One training seed a cell.

| Cell | Added to R1 | Weights | Games | Greedy alone | Greedy in the reference player | Chain conversion, points | Chain512 conversion, points |
|---|---|---:|---:|---:|---:|---:|---:|
| F1 | A8 to 64 | 254,244,175 | 100,000 | +8,489 ± 1,958 | +5,853 ± 992 | | |
| | | | 300,000 | +8,186 ± 2,864 | +433 ± 2,081 | -5.03 ± 1.19 | -3.20 ± 1.17 |
| | | | 500,000 | +1,447 ± 3,221 | +1,804 ± 2,699 | -0.45 ± 1.19 | +1.09 ± 1.10 |
| F2 | B8 to 64 | 254,244,175 | 100,000 | -3,918 ± 1,899 | +5,925 ± 986 | | |
| | | | 300,000 | -3,683 ± 2,881 | -6,184 ± 1,973 | -4.09 ± 1.18 | -4.38 ± 1.15 |
| | | | 500,000 | +3,314 ± 3,287 | -5,615 ± 2,678 | -3.81 ± 1.19 | +0.16 ± 1.12 |
| F3 | A8 to 128 | 265,256,590 | 100,000 | +4,021 ± 1,989 | +5,949 ± 994 | | |
| | | | 300,000 | +13,615 ± 2,951 | +1,392 ± 2,067 | -0.18 ± 1.18 | -1.63 ± 1.16 |
| | | | 500,000 | +10,303 ± 3,254 | +2,888 ± 2,697 | +2.94 ± 1.16 | +1.60 ± 1.12 |
| F4 | B8 to 128 | 265,256,590 | 100,000 | +5,486 ± 1,980 | +5,956 ± 973 | | |
| | | | 300,000 | +10,493 ± 2,899 | +660 ± 2,049 | -5.54 ± 1.15 | -2.94 ± 1.15 |
| | | | 500,000 | +8,056 ± 3,308 | +2,830 ± 2,671 | +1.79 ± 1.17 | +1.09 ± 1.12 |
| F5 (control) | A9 to 64 | 288,832,981 | 100,000 | +1,991 ± 1,945 | +7,593 ± 1,008 | | |
| | | | 300,000 | +14,070 ± 2,978 | +5,561 ± 2,123 | -0.70 ± 1.17 | -2.14 ± 1.14 |
| | | | 500,000 | +6,445 ± 3,253 | +136 ± 2,693 | +1.03 ± 1.16 | +1.02 ± 1.12 |

| F6 | B9 to 64 | 288,832,981 | 100,000 | -1,341 ± 1,927 | +5,762 ± 990 | | |
| | | | 300,000 | +10,711 ± 2,928 | +3,867 ± 2,127 | -0.48 ± 1.17 | -1.31 ± 1.15 |
| | | | 500,000 | +15,989 ± 3,304 | +2,891 ± 2,712 | -3.03 ± 1.20 | +0.67 ± 1.10 |

| F7 | A9 to 128 | 382,697,102 | 100,000 | +1,942 ± 1,921 | +9,863 ± 996 | | |
| | | | 300,000 | +10,678 ± 2,894 | +5,159 ± 2,099 | -0.58 ± 1.18 | -2.91 ± 1.15 |
| | | | 500,000 | +13,003 ± 3,267 | +5,163 ± 2,707 | -0.82 ± 1.17 | +0.06 ± 1.12 |

Measured, F1: an eight-cell table of geometry A to 64 (5.8 million weights) added to R1 helps early (about 8,000 alone and 6,000 in the reference player at 100,000 games) and is not distinguishable from R1 on any measure at 500,000 games. At 300,000 games it converts 5 points fewer chain boards than R1 and by 500,000 the difference is gone.

Measured, F2: the staircase eight to 64 added to R1 is level with R1 in greedy score alone and in chain512 conversion at 500,000 games, and behind it in chain conversion (-3.81 ± 1.19 points) and in the reference player's greedy score (-5,615 ± 2,678). The chain deficit is there at 300,000 games too (-4.09 ± 1.18).

Measured, F3: geometry A's eight read to 128 added to R1 scores 10,303 ± 3,254 more alone at 500,000 games (13,615 ± 2,951 at 300,000) and converts 2.94 ± 1.16 points more chain boards. Against the control, which has the nine-cell version to 64 and 23.6 million more weights, it is +3,857 ± 3,278 alone, +2,751 ± 2,733 in the reference player, +1.91 ± 1.15 points of chain conversion and +0.58 ± 1.11 of chain512: ahead on all four and inside the yardstick on all four.

Measured, F4: the staircase eight read to 128 added to R1 scores 8,056 ± 3,308 more alone at 500,000 games and converts 1.79 ± 1.17 points more chain boards. Against the control it is +1,611 ± 3,323 alone, +2,694 ± 2,722 in the reference player, +0.76 ± 1.18 and +0.06 ± 1.12 points of conversion. At 300,000 games it converted 5.54 ± 1.15 points fewer chain boards than R1, a dip that is gone by 500,000, as F1's was.

Measured, F6: the staircase nine to 64 added to R1 scores 15,989 ± 3,304 more alone at 500,000 games, the largest gain of any cell, and 10,711 ± 2,928 more at 300,000. In chain conversion it is 3.03 ± 1.20 points behind R1 and 4.06 ± 1.19 behind the control; at 300,000 games it was level with both. Chain512 conversion and the reference player's greedy score are level.

Measured, F7: geometry A's nine read to 128 added to R1 scores 13,003 ± 3,267 more alone at 500,000 games and 5,163 ± 2,707 more in the reference player, and is level with R1 in both conversions. Against the control (the same nine cells to 64, 93.9 million fewer weights) it is +6,558 ± 3,287 alone, +5,026 ± 2,764 in the reference player, -1.85 ± 1.18 and -0.96 ± 1.11 points of conversion. Its peak memory in training was 7.4 GB and its resumable checkpoint 4.59 GB before compression.

Differences among the seven cells trained so far, at 500,000 games (the full table for every age is in `logs/results.log` and `data/contrasts.csv`):

| Difference | Greedy alone | Greedy in the reference player | Chain conversion, points | Chain512 conversion, points |
|---|---:|---:|---:|---:|
| Geometry, B less A, at eight cells to 64 (F2 less F1) | +1,867 ± 3,210 | -7,418 ± 2,670 | -3.36 ± 1.19 | -0.93 ± 1.12 |
| Geometry, B less A, at eight cells to 128 (F4 less F3) | -2,247 ± 3,314 | -58 ± 2,720 | -1.15 ± 1.17 | -0.51 ± 1.11 |
| Tile limit, 128 less 64, at geometry A, eight cells (F3 less F1) | +8,856 ± 3,195 | +1,084 ± 2,751 | +3.39 ± 1.18 | +0.51 ± 1.13 |
| Tile limit, 128 less 64, at geometry B, eight cells (F4 less F2) | +4,742 ± 3,275 | +8,445 ± 2,684 | +5.60 ± 1.18 | +0.93 ± 1.11 |
| Eight cells, tile limit averaged over geometry | +6,799 ± 2,255 | +4,765 ± 1,922 | +4.50 ± 0.84 | +0.72 ± 0.79 |
| Eight cells, geometry averaged over tile limit | -190 ± 2,294 | -3,738 ± 1,890 | -2.26 ± 0.84 | -0.72 ± 0.79 |
| Eight cells, interaction: the geometry difference to 128 less to 64 | -4,114 ± 4,639 | +7,361 ± 3,843 | +2.21 ± 1.65 | +0.42 ± 1.59 |
| Geometry, B less A, at nine cells to 64 (F6 less control) | +9,543 ± 3,299 | +2,754 ± 2,729 | -4.06 ± 1.19 | -0.35 ± 1.10 |
| Length, nine less eight cells, at geometry B to 64 (F6 less F2) | +12,675 ± 3,337 | +8,506 ± 2,727 | +0.79 ± 1.19 | +0.51 ± 1.11 |
| To 64, geometry averaged over length | +5,705 ± 2,261 | -2,332 ± 1,898 | -3.71 ± 0.85 | -0.64 ± 0.79 |
| To 64, length averaged over geometry | +8,837 ± 2,358 | +3,419 ± 1,914 | +1.14 ± 0.81 | +0.22 ± 0.79 |
| To 64, interaction: the geometry difference at nine cells less at eight | +7,676 ± 4,683 | +10,173 ± 3,840 | -0.70 ± 1.68 | +0.58 ± 1.56 |
| Tile limit, 128 less 64, at geometry A, nine cells (F7 less control) | +6,558 ± 3,287 | +5,026 ± 2,764 | -1.85 ± 1.18 | -0.96 ± 1.11 |
| Length, nine less eight cells, at geometry A to 128 (F7 less F3) | +2,701 ± 3,279 | +2,275 ± 2,755 | -3.75 ± 1.18 | -1.53 ± 1.13 |
| Geometry A, tile limit averaged over length | +7,707 ± 2,269 | +3,055 ± 1,961 | +0.77 ± 0.84 | -0.22 ± 0.79 |
| Geometry A, length averaged over tile limit | +3,850 ± 2,345 | +304 ± 1,915 | -1.14 ± 0.82 | -0.80 ± 0.78 |
| Geometry A, interaction: the tile-limit difference at nine cells less at eight | -2,298 ± 4,629 | +3,942 ± 3,878 | -5.24 ± 1.66 | -1.47 ± 1.59 |
| Length, nine less eight cells, at geometry A to 64 (control less F1) | +4,999 ± 3,310 | -1,667 ± 2,696 | +1.48 ± 1.15 | -0.06 ± 1.11 |

Interpretation:

- At a limit of 64, geometry A's cells are already covered by the other four small-tile tables, in eight cells as in nine. Neither F1 nor the control is distinguishable from R1 beyond the yardstick. This is the coverage measure's prediction for geometry A.
- The staircase was chosen because it adds most cell pairs to R1's collection, and at eight cells to 64 it does not play better for it: it is 3 to 4 points of chain conversion behind both R1 and F1, at two ages. That is three standard errors and three times the yardstick's difference, on one seed. I read it as "no gain, possibly a small loss", not as an established loss: F1 itself sat 5 points behind R1 at 300,000 games and level at 500,000.
- Reading to 128 is what helps. The same eight cells that add nothing to 64 (F1) add about 9,000 of greedy score alone and 3 points of chain conversion to 128 (F3), three times the yardstick on both, at 11 million more weights. This is the direction the coverage measure gave (a table to 128 adds about three times the late cell pairs of one to 64), and it is one seed.
- For geometry A the cheap table to 128 does at least as well as the expensive one to 64: F3 is not behind the control on any measure with 23.6 million fewer weights.
- The tile-limit effect holds in both geometries. Averaged over them it is 4.50 ± 0.84 points of chain conversion, more than five standard errors, and it clears the Bonferroni threshold for the eight effects of its column; it is the one factorial effect so far that I would call established at this age, on one seed a cell.
- Geometry matters less than the limit. To 128 the two shapes are level on every measure. The averaged geometry difference (-2.26 ± 0.84 points of chain conversion against the staircase) comes from the cells to 64 and does not clear the Bonferroni threshold.
- No geometry by tile-limit interaction is established. At 500,000 games it is +2.21 ± 1.65 points of chain conversion; at 300,000 games the same contrast was -6.30 ± 1.63, the opposite sign. An interaction that changes sign between two ages of the same four runs is training noise, and it shows that single-milestone conversion differences of 5 points appear and vanish within a run.
- To 64 the staircase trades the two measures against each other. In nine cells it raises greedy score alone by more than any other cell (+15,989 ± 3,304 on R1), and in eight and in nine cells it lowers chain conversion by 3 to 4 points against geometry A (-3.71 ± 0.85 averaged, more than four standard errors and through the Bonferroni threshold for the 13 effects of its column). Two separately trained runs agree on the chain deficit, which makes it firmer than either alone; the greedy gain rests on F6 alone.
- Open: why a table that helps whole-game greedy play costs conversion from the start of the chain. The staircase's cells (0-1-2, 5-6-7, 9-10-11) leave the first column below the corner unread, where geometry A reads the corner block; a table to 64 is read mostly before the chain, so one reading is that it shifts what the six-cell tables are left to learn. No measurement here tests that.
- Length to 64: nine cells are ahead of eight in greedy score alone (+8,837 ± 2,358 averaged) and not in conversion (+1.14 ± 0.81 points), at seven times the weights.
- The tile limit raises greedy score alone at both lengths in geometry A (+7,707 ± 2,269 averaged). Its gain in chain conversion is confined to eight cells: +3.39 ± 1.18 points there and -1.85 ± 1.18 at nine, an interaction of -5.24 ± 1.66 that clears the Bonferroni threshold for the 18 effects of its column. Interactions of this size have reversed between milestones before (the geometry by limit one above), so I hold it as a strong hint, not a result.
- Nine cells to 128 buy nothing over eight cells to 128 that these measures see, at 6.6 times the table's weights (100.4 million against 16.8 million): F7 is level with F3 in greedy score and 3.75 ± 1.18 points behind it in chain conversion. Open: a table of 9^9 entries is visited more thinly than one of 8^8 over the same games (4.8% of F7's small-tile weights are written against 7.3% of F3's), so the nine may only be slower to fill; 500,000 games cannot separate "worse" from "slower".
- Across the cells, the nine-cell additions (the control's, F6's, F7's) raise greedy score alone by 6,000 to 16,000 over R1 and leave conversion level or lower; the eights to 128 raise both. For the reference player, where the arm serves from the 16384 on, conversion is the measure that counts.
- The coverage screen got the limit right and the geometry wrong: it ranked the staircase first at both limits, and the staircase is no better than geometry A to 128 and no better than nothing to 64.

## 6. Allocation candidates (J6)

Two candidates are chosen and queued to 500,000 games behind F7 and F8 (decided at 04:10 on 16 December, from the arms trained by then; neither has trained yet):

| Candidate | Small-tile tables | Weights | What it asks | Evidence for choosing it |
|---|---|---:|---|---|
| P1: N9-C replaced by two eights to 128 | E8-A, E8-B, N9-A, N9-B, A8 to 128, B8 to 128 | 282,033,806 (2.4% fewer than the control) | Do the gains of F3 and F4 add? Stronger at similar memory? | Each eight to 128 is worth about 3 points of chain conversion and 8,000 to 10,000 of greedy score alone over R1 (section 5) |
| P3 on R1's tables: N9-C removed, the central eight replaced by A8 to 128 | E8-A, N9-A, N9-B, A8 to 128 | 248,479,374 (14.0% fewer, R1's count) | Equivalent strength with fewer weights? A same-memory change of one table's shape against R1 | N9-C and the central eight can each be removed without a conversion cost (R1, R3); A8 to 128 is the best single addition (F3) |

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

## 7. Not established

- Every training-dependent answer but R1's and R2's: the other arms have not been evaluated.
- R2's deficit and R1's parity are measured to 500,000 games. Whether either persists to maturity is not known.
- Sensitivity on the present weights is not a training ablation (section 1.5).
- Coverage counts which cells a table reads together. It does not weigh what a table learns from them, so a higher coverage score is a reason to train a candidate, not evidence that it is stronger.
- Every arm trains on one seed. Differences between arms include that seed's luck, which the paired standard errors over evaluation games do not measure.
