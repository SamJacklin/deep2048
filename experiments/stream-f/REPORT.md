# Stream F: representations learned from scratch

Branch `exp/stream-f-scratch-representations`, after Streams D and E (`c46e37c`). Run on the laptop (Apple M4, 10
cores, 16 GB) from 15:40 on 14 December. Everything is in `experiments/stream-f/`; each figure names its log under
`logs/`. ± is one standard error. Commands, hashes and seeds are in [MANIFEST.md](MANIFEST.md).

The reference player and the deployed champion were not changed, no existing checkpoint was written to, and the final
evaluation seeds (200,000 to 209,999) were not touched.

Words used throughout. A **stage** is told by a board's own largest tile: **earlier** below a 16384, **later** with a
16384 or more. The **control** is the original Split512 architecture trained again from zero on this branch; the
**historical** run is the original Split512 run's own checkpoints (seed 42, the same recipe, four days earlier on the
same machine). **Alone** is a checkpoint playing greedy whole games from the first board, as it trains. **Composite
greedy** is the reference player at depth 1: the main network to the first 16384 and the checkpoint after. The
**reference** is the reference player's own second network, Split512 at 6.6M games.

## Summary

**No scratch-trained representation improves on Split512. Nothing is promoted, and the champion is unchanged.**
Stream F ran from 15:40 on 14 December to 00:45 on 15 December, 9 of the 24 hours allowed; Phases III and IV
were not needed.

| Arm, at its last checkpoint | Games | Greedy alone, less the control | Composite greedy, less the control | Chain, points | Chain512, points | Outcome |
|---|---:|---:|---:|---:|---:|---|
| F1 partial lap | 500,000 | -62,202 ± 2,845 | -61,596 ± 2,030 | -56.98 ± 0.88 | -65.74 ± 0.87 | Closed at 500,000 |
| F2 full lap | 1,000,000 | -83,658 ± 2,795 | -100,112 ± 2,368 | -56.07 ± 0.95 | -22.37 ± 1.14 | Closed at 1M |
| F3 whole-board tables | 500,000 | -208,435 ± 2,401 | -122,942 ± 2,055 | -58.10 ± 0.86 | -66.83 ± 0.84 | Closed at 500,000 |

The fresh control matches the historical Split512 run at 500,000 and 1M games on every measure (largest difference
5,637 ± 2,653 of composite greedy score), so the comparison is sound.

1. **Does partial lap separation work from scratch? No.** F1 makes the 32768 in 0.2% of greedy games and 1.1% of
   depth-3 chain boards at 500,000 games (control 17.9% and 58.1%) and is getting worse, not better.
2. **Does full lap separation work from scratch? No.** F2 spent 500,000 games learning to step into a later stage
   whose tables were empty, and looked to be recovering (chain 10.4% to 30.5%). By 1M it reaches the 16384 in 77.3%
   of games and still makes the 32768 in 0.2%; chain fell to 8.4%. It is Stream E's collapse again, reached from
   zero.
3. **Do the global lookup features help? No, they prevent learning.** F3 stops improving at 150,000 games and
   almost never makes a 16384. The tables learn that boards holding many large tiles are worth less (about 11,000
   a tile, against a margin of 4,124 between moves), and the arm stops making them.
4. **Best depth-3 architecture at equal training: Split512, unchanged.** At 1M games the control converts 64.5% of
   chain boards and 71.5% of chain512; the best experimental arm converts 8.4% and 49.1%.
5. **Did any arm justify a maturity run? No.** None met any promotion signal at any checkpoint.
6. **Does the evidence support replacing Split512? No.** It supports keeping it: the sharing between stages that
   Streams D and E measured as interference is also what lets the later stage be played at all at these budgets.

One training seed an arm, on one recipe. The deficits are 10 to 50 times the difference between two runs of the
control, so the ranking is safe; whether these representations could work under a different recipe (exploration,
optimistic values) is outside what was tested.

## The four arms

Every arm starts with every weight and every coherence sum at zero and trains by the original Split512 recipe: ordinary
greedy afterstate TD(0) on sampled transitions, temporal coherence at rate 0.02, a fifth of the games started late from
an upgraded 8192 board, seed 42, eight threads after 10,000 games, in sessions of 100,000 games each resumed from the
last. `preflight.py` compares the 56 settings of the original run's manifest with what the trainer reads for each arm:
none differs (`logs/preflight.log`).

| Arm | Run | What differs from Split512 | Weights |
|---|---|---|---:|
| F0 control | `stream-f-control-split512-seed42` | Nothing | 288,832,981 |
| F1 partial | `stream-f-partial-lap-2x6-seed42` | Tuple tables 1 and 5 have a second copy read by later-stage afterstates (`NTUPLE_LAP_TILE=16384 NTUPLE_LAP_TABLES=1,5`); the other six are shared | 322,387,413 |
| F2 full | `stream-f-full-lap-seed42` | All eight tuple tables have a later-stage copy (`NTUPLE_LAP_TILE=16384`, Stream E's implementation, from zero) | 423,050,709 |
| F3 global | `stream-f-global-geometry-seed42` | Four whole-board lookup tables, one weight read from each on every board (`NTUPLE_GLOBAL_FEATURES=true`) | 288,965,241 |

- The small-tile tables are shared by both stages in every arm, and the Split512 reading of the tiles is unchanged.
- **The stage is the evaluated afterstate's own**, read before the Split512 encoding, whatever board the move was made
  from and whether or not a 512 is on it. The move that makes the first 16384 therefore reads the later-stage copy
  while its rivals read the earlier one. That is part of what F1 and F2 test; nothing corrects for it.
- In search the evaluator is handed what the reference search hands it: the real afterstate before the first 32768,
  the mapped horizon afterstate when BOUNDARY meets a new 32768, the root-halved board after one. The stage and the
  whole-board features are computed from that board. A halved board after a 32768 still holds a 16384, so it reads
  the later stage.

### F1: which two tables (`select_tables.py`, `logs/select_tables.log`)

Chosen before any scratch game was played, from Stream E's saved TD errors of the reference Split512's own 2,000
greedy games. The rule, written into the script before it ran: on the weights both stages visit 20 times (and at
least once in each half of the games), a table's conflict is the error its two stages cancel, the sum over those
weights of |earlier errors| + |later errors| − |both|. It grows with the number of shared weights, with how often the
later stage reads them and with how squarely the errors oppose. The two tables with the most are taken if the same
two lead in each half of the source games alone; if not, tables 0 and 1.

| Table | Cells | Shared weights | Later-stage reads on them | Errors cancelled (millions): all | first half | second half | Share cancelled | Correlation of the stages' mean errors, noise removed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0-1-2-4-5-6 | 53,627 | 82.4M | 2,642 | 1,364 | 1,367 | 52.3% | −0.83 |
| **1** | 4-5-6-7-8-9 | 77,544 | 86.2M | **3,058** | 1,591 | 1,593 | 50.0% | −0.84 |
| 2 | 0-1-2-3-4-5 | 39,889 | 78.6M | 2,689 | 1,381 | 1,395 | 54.5% | −0.82 |
| 3 | 2-3-4-5-6-9 | 73,830 | 85.0M | 2,879 | 1,498 | 1,512 | 50.2% | −0.84 |
| 4 | 0-1-2-5-9-10 | 69,992 | 85.1M | 2,761 | 1,432 | 1,439 | 50.2% | −0.77 |
| **5** | 3-4-5-6-7-8 | 64,684 | 82.5M | **2,988** | 1,554 | 1,544 | 51.9% | −0.93 |
| 6 | 1-3-4-5-6-7 | 61,500 | 82.1M | 2,800 | 1,448 | 1,455 | 51.7% | −0.89 |
| 7 | 0-1-4-8-9-10 | 62,315 | 82.4M | 2,751 | 1,424 | 1,434 | 51.3% | −0.87 |

- **Tables 1 and 5** (cells 4-5-6-7-8-9 and 3-4-5-6-7-8, the two that span the second and third rows). The order of
  all eight tables is the same in each half of the games, so the ranking is reproducible and the fallback was not
  needed.
- The tables differ little: the most conflicted cancels 16% more than the least, and the second is 3.8% ahead of the
  third. Every table carries the conflict; the choice is the best supported, not a sharp one. No other pair was tried.

### F3: the four whole-board tables (`network.global_indices`)

Each is indexed with the stage and read once a board; a large tile is a 512 or more. Definitions are Stream E's
(`geometry.py`) where it had them.

| Table | Index | Weights |
|---|---|---:|
| G1 large cells | Which of the 16 cells hold large tiles, the smallest of the mask's eight symmetries | 2 × 65,536 |
| G2 chain | Sizes present without a gap below the largest tile, down to 512 (0 to 6), and how many of those links are adjacent on the board, unbroken from the top | 2 × 16 × 16 |
| G3 distances | Fewest steps from the largest tile to one of half its size, and from that size to the next (1 to 6; 6 when either is missing) | 2 × 7 × 7 |
| G4 inventory | Cells holding large tiles (0 to 16) and empty cells (0 to 16) | 2 × 17 × 17 |

- 132,260 weights, trained by the same TD(0) and coherence update at the same per-weight rate as every other weight.
  A board reads 4 more weights, so its update is a little larger; measured below, not corrected.
- Computed from the bitboard with shifts and masks and one 65,536-entry lookup for the symmetry, no array made per
  leaf.

## Preflight

| Check | Result | Where |
|---|---|---|
| Settings against the original manifest | 56 compared for each arm, 0 differ; of the 5 settings added since, only each arm's own are on | `logs/preflight.log` |
| Zero start | Every weight 0, every coherence sum 0, games and moves played 0, in all four arms | `logs/preflight.log` |
| Parameter counts | 288,832,981; 322,387,413; 423,050,709; 288,965,241 | `logs/preflight.log`, `tests/test_lap_tables.py` |
| Unit tests | 32 new (`tests/test_lap_tables.py`, `tests/test_global_features.py`) and the 302 there before, all passing | below |
| Existing checkpoints, new tables off | 0 of 4,000 chain512 games at depth 3 differ from the reference's saved games; 0 of 4,000 for Stream E's lap checkpoint against its saved screen; 0 of 1,000 greedy games alone and 0 of 1,000 in the reference player | `logs/parity.log` |
| The control's first games | Its first 10,000 games (one thread) repeat the original run's history to the last digit: 19,234,078 moves and the same mean score in every 1,000 games. After that eight threads update without locks and no two runs repeat | `training_history.csv` of both runs |
| Smoke test | Each arm from zero for 2,000 games, saved, resumed to 3,000: finite weights, sums and values, two sessions in the manifest, the expected tables visited, peak 5.2 to 5.4 GB | `logs/smoke.log` |

What the new tests cover:

- **Layout.** Exact weight counts of the four arms; where each copy starts; the blocks tile the weight array with no
  overlap and no hole; naming all eight tables gives exactly the full copy.
- **Which weights a board reads.** Earlier-stage boards read what Split512 reads. Later-stage boards (the move that
  makes the first 16384, with and without a 512, the move that makes the first 32768, the halved board after one) read
  the copies of the named tables, the shared tables as before, one copy of each and never both; the small tables are
  unchanged. The stage is the afterstate's own.
- **Whole-board indices.** 3,000 random boards against a cell-by-cell reading of the definitions; every index inside
  its own table; all eight symmetries of a board read the same four weights; the stage is the board's own 16384.
- **Updates.** One update from zero changes exactly the weights the board reads and their sums, by the rate times the
  error for each read; nothing in the other stage's copies or in any other whole-board entry; a second error of the
  other sign halves the coherence as it should.
- **Checkpoints.** Save and reload keep the weights, the sums, the features and every value.
- **Off means off.** Without the new tables a value is the sum of the tuple and small-table weights exactly as before.

## Phase I: every arm from zero to 500,000 games

Each arm's greedy figures are 4,000 whole games on seeds 600,000 to 603,999, the same for every arm and checkpoint.
Chain and chain512 are the depth-3 conversion benchmarks (3,303 and 3,129 boards), the checkpoint taking Split512's
place in the reference player. Paired differences are over the same seeds or boards.

### F0, the fresh control (`logs/train-control.log`, `eval-control.log`, `eval-historical.log`)

The control repeats the original run move for move through the single-threaded first 10,000 games (19,234,078 moves,
the same mean scores) and within noise after that, where eight lock-free threads make two runs of one seed differ.

| Checkpoint | Transitions | Greedy alone | 16384, 32768 | Composite greedy | Chain | Chain512 |
|---|---:|---:|---:|---:|---:|---:|
| control 100,000 | 0.47B | 184,910 ± 1,373 | 27.1%, 0.1% | 291,929 ± 1,083 | | |
| control 300,000 | 2.24B | 294,638 ± 2,095 | 67.3%, 9.3% | 354,026 ± 1,913 | 41.6% ± 0.9 | 60.9% ± 0.9 |
| control 500,000 | 4.44B | 336,720 ± 2,345 | 75.1%, 17.9% | 384,796 ± 2,292 | 58.1% ± 0.9 | 66.8% ± 0.8 |
| historical 500,000 | 4.38B | 333,957 ± 2,304 | 74.6%, 16.6% | 379,159 ± 2,209 | 59.2% ± 0.9 | 67.6% ± 0.8 |
| reference, 6.6M | 88.60B | 421,392 ± 2,325 | 88.2%, 35.9% | 477,660 ± 3,095 | 71.4% ± 0.8 | 75.3% ± 0.8 |

| Control at 500,000, paired | Greedy alone | Composite greedy | Chain, points | Chain512, points |
|---|---:|---:|---:|---:|
| less historical Split512 at 500,000 | +2,763 ± 3,303 | +5,637 ± 2,653 | -1.15 ± 1.17 | -0.80 ± 1.10 |
| less the reference | -84,672 ± 3,254 | -92,864 ± 3,270 | -13.26 ± 1.12 | -8.50 ± 1.08 |

- **The control reproduces the historical run.** Three of the four differences are inside one standard error and the
  fourth (composite greedy) is two. Two runs of the same architecture and seed therefore differ by up to about 5,000
  points of greedy score and one point of conversion at this age, which is the noise any arm has to clear.
- **What the control looks like inside at 500,000** (`logs/diagnose-control-500000.log`, `steps.log`), the same as
  the historical run at that age on every line:

| | Control 500,000 | Historical 500,000 | Reference |
|---|---:|---:|---:|
| Takes a move that makes the first 16384 (352 boards) | 94.3% | 93.5% | 100.0% |
| Its value less the best other move's | +23,271 ± 1,062 | +18,816 ± 1,021 | +101,588 ± 1,025 |
| Later-stage value, first fifth of the stage | 257,575 | 253,137 | 346,003 |
| Later-stage value, last fifth | 217,486 | 215,941 | 275,361 |
| One-step residual, later stage, mean | +285 | +284 | -8 |
| One-step residual, mean size | 532 | 529 | 184 |
| Depth-3 margin of the best move, mean (400 boards) | 9,565 | 9,502 | 11,224 |
| Greedy move is the depth-3 move | 72.0% | 73.0% | 74.5% |

- **The alias the copies are meant to remove is present from the start.** On the control's own games at 500,000 its
  later-stage values run 134,705 ± 2,193 above the rewards actually collected afterwards (earlier stage +9,460 ±
  4,418), and 34.5% of the two stages' errors cancel on the tuple-table weights both stages read (18.6% at 100,000,
  30.6% at 300,000). Tables 1 and 5 cancel 33.8%, the other six 34.8%.
- **Step size.** One update moves a board's own value by 0.020 of its error in the earlier stage and 0.022 in the
  later, at rate 0.02.
- **Speed.** 1.56 h of wall-clock and 11.6 h of CPU against the historical run's 1.07 h and 7.7 h for the same games.
  The first 50,000 games ran at the historical speed; after that the laptop was short of memory (9.0 of 10.2 GB of
  swap in use, other applications holding about 7 GB) and the trainer ran at 0.76M to 0.96M moves a second against
  1.25M to 1.40M. The control was also started at lower priority (nice 5) by mistake; the other arms were not. Wall-
  clock and CPU times in this report compare arms only loosely for that reason; transitions do not have the problem.

### F1, later-stage copies of tables 1 and 5 (`logs/train-partial.log`, `eval-partial.log`, `diagnose-partial-500000.log`)

| Checkpoint | Transitions | Greedy alone | 16384, 32768 | Composite greedy | Chain | Chain512 |
|---|---:|---:|---:|---:|---:|---:|
| partial 100,000 | 0.46B | 176,604 ± 1,221 | 26.3%, 0.0% | 275,155 ± 935 | | |
| partial 300,000 | 2.06B | 252,363 ± 1,671 | 57.1%, 0.0% | 318,174 ± 1,144 | 1.7% ± 0.2 | 0.9% ± 0.2 |
| partial 500,000 | 3.92B | 274,518 ± 1,600 | 65.8%, 0.2% | 323,200 ± 1,137 | 1.1% ± 0.2 | 1.1% ± 0.2 |
| control 500,000 | 4.44B | 336,720 ± 2,345 | 75.1%, 17.9% | 384,796 ± 2,292 | 58.1% ± 0.9 | 66.8% ± 0.8 |

| Partial less the control of the same age, paired | Greedy alone | Composite greedy | Chain, points | Chain512, points |
|---|---:|---:|---:|---:|
| 100,000 | -8,305 ± 1,814 | -16,775 ± 961 | | |
| 300,000 | -42,275 ± 2,712 | -35,852 ± 1,694 | -39.90 ± 0.89 | -60.08 ± 0.89 |
| 500,000 | -62,202 ± 2,845 | -61,596 ± 2,030 | -56.98 ± 0.88 | -65.74 ± 0.87 |
| 500,000, less historical Split512 | -59,439 ± 2,810 | -55,959 ± 1,958 | -58.13 ± 0.88 | -66.54 ± 0.86 |

- **The partial copies do not work from scratch.** The arm almost never makes the 32768: 0.2% of its own greedy games
  at 500,000 against the control's 17.9%, and 1.1% of the depth-3 chain boards against 58.1%. It is behind the
  control at every checkpoint and the gap grows, from 8,000 points of greedy score at 100,000 games to 62,000 at
  500,000.
- **It is the collapse Stream E saw, reached from zero.** Nothing in the run was unstable (values finite, peak 7.8 GB;
  8,175,583 of the later-stage copies' 33,554,432 entries written, more than the 6,292,383 of the earlier-stage
  copies), and between 300,000 and 500,000 games nothing recovers:

| | Partial 100,000 | 300,000 | 500,000 | Control 500,000 | Stream E's lap arm (3.4M) |
|---|---:|---:|---:|---:|---:|
| Takes a move that makes the first 16384 | 93.8% | 73.0% | 59.9% | 94.3% | 73.0% |
| Its value less the best other move's | +10,022 ± 507 | +6,688 ± 682 | +4,510 ± 698 | +23,271 ± 1,062 | |
| Later-stage value, first fifth of the stage | 89,242 | 165,452 | 184,309 | 257,575 | 261,840 |
| Later-stage value, last fifth | 64,835 | 99,806 | 79,849 | 217,486 | 60,576 |
| Value less the earlier-stage reading of the same board, last fifth | -10,313 | -61,635 | -109,676 | 0 | -149,254 (all) |
| One-step residual, last fifth, mean | +509 | +540 | +656 | +380 | |
| Greedy margin of the best move, last fifth | 6,425 | 9,087 | 7,577 | 17,237 | |
| Depth-3 margin of the best move, mean | 3,839 | 5,828 | 5,765 | 9,565 | |
| Greedy move is the depth-3 move | 75.0% | 73.0% | 69.5% | 72.0% | |

- **What the copies learned.** The two later-stage copies take a mean 5,044 off a later-stage value (mean size
  9,054, larger than the arm's own greedy margin of 7,829), and by the last fifth of the stage the value is 109,676
  below the reading the same board would get in the earlier stage. The values are closer to the truth than the
  control's (the later stage overstates the rewards to come by 85,917 ± 1,140 against 134,705 ± 2,193), and play
  is far worse. The value falls through the stage as the arm's own games end there, and the one-step residual in
  the last fifth grows with training (+509, +540, +656) where the rest of the stage's shrinks; these runs do not
  separate cause from effect between the falling value and the games ending.
- **The step into the later stage is avoided.** The move that makes the first 16384 is worth 4,510 more than the
  best other move against the control's 23,271, and the arm takes it on 59.9% of the boards where it can, down from
  93.8% at 100,000 games.
- **Sharing.** The six shared tables still cancel 25.4% of the two stages' errors (control 34.5%); a board's update
  moves its own value by 0.022 and 0.023 of its error against the control's 0.020 and 0.022 (`logs/steps.log`).
- **Cost.** 3.92B transitions (fewer than the control because games end sooner), 1.13 h of wall-clock, 8.2 h of CPU,
  peak 7.82 GB.

F1 is closed at 500,000 games: it meets none of the signals for Phase II.

### F2, later-stage copies of all eight tables (`logs/train-full.log`, `eval-full.log`, `diagnose-full-500000.log`)

| Checkpoint | Transitions | Greedy alone | 16384, 32768 | Composite greedy | Chain | Chain512 |
|---|---:|---:|---:|---:|---:|---:|
| full 100,000 | 0.43B | 163,696 ± 1,015 | 11.2%, 0.0% | 256,648 ± 755 | | |
| full 300,000 | 1.78B | 200,643 ± 1,125 | 23.8%, 0.0% | 290,368 ± 991 | 10.4% ± 0.5 | 23.4% ± 0.8 |
| full 500,000 | 3.35B | 243,339 ± 1,443 | 50.6%, 0.1% | 307,286 ± 1,101 | 30.5% ± 0.8 | 46.1% ± 0.9 |
| control 500,000 | 4.44B | 336,720 ± 2,345 | 75.1%, 17.9% | 384,796 ± 2,292 | 58.1% ± 0.9 | 66.8% ± 0.8 |

| Full less the control of the same age, paired | Greedy alone | Composite greedy | Chain, points | Chain512, points |
|---|---:|---:|---:|---:|
| 100,000 | -21,214 ± 1,700 | -35,281 ± 859 | | |
| 300,000 | -93,995 ± 2,357 | -63,657 ± 1,707 | -31.21 ± 1.00 | -37.55 ± 1.14 |
| 500,000 | -93,381 ± 2,776 | -77,509 ± 2,070 | -27.55 ± 1.15 | -20.77 ± 1.16 |
| 500,000, less historical Split512 | -90,618 ± 2,699 | -71,872 ± 1,981 | -28.70 ± 1.16 | -21.57 ± 1.17 |

- **The full copies are far behind the control at 500,000 games but learning, not collapsed.** Depth-3 conversion
  trebles between 300,000 and 500,000 games on chain (10.4% to 30.5%) and doubles on chain512 (23.4% to 46.1%), and
  the gap to the control narrows on both (chain512 from 37.6 points to 20.8). Greedy play is still 93,000 points
  behind alone and makes the 32768 in 0.1% of games.
- **The step into the later stage was the obstacle, and the arm is learning through it.** With every table new in
  the later stage, the move that makes the first 16384 starts out worth 23,556 less than not making it, and at
  100,000 games the arm takes it on 0.3% of the boards where it can. Late starts keep feeding the later-stage tables
  regardless, and by 500,000 the move is worth more than the alternative:

| | Full 100,000 | 300,000 | 500,000 | Control 500,000 |
|---|---:|---:|---:|---:|
| Takes a move that makes the first 16384 | 0.3% | 12.5% | 65.6% | 94.3% |
| Its value less the best other move's | -23,556 ± 361 | -11,177 ± 521 | +2,730 ± 499 | +23,271 ± 1,062 |
| Training games that make the 16384 (last 1,000) | 11.6% | 23.3% | 51.3% | 75.0% |
| Later-stage value, first fifth of the stage | 25,701 | 54,488 | 68,659 | 257,575 |
| Later-stage value, last fifth | 17,836 | 35,255 | 43,229 | 217,486 |
| Later-stage value less the rewards collected afterwards | +473 ± 1,247 | +18,234 ± 1,175 | +23,906 ± 1,191 | +134,705 ± 2,193 |
| One-step residual, later stage, mean size | 641 | 768 | 755 | 532 |
| Greedy margin of the best move, later stage | 2,569 | 3,906 | 4,304 | 12,607 |
| Depth-3 margin of the best move, mean | 1,508 | 2,370 | 2,776 | 9,565 |
| Greedy move is the depth-3 move | 68.8% | 65.8% | 64.8% | 72.0% |

- **No collapse of the kind Stream E and F1 show.** The later-stage value falls by a third across the stage (68,659 to
  43,229) where F1's falls by more than half and Stream E's by three quarters, and it is close to the rewards
  actually collected (+23,906 against the control's +134,705). The later-stage tables are simply young: their
  margins are a third of the control's and greedy play agrees with depth 3 less often.
- **Step size.** A later-stage board's update moves its own value by 0.036 of its error (earlier stage 0.023,
  control 0.020 and 0.022), because the later-stage weights have short histories (`logs/steps.log`).
- **Cost.** 3.35B transitions, 1.07 h of wall-clock, 7.6 h of CPU, peak 8.32 GB; 27,110,124 later-stage and
  29,802,484 earlier-stage tuple weights written.

F2 goes to Phase II: it is stable and improving, which is the condition the assignment sets for taking it to 1M
despite being behind.

### F3, four whole-board tables (`logs/train-global.log`, `eval-global.log`, `global-tables.log`, `ablation-global-500000.log`)

| Checkpoint | Transitions | Greedy alone | 8192, 16384 | Composite greedy | Chain | Chain512 |
|---|---:|---:|---:|---:|---:|---:|
| global 100,000 | 0.31B | 117,899 ± 735 | 60.7%, 0.4% | 248,302 ± 644 | | |
| global 300,000 | 1.32B | 133,239 ± 573 | 82.6%, 0.0% | 262,868 ± 719 | 0.0% | 0.0% |
| global 500,000 | 2.31B | 128,285 ± 527 | 86.6%, 0.1% | 261,854 ± 772 | 0.0% | 0.0% |
| control 500,000 | 4.44B | 336,720 ± 2,345 | 94.5%, 75.1% | 384,796 ± 2,292 | 58.1% ± 0.9 | 66.8% ± 0.8 |

| Global less the control of the same age, paired | Greedy alone | Composite greedy | Chain, points | Chain512, points |
|---|---:|---:|---:|---:|
| 100,000 | -67,011 ± 1,560 | -43,627 ± 803 | | |
| 300,000 | -161,400 ± 2,180 | -91,158 ± 1,657 | -41.60 ± 0.86 | -60.95 ± 0.87 |
| 500,000 | -208,435 ± 2,401 | -122,942 ± 2,055 | -58.10 ± 0.86 | -66.83 ± 0.84 |
| 500,000, less historical Split512 | -205,672 ± 2,379 | -117,304 ± 1,963 | -59.25 ± 0.86 | -67.63 ± 0.84 |

- **The whole-board tables stop the network learning.** The arm's training score reaches 133,000 at 150,000 games
  and stays there to 500,000 (the control passes 330,000). It makes the 8192 in 86.6% of greedy games and the 16384
  in 3 of 4,000, and never the 32768 at depth 3. Its scores have a ceiling: the 99th percentile is 177,324, 175,088
  and 170,616 at the three checkpoints, about what a board holding 8192, 4096, 2048, 1024 and 512 has scored.
- **Why: the tables learned that holding large tiles is bad.** The inventory table's entries, averaged over the
  empty-cell counts written, by how many cells hold a 512 or more (`logs/global-tables.log`):

| Cells holding a 512 or more | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| global 100,000 | +2,439 | +4,040 | +6,275 | +900 | -4,288 | -8,384 | -154 |
| global 300,000 | +4,058 | +7,052 | +8,978 | -2,572 | -13,598 | -20,532 | -7,449 |
| global 500,000 | +5,321 | +8,536 | +7,215 | -4,204 | -16,240 | -25,679 | -15,984 |

  Each large tile beyond the second takes about 11,000 off a board's value at 500,000 games, against a greedy
  margin of 4,124 between the two best moves, and the slope steepens with training. The chain table does the same
  (-7,334 to -12,115 with four sizes present below the largest). The arm's games end with four to six large tiles
  on the board, so one weight read by every such board, well ordered or not, takes the blame; a move that makes
  another large tile then looks worse than one that does not, the arm makes fewer of them, and nothing it plays
  afterwards corrects the entry. The tuple tables carry the same correlation in the control but pattern by pattern,
  where a well-ordered board reads different weights from a dying one.
- **The step into the later stage is not what holds it at 500,000.** On the reference's boards the move that makes
  the first 16384 is avoided at 100,000 games (taken on 1.4%, worth 19,657 less than the alternative), level at
  300,000 (48.0%, -2,841) and taken every time at 500,000 (+36,651); the arm's own games do not get that far.
- **What the tables carry.** At 100,000 games the four whole-board weights supply 66,499 of an earlier-stage
  board's mean value of 96,221 and the 64 tuple weights 28,845; at 500,000 they supply 37,954 of 96,038. They add
  1,065 of the 4,124 between the two best moves (mean size 2,470), and the best move is a different one without
  them on 27.2% of boards. 2,505 of the large-cell table's 131,072 entries, 21 of the chain table's 512, 62 of the
  98 distances and 141 of the 578 inventory entries were written; greedy play reads almost none of the later stage's
  entries after 100,000 games (one or two moves a game on average).
- **Coherence and step.** The whole-board weights' coherence weighted by error size is 0.002 to 0.005 at 500,000
  games (tuple tables 0.033), so by then they barely move: they add 0.00 to a board's summed coherence of 1.13, and
  one update moves a board's own value by 0.023 of its error against the control's 0.020 (`logs/steps.log`). The
  larger board-level step the assignment asked to be measured is therefore gone by this age. How large it was while
  the entries were young is not measured: the coherence sums are kept only in the latest checkpoint.
- **Ablation (diagnostic only).** Read without its whole-board tables the network scores 17,922 ± 219 alone
  (-110,363 ± 566) and 210,006 ± 425 in the reference player (-51,848 ± 493): the tuple tables were trained around
  them and are not a usable network alone.
- **Depth 3.** Search does not rescue it: depth-3 margins are a quarter of the control's (2,496 against 9,565) and
  the greedy move agrees with the searched one on 51.2% of boards, down from 66.5% at 100,000 games.
- **Cost.** 2.31B transitions (its games are half as long), 0.72 h of wall-clock, 5.1 h of CPU, peak 7.91 GB.
  Greedy play runs at 2.58M to 2.78M moves a second on ten threads against the control's 2.68M to 2.75M, so the four
  extra reads cost little; depth-3 throughput was not measured on boards that play on, because none do.

F3 is closed at 500,000 games as a failure from scratch: flat for 350,000 games, with the cause identified.

### Phase I in one table (500,000 games each)

| Arm | Transitions | Greedy alone | Composite greedy | Chain | Chain512 | Phase II |
|---|---:|---:|---:|---:|---:|---|
| F0 control | 4.44B | 336,720 ± 2,345 | 384,796 ± 2,292 | 58.1% | 66.8% | extended, as the comparison |
| F1 partial lap | 3.92B | 274,518 ± 1,600 | 323,200 ± 1,137 | 1.1% | 1.1% | closed |
| F2 full lap | 3.35B | 243,339 ± 1,443 | 307,286 ± 1,101 | 30.5% | 46.1% | extended: improving |
| F3 whole-board | 2.31B | 128,285 ± 527 | 261,854 ± 772 | 0.0% | 0.0% | closed |
| historical Split512 | 4.38B | 333,957 ± 2,304 | 379,159 ± 2,209 | 59.2% | 67.6% | |

## Phase II: the control and F2 to 1,000,000 games

Each run resumed its own latest checkpoint (`phase2.sh`); F1 and F3 were not extended.

| Checkpoint | Transitions | Greedy alone | 16384, 32768 | Composite greedy | Chain | Chain512 |
|---|---:|---:|---:|---:|---:|---:|
| control 1,000,000 | 10.66B | 379,385 ± 2,406 | 82.8%, 26.7% | 423,541 ± 2,665 | 64.5% ± 0.8 | 71.5% ± 0.8 |
| historical 1,000,000 | 10.58B | 377,964 ± 2,411 | 82.4%, 25.9% | 423,158 ± 2,684 | 65.4% ± 0.8 | 70.2% ± 0.8 |
| full 500,000 | 3.35B | 243,339 ± 1,443 | 50.6%, 0.1% | 307,286 ± 1,101 | 30.5% ± 0.8 | 46.1% ± 0.9 |
| full 1,000,000 | 8.29B | 295,727 ± 1,461 | 77.3%, 0.2% | 323,429 ± 1,142 | 8.4% ± 0.5 | 49.1% ± 0.9 |

| Paired at 1,000,000 | Greedy alone | Composite greedy | Chain, points | Chain512, points |
|---|---:|---:|---:|---:|
| control less historical Split512 | +1,420 ± 3,409 | +383 ± 3,121 | -0.91 ± 1.12 | +1.25 ± 1.05 |
| full less the control | -83,658 ± 2,795 | -100,112 ± 2,368 | -56.07 ± 0.95 | -22.37 ± 1.14 |
| full less historical Split512 | -82,237 ± 2,806 | -99,728 ± 2,396 | -56.98 ± 0.96 | -21.12 ± 1.17 |
| full less the reference | -125,665 ± 2,755 | -154,231 ± 2,760 | -62.97 ± 0.93 | -26.24 ± 1.15 |

- **The control still reproduces the historical run** at 1M: every difference is inside 1.2 standard errors.
- **F2 did not keep improving.** Against the control of the same age, between 500,000 and 1M games:

| Full less the control | 500,000 | 1,000,000 |
|---|---:|---:|
| Greedy alone | -93,381 ± 2,776 | -83,658 ± 2,795 |
| Composite greedy | -77,509 ± 2,070 | -100,112 ± 2,368 |
| Chain, points | -27.55 ± 1.15 | -56.07 ± 0.95 |
| Chain512, points | -20.77 ± 1.16 | -22.37 ± 1.14 |

  Its own chain conversion fell from 30.5% to 8.4% and chain512 moved from 46.1% to 49.1%. Greedy play alone gained
  52,000 points, all of it from reaching the 16384 more often (50.6% to 77.3% of games); once there it makes the
  32768 in 0.2% of games, as at every earlier checkpoint, against the control's 26.7%.
- **It reaches the later stage and cannot finish it** (`logs/diagnose-full-1000000.log`):

| | Full 500,000 | Full 1,000,000 | Control 1,000,000 |
|---|---:|---:|---:|
| Takes a move that makes the first 16384 | 65.6% | 44.0% | 96.6% |
| Its value less the best other move's | +2,730 ± 499 | -1,848 ± 582 | +25,954 ± 1,112 |
| Later-stage value, first fifth of the stage | 68,659 | 85,916 | 312,559 |
| fourth fifth | 57,671 | 73,126 | 271,472 |
| last fifth | 43,229 | 44,774 | 261,886 |
| Later-stage value less the rewards collected afterwards | +23,906 ± 1,191 | +44,250 ± 1,210 | +169,131 ± 2,527 |
| One-step residual, later stage, mean size | 755 | 760 | 405 |
| Greedy margin of the best move, later stage | 4,304 | 4,812 | 14,263 |
| Depth-3 margin of the best move, mean | 2,776 | 3,449 | 11,129 |
| Greedy move is the depth-3 move | 64.8% | 62.0% | 70.5% |

  The value rose through the first four fifths of the stage and not in the last, so the fall at the end of the
  stage is now as steep as F1's was (73,126 to 44,774). The later-stage tables are no longer short of data: they
  hold 39,434,827 written weights against the earlier stage's 31,541,223, a game spends 4,180 of its 11,341 moves
  there, and a later-stage update moves a board's value by 0.020 of its error (control 0.015), down from 0.036.
- **Phase II decision.** F2 at 1M is 84,000 points of greedy score, 56 points of chain conversion and 22 points of
  chain512 conversion behind the control of the same age, and on two of the four measures further behind than at
  500,000. No arm shows any of the signals set for promotion (10,000 points of greedy score, 2 points of conversion,
  or smaller gains throughout). **Phase III and Phase IV were not run**, and the evaluations reserved for promising
  candidates (both quarter benchmarks, post-32768, whole games at depth 3) were not spent on any arm.

## Learning curves

Greedy figures are 4,000 games on seeds 600,000 to 603,999; chain and chain512 are 3,303 and 3,129 boards at depth 3
(`curves.py`, `logs/curves.log`, which also holds every paired difference from the reference).

| Architecture | Games | Transitions | Training time | Greedy | Composite greedy | Chain | Chain512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| F0 control | 100,000 | 0.47B | 0.16 h | 184,910 ± 1,373 | 291,929 ± 1,083 | | |
| F0 control | 300,000 | 2.24B | 0.78 h | 294,638 ± 2,095 | 354,026 ± 1,913 | 41.6% ± 0.9 | 60.9% ± 0.9 |
| F0 control | 500,000 | 4.44B | 1.56 h | 336,720 ± 2,345 | 384,796 ± 2,292 | 58.1% ± 0.9 | 66.8% ± 0.8 |
| F0 control | 1,000,000 | 10.66B | 3.20 h | 379,385 ± 2,406 | 423,541 ± 2,665 | 64.5% ± 0.8 | 71.5% ± 0.8 |
| F1 partial | 100,000 | 0.46B | 0.16 h | 176,604 ± 1,221 | 275,155 ± 935 | | |
| F1 partial | 300,000 | 2.06B | 0.62 h | 252,363 ± 1,671 | 318,174 ± 1,144 | 1.7% ± 0.2 | 0.9% ± 0.2 |
| F1 partial | 500,000 | 3.92B | 1.13 h | 274,518 ± 1,600 | 323,200 ± 1,137 | 1.1% ± 0.2 | 1.1% ± 0.2 |
| F2 full | 100,000 | 0.43B | 0.15 h | 163,696 ± 1,015 | 256,648 ± 755 | | |
| F2 full | 300,000 | 1.78B | 0.61 h | 200,643 ± 1,125 | 290,368 ± 991 | 10.4% ± 0.5 | 23.4% ± 0.8 |
| F2 full | 500,000 | 3.35B | 1.07 h | 243,339 ± 1,443 | 307,286 ± 1,101 | 30.5% ± 0.8 | 46.1% ± 0.9 |
| F2 full | 1,000,000 | 8.29B | 2.49 h | 295,727 ± 1,461 | 323,429 ± 1,142 | 8.4% ± 0.5 | 49.1% ± 0.9 |
| F3 global | 100,000 | 0.31B | 0.10 h | 117,899 ± 735 | 248,302 ± 644 | | |
| F3 global | 300,000 | 1.32B | 0.42 h | 133,239 ± 573 | 262,868 ± 719 | 0.0% | 0.0% |
| F3 global | 500,000 | 2.31B | 0.72 h | 128,285 ± 527 | 261,854 ± 772 | 0.0% | 0.0% |
| historical Split512 | 500,000 | 4.38B | 1.07 h | 333,957 ± 2,304 | 379,159 ± 2,209 | 59.2% ± 0.9 | 67.6% ± 0.8 |
| historical Split512 | 1,000,000 | 10.58B | 2.50 h | 377,964 ± 2,411 | 423,158 ± 2,684 | 65.4% ± 0.8 | 70.2% ± 0.8 |
| reference Split512 (champion's) | 6,600,000 | 88.60B | 22.26 h | 421,392 ± 2,325 | 477,660 ± 3,095 | 71.4% ± 0.8 | 75.3% ± 0.8 |

| Paired, at the same games | Greedy | Composite greedy | Chain, points | Chain512, points |
|---|---:|---:|---:|---:|
| F1 less control, 100,000 | -8,305 ± 1,814 | -16,775 ± 961 | | |
| F1 less control, 300,000 | -42,275 ± 2,712 | -35,852 ± 1,694 | -39.90 ± 0.89 | -60.08 ± 0.89 |
| F1 less control, 500,000 | -62,202 ± 2,845 | -61,596 ± 2,030 | -56.98 ± 0.88 | -65.74 ± 0.87 |
| F1 less historical, 500,000 | -59,439 ± 2,810 | -55,959 ± 1,958 | -58.13 ± 0.88 | -66.54 ± 0.86 |
| F2 less control, 100,000 | -21,214 ± 1,700 | -35,281 ± 859 | | |
| F2 less control, 300,000 | -93,995 ± 2,357 | -63,657 ± 1,707 | -31.21 ± 1.00 | -37.55 ± 1.14 |
| F2 less control, 500,000 | -93,381 ± 2,776 | -77,509 ± 2,070 | -27.55 ± 1.15 | -20.77 ± 1.16 |
| F2 less historical, 500,000 | -90,618 ± 2,699 | -71,872 ± 1,981 | -28.70 ± 1.16 | -21.57 ± 1.17 |
| F2 less control, 1,000,000 | -83,658 ± 2,795 | -100,112 ± 2,368 | -56.07 ± 0.95 | -22.37 ± 1.14 |
| F2 less historical, 1,000,000 | -82,237 ± 2,806 | -99,728 ± 2,396 | -56.98 ± 0.96 | -21.12 ± 1.17 |
| F3 less control, 100,000 | -67,011 ± 1,560 | -43,627 ± 803 | | |
| F3 less control, 300,000 | -161,400 ± 2,180 | -91,158 ± 1,657 | -41.60 ± 0.86 | -60.95 ± 0.87 |
| F3 less control, 500,000 | -208,435 ± 2,401 | -122,942 ± 2,055 | -58.10 ± 0.86 | -66.83 ± 0.84 |
| F3 less historical, 500,000 | -205,672 ± 2,379 | -117,304 ± 1,963 | -59.25 ± 0.86 | -67.63 ± 0.84 |
| Best arm's last checkpoint (F2, 1M) less the champion's Split512 | -125,665 ± 2,755 | -154,231 ± 2,760 | -62.97 ± 0.93 | -26.24 ± 1.15 |
| Control 1M less the champion's Split512 | -42,008 ± 3,327 | -54,119 ± 3,412 | -6.90 ± 1.09 | -3.87 ± 1.04 |

The three comparisons are different questions: against the fresh control (the architecture, at equal training),
against the historical run (the same, with a run made on another day), and against the champion's 6.6M-game network
(what would have to be beaten to deploy). The first is the one each arm was judged on.

## Efficiency

| | F0 control | F1 partial | F2 full | F3 global | Historical Split512 |
|---|---:|---:|---:|---:|---:|
| Weights | 288,832,981 | 322,387,413 | 423,050,709 | 288,965,241 | 288,832,981 |
| Games trained | 1,000,000 | 500,000 | 1,000,000 | 500,000 | (1,000,000) |
| Transitions | 10.66B | 3.92B | 8.29B | 2.31B | 10.58B |
| Wall-clock | 3.20 h | 1.13 h | 2.49 h | 0.72 h | 2.50 h |
| CPU | 23.9 h | 8.2 h | 18.3 h | 5.1 h | 18.2 h |
| Training moves a second | 926,625 | 967,851 | 922,612 | 891,560 | 1,177,167 |
| Training games a second | 86.8 | 122.6 | 110.6 | 191.9 | 111.1 |
| Peak resident memory | 7.65 GB | 7.82 GB | 8.32 GB | 7.91 GB | 5.99 GB |
| Resumable checkpoint (weights and sums) | 3.47 GB | 3.87 GB | 5.08 GB | 3.47 GB | |
| Last milestone, weights only | 290 MB | 245 MB | 361 MB | 263 MB | |
| Depth-3 decisions a second, one thread | 1,557 | 1,548 | 1,556 | 1,494 | 1,535 (reference) |

- **Depth-3 speed is the same for every architecture** to within 4% (`throughput.py`, `logs/throughput.log`: 400
  fixed later-stage boards, full width, best of three). The copies cost nothing at inference, since a board reads
  one copy; the four whole-board reads cost 4%.
- **Memory is the cost of the copies**: F2 needs 6.8 GB for weights and sums before anything else, and its
  resumable checkpoint is 5.1 GB.
- **Wall-clock and CPU compare loosely.** The laptop was short of memory until 18:15 on 14 December, which slowed
  the control's first 500,000 games by about 40% and F1's by less; the control's first session also ran at lower
  priority. Peak resident memory before then understates what the trainer needed, because part of it was
  compressed. Transitions are unaffected. The arms' games a second differ mostly because their games are shorter.

**Training spent, none of it adopted.** Stream F trained 3,000,000 games, 25.18 billion transitions, in 7.54 h of
wall-clock and 55.5 h of CPU across the four runs. No network from it enters the player, so the champion's adopted
ancestry is unchanged at 11.4M games.

## Interpretation

- **Stream E's collapse was not a mature network failing to adapt.** That was this stream's hypothesis, and F1 and
  F2 reject it for later-stage copies: started from zero, with nothing to unlearn, both arrive where Stream E's arm
  did. They reach the later stage and almost never finish it (the 32768 in 0.2% of greedy games for both, against
  17.9% and 26.7% for the control at the same ages).
- **F1 is a failure from scratch, not slow learning.** Nothing improves between 300,000 and 500,000 games and the
  stage boundary gets worse with training (the first-16384 move taken on 93.8%, 73.0%, 59.9% of boards).
- **F2 is slower learning followed by the same failure.** Its first 500,000 games were spent learning to cross
  into a stage whose tables were empty (0.3% to 65.6%), which looked like recovery at 500,000. By 1M the later
  stage has ample data and the arm still does not finish it; depth-3 conversion on the full-chain boards fell
  from 30.5% to 8.4%. More training cannot be ruled out as a cure, but the trend from 500,000 to 1M is away from
  the control on composite greedy and chain and flat on chain512, so nothing here argues for it.
- **More accurate values, worse play.** The copies do what they were built to do: the later-stage value overstates
  the rewards to come by 85,917 (F1) and 44,250 (F2, 1M) against the control's 134,705 and 169,131. The control's
  overstatement is the earlier stage's valuation read on later-stage boards. Removing it bought nothing and cost
  the play.
- **A reading of why, which these runs support but do not prove.** Under Split512 a later-stage board is valued as
  the earlier-stage board it looks like, so the end of the second lap inherits the confidence of the end of the
  first, which the network completes in most games. A separate later-stage copy holds only what the arm's own
  later-stage play has earned, which is little near the end of the stage because its games end there; greedy
  training has no exploration to get past that. The falling value toward the end of the stage (F1 184,309 to
  79,849; F2 85,916 to 44,774; Stream E 261,840 to 60,576) and the shrinking margin at the first 16384 are what
  this predicts. The runs do not separate it from the alternative that the copies are merely slow, beyond F2's
  failure to improve with twice the games.
- **F3 is a different failure, and a clear one.** Whole-board tables are a handful of weights that every board
  reads. They learned how far the game has got, which under the arm's own play is how near the game is to ending,
  and charged every board for it. Stream E found these features added 0.1% to a mature network's fit; trained
  from scratch they are harmful, not neutral. Indexing them with the stage is not what failed.
- **No value-accuracy-without-gameplay-gain case and no real depth-3 gain** was found beyond the above: no arm is
  ahead of the control on any measure at any age.

## Limits

- **One training seed.** Each arm is a single run; the control against the historical run shows what two runs of
  one architecture differ by (up to 5,637 ± 2,653 of composite greedy score and 1.25 points of conversion). The
  arms' deficits are 10 to 50 times that, so the ranking does not rest on the seed, but no general claim about
  these representations under other recipes is made.
- **Screening depth.** F1 and F3 stop at 500,000 games and F2 at 1M, against the 6.6M of a mature network. The
  conclusion is that none earned further training by the assignment's rules, not that none could ever work.
- **Benchmarks not run.** Quarter, quarter-b, post-32768 and whole-game depth 3 were reserved for promising
  candidates and there were none.
- **F3's early step sizes** were not measured (the coherence sums exist only in the latest checkpoint), and its
  depth-3 conversion is zero because its boards do not play on, which says nothing about search speed.
- **The recipe was held fixed**, as instructed. Optimistic initialisation, exploration or a different late-start
  schedule might change what separate later-stage tables learn; none was tried.

## Reproducing

[MANIFEST.md](MANIFEST.md) has the commits, the settings, every command, the seeds and the checkpoint hashes. Each
run's own `experiments/stream-f-*/manifest.json` records its sessions, commit, settings and timings.
