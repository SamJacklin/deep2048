# Stream A: search correctness and representation audit

Branch `exp/stream-a-search-audit`, from the reviewed commit `cc847d7390e2374154fae66d6e0245aeb252ef03`. Run on the
laptop on 14 December. Everything is in `experiments/audit/`; each figure names the log it comes from under `logs/`.

The reference player throughout: the main network (4.8M games) to the first 16384, then Split512 seed 42 (6.6M games),
`BOUNDARY=1`, `BETA=0`, depth 3, cutoff 0. Its benchmarks: quarter 64.5% ± 0.8% (3,585 arrivals), second quarter set
65.0% ± 0.8% (3,626), 262,827 ± 1,756 added after the 32768 (2,313 boards). ± is one standard error throughout, and a
difference between players is game for game on the same boards and tiles.

## Executive summary

- **Most important finding.** The search is correct, and the places where it is an approximation cost nothing
  measurable. Four corrections were built and benchmarked; none improves play:

  | Correction | Benchmark | Reference | Candidate | Difference |
  |---|---|---:|---:|---:|
  | A leaf after which every spawn ends the game is worth 0 (A1) | quarter, 3,585 arrivals | 64.5% | 64.2% | −0.36 ± 0.11 points |
  | After a 32768, search the real board's tree, leaves read as the reference reads them (A3, B) | after the 32768, 2,313 boards | 262,827 | 263,731 | +905 ± 698 |
  | The same with each leaf read by its own gap (A3, C) | after the 32768, 2,313 boards | 262,827 | 260,824 | −2,002 ± 724 |
  | Leaves lowered by the lap alias's step (A4, diagnostic) | quarter, both sets, 7,211 arrivals | 64.8% | 64.7% | −0.02 ± 0.72 points |

- **Confirmed implementation defect: none.** The reference code was reproduced bit for bit by a second implementation
  at 7,749 of 7,749 roots and by a slow plain-Python search at 400 of 400, and replays its saved games exactly.
- **Does any candidate improve gameplay: no.** No candidate is promoted. The reference stays as it is.
- **The largest thing the audit turned up is in the value function, not the search.** Split512 reads a second-lap board
  that holds no real 512 with the same tuple weights as a first-lap board, and its value steps by about 54,000 points
  in one move where that sharing ends (the 512 made with 16384, 8192, 4096, 2048 and 1024 on the board), then back up
  by about 65,000 when the 32768 is made. Taking the step out of the search's leaves changes 7 decisions a game in the
  last quarter and does not change the conversion rate.
- **Recommended next step.** Stop looking for gains in the search. 77% of the games that fail to make the 32768 end
  with the whole chain 16384 to 1024 on the board (162 of 211), 64% with a 512 beside it: what is left is how well the
  second network plays those last few hundred moves, which is a training question. See the ranked list below.

## Experiment table

| Experiment | Status | Finding | Gameplay effect | Confidence | Recommendation |
|---|---|---|---|---|---|
| A0 Baseline | Done | Checkpoint hashes, features and the prefixes' provenance recorded. Replays exact: 20 of 20 whole games, 200 of 200 quarter, 200 of 200 second set, 100 of 100 after the 32768. The original quarter arrivals were played to the arrival by split64, not Split512 (the second set by Split512). | None | High | None |
| A1 Terminal leaves | Done, negative | 0.16% to 0.51% of leaves are afterstates after which every spawn ends the game; the network gives them 6,879 to 62,810 on average. Valuing them at 0 changes a move's value at 43 of 4,999 roots and the best move at 0. | 64.2% against 64.5% on the quarter: −0.36 ± 0.11 points | High that it does not help (3 standard errors the wrong way) | Keep the reference |
| A2 Slow reference | Done, clean | Second implementation identical at 7,749 of 7,749 roots; slow search agrees at 400 of 400 roots and at the first 32768 made on move 1, 2 or 3; values the same under the 8 symmetries to 6e-16; exact ties at 3 of 7,748 roots; score equals the potential gained less 4 a spawned 4 in 20 of 20 games | None | High | None |
| A3.1 Halved tree | Done | The halved and real trees are the same tree until a tile the size of the root's gap is made. That can happen within the tree at 0.148% of roots after the 32768 (14.1 a game); at 54% of those the halved tree holds a merge the real board lacks | See B and C | High | — |
| A3.2 B: real tree, leaves halved above the root's gap | Done, not promoted | Best move differs at 0.026% of roots after the 32768 (13.1% of the roots that can fill the gap) | +905 ± 698 after the 32768; second 16384 on the last board 62.4% for both | High that any gain is under 2,500 | Keep the reference. B is safe to adopt as a tidier model but is not an improvement |
| A3.2 C: B with each leaf read by its own gap | Done, negative | Best move differs at 0.037% of roots (23.9% of the roots that can fill the gap). The fresh reading moves a leaf's value by tens of thousands of points against its neighbours | −2,002 ± 724 after the 32768 | High that it does not help (2.8 standard errors the wrong way) | Do not use |
| A3.2 D: real rewards | Unresolved, not benchmarked | Real rewards differ from the halved-scale ones only for merges of tiles above the gap, which a three-move tree cannot reach before the trees part: D's values are C's at all 788 gap-filling roots. Real rewards beside leaves on the halved scale are in two units, and no scaling of the leaves was justified | Not measured | — | Do not run |
| A4.1 Evaluator by table | Done | Tuples carry 97% of the value, the strips about 5,000 points and the shapes about 4,900 before the first 16384. The three sums match a slow reference exactly | None | High | None |
| A4.2 Small tables switching on and off | Done | No bias: a move that makes a 128 (shapes switch off, −2,641) has residual +23 ± 6, tuples making it up (+2,765); the move after it +49 ± 6. Same for the 256 and the strips | None found | High | None |
| A4.2 Lap alias (found here) | Done | −54,153 ± 1,904 when the 512 is made with the full chain on the board; +64,813 ± 2,121 when the 32768 is made; +19,310 ± 1,099 when the main network makes the 16384; +20,320 ± 250 at the handover | Leaves lowered by the step: +0.81 ± 1.03 and −0.85 ± 1.01 points on the two quarter sets, −0.02 ± 0.72 pooled | High that the search does not lose conversions to it | No search change. A training question (below) |
| A4.3 Real-input small tables | Skipped: its condition is not met | After the 32768 the small tables read the halved board exactly as the real one at 4,000 of 4,000 roots: tiles are halved only above the gap, the smallest gap seen is the 512, and the tables read no cell above 128 | — | High | None |
| A4.4 Overflow category | Skipped: its condition is not met | Switching the small tables on and off is not harmful (A4.2), and an overflow category would not touch the lap alias, which is in the tuples | — | — | None |
| A5 Update size | Done | Repeated weights barely matter: the sum of m² is 64 to 91 for 90% of boards. The step varies 7 to 10 times over among played afterstates and 44 to 108 times among afterstates not played, all of it through coherence | Diagnostic only | High | One cap proposed for any future training that updates afterstates not played |
| A6 Confirmation | Done | No candidate promoted. The alias diagnostic was run on the independent second arrival set, which reversed its sign | — | — | None |

## Technical evidence

### 1. A leaf after which every spawn ends the game is valued by the network (A1)

- **Code.** [dual.py:51-66](../search/dual.py#L51-L66): at depth 0 `_afterstate` returns `evaluate(...)` without
  looking at what can spawn. One ply shallower the same dead end is exact: `_state` returns 0.0 for a board with no
  legal move ([dual.py:41-47](../search/dual.py#L41-L47)).
- **Minimal example.** Exponents `[[0, 3, 5, 3], [3, 5, 3, 5], [5, 3, 5, 3], [3, 5, 3, 5]]`: one empty cell between two
  8s, so neither a 2 nor a 4 can merge and the game is over after any spawn. `test_audit.py` checks the test in all 8
  symmetries, the two cases where only one of the spawns ends the game, and 20,000 random boards against a plain
  reference.
- **Frequency** (`a1.log`, 4,999 roots):

  | Part of the game | Terminal leaves, share of all | Roots with one | Mean value the network gives them |
  |---|---:|---:|---:|
  | Before the first 16384 | 0.16% | 40.6% | 62,810 |
  | 16384, first three quarters | 0.21% | 44.0% | 54,161 |
  | 16384, last quarter | 0.51% | 60.2% | 6,879 |
  | After the 32768 | 0.29% | 50.6% | 34,858 |

- **Probability-weighted impact.** The chance that the played move's line ends on such a leaf is 0 in the first three
  parts and 0.006% after the 32768; the played move's value changes by −0.3 points on average there and by 0 elsewhere.
- **Root rankings.** A move's value changes at 43 of 4,999 roots; the best move at none.
- **Gameplay.** Quarter benchmark 64.2% against 64.5%, −0.36 ± 0.11 points; rewards to the 32768 −249 ± 77; 5.2% of
  games differ (`bench.log`).
- **Kind.** An approximation at the horizon, not a bug. The exact value does not help: it puts a 0 beside leaves that
  are one spawn from the same end and still carry the network's value. Not promoted, and no whole-game run was made.

### 2. After a 32768 the search runs on the halved board (A3)

- **Code.** [dual.py:102-107](../search/dual.py#L102-L107) halves the root above its largest missing tile (the gap) and
  searches that board as if it were real, with its rewards.
- **What is exact.** While no tile the size of the gap is on the board, the halved board has the same moves, merges and
  spawns as the real one. Tiles above the gap stay equal to each other and unlike any tile below it.
- **Minimal example** (`test_audit.py`, the synthetic counterexample). Real row `[2048, 2048, 8192, 0]` with the 4096
  missing. Both boards merge the 2048s. The real row is then `[4096, 8192]` and cannot move; the halved row is
  `[4096, 4096]` and merges again.
- **Frequency** (`a3.log`, `a3_fills.log`, `a3_check.log`). The gap after the 32768 is the 16384 at 74.5% of roots, the
  8192 at 18.2%, the 4096 at 5.9%, lower at 1.3%; it was never missing or at the 2 or 4.

  | | Roots after the 32768 |
  |---|---:|
  | In 100 reference games (56 reach the 32768) | 532,288 |
  | Whose tree can make a tile the size of the gap | 788 (0.148%, 14.1 a game) |
  | Of those, the halved tree holds a merge the real board lacks | 426 (54.1%) |
  | Such merges; share not legal at all on the real board | 233,796; 10.2% |
  | Merges of two gap-sized tiles in matched trees | 0 |

- **Probability-weighted impact.** At the 788 roots the played move's line passes a false merge with a mean chance of
  12.0% (above 0 at 22.8% of them), fills the gap with 43.0%, and ends on a leaf the player would read otherwise once
  real with 31.0%.
- **Candidates.** All keep three player decisions. `player.py` searches the real tree only where a test that never says
  no wrongly allows the trees to part (0.45% of roots after the 32768) and the reference's tree elsewhere; over 93,784
  boards and the 788 roots its values equal a search with no table and no test at every root.

  | Candidate | Moves | Leaf read | Rewards | Best move differs, all roots after the 32768 | at the 788 roots | Played move's value against the reference's (788 roots) |
  |---|---|---|---|---:|---:|---:|
  | Reference | halved board's | halved above the root's gap | halved board's | — | — | — |
  | B (`REAL`) | real board's | halved above the root's gap | halved scale, from real merges | 0.026% | 13.1% | +1,158 |
  | C (`REAL + FRESH`) | real board's | halved above the leaf's own gap | as B | 0.037% | 23.9% | −18,843 |
  | D (`+ REAL_REWARDS`) | real board's | as C | real | as C | as C | as C |

- **Reward convention.** A real merge that makes 2^m counts 2^m when m is at or below the gap + 1 and 2^(m−1) above.
  With the potential F(board) = Σ tile × (log2(tile) − 1), the halved-scale reward of every move equals the potential
  the halved board gains, checked on 12,000 moves, with one exception: two gap-sized tiles merging. The halved board
  shows their result at half size, so no scale fits; the test confirms the mismatch is exactly (gap + 1) × 2^gap a
  merge. It happened 0 times in the matched trees, so the convention never had to choose.
- **Does the fresh reading add discontinuities (C): yes.** The same real afterstate valued halved above the old gap and
  above the new (`a4.log`, greedy games, 95 changes of gap): −33,500 ± 6,869 on average; by change, 16384 to 8192
  +13,421 ± 5,516, 8192 to 4096 −61,566 ± 3,515, 4096 to 2048 −101,345 ± 20,415. C compares leaves read both ways in
  one tree, which is why its played move looks 18,843 worse than the reference's.
- **Gameplay** (`bench.log`, `a3_report.py`):

  | Player | Added after the 32768 | Against the reference | Games that differ | Last board holds a 16384 | An 8192 its next largest | A 4096 or less |
  |---|---:|---:|---:|---:|---:|---:|
  | Reference | 262,827 ± 1,756 | | | 62.4% | 35.1% | 2.5% |
  | B | 263,731 ± 1,769 | +905 ± 698 | 55.1% | 62.4% | 35.1% | 2.5% |
  | C | 260,824 ± 1,709 | −2,002 ± 724 | 59.4% | 62.3% | 35.1% | 2.5% |

- **Kind.** An intentional approximation, exact at 99.85% of roots after the 32768 and wrong in a way that neither helps nor hurts
  measurably at the rest (B). Reading each leaf by its own gap (C) is the cleaner model on paper and plays worse: the
  two readings of a leaf are on different scales and one tree then holds both.

### 3. The lap alias: value steps where a board stops reading like one a lap earlier (A4)

- **Code.** Split512's tuples read `bb.halved(board, 14, False, 8, False, True)`
  ([bitboard.py:321-347](../../deep_2048/game/bitboard.py#L321-L347)): with a 16384 on the board every tile from the
  1024 up reads a size smaller, the 512 reads as a symbol of its own (15) and the 256 and below are unchanged. No two
  sizes on one board read alike. But a second-lap board with no real 512 reads exactly as a first-lap board:
  16384, 8192, 4096, 2048, 1024 read as 8192, 4096, 2048, 1024, 512.
- **Minimal example** (printed first by `a4_alias.py`). The afterstate
  `2048 4096 8192 16384 / 1024 256 256 0 / 2 8 4 0 / 4 0 0 0` is worth 298,672 to Split512. A 2 spawns in the last
  cell and the best move merges the 256s for 512 points: `2048 4096 8192 16384 / 1024 512 0 0 / 2 8 4 0 / 4 2 0 0`,
  worth 240,713. Nothing was lost on the board and the value fell by 57,446.
- **Frequency and size** (`a4_alias.log`, 200 greedy games each). The step is r + V(next afterstate) − V(afterstate),
  which should average 0:

  | Player | Largest tile | Chain below it | 512s before the move | Tile made | n | Mean step | Median |
  |---|---:|---|---:|---:|---:|---:|---:|
  | Split512 alone, whole games (as trained) | 8192 | full (4096, 2048, 1024) | 1 | 512 | 176 | +55,766 ± 1,443 | +51,714 |
  | Split512 alone | 8192 | none | 0 | 16384 | 175 | +34,841 ± 1,238 | +35,049 |
  | Split512 alone | 16384 | 8192, 4096, 2048 | 0 | 512 | 134 | −5,616 ± 308 | −6,811 |
  | Split512 alone | 16384 | full (8192 to 1024) | 0 | 512 | 118 | −53,619 ± 2,205 | −57,830 |
  | Split512 alone | 16384 | full | 1 | 512 | 76 | −662 ± 346 | −159 |
  | Split512 alone | 16384 | none | 0 | 32768 | 69 | −17,851 ± 3,622 | −3,615 |
  | Composite | 8192 | none | 0 | 16384 (main network) | 181 | +19,310 ± 1,099 | +22,473 |
  | Composite | 16384 | full | 0 | 512 | 125 | −54,153 ± 1,904 | −57,430 |
  | Composite | 16384 | none | 0 | 32768 (`BOUNDARY` reading) | 88 | +64,813 ± 2,121 | +63,721 |
  | Composite | first move by Split512 | | | | 217 | +20,320 ± 250 | |

  The same weights are pulled up by the first lap (+55,766 at the matching first-lap board) and down by the second
  (−53,619): the two laps' true values there differ by about 110,000 and the shared weights sit between them. It
  happens once a game that reaches the full chain (91.8% of quarter arrivals).
- **It is the rule, not the seed.** Each network alone on 200 whole greedy games:

  | Network | First lap, full chain, second 512 made | First 16384 made | Second lap, full chain, first 512 made | First 32768 made |
  |---|---:|---:|---:|---:|
  | Split512 seed 42 | +55,766 ± 1,443 | +34,841 ± 1,238 | −53,619 ± 2,205 | −17,851 ± 3,622 |
  | Split512 seed 43 | +57,112 ± 1,491 | +35,457 ± 1,184 | −52,555 ± 2,019 | −29,899 ± 3,542 |
  | Split512 seed 44 | +56,961 ± 1,692 | +36,110 ± 1,006 | −55,866 ± 2,891 | −21,521 ± 3,579 |
  | Main network (gap rule) | +5,825 ± 805 | +16,439 ± 1,009 | −20,281 ± 2,119 | −16,483 ± 2,660 |

  The three seeds have the same steps to within their errors, so the alias does not explain why seed 42 plays best.
  The main network's rule has it too, at about a third of the size.
- **Root rankings** (`a4_alias.log`, `ALIAS`: a leaf with the full chain and no 512 lowered by 53,619, with the chain to
  the 2048 by 5,616, the steps measured in Split512's own games, set before any benchmark and not tuned). A move's
  value changes at 25.8% of last-quarter roots and 9.0% after the 32768; the best move at 0.40% (about 7 decisions a
  game) and 0.05%.
- **What the player does there** (600 reference games from quarter arrivals). With the full chain and no 512 it spends
  216 moves a game, which is the time a 512 takes to build. A move making the 512 is legal on 1.20 of them and it plays
  another on 0.33; never more than 4 times in a game. Games that put the 512 off make the 32768 75.3% of the time,
  games that never did 73.6%. The board's shape forces the merge: both sideways moves make it.
- **Gameplay.** `ALIAS` on the quarter 65.3% against 64.5%, +0.81 ± 1.03 points; on the second set 64.1% against 65.0%,
  −0.85 ± 1.01; pooled over 7,211 arrivals −0.02 ± 0.72 (`bench-alias.log`). 94% of games differ, so the correction
  does change play; it does not change how often the 32768 is made.
- **Kind.** A representational limitation of sharing weights between laps. It distorts values by tens of thousands of
  points at known boards and does not distort the choice of move enough to measure, because the search rarely has leaves
  on both sides of a step in one tree.

### 4. The small-tile tables (A4)

- **Manifest** (`a0.log`, `a4.log`). Both networks: 8 six-tuples, the top and middle strips read where no cell is above
  128, three nine-cell shapes read where no cell is above 64, 288,832,981 weights, one stage. Split512 adds
  `downgrade_rule: split512`.
- **Contribution** (afterstate of the move played, 5,000 roots):

  | Part of the game | Value | Tuples | Strips | Shapes | Strips read (of 16) | Shapes read (of 24) | Weights read | Different |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | Before the first 16384 | 343,250 | 333,284 | 5,071 | 4,896 | 6.3 | 7.2 | 77.5 | 77.2 |
  | 16384, first three quarters | 321,009 | 311,302 | 4,936 | 4,771 | 5.5 | 6.6 | 76.2 | 75.9 |
  | 16384, last quarter | 279,557 | 272,298 | 3,953 | 3,306 | 3.3 | 3.9 | 71.2 | 71.1 |
  | After the 32768 | 303,152 | 294,440 | 4,491 | 4,221 | 4.7 | 5.6 | 74.3 | 74.2 |

  `a4.log` has the same for each of the 13 tables.
- **Switching on and off** (greedy games, 4.2M moves; residual r + V(next) − V(before)):

  | Part of the game | Move makes a 128 | Tuples' change | Shapes' change | The move after it | Move makes a 256 | Strips' change |
  |---|---:|---:|---:|---:|---:|---:|
  | Before the first 16384 | +23 ± 6 | +2,765 | −2,641 | +49 ± 6 | +77 ± 9 | −1,422 |
  | 16384, first three quarters | +2 ± 6 | +1,504 | −1,603 | +20 ± 5 | +11 ± 8 | −1,414 |
  | 16384, last quarter | −19 ± 23 | +542 | −1,627 | +40 ± 35 | −16 ± 39 | −525 |
  | After the 32768 | +28 ± 12 | +1,067 | −1,521 | +40 ± 13 | +0 ± 18 | −1,169 |

  When a table stops being read the others make up what it gave. Residuals by how many small-table weights the
  afterstate reads are within ±45 points wherever there are 5,000 boards or more. The only large residuals after a 256
  (−3,815 ± 267 in the last quarter, −1,120 ± 101 after the 32768) are the lap alias: the next move makes the 512.
- **Halved tiles.** After the 32768 the tables read the halved board exactly as the real one at 4,000 of 4,000 roots.
- **Hypothetical branches.** On the tree's branches residuals are large (+9,797 to +24,291 on average by part of the game) and
  about 94% of it is the tuples: the known low value of afterstates the player would not choose, not the small tables.
- **Kind.** No issue found.

### 5. How far one update moves a value (A5)

- **Code.** [network.py](../../deep_2048/agents/ntuple/network.py) `update_coherent`: each read of a weight adds
  rate × coherence × error. A board's value moves by rate × error × Σ m² × coherence, m the times a weight is read.
- **Measured** (`a5.log`: 6,000 states of greedy games, every legal afterstate, 7 checkpoints of Split512; the exact
  update replayed on a copy of the touched weights and sums; no checkpoint written):

  | Checkpoint | Rate | Afterstate | Mean \|error\| | Share of the error one update removes: median (5% to 95%) | 95th over 5th percentile | Above 0.5 |
  |---|---:|---|---:|---:|---:|---:|
  | 0.5M games | 0.02 | played | 256 to 1,013 | 0.016 to 0.038 by part of the game | 9.3 | 0.12% |
  | 0.5M games | 0.02 | not played | 19,736 to 29,016 | 0.046 to 0.117 | 43.5 | 8.11% |
  | 2M games | 0.02 | played | 168 to 622 | 0.007 to 0.015 | 8.8 | 0.00% |
  | 2M games | 0.02 | not played | 21,251 to 38,605 | 0.019 to 0.043 | 62.2 | 0.93% |
  | 6.6M games | 0.00125 | played | 91 to 382 | under 0.001 | 6.9 | 0.00% |
  | 6.6M games | 0.00125 | not played | 21,232 to 42,796 | 0.001 to 0.002 | 59.9 | 0.00% |

- **Repeated weights are not the cause.** A board reads 71 to 82 weights and nearly all are different: Σ m² is 64 to 91
  for 90% of boards (294 to 336 for the most symmetric). The step's logarithm correlates +0.99 to +1.00 with coherence
  and +0.10 to +0.25 with Σ m² among played afterstates. The exact update equals the first-order one (ratio 1.000).
- **Played against not played.** An afterstate the player would not choose reads weights with 4 to 10 times the
  coherence (0.04 to 0.16 against 0.004 to 0.04) and 0.5% to 5.5% of its reads are weights never updated. Its target is
  18,000 to 42,000 above its value. At full coherence one update at rate 0.02 would move a value 1.4 to 1.7 times its
  error.
- **What updating every afterstate does** (first order). At 0.5M games and rate 0.02 a move not played moves by 9,153
  points a visit and the played move by 90, of which 48 is its own update: the other moves' updates move the played
  value about as much again through the 8% of reads they share. At 6.6M and rate 0.00125: 357 and 0.9.
- **Kind.** Working as designed. Coherence gives rarely visited weights large steps on purpose. This fits the failed
  refinements (large coherent errors on afterstates not played, spilling into played values) but does not show it
  caused them.
- **One proposal, not implemented.** Cap the board's step and leave each weight's coherence alone:
  Δw_i = rate × c_i × error × min(1, β ÷ (rate × Σ_j m_j² c_j)), with β about 0.5. It changes nothing where the board's
  step is under β (every played afterstate measured from 2M games on) and bounds the 0.4% to 8% of afterstates not
  played whose step is above it at rate 0.02. Dividing by Σ m² alone would do almost nothing: that sum barely varies.

## Candidate performance

| | Reference | TERMINAL (A1) | B: REAL (A3) | C: REAL + FRESH (A3) | ALIAS (A4 diagnostic) |
|---|---:|---:|---:|---:|---:|
| Greedy score | 473,532 ± 1,388 | not measured | same player: applies after the 32768 only where the tree is searched | same | not measured |
| Depth 3 score, whole games | 563,971 ± 2,186 | not run (failed its screen) | not run | not run | not run |
| Quarter conversion | 64.5% ± 0.8% | 64.2%, −0.36 ± 0.11 points | unchanged (acts after the 32768) | unchanged | 65.3%, +0.81 ± 1.03 points |
| Second quarter set | 65.0% ± 0.8% | not run | unchanged | unchanged | 64.1%, −0.85 ± 1.01 points |
| Added after the 32768 | 262,827 ± 1,756 | not run | 263,731, +905 ± 698 | 260,824, −2,002 ± 724 | not run |
| Search speed, decisions a second on one thread, before and after the 32768 | 1,671 and 1,733 | 1,675 and 1,725 | 1,680 and 1,743; 0.89 of the reference's at the roots it searches differently | 1,676 and 1,747; 0.88 at those roots | 1,675 and 1,725 |
| Memory | 2.3 GiB of weights, one table a thread | same | same | same | same |
| Extra training | — | 0 | 0 | 0 | 0 |

Speeds are from `speed.log` (the sampled roots, best of 3 runs). Greedy is unaffected by B and C in principle (a depth 1 tree cannot fill the gap and then merge on it), and TERMINAL and
ALIAS were not worth a greedy run after their depth 3 screens. No whole-game development screen was run: A6 asks for it
for a promoted candidate, and none was promoted.

## Research recommendations

Ranked by evidence, likely effect, cost and fit with fixed depth 3 (all five fit: none changes the search's depth).

1. **Freeze the search.** Evidence: strong (five paired benchmarks of four corrections, none positive beyond 1.3
   standard errors and two clearly negative; the code reproduced two independent ways). Effect of further search corrections: under about 2,500 points after the 32768
   and under about 1.5 points of conversion at 95%. Cost: none.
2. **Measure the last stretch directly.** 162 of 211 failed conversions end with the full chain on the board and 134
   with a 512 as well. A benchmark that starts at the first board with the full chain (91.8% of quarter arrivals reach
   it, 70.6% of those convert) would put every game in the part that decides the outcome, so it would see a given
   change with fewer games than the quarter benchmark. Evidence: strong for where games end, none yet for a fix.
   Cost: one prefix run.
3. **The lap alias as a training question.** Evidence: strong that the value is wrong by tens of thousands of points at
   known boards. Against it mattering: taking it out of the search's leaves does not change conversions, and the three
   seeds of Split512 have the same step while their play differs by 7,000 to 11,000 points at greedy, so it is not what
   separates a good network from a worse one. What is untested is whether a network trained without it (a lap marker
   that is always on, or first-lap games kept out of the entries the composite player reads) would be better
   everywhere. In the composite player Split512 never plays the first lap, yet its first-lap games pull those weights
   up by about 55,000. Effect: unknown, and the two checks above point to small. Cost: one training run.
4. **The update cap (A5)** for any future run that updates afterstates the player did not choose. Evidence: the step
   there varies 44 to 108 times over and 0.4% to 8% of updates remove over half the error at rate 0.02. It is not
   shown that this caused the failed refinements. Cost: a few lines; needs its own screen.
5. **B as a tidier model.** No measurable gain (+905 ± 698). Adopt only if a cleaner description of the search is
   wanted for a write-up.

## Final operational state

- **Completed:** A0, A1, A2, A3.1, A3.2 (B and C), A3.3, A4.1, A4.2, A5, A6.
- **Skipped under their conditions:** A4.3 (the small tables never read a halved tile), A4.4 (switching the small
  tables on and off is not harmful). **Unresolved by design:** A3.2's D (no justified units; not benchmarked).
- **Not run:** whole-game and greedy screens of a candidate (none was promoted); the alias diagnostic after the 32768
  (its two conversion screens were null).
- **One addition to the plan:** the lap alias came out of A4.2's residuals, and its effect on decisions was measured
  with one pre-set correction on the two quarter benchmarks.
- **Preserved:** code and 23 unit tests in `experiments/audit/`; logs in `experiments/audit/logs/`; sampled roots and
  small result arrays in `experiments/audit/data/`; candidate games in `experiments/paired-games/games/audit-*.npy`;
  the candidate manifest in `experiments/audit/MANIFEST.md`. No checkpoint was written, changed or deleted. The
  reference implementation (`experiments/search/dual.py`, `deep_2048/`) is untouched: every candidate lives in
  `experiments/audit/player.py` behind a flag that is off by default.
- **Final evaluation seeds 200,000 to 209,999:** not touched.
- **Jobs running:** none.
- **Time used:** about 3 hours 20 minutes of the 12 hours.
