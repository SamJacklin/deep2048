# Search at play time on the 9-cell network

Written 2026-11-29, extended 2026-11-30. Greedy play is the project's headline. This file records how the best greedy network behaves when it is allowed to search, why the gain is smaller than published ones, and what was tried to raise it.

**Search adds about 32k at depth 3, or 47k with a correction to the values at the end of the search. All of that gain is made before the last stretch of the 16384 stage, where half the games die whether our player is greedy, depth 3 or depth 4. Guei's released network is 61k behind ours at greedy, and from the same last-stretch boards its depth 3 lifts the share making the 32768 from 40.5% to 58.3%. So the positions and the search code are sound, and the fault is in our network's values after 16384. A second set of weights that reads the real tiles there, learned from the greedy player's own games and read only by the search in the last stretch, lifts depth 3 to 508,194 (+22,509 ± 6,077 over the link correction) on the seeds its use was chosen on.**

The network throughout is `checkpoints/ntuple/small-ninth-nolate/latest.npz` (5.4M training games), played with repeated halving. Depth 3 means the move, the tile that appears, and two more moves with their tiles, which is the published 3-ply.

## Where we stand

| Player | Games | Score | ≥16384 | ≥32768 | 16384→32768 | Minus greedy, same seeds (± 1 se) |
|---|---:|---:|---:|---:|---:|---:|
| Greedy | 50,000 | 433,454 | 88.9% | 32.1% | 36.1% | — |
| Greedy, seeds 0 to 999 | 1,000 | 438,425 | 89.7% | 32.9% | 36.7% | — |
| Depth 3 | 1,000 | 469,960 | 95.9% | 35.4% | 36.9% | +31,535 ± 7,678 |
| Depth 3 with the link correction | 1,000 | 485,685 | 95.9% | 41.6% | 43.4% | +47,260 ± 7,809 |
| Depth 3 with the link correction, and the search weights in the last stretch | 1,000 | 508,194 | 95.9% | 47.8% | 49.8% | +69,769 ± 8,022 |
| Depth 4, seeds 0 to 199 | 200 | 449,481 | 96.0% | 28.0% | 29.2% | −14,533 ± 16,270 |

Greedy scores 464,014 on seeds 0 to 199, well above its 50,000-game average, so the depth 4 row is not evidence that depth 4 loses to greedy. It is evidence that one more move of search does not raise the conversion.

Guei's 8×6 at depth 3, for comparison: 475,126 with one stage after 100M games, and 563,316 with two stages and downgrading after 200M. Ours is level with his one-stage figure after 5.4M games and about 80k short of his best.

## What search does, network by network

Depth 3 against greedy on 400 seeds, five networks:

| Network | Greedy | Depth 3 | Change in 16384→32768 |
|---|---:|---:|---:|
| Strips, 3.6M | 359,889 | 416,533 | +2 points |
| Strips, 4.8M | 386,543 | 429,545 | −3 |
| Strips, 5.8M | 367,030 | 422,826 | −2 |
| Strips, 7.0M | 379,561 | 447,969 | +5 |
| 9-cell, 5.4M | 447,233 | 463,357 | −1 |

On every network depth 3 lifts the share reaching 16384 to about 95% and leaves the conversion after 16384 where it was. There is no trend with training.

## Where the games die after 16384

The stage is cut into four stretches by score, which tracks how far the chain of big tiles has been built. The boundaries are approximate. Each cell is the share of the games entering the stretch that die in it.

| Stretch | Greedy (10,000 games) | Depth 3 (1,000) | Depth 3, link correction (1,000) | Depth 4 (200) |
|---|---:|---:|---:|---:|
| 16384 alone | 8.1% | 3.3% | 3.3% | 4.7% |
| 8192 built | 8.4% | 3.5% | 3.2% | 3.3% |
| 4096 built | 12.8% | 12.7% | 7.7% | 15.8% |
| 2048 built, to the 32768 | 50.9% ± 0.6 | 54.7% ± 1.8 | 49.8% ± 1.7 | 62.4% ± 4.0 |

- **Search works early in the stage.** Deaths fall by more than half in the first two stretches, as they do before 16384.
- **The link correction repairs the third stretch.** That is where its gain comes from.
- **Nothing in our search reaches the last stretch.** It holds 58% of greedy's deaths after 16384 and 71% of depth 3's.
- **The matching stretch before 16384 is mild.** With 8192, 4096 and 2048 built, greedy loses 6.4% and depth 3 loses 3.3%.

Counted by moves, greedy's risk of dying rises with every tile added to the chain, and is 4 to 9 times higher with a 16384 on top than with an 8192 on top at the same chain length (`stretch.py`, 3,000 games):

| Big tiles in the chain | Deaths per 10,000 moves, 8192 on top | 16384 on top |
|---:|---:|---:|
| 1 | 0.06 | 0.26 |
| 3 | 0.26 | 0.96 |
| 5 | 0.89 | 4.44 |
| 7 | 2.71 | 14.66 |
| 9 | 4.36 | 37.19 |

Depth 3's death rate as a fraction of greedy's fades in the same way in both stages. It is about 0.45 with one or two big tiles after 16384, 0.73 with three, and about 1.0 beyond. Before 16384 it is about 0.25 until the chain is seven tiles long and 0.94 ± 0.27 after that (13 deaths).

## What was tried

### The link correction: +15,725 ± 6,298 over plain depth 3

After 16384 the network reads the chain halved. When a small tile joins the chain, that tile is halved too, and the board reads as if a tile had vanished. `calib.py` measured the fall in value at that moment at 13k to 34k, depending on where in the chain it happens.

A search compares boards on both sides of that fall. `search_fix.py` adds the measured fall back to each board at the end of the search, once for every tile the chain gained since the board the search began from. Five variants were tried on seeds 0 to 399 (one number for every position or one for each, at one to two times the measured size). All gained between 7k and 22k, and the two best were rerun on 600 fresh seeds:

| Depth 3, 1,000 seeds | Score | 16384→32768 | Minus plain depth 3 (± 1 se) |
|---|---:|---:|---:|
| Plain | 469,960 | 36.9% | — |
| One number for all positions | 480,232 | 40.7% | +10,272 ± 6,128 |
| One for each position, doubled | 485,685 | 43.4% | +15,725 ± 6,298 |

The correction costs greedy play 3,171 ± 2,355 over 5,000 games, so it is a setting for search only. Reading every board in the search with the first board's halving (Guei's downgrading) was worse than plain search on this network.

### A second set of weights after 16384: lost 50k, stopped

An older two-stage network converts better under search than its one-stage relative (18.4% against 8.0% at depth 3, 400 seeds), so a second stage was started on the 9-cell network. It began as an exact copy, which replayed the base's games move for move, and then trained on whole games at 0.005.

| Games trained | Greedy, minus the base (± 1 se) | Depth 3, minus the base |
|---:|---:|---:|
| 5.6M | −38,538 ± 3,458 | −44,623 ± 10,142 |
| 5.9M | −49,623 ± 3,458 | −44,881 ± 10,544 |

The values after 16384 are about 117k above what the games go on to earn. The separate weights began to move toward the truth, by about 10k in 270k games, and play fell apart as they moved. The run was stopped at 5.9M. This agrees with the roadmap's closed list: second stages need far more games than the budget allows.

### One more move of search: no gain

Depth 4 on 200 seeds converts 29.2% after 16384, against 37.0% for depth 3 and 41.0% for greedy on the same seeds. The fall is about 1.6 standard errors, so it is not established as a real loss, but a clear gain is ruled out. In the last stretch depth 4 loses 62.4% ± 4.0, above greedy's 50.9%.

The link correction helps depth 4 about as much as it helps depth 3, and leaves it no better than depth 3. Seeds 0 to 199:

| Player | Score | 16384→32768 | Lost in the last stretch |
|---|---:|---:|---:|
| Greedy | 464,014 | 41.0% | 46.5% |
| Depth 3 | 462,510 | 37.0% | 54.2% |
| Depth 3 with the link correction | 480,585 | 44.4% | 46.2% |
| Depth 4 | 449,481 | 29.2% | 62.4% |
| Depth 4 with the link correction | 470,710 | 38.0% | 55.5% |

Depth 4 with the correction is +21,229 ± 13,767 over plain depth 4 and −9,875 ± 16,855 against depth 3 with the correction. With or without it, a deeper search does not convert better.

### Depth 2: the correction matters more than the extra move

Seeds 0 to 999:

| Player | Score | ≥16384 | ≥32768 | 16384→32768 | Minus greedy (± 1 se) |
|---|---:|---:|---:|---:|---:|
| Greedy | 438,425 | 89.7% | 32.9% | 36.7% | — |
| Depth 2 | 430,789 | 92.8% | 26.6% | 28.7% | −7,636 ± 7,605 |
| Depth 2 with the link correction | 464,284 | 92.8% | 38.5% | 41.5% | +25,859 ± 7,760 |
| Depth 3 | 469,960 | 95.9% | 35.4% | 36.9% | +31,535 ± 7,678 |
| Depth 3 with the link correction | 485,685 | 95.9% | 41.6% | 43.4% | +47,260 ± 7,809 |

The correction is worth +33,494 ± 5,661 at depth 2 and +15,725 ± 6,298 at depth 3. With it, depth 3 is +21,402 ± 7,451 over depth 2. Share of the games entering each stretch that die in it:

| Stretch | Greedy | Depth 2 | Depth 2, corrected | Depth 3 | Depth 3, corrected |
|---|---:|---:|---:|---:|---:|
| 16384 alone | 7.8% | 4.8% | 4.8% | 3.3% | 3.3% |
| 8192 built | 8.0% | 6.1% | 4.6% | 3.5% | 3.2% |
| 4096 built | 14.5% | 24.2% | 7.7% | 12.7% | 7.7% |
| 2048 built, to the 32768 | 49.5% | 57.6% | 50.5% | 54.7% | 49.8% |

### Training with expected backups: no help to search

A plain 8×6 pair at 6.65M games, one trained with the expected value over the next tile as its target, 400 seeds with repeated halving:

| Network | Greedy | Depth 3 | 16384→32768 at depth 3 | Depth 3 minus greedy (± 1 se) |
|---|---:|---:|---:|---:|
| Control | 339,700 | 404,333 | 15.1% | +64,633 ± 8,490 |
| Expected backups | 341,138 | 404,561 | 16.1% | +63,422 ± 9,464 |

The two depth 3 players differ by +228 ± 7,988.

### What a death counts for inside the search: no help

The values after 16384 are about 93k too high, so a death (worth 0) looks worse to the search than it is. Depth 3 with the link correction, 400 seeds:

| A death with 16384 on top counts for | Score | 16384→32768 | Lost in the last stretch | Minus 0 (± 1 se) |
|---|---:|---:|---:|---:|
| 0 | 485,814 | 44.4% | 47.8% | — |
| +93,000 | 468,660 | 38.3% | 52.6% | −17,154 ± 6,834 |
| −93,000 | 485,142 | 43.0% | 49.7% | −672 ± 3,614 |

## Against Guei's released network

`guei_weights.py` converts the weights released with TDL2048+ (`8x6patt.w`, a 2019 baseline, not his record network) into one of our checkpoints, to measure against only. His eight patterns are our `8x6` in the same order, and the network reads the real tiles at every stage. Our code reproduces his program on it: 372,714 ± 1,369 at greedy over 10,000 games against his 371,920, and 445,172 at depth 2 over 2,000 against his 449,583.

| Guei's released network | Games | Score | ≥16384 | ≥32768 | 16384→32768 |
|---|---:|---:|---:|---:|---:|
| Greedy (our code) | 10,000 | 372,714 | 85.6% | 22.5% | 26.3% |
| Depth 2 (our code) | 2,000 | 445,172 | 94.2% | 41.9% | 44.5% |
| Depth 3 (his program) | 1,000 | 484,330 | 97.2% | 53.6% | 55.1% |

It is 61k behind our network at greedy and level with our corrected depth 3 (485,685) at depth 3.

### The same boards, both networks (`cross.py`)

A board is the first one in a greedy game with the stage's tile on top and every tile down to 2048 in the chain, which is where the last stretch begins. Every player carries every board on to the next top tile or the game's end, on the same tiles. Share making the 32768 from a 16384 (2,000 games a network; ± 1 se about 1.4 points):

| Carried on by | From our boards (1,363) | From Guei's boards (1,077) |
|---|---:|---:|
| Ours, greedy | 44.8% | 47.9% |
| Ours, depth 2 with the link correction | 47.9% | 45.1% |
| Ours, depth 3 | 40.2% | 42.2% |
| Ours, depth 3 with the link correction | 46.1% | 47.4% |
| Guei's, greedy | 40.5% | 42.6% |
| Guei's, depth 2 | 55.2% | 55.2% |
| Guei's, depth 3 | 58.3% | 59.2% |

Our greedy player is the better of the two from either set of boards, and Guei's search gains 17 points from either set while ours gains none. One stage earlier the two networks search alike. Share making the 16384 from an 8192 with the chain built to 2048:

| Carried on by | From our boards (1,904) | From Guei's boards (1,867) |
|---|---:|---:|
| Ours, greedy | 93.0% | 93.8% |
| Ours, depth 2 | 96.1% | 95.4% |
| Ours, depth 3 | 97.0% | 96.3% |
| Guei's, greedy | 90.7% | 90.7% |
| Guei's, depth 2 | 96.3% | 96.0% |
| Guei's, depth 3 | 97.4% | 97.6% |

Our network reads the real tiles before 16384 and halved ones after it.

### Separate weights after 16384 are not enough

The older two-stage network (`final-long-stage2-tc0.005`, 8.2M games) has its own weights after 16384, which still read halved boards. Share making the 32768:

| Carried on by | From our boards (1,363) | From its own boards (928) |
|---|---:|---:|
| Two-stage, greedy | 17.8% | 14.9% |
| Two-stage, depth 2 | 19.4% | 18.2% |
| Two-stage, depth 3 | 19.1% | 19.7% |
| Ours, greedy | 44.8% | 42.2% |
| Ours, depth 3 with the link correction | 46.1% | 43.5% |

Its depth 3 gains +4.8 ± 1.7 points on its own boards and +1.3 ± 1.5 on ours.

## What the failure is not

- **Depth 3 is not choosing worse moves than greedy.** Where the two differ in the last 64 moves before a greedy death, each move was played out 32 times (`disagree.py`, 2,000 games). In the last four moves, depth 3's move is worth +1,790 ± 374 in rewards with a 16384 on top and +1,702 ± 605 with an 8192 on top. A rescued game then makes the next tile 7.6% of the time after 16384 and 18.6% before it.
- **Search does not stall.** Depth 3 spends the same number of moves at every chain length as greedy (`stretch.py`), so it is not avoiding the moves that extend the chain.
- **The network is not blind to crowding.** Its error is the same, within about 12k, at every count of empty cells and of equal neighbours (`doom.py`).
- **A constant error is not the cause.** Values after 16384 are about 93k too high everywhere (288k against 194k earned), and before 16384 about 12k too low. A shift that is the same for every move does not change which move is best.

- **The positions are not the cause.** Guei's search gains as much from our boards as from its own.
- **The search code is not the cause.** It reproduces his program's scores on his network.
- **The last stretch is not beyond a search of three moves.** This file said so until 30 November: deaths on a long chain build over tens of moves, and the network marks a doomed board down late (199k at 64 moves before a death, 112k at 4, against a stage average of 288k). That is true of our network and it is not a limit on search, because Guei's depth 3 saves 17 points of those games.

## What the failure is

Our network's values after 16384 rank moves well enough for greedy play and are not accurate enough to search with. The same network searches as well as Guei's one stage earlier, where it reads the real tiles. After 16384 it reads every board halved, with weights it shares with the stage before, so a board with a 16384 on top is valued as the matching board with an 8192 on top, where a death is 4 to 9 times less likely at the same chain length.

Established: the fault is in the values after 16384, and separate weights that still read halved boards do not repair it. Weights for that stage that read the real tiles were tested next and do help the search, in the last stretch only (below). Not ruled out: that Guei's values there are better only because of his far longer training.

## What moves the last stretch

Greedy play, 10,000 games each, share of the games entering each stretch that die in it:

| Network | Score | 16384 alone | 8192 built | 4096 built | 2048 built, to the 32768 |
|---|---:|---:|---:|---:|---:|
| Plain 8×6, 4.6M | 335,284 | 16.6% | 15.6% | 22.3% | 71.6% |
| Strips, 5.8M | 391,833 | 12.3% | 11.6% | 16.1% | 58.5% |
| 9-cell, 5.4M | 434,666 | 8.1% | 8.4% | 12.8% | 50.9% |

Each step up in the small-tile tables lowers every stretch, the last one included. No change to the search has done that.

## Search weights that read the real tiles (`leaf.py`)

The network is frozen. On every board with a 16384 or more, a correction is added to its value: a constant, plus a plain 8×6 network that reads the real tiles (134,217,728 weights, 537 MB, `deep_2048/agents/ntuple/residual.py`). Greedy play never reads it, so the greedy score is untouched.

- **Games:** the frozen network's greedy games (repeated halving), played on from a greedy game's first board with a 16384, to its end or a second 32768. 8,884 starting boards from seeds 1,000,000 up.
- **Learning:** each game is learned from its end backwards, TD(0) with temporal coherence, 0.1 a board, from zero. The constant is fitted first as the mean of what the games earned minus the network's value: −117,066.
- **Run:** `leaf-ninth`, 10 rounds of 100,000 games on the 9-cell network, about 135 games a second, 2.5 hours with its tests. Only the last round's weights were kept.

### From the last-stretch boards: +5.8 points over the link correction

`cross.py`'s 1,363 boards (the start of the last stretch) carried on to a 32768 or the game's end, on its tile streams. Share making the 32768 (± 1.3 to 1.4):

| Games learned from | Depth 2 | Depth 3 |
|---:|---:|---:|
| 0, no correction | — | 40.2% |
| 0, the constant alone | 38.5% | 36.7% |
| 100,000 | 22.7% | 26.9% |
| 200,000 | 33.4% | 38.4% |
| 300,000 | 34.6% | 39.7% |
| 400,000 | 41.4% | 44.9% |
| 500,000 | 45.6% | 49.9% |
| 600,000 | 48.3% | 54.4% |
| 700,000 | 49.6% | 53.6% |
| 800,000 | 48.8% | 52.3% |
| 900,000 | 49.6% | 53.3% |
| 1,000,000 | 47.8% | 51.9% |

On the same boards greedy makes it 44.8%, depth 3 with the link correction 46.1% and Guei's network at depth 3 58.3%. At 1M games the weights are +5.8 ± 1.8 on the link correction and −6.4 ± 1.8 on Guei's. The best round was the sixth; from there the mean of earned minus value before each update drifted from +81 to −2,276, so the values were still moving at a fixed rate.

### Whole games: a loss everywhere after 16384, a gain in the last stretch only

Depth 3, seeds 0 to 999 (`leaf_games.py`). The game is the link-corrected player's up to the point where the weights are switched on.

| The search reads the weights | Score | ≥16384 | ≥32768 | Average of a 32768 game | Minus the link correction (± 1 se) |
|---|---:|---:|---:|---:|---:|
| Never (link correction) | 485,685 | 95.9% | 41.6% | 662,627 | — |
| From the first 16384 on | 369,254 | 95.9% | 15.0% | — | −116,431 ± 5,563 |
| The same, constant 0 | 378,940 | 95.9% | 17.1% | — | −106,745 ± 5,711 |
| The same at depth 2 | 344,202 | 92.8% | 9.4% | — | −141,484 ± 6,056 |
| **In the last stretch only** | **508,194** | 95.9% | 47.8% | 675,692 | **+22,509 ± 6,077** |
| In the last stretch and after a 32768 | 473,580 | 95.9% | 47.8% | 603,278 | −12,105 ± 5,283 |

- **On for the whole stage, the games die early in it.** Deaths with 16384 on top, by score (230k to 330k, 330k to 376k, above 376k): plain depth 3 33, 145 and 427; with the weights 257, 433 and 115.
- **`leaf_disagree.py` does not find the harm move by move.** Over 600 greedy games the weights' depth 3 move differs from the base's in 26% to 48% of positions, and played out by greedy 32 times each the difference in making the 32768 is −0.10 ± 0.23, −0.14 ± 0.26 and −0.14 ± 0.26 points in the first three stretches and +0.43 ± 0.25 in the last. A tenth of a point lost on each of a thousand differing moves would be enough for the collapse.
- **In the last stretch alone it is the best depth 3 player so far:** +6.2 ± 2.0 points making the 32768.
- **After a 32768 it costs 34,614 ± 2,309** against the last-stretch player: as many games make the 32768 and each then scores 72k less.
- **It holds on fresh seeds.** Where to switch the weights on was chosen on seeds 0 to 999, so both players were played on seeds 1,000 to 1,999:

| Depth 3, 9-cell network | Seeds 0 to 999 | Seeds 1,000 to 1,999 | All 2,000 |
|---|---:|---:|---:|
| Link correction | 485,685 | 479,024 | 482,355 |
| Search weights in the last stretch only | 508,194 | 504,399 | 506,297 |
| Difference (± 1 se) | +22,509 ± 6,077 | +25,375 ± 6,128 | +23,942 ± 4,315 |
| ≥32768 | 41.6% → 47.8% | 39.1% → 48.0% | 40.4% → 47.9% |

- **A fault found on the way:** from the commit that added the after-32768 setting until 1 December, `leaf_games.py` kept that setting on whatever was asked (an afterstate was stored under its name). The 508,194 games were played before it. The first fresh-seed file was therefore the after-32768 player's and is named so (`leaf-ninth-1M-last32-d3-1000-from1000.npy`: 474,068, −4,957 ± 5,460 on the link correction).

## The three-table network under search

`checkpoints/ntuple/small-three-nolate/latest.npz`: three 9-cell tables read up to 64 (288,832,981 weights), the 9-cell network's schedule from zero (stalls at 2.0M and 3.8M games, then 1M at 0.005 with no late starts; 4.8M games).

| Network | Greedy, 50,000 games | ≥16384 | ≥32768 | Depth 3 with the link correction, seeds 0 to 999 | ≥16384 | ≥32768 | Average of a 32768 game |
|---|---:|---:|---:|---:|---:|---:|---:|
| 9-cell, 5.4M | 433,454 | 88.9% | 32.1% | 485,685 | 95.9% | 41.6% | 662,627 |
| Three tables, 4.8M | 443,256 | 90.3% | 33.5% | 486,207 | 95.8% | 41.0% | 670,697 |
| Three tables minus 9-cell (± 1 se) | +9,802 ± 1,131 | +1.4 | +1.4 | +522 ± 7,473 | | | |

Its greedy gain is not seen at depth 3, though 1,000 games could hide a gain of that size. One run of each network.

### Search weights on the three-table network: +9,956 ± 4,202, under half the 9-cell network's gain

`leaf-three`: the same learning on the three-table network, 1M games, the rate a quarter (0.025 a board) after 600,000, a copy kept after every round (`checkpoints/ntuple/leaf-three/games_N.npz`). Constant −124,234. From its own 1,454 last-stretch boards, share making the 32768 at depth 3 (± 1.3): no weights 44.6% (greedy 48.5%), 500,000 games 51.7%, 600,000 56.4%, then 54.3%, 54.3%, 55.3% and 55.3% at 1M. The lower rate stopped the first run's slide and did not pass its peak.

Whole games at depth 3, weights in the last stretch only:

| Three-table network | Seeds 0 to 999 | Seeds 1,000 to 1,999 | All 2,000 |
|---|---:|---:|---:|
| Link correction | 486,207 | 484,025 | 485,116 |
| Search weights after 1M games | 491,694 | 498,450 | 495,072 |
| Difference (± 1 se) | +5,487 ± 6,060 | +14,424 ± 5,824 | +9,956 ± 4,202 |
| ≥32768 | 41.0% → 43.9% | 40.9% → 45.3% | 40.9% → 44.6% |
| Search weights after 600,000 games | 495,379 (+9,172 ± 6,183) | — | — |

- The gain is real and 14k smaller than on the 9-cell network (+23,942 ± 4,315), a difference of about 2.3 standard errors.
- With the search weights the 9-cell network is the better depth 3 player, 506,297 against 495,072, though it is 9.8k behind at greedy.
- The board test compares with plain depth 3, and in whole games the weights replace the link-corrected player, so the board test overstates what whole games gain. The link-corrected player was not played from the three-table network's boards.

## Where in the last stretch the search fails (1 December)

### Not foresight: every set of values sees a death equally late (`see.py`)

6,000 greedy games of the player; from each that dies in the last stretch, the afterstate 4, 16, 64 and 256 moves before the death; from each that makes the 32768, one last-stretch afterstate at random. The figure is the share of (safe, doomed) pairs, tiles summing to within the same 128, in which the values put the safe board higher. 50% is blind. Standard errors are 0.7 to 1.5 points.

| Games played by | Values | 4 moves before the death | 16 | 64 | 256 |
|---|---|---:|---:|---:|---:|
| Three-table network | Its own | 91.0% | 87.5% | 64.6% | 53.7% |
| | Its search weights (`leaf-three`) | 86.9% | 80.8% | 66.3% | 54.3% |
| | Guei's | 86.6% | 80.0% | 65.2% | 52.3% |
| Guei's network | Three-table network's | 91.2% | 85.1% | 63.1% | 52.7% |
| | Its search weights | 86.5% | 79.6% | 65.5% | 53.6% |
| | Guei's own | 89.8% | 80.5% | 64.0% | 54.8% |

- No set of values sees a death more than about 64 moves ahead, and ours is the best of the three inside 16 moves. Guei's search does not gain from better foresight.
- Without the matching on tile sum the figures mislead (ours 44.1% and Guei's 74.2% at 256 moves): a doomed board sits later in the stretch than a safe one drawn at random, and each set of values trends with progress in its own way.
- Deaths cluster at the very end: 4 moves before a death the tiles sum to a median of 32,632 in our games and 32,369 in Guei's, and the stretch ends at 32,768.

### The whole gap to Guei's depth 3 is the final quarter

The last stretch takes about 935 moves. From `cross.py`'s 1,363 boards of the 9-cell network, share of all boards dying 0 to 250, 250 to 500, 500 to 750 and more than 750 moves on (from the saved games' move counts):

| Player | First quarter | Second | Third | Final | Makes the 32768 | Of those reaching the final quarter, die |
|---|---:|---:|---:|---:|---:|---:|
| Our greedy | 5.4% | 7.0% | 10.5% | 32.2% | 44.8% | 41.9% |
| Our depth 3 | 3.4% | 7.0% | 12.5% | 36.8% | 40.2% | |
| Our depth 3 with the link correction | 3.4% | 6.2% | 12.0% | 32.2% | 46.1% | 41.2% |
| Guei's greedy | 6.0% | 12.4% | 13.6% | 27.5% | 40.5% | 40.4% |
| Guei's depth 3 | 4.5% | 6.4% | 9.5% | 21.3% | 58.3% | 26.8% |
| Our depth 3 with the search weights, 600,000 games | 9.7% | 8.1% | 6.4% | 21.4% | 54.4% | 28.3% |
| The same, 1M games | 10.4% | 8.5% | 6.7% | 22.5% | 51.9% | 30.2% |

The same from the three-table network's 1,454 boards: greedy 3.5%, 6.5%, 8.2%, 33.3% (final-quarter death rate 40.7%); search weights after 600,000 games 7.2%, 7.2%, 8.4%, 20.8% (27.0%); after 1M 7.7%, 6.9%, 8.0%, 22.1% (28.5%).

- Three players lose about 41% of the games that reach the final quarter: our greedy, our link-corrected depth 3 and Guei's greedy. Only Guei's depth 3 does better. His network does not know the end of the stage better than ours; his values gain from search there and ours do not.
- The search weights already match his search in the final quarter (27% to 30% against 26.8%). They lose it in the first quarter, where 7% to 10% of boards die against 3.4% for the link-corrected player.
- Why the halved values gain nothing from search in the final quarter is not established.

### Switching the search weights on later: +14,753 ± 5,699 on the three-table network

`GAP` in `leaf_games.py` sets how long the chain must be before the search weights are read: 11 is the whole last stretch, 10 once the 1024 is built (about half way), 9 once the 512 is (about the final quarter). Three-table network, `leaf-three` after 1M games, depth 3, seeds 0 to 999:

| Search weights read | Score | Minus the link correction (± 1 se) | ≥32768 | Average of a 32768 game |
|---|---:|---:|---:|---:|
| Never (link correction) | 486,207 | — | 41.0% | 670,697 |
| Whole last stretch | 491,694 | +5,487 ± 6,060 | 43.9% | 666,479 |
| Once the 1024 is built | 500,960 | +14,753 ± 5,699 | 47.1% | 665,663 |
| Once the 512 is built | 498,970 | +12,763 ± 5,379 | 44.8% | 675,352 |

The setting was chosen on these seeds; the two later settings are not told apart. On seeds 1,000 to 1,999 the 1024 setting scores 499,375 (+15,350 ± 5,415 on the link correction's 484,025) and is level with the whole last stretch (+925 ± 5,910). Over all 2,000 seeds it scores 500,168, +15,051 ± 3,929 on the link correction and +5,096 ± 4,180 on the whole last stretch, so later is no worse and is not shown to be better.

### After the 32768: tile-downgrading at the root, +8,451 ± 1,370

Guei's 3-ply table gives 563,316 with 57.90% reaching the 32768, and the same network without tile-downgrading 538,582 with 57.58% (his Tables X and VIII). Ours with the 1024 setting is 500,168 with 46.3%, a 32768 game averaging 668,671 and every other game 354,884. At his rate with our averages we would score 536,567, so of the 63k between us about 36k is the 32768 rate and about 27k is play after the 32768, which is what his downgrading buys him (+24,734 at an unchanged rate).

Of our 32768 games, 35% build another 16384. Most of the rest die near 625,000 with the 32768 and a full chain from the 8192 down, the same kind of board as the last stretch, where the search weights were off (read from the real board with a 32768 on it they cost 34,614).

`DOWN=1` in `leaf_games.py`: with a 32768 on top, every tile above the largest missing one is halved before the search (Guei's rule, applied once at the root), which turns the board into one of the 16384 stage, and where that board is in the last stretch the search weights choose the move from it. Three-table network, `leaf-three` after 1M games, depth 3, the 1024 setting:

| | Seeds 0 to 999 | Seeds 1,000 to 1,999 | All 2,000 |
|---|---:|---:|---:|
| Link correction | 486,207 | 484,025 | 485,116 |
| Search weights from the 1024 | 500,960 | 499,375 | 500,168 |
| The same with tile-downgrading after the 32768 | 509,317 | 507,921 | 508,619 |
| Downgrading minus none (± 1 se) | +8,357 ± 1,892 | +8,546 ± 1,984 | +8,451 ± 1,370 |
| Minus the link correction | +23,110 | +23,896 ± 5,547 | +23,503 ± 4,023 |
| ≥32768 | 47.1% | 45.5% | 46.3% |
| Average of a 32768 game, without → with | 665,663 → 683,406 | 671,786 → 690,568 | 668,671 → 686,925 |
| 32768 games building another 16384 | 33.1% → 44.6% | 37.6% → 48.6% | 35.3% → 46.5% |

The games are identical until the first 32768, which is why the difference is measured so closely. The 9-cell network the same way (`leaf-ninth`, seeds 0 to 999): 512,178 with 46.8% reaching the 32768, against 508,194 with its weights on for the whole last stretch and no downgrading (+3,984 ± 6,225); a 32768 game averages 689,251 against 675,692.

Where depth 3 games die after the 16384, read from final scores (three-table network, all 2,000 seeds, share of the games with a 16384): 3.8% before the 8192 is built, 3.9% before the 4096, 3.8% before the 2048, and 40.2% in the last stretch with the search weights and downgrading (45.8% with the link correction alone). The 11.5% before the last stretch are played by the link correction alone.

### Small-tile tables inside the search weights: no gain

`SMALL=1` in `leaf.py` gives the search weights the base's own small-tile tables beside their 8×6 (288.8M weights in place of 134.2M), learned the same way. Three-table network, 1M games, the rate a quarter after 600,000. Share of the 1,454 boards making the 32768 at depth 3 (± 1.3):

| Games | 200,000 | 400,000 | 600,000 | 800,000 | 1M |
|---|---:|---:|---:|---:|---:|
| 8×6 only (`leaf-three`) | 40.6% | 48.3% | 56.4% | 54.3% | 55.3% |
| With small-tile tables | 42.4% | 45.5% | 55.9% | 52.9% | 55.9% |

Level, so whole games were not played and the weights were not kept.

## Changing how the network reads boards after 16384 (1 December)

The network halves the tiles above the largest missing one (Guei's rule). Each time a small tile fills that hole, every tile between the old hole and the new one is read differently, and a board one tile short of extending the chain reads as a board one merge from finishing the stage before. Search works early in the 16384 stage, where the hole is at a large tile and rarely fills, and fails in the last stretch, where it sits among the small tiles and fills every few moves. That the re-reading is the cause is inferred from those measurements. The two arms below test it in the base network: the three-table network and its schedule from zero, to 2M games, with one change to the reading. Boards below 16384 are read as before.

### Large tiles by their place below the largest: never makes a 32768, stopped at 1M

`NTUPLE_DOWNGRADE_RULE=anchored` (`bb.anchored`): with a 16384 or larger on the board, tiles from 4096 up are named by their place below the largest. The largest and the next size down read as the 8192 and 4096 of the stage before, the third size down has entries of its own, and 2048 and below are real. No hole is filled.

| Games | Greedy, 1,000 games | ≥16384 | Three-table network, same point | ≥16384 |
|---:|---:|---:|---:|---:|
| 500,000 | 298,937 | 77.3% | 350,652 | 80.6% |
| 1,000,000 | 319,178 | 84.7% | 372,827 | 85.6% |

In training games it made a 32768 in 0.0% to 0.3% of each 1,000 from 300,000 games to the end, where the three-table network was at 18.5% by 650,000.

`trap.py`, 400 greedy games: boards with the top tile, one tile of the next size down and none of the size below, where a move would make that third size.

| Checkpoint | Top tile | Boards | Greedy makes it | Value of the best other move, minus making it |
|---|---|---:|---:|---:|
| 650,000 games | 8192 (control, real tiles) | 479 | 75.2% | −36,007 |
| | 16384 | 695 | 32.5% | +9,782 |
| 1M games | 8192 (control) | 504 | 72.8% | −33,763 |
| | 16384 | 558 | 43.7% | +1,019 |

Of the deaths with a 16384 on top, 70.6% (650,000 games) and 75.3% (1M) are on boards holding 16384, 8192 and 4096.

- A board with 16384 and 8192 and no 4096 reads exactly as a real board with 8192 and 4096, so it borrows that board's value. With the 4096 made, the lookups that cover its cell (three in eight on average, each covering 6 of the 16 cells) are entries learned from zero after 16384. The player puts the 4096 off, and dies soon after making it.
- That the mix of borrowed and new entries is the cause is inferred from the table, not tested. The checkpoint was not kept.

### Every tile halved, a 2 staying a 2: search helps in the last stretch, greedy is 59k behind at 2M

`NTUPLE_DOWNGRADE_RULE=whole` (`bb.halved`): with a 16384 or larger on the board, every tile reads as half its size. No hole is filled, making a tile never changes how another is read, and every lookup is shared with the stage before, as under Guei's rule. The price is that a 2 and a 4 read alike in the 8×6 tables (the small-tile tables read the real board). Run `methods-8x6-scratch-stall-small-three-whole`, started 1 December 21:36. To compare: the three-table network's 350,652, 372,827, 397,671 and 388,060 at 500,000, 1M, 1.5M and 2M games, and at 2M greedy against plain depth 3 from its own last-stretch boards (three-table network at 4.8M: 48.5% greedy, 44.6% depth 3).

Greedy evaluations (1,000 games) against the current three-table network at the same age:

| Games | Every tile halved | ≥16384 | Current rule | ≥16384 | Difference |
|---|---|---|---|---|---|
| 500k | 277,984 | 66.0% | 350,652 | 80.6% | −72,668 |
| 1M | 307,488 | 73.1% | 372,827 | 85.6% | −65,339 |
| 1.5M | 321,036 | 75.4% | 397,671 | | −76,635 |
| 2M | 329,380 | 76.5% | 388,060 | | −58,680 |

`own.py`: from a network's own greedy boards at the start of the last stretch, each depth carries on to a 32768 or the game's end, with no correction to the values. Share making the 32768 (± 1 se):

| Network | Boards | Greedy | Depth 2 | Depth 3 | Depth 3 minus greedy |
|---|---|---|---|---|---|
| Every tile halved, 510k games | 294 | 21.4% ± 2.4 | 25.5% | 28.9% | +7.5 ± 3.4 points |
| Every tile halved, 1M | 699 | 21.5% ± 1.6 | 26.6% | 30.3% | +8.9 ± 2.2 |
| Every tile halved, 2M | 917 | 30.1% ± 1.5 | 37.1% | 40.1% | +10.0 ± 2.1 |
| Plain 8×6 under the current rule, 2.4M (`methods-8x6-scratch-stall/stall_2400000.npz`) | 758 | 20.2% ± 1.5 | 16.9% | 12.0% | −8.2 ± 1.8 |

The plain 8×6 network was picked for a greedy rate like the new network's at 510k; it has no small-tile tables and is older. The current three-table network at 4.8M: greedy 48.5%, depth 3 44.6% (`cross.py`).

Whole games at 2M, seeds 0 to 999, played without repeated halving (with it greedy scores 315,326: the network was trained without, and halving twice reads 2, 4 and 8 alike):

| Player | Score | ≥16384 | 16384→32768 |
|---|---|---|---|
| Greedy | 329,380 | 76.5% | 17.6% |
| Depth 3 | 419,318 | 92.1% | 31.5% |

Depth 3 minus greedy: +89,938 ± 5,842. Search lifts the share of 16384 games that make a 32768 by 14 points. Under the current rule plain depth 3 leaves that share about where greedy has it, and on the three-table network the link correction lifts it 5.5 points (37.3% to 42.8%, same seeds). The network is too weak at greedy for this to be a better depth 3 player than the current one (508,619 with the search weights).

### Tiles from 64 up halved, 32 and smaller left alone: depth 3 at 447,832 after 2M games, greedy 36k behind

`NTUPLE_DOWNGRADE_RULE=from64` (`bb.halved` with a floor): as above, but small tiles are read as they are, so the only two sizes read alike are 32 and 64, both within the small-tile tables' reach. Run `methods-8x6-scratch-stall-small-three-from64`, same schedule; 2M games reached on 2 December and carried on towards 4.8M.

Greedy evaluations (1,000 games):

| Games | From 64 up | ≥16384 | Every tile | Current rule | ≥16384 | From 64 up minus current |
|---|---|---|---|---|---|---|
| 500k | 288,364 | 68.8% | 277,984 | 350,652 | 80.6% | −62,288 |
| 1M | 315,433 | 74.5% | 307,488 | 372,827 | 85.6% | −57,394 |
| 1.5M | 340,184 | 76.4% | 321,036 | 397,671 | 87.0% | −57,487 |
| 2M | 352,189 | 77.6% | 329,380 | 388,060 | 87.1% | −35,871 |

The current network's later evaluations: 407,789 at 2.5M, 400,940 at 3M, 405,948 at 3.5M.

`own.py`, share of its own last-stretch boards carried on to a 32768 (± 1 se):

| Games | Boards | Greedy | Depth 2 | Depth 3 | Depth 3 minus greedy |
|---|---|---|---|---|---|
| 510k | 506 | 24.5% ± 1.9 | 32.8% | 39.7% | +15.2 ± 2.8 points |
| 1M | 751 | 32.9% ± 1.7 | 34.0% | 46.6% | +13.7 ± 2.4 |
| 2M | 957 | 37.3% ± 1.6 | 38.1% | 50.7% | +13.4 ± 2.1 |

The current network at 4.8M makes it 44.6% at plain depth 3 and 46.1% with the link correction, from its own boards. Depth 2 gains nothing from 1M on, which is not explained.

Whole games at 2M, seeds 0 to 999, without repeated halving (with it greedy scores 333,062):

| Player | Score | ≥16384 | ≥32768 | 16384→32768 |
|---|---|---|---|---|
| Greedy | 352,189 | 77.6% | 20.7% | 26.7% |
| Depth 3, no correction | 447,832 | 92.0% | 41.8% | 45.4% |
| Every tile halved at 2M, depth 3 | 419,318 | 92.1% | 29.0% | 31.5% |
| Current network at 4.8M, depth 3 with the link correction | 486,207 | 95.8% | 41.0% | 42.8% |
| Current network at 4.8M, depth 3 with the search weights (`GAP=10 DOWN=1`) | 509,317 | 95.8% | 47.1% | 49.2% |

Depth 3 minus greedy is +95,643 ± 6,481; minus every tile halved at depth 3, +28,514 ± 6,165; minus the current network's link-corrected depth 3, −38,375 ± 6,800. It makes a 32768 as often as the link-corrected player and scores 38k less: fewer games reach 16384 (92.0% against 95.8%), and the rest comes after the 32768: games that make one end at 596,282 against 670,697, and deaths at 16384 score the same (about 371k).

`root_down.py` plays the board after a 32768 as the 16384-stage board it mirrors: at the root of each search every tile above the largest missing one is halved (Guei's tile-downgrading), and the network reads that. Each seed is played both ways by the same weights, the live checkpoint at about 2.1M games:

| Player | Seeds | Plain | Halved at the root after 32768 | Difference (± 1 se) | Games with a 32768 end at |
|---|---|---|---|---|---|
| Greedy | 2,000 | 347,338 | 357,841 | +10,503 ± 1,005 | 575,737 → 633,132 |
| Depth 3 | 500 | 446,845 | 487,145 | +40,300 ± 3,346 | 597,082 → 691,683 |

On the same 500 seeds the current network at 4.8M scores 491,080 with the link correction (−3,935 ± 11,351 for this player against it) and 512,503 with the search weights (−25,358 ± 11,617). Both make 16384 in 96.4% of games against 90.4% here.

At 3M games greedy scores 358,993 (361,762 at 2.5M; the current network 400,940 and 407,789), and `own.py` gives greedy 38.9%, depth 2 47.6%, depth 3 55.9% (+17.0 ± 2.1 points, 1,039 boards). Depth 3 on seeds 0 to 999 with the halving at the root after a 32768: 498,001 ± 6,160 (≥16384 91.0%, 16384→32768 50.4%), +40,793 ± 2,488 over the same weights played plainly, +11,794 ± 8,102 over the current network's link-corrected player and −11,316 ± 8,194 against its search weights. It dies before 16384 in 9.0% of games against 4.2%, and that is the whole deficit.

`two_nets.py` plays the current network (4.8M games) until the board holds a 16384 and this one (3.2M games) from there on, seeds 0 to 999:

| Player | Score | ≥16384 | ≥32768 | 16384→32768 |
|---|---|---|---|---|
| Two networks, greedy (2,000 seeds) | 409,419 | 90.5% | 27.2% | 30.0% |
| Two networks, depth 3 | 514,530 ± 5,844 | 95.8% | 48.3% | 50.4% |
| Two networks, depth 3, this one at 4M games | 520,084 ± 5,871 | 95.8% | 49.7% | 51.9% |
| Current network, depth 3 with the search weights | 509,317 | 95.8% | 47.1% | 49.2% |

Two networks minus the search weights at depth 3: +5,213 ± 7,399 with this network at 3.2M games and +10,767 ± 7,301 at 4M (4M minus 3.2M: +5,554 ± 7,455), so level to slightly ahead, and not yet a clear gain. No value is corrected in the two-network player. At greedy the current network alone is better (445,172).

At 4M games (the run's first stall; greedy 366,615): `own.py` gives greedy 42.1%, depth 2 41.9%, depth 3 56.4% (+14.3 ± 2.0 points, 2,000 boards). This network alone at depth 3 with the halving at the root, seeds 0 to 999: 509,275 ± 6,145 (≥16384 92.6%, 16384→32768 50.9%), +44,492 ± 2,509 over the same weights played plainly (464,783), and level with the current network's search weights (509,317). The two-network player at greedy, 2,000 seeds: 407,511 ± 3,570 (16384→32768 28.7%), so 38k under the current network alone.

The reset phase (4M to 5.3M, greedy 379,297 at 5M) changed the last stretch and not the whole game: at 5.3M `own.py` gives greedy 44.6%, depth 2 52.6%, depth 3 59.9% (+15.3 ± 2.0 points, 2,000 boards), and the two-network player at depth 3 scores 515,552 ± 5,881 (≥16384 95.8%, 16384→32768 49.9%), −4,532 ± 7,577 against the 4M pairing and +6,235 ± 7,460 over the search weights. Three pairings (3.2M, 4M, 5.3M) at 514,530, 520,084 and 515,552: flat.

The rate cut (0.005 from 5.3M) left greedy where it was (376,851 at 5.5M, 377,559 at 6M) and `own.py` too (6M: greedy 46.2%, depth 2 52.2%, depth 3 58.2%, +12.0 ± 2.0 points). The two-network player at depth 3 with this network at 6M, seeds 0 to 999: 528,270 ± 5,977 (≥16384 95.8%, ≥32768 51.2%, 16384→32768 53.4%), the highest of the four pairings. Seeds 1,000 to 1,999, used to choose nothing: 527,931 ± 5,910 (16384→32768 53.0%). Over all 2,000 seeds 528,100 ± 4,202, +19,481 ± 5,292 over the current network with the search weights (508,619) and about +43k over its link correction.

The last phase (0.00125 from 6.3M, run to its floor at 7.3M, 3 December) added nothing. Greedy 385,273 at 6.5M and 379,278 at 7M (1,000 games each; 377,559 at 6M); training games average 381,168 before the cut (6M to 6.3M) and 381,626 after it (6.3M to 7.3M), with 27.4% and 27.6% reaching the 32768. The two-network player at depth 3 with this network at 7.3M, seeds 0 to 999: 520,264 ± 5,988 (≥16384 95.8%, ≥32768 48.0%, 16384→32768 50.1%), −8,005 ± 7,398 against the 6M pairing on the same seeds. The snapshot kept at the cut (6.3M, the end of the 0.005 phase): 519,664 ± 6,000 (16384→32768 50.7%), −8,605 ± 8,019 against 6M and −600 ± 7,807 against 7.3M. Six pairings from 3.2M to 7.3M lie between 514,530 and 528,270 with 6M the highest, and neither neighbour is separated from it. The run's `latest.npz` was overwritten as it went on, so the 6M network exists only as its saved games (2,000 seeds, 528,100 ± 4,202); the two-network player that can be replayed uses the finished 7.3M network and scores about 520,000 on seeds 0 to 999.

`CHAIN=11` in `two_nets.py` hands over only once the 16384, 8192, 4096 and 2048 are all on the board (the current network plays plain depth 3 until then, on the halved root too after a 32768). It is worse at depth 3: 505,432 ± 5,828 (16384→32768 46.3%), −22,838 ± 7,422 against the handover at the first 16384. At greedy it is level with the current network alone (444,179 on 2,000 seeds against 445,172). Where the 958 games that reach a 16384 die, by how far the chain was built (from the saved last boards):

| Handover | Before the 2048 is built | With the chain ending at 2048 | Later in the last stretch | Makes the 32768 |
|---|---:|---:|---:|---:|
| At the first 16384 | 11.7% | 5.3% | 29.6% | 53.4% |
| At the full chain | 13.7% | 11.8% | 28.2% | 46.3% |

So this network loses no more games than the current one before the last stretch (the guess that it did was wrong), and the late handover loses its games just after the switch, on boards the current network built.

`AFTER=early` gives every board holding a 32768 back to the current network (plain depth 3 on the halved root). The same 512 of seeds 0 to 999 make the 32768 either way, and those games average 668,189 with the current network after it against 695,798 with this one: −27,609 ± 5,091 a game. So this network is the better of the two after the 32768 as well.

#### Scoring the handed-over boards with both networks: a loss in every form tried

After the handover, `ADV=b` scores each move as the current network's depth 1 value plus b times (this network's depth 3 value minus its depth 1 value), and `MIX=b` as (1 − b) of the current network's depth 1 value plus b of this network's depth 3 value. Seeds 0 to 999, depth 3 before the handover, against the plain two-network player (528,270):

| Scoring after the handover | Score | 16384 → 32768 | Minus plain |
|---|---|---|---|
| Plain: this network's depth 3 | 528,270 | 53.4% | |
| `MIX=0.5` | 495,287 | 45.7% | −32,983 ± 7,660 |
| `ADV=0.5` | 397,528 | 21.0% | −130,742 ± 6,627 |
| `ADV=1` | 267,723 | 0.1% | −260,547 ± 5,844 |
| `ADV=2` | 210,861 | 0.0% | −317,409 ± 5,827 |

The code is not at fault: with one network in both roles `ADV=1` is depth 3 itself, and plays 24 seeds move for move as plain depth 3 does. `spread.py` shows the cause on the first 400 handover boards of the plain games (G1: the current network at depth 1; S1 and S3: this network at depths 1 and 3):

| Value | Standard deviation across a board's moves | Its best move is S3's |
|---|---|---|
| G1 | 8,642 | 54.2% |
| S1 | 6,167 | 57.5% |
| S3 | 691 | 100% |
| S3 − S1 | 5,641 | 9.8% |
| G1 − S1 | 3,445 | 40.2% |
| G1 + S3 − S1 | 3,943 | 48.2% |

Depth 3 tells a board's moves apart by about 700 points; either network at depth 1 by 6,000 to 9,000, since it marks down moves the next two can put right. So S3 − S1 is nearly −S1, and its best move is the one depth 1 likes least (9.8% agreement with depth 3, under the 25 to 50% of a random choice). Added to another network's depth 1 value it leaves G1 − S1, the two networks' disagreement, five times the size of everything depth 3 has to say. Any score that adds a depth 1 value to a depth 3 value will be decided by the depth 1 value.

#### More moves of search in the last stretch: nothing at depth 4 or depth 5

`DEPTHS=3,4` and `DEPTHS=3,5` in `own.py`, this network at 6M games, the same 1,197 last-stretch boards and tile streams:

| Carried on by | Makes the 32768 | Rewards from the board on |
|---|---|---|
| Greedy | 46.2% ± 1.4% | 44,144 |
| Depth 2 | 52.2% ± 1.4% | 48,534 |
| Depth 3 | 58.2% ± 1.4% | 52,807 |
| Depth 4 | 58.6% ± 1.4% | 53,159 |
| Depth 5 | 57.9% ± 1.4% | 52,752 |

Depth 4 minus depth 3 is +0.4 ± 1.9 points and depth 5 minus depth 3 is −0.3 ± 1.9, after +6.0 for each of the two moves before them. The gain from search stops at depth 3, so a pruned, deeper tree has nothing to reach for with these values.

#### Carrying this network on in the 16384 stage alone: worse, with or without a fixed value for the 32768 (3 December)

`prob_train.py` carries the 6M network on with every game started from a first board holding a 16384 (10,956 of them, from the two-network player's greedy and depth 3 games on seeds from 1,000,000) and ended on the move that makes the 32768, which is worth a fixed GOAL (`NTUPLE_GOAL_TILE`, `NTUPLE_START_POOL`; the search values such an afterstate at GOAL too, `two_nets.py`'s `PROB=`). On 2,000 of those boards the 6M network, greedy, makes the 32768 from 34.4%, collects 179,890 in rewards from the board on (242,848 when it gets there) and values the afterstate holding the new 32768 at 218,962 (sd 8,417). So the chance of the 32768 is under a third of what a start board is worth to it (258,152); the rest is rewards inside the stage.

| Training from the 6M network | Greedy games making the 32768, in training | Depth 3 in the two-network player, seeds 0 to 999 |
|---|---|---|
| None | 34.4% | 528,270, conversion 53.4% |
| GOAL 10,000,000, coherence sums reset, rate 0.02 (weights first multiplied by 11.6, or not) | about 1% at once, 0.1% after 200,000 games | not played |
| GOAL 219,000, sums kept, rate 0.005, 200,000 games | 32.8% in the first 25,000, 27.9% by 100,000, 20.9% by 200,000 | 497,858, conversion 42.8%: −30,412 ± 7,567 |
| No goal (games play to their end), otherwise the same, 150,000 games | 33.5%, 28.7% by 100,000, 22.7% by 150,000 | not played |

The last row falls as the third does, so the fixed value is not the cause: 150,000 to 200,000 games on this stage alone take a third off the network's conversion. Not tested: why. One reading is that the entries a board with a 16384 shares with the board it mirrors a stage earlier held values that suit both, and move off them once only one of the two is trained. Raising GOAL in steps was not tried, since each step would start from a worse network.

#### The same from the 7.3M network, alone and mixed with whole games (`pool_mix.py`, 3 December): no fall, no gain

`START_POOL_FRACTION` starts that share of the training games from the pool and plays the rest whole. Two arms from the finished 7.3M network, rate 0.005, sums kept; before each round and at the end the network plays without learning, 4,000 games from the pool and 2,000 whole games (the first row is the same network measured twice, so a cell is good to about 1.5 points):

| Pool games trained | Half from the pool: pool boards making the 32768 | whole games | ≥16384 | The pool alone: pool boards making the 32768 | whole games | ≥16384 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 32.1% | 385,012 | 83.5% | 34.8% | 382,376 | 82.3% |
| 50,000 | 33.2% | 380,557 | 80.1% | 32.0% | 371,245 | 79.0% |
| 100,000 | 32.9% | 371,522 | 79.7% | 31.4% | 360,577 | 75.0% |
| 150,000 | 32.8% | 376,935 | 80.5% | 31.8% | 352,054 | 73.9% |

- The fall above does not repeat from this network: the pool alone reads 33.1% in the first 25,000 training games and 31.3% in the last, where the 6M network went from 33.5% to 22.7%. Why the two differ is not known (the 6M file is gone); the 7.3M network had a million games at the lowest rate in between.
- Training the stage alone costs the stage before: whole games lose 30,000 and 8 points of reaching the 16384 in 150,000 games. The entries the two stages share do drift when one of them stops being trained. Mixed, the whole games in the training log go from 381,257 to 377,426.
- Neither arm raises the conversion, and the mixed network is level at depth 3 in the two-network player: 519,695 ± 5,902 (16384→32768 51.4%), −569 ± 7,767 against the 7.3M network on the same seeds. So 150,000 more games of this stage from first-16384 boards add nothing, at greedy or with search.

#### Predictions against played-out games (`calibrate.py`, 3 December): our values overstate differences, and that does not explain the play

The 6M network's greedy games give 1,197 last-stretch boards; depth 3 carries each on and one decision of each game, drawn evenly, is a root. From every move of a root and every tile that could spawn after it (25,364 boards) the 6M network plays 200 greedy games on to the 32768 or the end; a game is worth its rewards plus 219,000 for the 32768. A second set of 1,145 roots is the first moved two random moves on (boards the search looks at and play does not reach; 19.1% of their played-out games make the 32768 against 37.2%). Slopes are of truth on prediction: 1 means a predicted point is a real point. The other networks predict their own play's value and the truth is the 6M network's, so their rows are a little unfair to them.

Boards that differ in the spawned tile only, compared within a move:

| Network | Spread predicted | True spread | Slope | Correlation | Off the game: spread predicted | true | slope | correlation |
|---|---|---|---|---|---|---|---|---|
| Current (gap rule) | 20,329 | 11,002 | 0.34 ± 0.02 | 0.63 | 17,399 | 9,293 | 0.33 ± 0.03 | 0.62 |
| This one, 6M | 15,824 | 11,002 | 0.50 ± 0.02 | 0.72 | 14,412 | 9,293 | 0.44 ± 0.03 | 0.68 |
| Guei's | 11,934 | 11,002 | 0.64 ± 0.04 | 0.69 | 11,561 | 9,293 | 0.51 ± 0.04 | 0.63 |

A root's moves (their true spread is 68,678, most of it the plainly bad moves):

| Network | Slope, no search | Slope, depth 3 | Chosen move's true worth above the root's average move, no search | Depth 3 minus no search | Off the game: depth 3 minus no search |
|---|---|---|---|---|---|
| Current (gap rule) | 0.62 | 0.70 | +46,191 ± 622 | +111 ± 128 | +209 ± 208 |
| This one, 6M | 0.69 | 0.78 | +46,180 ± 618 | +55 ± 103 | +263 ± 143 |
| Guei's | 0.94 | 1.22 | +46,072 ± 619 | +60 ± 122 | +103 ± 121 |

- The current network sees nearly twice the difference there is between boards a spawn apart, this network 1.4 times, Guei's 1.1 times; this network ranks them as well as Guei's does. Two moves off the game every network is a little worse, none sharply.
- One decision is too fine to measure: the move every network chooses, with or without search, is truly worth the same to within about 100 points. Depth 3 converts 58.2% from these boards and greedy 46.2% over some 850 moves, which is of the order of 40 points a decision.
- The measure does not follow the play (`calibrate_score.py`, the same played-out games): the 5.3M network scores as the 6M one does (error unrelated to the truth 11,015 against 11,004 on spawned boards), and the network carried on in this stage alone, 30,412 worse at depth 3, scores better (9,366; move slope 0.87). So smaller errors of this kind are not what a better search player has, and this is no stand-in for playing games.

`td.py` (400 greedy games) looked for one cause of the slow greedy learning and did not find it: if halved tiles paid twice what the shared entries allow for, the one-step error r' + V' − V on moves with a large reward would be well above zero with 16384 on top and below it with 8192. It is within about a tenth of the reward in both stages on the network with every tile halved (2M games), and no larger than on the current network. Why these rules learn greedy play more slowly is not known.

## Telling the 32 and the 64 apart (4 to 6 December)

Under `from64` a board holding a 16384 has every tile from 64 up halved, so a real 64 and a real 32 both read as a 32 in the 6-cell tables: 53% of that stage's 6-cell reads hold one or the other, and 28% of its boards have a 32 beside a 64, which reads as a pair that could merge. A board halved once never holds symbol 15, so one of the two can be given it at no cost in table size. Three rules (`bb.downgrade`, `NTUPLE_DOWNGRADE_RULE`):

| Rule | Real 32 reads as | Real 64 reads as |
|---|---|---|
| `from64` | 32 | 32 |
| `split32` | 15 | 32 |
| `split64` | 32 | 15 |
| `both15` | 15 | 15 (the stage gets entries of its own, the two still read alike) |

All depth 3 figures below are the two-network player (`two_nets.py`: the three-table network until the first 16384, the network named from there on), ± one standard error, differences paired by seed. `PREFIX=1` saves each game at its handover with the generator's state and `FROM=` carries it on, an exact replay of the whole game, so a candidate costs 18 minutes per 1,000 games, not 32. Development seeds are 0 to 3,999, held-out seeds 100,000 to 103,999.

### Repairing the finished network: +13k, from the collision and not from the split

`split32.py RUN GAMES ROUNDS RULE` starts from the from-64 network at 7.3M games with every entry holding a 15 copied from the entry those cells read before (the network plays exactly as it did, checked on 47,913 boards), then trains whole games with that run's last settings. Each arm had 300,000 games.

| Second network | Development seeds | 16384→32768 | Minus from-64 | Held-out seeds | Minus from-64 |
|---|---|---|---|---|---|
| From-64, 7.3M | 522,060 ± 2,977 | 50.6% | | 521,912 ± 2,974 | |
| Control: 300k more games, `from64` | 519,897 ± 2,939 | 51.1% | −2,164 ± 3,806 | | |
| `both15`, 7.6M | 506,687 ± 2,848 | 47.2% | −15,373 ± 3,701 | | |
| `split32`, 7.6M | 533,966 ± 3,023 | 54.2% | +11,906 ± 3,820 | 529,809 ± 3,022 | +7,897 ± 3,840 |
| `split32`, 7.9M | 534,487 ± 3,021 | 53.7% | +12,427 ± 3,839 | | |
| `split64`, 7.6M | 535,242 ± 3,035 | 53.8% | +13,182 ± 3,905 | 536,345 ± 3,021 | +14,433 ± 3,831 |

- The gain is the reading, not the games: the control is flat, and `split32` is +14,069 ± 3,851 over it.
- It is the collision, not the stage having entries of its own: `both15` loses 13,210 ± 3,790 to the control. Sharing entries with the early game is worth keeping.
- 300,000 more games add nothing (+521 ± 3,880 from 7.6M to 7.9M).
- The second network's own greedy play (10,000 whole games): control 384,572, `split32` 384,185, `both15` 366,579, `split64` 394,286.
- Before this, mixing in training games started from the search player's own boards was flat (519,866 ± 5,926 on 1,000 seeds, −398 ± 7,636).

### Trained that way from the start: 546,120 at depth 3, 465,361 greedy

`NTUPLE_DOWNGRADE_RULE=split64 scripts/methods.py scratch-stall --tag small-three-split64`, the from-64 run's settings and schedule. Its phases began at 0, 3.2M, 4.4M and 5.4M games (the from-64 run's at 0, 4.0M, 5.3M and 6.3M) and a stall in the last ended it at 6.4M. Its training score ran about 40,000 above the from-64 run's from 0.5M games on; the two rate cuts added almost nothing.

At 2M games, the network alone on seeds 0 to 999:

| | From-64 | `split64` | Difference |
|---|---|---|---|
| Greedy | 352,189 | 391,511 | +39,323 ± 6,736 |
| Depth 3 | 447,832 | 480,776 | +32,944 ± 6,277 |

Finished (6.4M games), as the two-network player's second network at depth 3:

| Seeds | From-64, 7.3M | `split64` repaired, 7.6M | `split64` from scratch, 6.4M | Minus from-64 | Minus repaired |
|---|---|---|---|---|---|
| Development | 522,060 ± 2,977 | 535,242 ± 3,035 | 546,120 ± 3,032 | +24,060 ± 3,843 | +10,878 ± 3,830 |
| Held-out | 521,912 ± 2,974 | 536,345 ± 3,021 | 546,158 ± 3,056 | +24,246 ± 3,848 | +9,813 ± 3,889 |

It makes the 32768 from 56.7% of its 16384 boards on the development seeds and 56.4% on the held-out ones (from-64: 50.6% and 51.5%); its 32768 games average 705,990 and 708,881. Guei's published depth 3 is 563,316.

Greedy, the same handover with no search (`two_nets.py … 1 10000` against `search_games.py` on the three-table network with repeated halving):

| Seeds | Three-table network alone | Handing over at the first 16384 | Difference | ≥32768 |
|---|---|---|---|---|
| 0 to 9,999 | 446,636 ± 1,793 | 465,361 ± 1,916 | +18,725 ± 2,157 | 34.4% → 39.7% |
| 100,000 to 109,999 | 440,639 ± 1,787 | 461,538 ± 1,911 | +20,899 ± 2,149 | 33.0% → 39.0% |

The two networks cost 4.8M + 6.4M = 11.2M training games.

The new network alone is not enough. Greedy on seeds 0 to 999 it scores 414,823 ± 4,970. At depth 3 for the whole game (`two_nets.py` with it in both places, development seeds) it scores 536,507 ± 3,171, 9,613 ± 4,307 below the two-network player: it converts the same 56.7% but reaches a 16384 in 93.0% of games against 95.8%. `search_games.py` on it gives 480,806 at depth 3 with a 59.3% conversion, because that script does no halving at the root after a 32768 and its 32768 games average 594,658.

The checkpoint is `checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split64/latest.npz`; its copy `games_7300000.npz` and the game files named `split64-scratch-7.3M` were named before the run ended at 6.4M.

### A finisher and the search weights on the new network: neither helps (6 December)

Both were tried on `split64` at 6.4M games, on its own boards.

A finisher for the last 64 before the 32768 (`scripts/finisher.py`, the usual recipe) was stopped after its baseline, because its teacher has nothing to teach there. From 1,283 development boards in the window:

| Player | Makes the 32768 |
|---|---|
| Greedy | 78.0% |
| Depth 3 | 77.1% |
| Depth 8, the teacher | 79.3% |

Greedy from the first 16384 makes it 59.1% of the time on those games, so what greedy loses to depth 3 (43.8% against 56.7% over the whole stage) is lost earlier in the stage. The check before the baseline found a bug: `FinisherNetwork` built its layout without the base's reading rule, so an untrained finisher on a base with any rule but `gap` did not play as the base. Fixed.

The search weights (`FALL_AT=600000 leaf.py … leaf-split64 6 100000`), from 1,318 of its last-stretch test boards (`chains-2026-12-04/leaf-split64.log`):

| Games learned from | Depth 2 | Depth 3 |
|---|---|---|
| Plain network, no correction | | 64.1% ± 1.3% |
| 0, the constant alone | 51.5% | 55.2% |
| 100,000 | 49.6% | 50.5% |
| 200,000 | 47.6% | 51.7% |
| 300,000 | 53.3% | 56.9% |
| 400,000 | 53.6% | 59.1% |
| 500,000 | 53.9% | 57.7% |
| 600,000 | 51.8% | 55.5% |

(each ± 1.4%; greedy 57.8% ± 1.4%). The constant, -180,993, costs 9 points by itself and the learned part never wins them back: the best round is 5 points below the plain search. On the three-table network the same recipe gained. Not tested: why; one difference is that this network's plain depth 3 already beats its greedy by 6 points from these boards.

How much the search fears a death is not the lever either (`fear.py`, no training). The constant is added to every value after a 16384 and a death is worth 0, so it alone sets how bad a death looks. The same 1,318 boards, paired with the plain search:

| Constant | Depth 2, makes the 32768 | Minus plain | Depth 3 | Minus plain | Depth 3 rewards, minus plain |
|---|---|---|---|---|---|
| 0, the plain search | 60.4% | | 64.1% | | |
| -90,000 | 58.0% | -2.4 ± 0.6 | 61.1% | -3.0 ± 1.1 | -2,326 ± 765 |
| +50,000 | 59.3% | -1.1 ± 0.3 | 63.6% | -0.5 ± 0.8 | -340 ± 564 |
| +100,000 | 59.6% | -0.8 ± 0.4 | 63.8% | -0.3 ± 1.0 | -202 ± 640 |
| +200,000 | 59.3% | -1.1 ± 0.5 | 64.1% | +0.0 ± 1.1 | +27 ± 718 |
| +400,000 | 59.1% | -1.3 ± 0.6 | 63.4% | -0.7 ± 1.1 | -411 ± 749 |
| +1,000,000 | 58.3% | -2.0 ± 0.7 | 60.5% | -3.6 ± 1.2 | -2,418 ± 829 |

Less fear costs, much more fear costs, and nothing between gains: the network's own values already sit where the search plays best.

### A finisher for the whole 16384 stage, taught by depth 3: every form makes greedy play worse (6 December)

Over the whole stage depth 3 makes the 32768 from 56.7% of first-16384 boards and greedy from 43.8%, so the stage is where a search has something to teach. `stage_finisher.py` is the finisher's patch with a wider window and a depth 3 teacher; it trains only, since `scripts/finisher.py` measures at depth 3 from the window after every segment. Half its attempts are led by the finisher's own greedy moves, and the share of those that make the 32768 is the quick reading below (about 200 games a segment, so ± 3.5 points). An untrained patch plays the two-network greedy player's games exactly (2,000 of 2,000).

The whole stage (window 16,383 of tile sum, from the first 16384 of the three-table network's greedy games), after 400, 800 and 1,200 attempts:

| Taught | Step | Finisher-led games making the 32768 |
|---|---|---|
| Nothing (step 0) | | 42.6% |
| Mistakes, the usual recipe | 0.01 | 12.6%, 14.6%, 14.6% |
| Mistakes | 0.001 | 14.9%, 12.2%, 17.5% |
| Mistakes, the taught gap at most 1,000 (`CAP`) | 0.01 | 9.8%, 5.9%, 6.2% |
| Mistakes, at most 100 | 0.01 | 4.8%, 5.8%, 3.2% |
| The search's value of every move | 0.01 | 0.0%, 0.0%, 0.0% |
| The same | 0.001 | 0.0%, 0.0%, 0.0% |
| The same, centred at each decision | 0.01 | 0.0%, 0.0%, 0.0% |

Narrower windows, to find where it breaks (means over the segments run):

| Window | Nothing taught | Mistakes | Mistakes, every weight learning | Values |
|---|---|---|---|---|
| The last 64 (12 segments each) | 77.5% | 74.1% | | 72.7% |
| The last stretch, 2,048 (6,628 boards) | 51.7% | 41.5% | 44.7% | 17.3% centred |
| The whole stage | 42.6% | 13.9% | | 0.0% |

- The damage grows with the window: nothing at the last 64 within noise, 10 points at the last stretch, 29 over the stage.
- The step is not the cause (0.01 and 0.001 fall alike), nor a few very large gaps (capping them is worse), nor the level of the search's values (centring does not help).
- For memory only the stage's copies of the 8x6 tables learn here (the small-tile tables' sums would be 14 GB). That is not the cause either: at the last stretch every weight learning gives 44.7% against 41.5%, still below the 51.7% of nothing taught.
- The learner changes the weights the player reads: `fill_indices` and `evaluate` agree on 33,766 moves from this network's first-16384 boards (`chains-2026-12-04/reads.py`).
- Why teaching hurts is not established. Greedy and depth 3 differ on about a third of moves on this network (65.2% agreement before the last 64), and the patch is taught at each one through entries the whole window shares.

No measured run was made: a patch that makes the 32768 a third as often in training was not worth 10,000 games.

#### Why: the lessons land on well-trained weights (`gaps.py`, the same day)

`gaps.py` walks 200 games of depth 3 through the stage (1,481,313 decisions, 62.0% make the 32768) and at each compares greedy's move with the search's. They agree at 71.3%. The rest, by how much more the search values its own move (the regret):

| Regret | A game | Share of all regret | Greedy's own margin for its move, median | Greedy has the search's move too low by, median | Its own move too high by |
|---|---|---|---|---|---|
| Up to 10 | 362 | 0.3% | 84 | 76 | 13 |
| 10 to 100 | 1,170 | 9.3% | 137 | 157 | 20 |
| 100 to 1,000 | 521 | 28.1% | 584 | 765 | 45 |
| 1,000 to 10,000 | 65 | 32.2% | 3,775 | 5,491 | 529 |
| 10,000 to 100,000 | 6.1 | 29.4% | 16,715 | 21,417 | 14,921 |

- Where the two agree, the search's value of the move is the network's plus 8 (median): the network is accurate on the moves it plays.
- Most disagreements are near-ties; 71 a game carry 62% of the regret, and at those greedy is not undecided but wrong by thousands, mostly about the move it does not take.

Weights that 4,000 other greedy games from the first 16384 never read (they read 5.2M of the 870M), among the about 88 an afterstate reads:

| Regret | Behind the search's move | Behind greedy's move |
|---|---|---|
| The two agree | 0.15 | 0.15 |
| 100 to 1,000 | 1.04 | 0.30 |
| 1,000 to 10,000 | 4.64 | 3.09 |
| 10,000 to 100,000 | 10.51 | 6.26 |

Weights training never changed (exactly 0) are few: 0.38 behind the search's move at 10,000 to 100,000. So the costly decisions come where a game has left the boards greedy games visit, and both moves read little-trained weights.

Those low values are mostly right, though (`familiar.py`): greedy play that reads each such weight as the mean of the board's familiar weights of its kind makes the 32768 from 0.0% of 5,062 boards (44.6% as the network reads them) and lasts 292 moves against 6,865. Unfamiliar boards are mostly bad boards; the search finds the exceptions.

What teaching did to the mistakes, on the same 200 games (mistakes a game):

| Regret | Untaught | Mistakes, 400 attempts | Only regret of 1,000 or more (`FLOOR`), 800 | Only 100 or less (`CEILING`), 800 | Only the weights those greedy games never read (`RARE`), 1,200 | The same, step 0.1 | The same, every table (`FULL`) |
|---|---|---|---|---|---|---|---|
| 100 to 1,000 | 521 | 750 | 1,045 | 948 | 523 | 527 | 521 |
| 1,000 to 10,000 | 65.0 | 91.2 | 87.3 | 137.0 | 64.8 | 65.7 | 60.6 |
| 10,000 to 100,000 | 6.1 | 6.1 | 5.0 | 12.5 | 6.0 | 5.5 | 5.2 |
| Regret a game | 512,971 | 633,044 | 679,536 | 980,466 | 509,504 | 501,444 | 479,261 |
| Finisher-led games making the 32768 | 42.6% | 9.0% | 8.3%, 10.1% | 14.0%, 3.1% | 41.9%, 45.5%, 42.7% | 37.2%, 37.4%, 44.0% | 48.1%, 41.3%, 41.1% |
| Greedy's margin at regret up to 100, median | about 110 | about 650 | about 2,100 | about 420 | about 110 | about 110 | about 110 |

- Teaching the costly mistakes alone or the near-ties alone both break play: each lesson moves every weight the two boards read, and the well-trained ones serve thousands of ordinary decisions settled by margins near 100.
- With the weights greedy games read frozen (their sums set so their step is 0), nothing breaks. At the recipe's step almost nothing is learned either, since 5 to 10 of a board's 88 weights are free; at ten times the step with every table's rare weights learning, the regret falls 6.6% in 1,200 attempts.

Carried on, the last arm does not turn into score. At 4,800 attempts the two-network greedy player with the patch, seeds 0 to 9,999, scores 449,752 ± 1,859 against 465,361: −15,610 ± 2,189, with 37.3% of games reaching the 32768 against 39.7% (−2.41 ± 0.65 points). Along the search's games it was still improving (regret a game 445,101, mistakes of 10,000 or more 4.5 a game). Along each greedy player's own games (`OWN=1`, 400 games):

| | Untaught | Rare weights, both halves, 4,800 attempts | Rare weights, lowering only (`LOWER`), 2,400 |
|---|---|---|---|
| Makes the 32768 | 46.5% | 42.2% | 46.8% |
| Regret a game | 358,171 | 450,170 | 364,514 |
| Mistakes of 1,000 to 10,000, a game | 51.3 | 68.6 | 52.2 |
| Mistakes of 10,000 to 100,000 | 3.0 | 4.6 | 3.1 |
| Share of those disagreements from its own move being too high | 7%, 23% | 18%, 36% | |
| Two-network greedy player, 10,000 seeds, minus the plain pair | | −15,610 ± 2,189 | −1,756 ± 2,042 |

- A lesson raises the search's move and lowers the finisher's pick. Raising says that an unfamiliar board is better than it reads, and the weights carry that to other unfamiliar boards, most of which are not: on its own games the patch has its own move too high more often and makes a third more costly mistakes.
- Lowering alone is harmless and teaches nothing that shows: the same mistakes a game, a level score.
- So what depth 3 knows at a costly decision is that one unfamiliar board is fine. In these tables that cannot be said about the one board without being said about others. Not tried: learning those boards' values by play, with training games that visit them.

### The costly disagreements played out: a quarter of the search's estimate at most (`truth.py`, 7 December)

The regret above is the search's own estimate: depth 3's value of its move less its value of greedy's. `truth.py` plays both moves out. Its roots are the decisions of 300 games through the stage where depth 3 values its move 1,000 or more above greedy's: every one of 10,000 or more and 6,000 drawn from the rest. After each move, 8 games to the game's end by the two-network player's rules, the same random streams for both moves, with greedy choosing from there or depth 3 choosing the next 2 moves first. The roots lie along depth 3's games (260,416 games played out) or, with `OWN=1`, along the greedy player's own (218,560). Points from the root to the game's end, the search's move minus greedy's, paired by root:

| Roots along | The search's estimate | Roots | A game | The search's estimate, mean | Greedy's own estimate | Real, greedy from there | Real, depth 3 for 2 moves, then greedy | Makes the 32768, greedy from there (points) |
|---|---|---|---|---|---|---|---|---|
| Depth 3's games | 1,000 to 10,000 | 6,000 | 64.3 | +2,606 | −13,273 | −409 ± 836 | −1,550 ± 834 | −0.28 ± 0.27 |
| | 10,000 to 100,000 | 2,135 | 7.1 | +23,532 | −33,095 | +2,172 ± 1,083 | +1,307 ± 1,061 | +0.30 ± 0.36 |
| Greedy's own games | 1,000 to 10,000 | 6,000 | 49.0 | +2,431 | −9,967 | −107 ± 901 | +310 ± 892 | −0.01 ± 0.27 |
| | 10,000 to 100,000 | 828 | 2.8 | +20,346 | −26,815 | +3,384 ± 2,006 | +3,243 ± 2,086 | +0.77 ± 0.58 |

(Five roots of 100,000 or more are left out.)

- The search's estimate is several times too large for a player that is greedy from there. Both sets of roots together, the real difference is −269 ± 613 where the search claims about 2,500, and +2,445 ± 953 where it claims over 20,000.
- Two more moves by depth 3 do not release it. What depth 3 gains over greedy (546,120 against 465,361 a game) it gains by searching at every move, not at decisions a greedy player could copy one at a time. This is 3 December's finding (`calibrate.py`: one decision is too fine to measure) holding at the very decisions the search calls costly.
- Greedy's estimate is wrong the other way, by 10,000 to 33,000: it reads the search's move as far worse when the two are really level. So real-outcome training from these boards has values to correct, but once corrected greedy is choosing between moves worth the same. That is also a plainer account of why teaching greedy the search's move gained nothing.
- More play-outs on greedy's own games find a real edge there (`OWN=1 LEAD=0 SKIP=300`, 24 games a move at every one of 15,863 roots of 300 further games, 761,424 games):

| The search's estimate | Roots | A game | The search's estimate, mean | Real, greedy from there | Both runs on greedy's games | Makes the 32768 (points) |
|---|---|---|---|---|---|---|
| 1,000 to 10,000 | 15,053 | 50.2 | +2,399 | +563 ± 344 | +478 ± 321 | +0.17 ± 0.10 |
| 10,000 to 100,000 | 809 | 2.7 | +19,554 | +6,071 ± 1,279 | +5,294 ± 1,078 | +1.35 ± 0.36 |

- So on its own games greedy does lose real points at the decisions the search values at 10,000 or more: about a quarter of the search's estimate, at 2.7 decisions a game some 14,000 a game were each worth what it is alone. Below 10,000 the edge is about a fifth of the estimate and not yet clear of zero (50 a game at +478 ± 321). That is what training on these boards with real outcomes could win for greedy, an upper figure since one changed move changes the decisions after it.
- Every value in the log's last table, the network's and the search's, of either move, is 60,000 to 107,000 above the real points that followed. It is the same for both moves, so it changes no choice here; not looked into.

### Training games that start from those decisions: no gain at 100,000 games or at 300,000 (`targets.py`, `targeted.py`, 9 and 10 December)

The 8 December roadmap's A1. `truth.py` found real points at the decisions depth 3 values 10,000 or more above greedy's move, so this trains from them by play alone: a fifth of the training games start from the afterstate of one of those decisions and are played out by the usual rule. Nothing of the search's values is taught.

**The trainer** (`NTUPLE_AFTERSTATE_POOL`, `NTUPLE_AFTERSTATE_POOL_FRACTION`). A pool row is a board and one move's afterstate. A game drawn from the pool starts at the afterstate, the tile that follows drawn from the game's own stream, and the afterstate learns from the game's first move like any other afterstate. The reward of the move that made it is not part of that lesson. The other games start as before, a fifth of them from synthetic late starts at 8192 as in the Split64 run: the pool adds to the late starts and does not replace them, in every arm.

**The pools** (`targets.py`, `experiments/targeted/targets.log`). 3,599 greedy games of the two-network player through the 16384 stage on seeds 2,000,000 to 2,003,999, kept apart from every evaluation seed, with depth 3 valuing each decision: 24,729,316 decisions in 3,275 s. Depth 3 values its move 1,000 or more above greedy's at 197,239 of them (54.8 a game) and 10,000 or more at 10,800 (3.00 a game). At most 8 of each kind are kept from a game; all are saved in `experiments/targeted/roots.npz` (37,653 roots: both moves, both afterstates and rewards, every legal move's value to greedy and to depth 3).

| Pool | Rows | Different boards | What a row is |
|---|---|---|---|
| `pool-large.npy` | 17,922 | 8,732 | Each move, the search's and greedy's, of the 8,961 kept decisions of 10,000 or more (from 2,930 games) |
| `pool-mixed.npy` | 23,896 | 11,684 | Those, with one row in four from the decisions of 1,000 to 10,000 |
| `pool-ordinary.npy` | 17,922 | 16,728 | Greedy's move at decisions that are not disagreements, matched to the large ones by tile sum (bands of 1,024) and empty cells |

The large decisions have a tile sum of 29,421 and 2.09 empty cells on average, 52.9% of them with one empty cell or none; the matched ordinary ones 29,355, 2.09 and 52.9%.

**The arms** (`targeted.py`, `experiments/targeted/run.sh`). Each starts from the finished Split64 network (6.4M games, its coherence sums kept, sha256 `9655030b…`) and trains 100,000 games with that run's last settings (rate 0.00125 with temporal coherence, 8 threads). One training run an arm.

| Arm | Games from its pool | Moves in them | Moves a pool game | All moves trained | Training score | Minutes | Checkpoint sha256 |
|---|---|---|---|---|---|---|---|
| control | 0 | | | 1,389M | 409,997 | 25 | `1d485441…` |
| ordinary | 19,915 | 92.8M | 4,658 | 1,207M | 410,916 | 20 | `35a7b5ba…` |
| large | 19,909 | 62.1M | 3,118 | 1,175M | 411,165 | 17 | `8ded8fab…` |
| mixed | 19,999 | 72.3M | 3,616 | 1,184M | 409,943 | 19 | `a5c11011…` |

A pool game is a third as long as a whole game or less, so the pool arms train 13% to 15% fewer moves than the control for the same number of games, and their pool games are 5% to 8% of their moves.

**The screen**, each arm as the two-network player's second network on the development seeds (greedy on 0 to 9,999, depth 3 from the saved prefixes of 0 to 999):

| Arm | Greedy | ≥32768 | Minus the start | Depth 3 | 16384→32768 | Minus the start | Minus the control |
|---|---|---|---|---|---|---|---|
| Start, 6.4M | 465,361 ± 1,916 | 39.7% | | 550,001 ± 6,063 | 58.0% | | |
| control | 465,378 ± 1,909 | 39.9% | +17 ± 2,245 | 538,708 ± 6,133 | 53.5% | −11,293 ± 7,930 | |
| ordinary | 466,577 ± 1,914 | 40.1% | +1,215 ± 2,219 | 560,856 ± 6,131 | 59.2% | +10,855 ± 7,451 | +22,147 ± 7,710 |
| large | 467,829 ± 1,916 | 40.1% | +2,468 ± 2,248 | 549,411 ± 6,085 | 57.1% | −590 ± 7,561 | +10,703 ± 7,700 |
| mixed | 463,839 ± 1,904 | 39.2% | −1,522 ± 2,253 | 555,523 ± 6,153 | 58.2% | +5,522 ± 7,687 | +16,815 ± 7,580 |

Greedy moved in no arm. At depth 3 only ordinary cleared the bar (10,000 on one measure, or 5,000 on both), and every pool arm stood above the control. So ordinary and the control were played on seeds 100,000 on (`experiments/targeted/confirm.sh`: 10,000 greedy games, 4,000 at depth 3 from the saved prefixes):

| Network | Greedy | ≥32768 | Minus the start | Depth 3 | 16384→32768 | Its 32768 games | Minus the start | Minus the control |
|---|---|---|---|---|---|---|---|---|
| Start, 6.4M | 461,538 ± 1,911 | 39.0% | | 546,158 ± 3,056 | 56.4% | 708,881 | | |
| control | 461,369 ± 1,919 | 38.8% | −168 ± 2,217 | 549,659 ± 3,053 | 57.7% | 707,813 | +3,501 ± 3,875 | |
| ordinary | 462,754 ± 1,917 | 39.5% | +1,216 ± 2,204 | 549,218 ± 3,051 | 57.8% | 706,803 | +3,060 ± 3,929 | −441 ± 3,830 |

- Neither screen result at depth 3 held. The control's −11,293 became +3,501 and ordinary's +10,855 became +3,060; the two are level (−441 ± 3,830). On both seed sets together (5,000 depth 3 games, 20,000 greedy) the control is +542 ± 3,483 and −76 ± 1,577 against the start, and ordinary is +4,077 ± 3,432 and +1,292 ± 1,581 against the control.
- So 100,000 more games change nothing measurable, with or without a fifth of them started late in the 16384 stage. A gain of a few thousand from the ordinary pool is not ruled out and not shown.
- The decisions the search calls costly are no better a place to start from than ordinary decisions of the same tile sum and empty cells: on the development seeds large and mixed are −11,445 ± 7,781 and −5,333 ± 7,771 against ordinary at depth 3, and +1,253 ± 2,240 and −2,737 ± 2,244 greedy.
- 1,000 depth 3 games cannot carry a screen at this size of effect. A paired difference has a standard error of 7,500 to 7,900 there, because 96% of games differ once the networks do, and both of its results of 1.4 to 1.5 standard errors went away on 4,000 seeds.
- With no arm ahead, no control matched on moves was run.

**300,000 games.** No arm had earned more games; the large arm was given them as the direct test of the idea, 200,000 more to 6.7M (59,807 games from its pool in all, 186.6M of its 3,521M moves; sha256 `84179ae4…`). Development seeds:

| Large arm | Greedy | ≥32768 | Minus the start | Depth 3 | 16384→32768 | Minus the start |
|---|---|---|---|---|---|---|
| 100,000 games | 467,829 ± 1,916 | 40.1% | +2,468 ± 2,248 | 549,411 ± 6,085 | 57.1% | −590 ± 7,561 |
| 300,000 games | 466,575 ± 1,917 | 40.2% | +1,214 ± 2,249 | 549,078 ± 6,115 | 57.0% | −923 ± 7,893 |

Three times the games move neither measure (−1,254 ± 2,234 greedy and −333 ± 7,886 at depth 3 against itself at 100,000). Its training score over the 300,000 games is 410,578, the control's over its 100,000 is 409,997. Closed: starting training games at the decisions depth 3 calls costly does not make this network play them better, at greedy or under search. `truth.py`'s 14,000 points a game stay out of reach of play alone at this rate and these counts, as they were of teaching the search's move.

### One network that is a weighted mean of the scratch and repaired ones: no gain (`blend.py`, 10 December)

The 8 December roadmap's A2. The scratch `split64` network (6.4M games) and the repaired one (7.6M) read the same entries for every board, so a network whose weights are (1 − β) of the first's plus β of the second's values every board at the weighted mean of their two values, in one search at the usual cost. `blend.py` checks that on 40,724 boards (the 16384-stage decisions of `roots.npz` and the last boards of saved depth 3 games, as they are and halved at the root): within 0.011 for every β. It is not the mean of two searches' answers. Each blend as the two-network player's second network on the development seeds (`experiments/blend/run.sh`, depth 3 from the saved prefixes):

| β, the repaired network's share | Greedy, 10,000 seeds | 16384→32768 | Minus the scratch network | Depth 3, 1,000 seeds | 16384→32768 | Minus the scratch network |
|---|---|---|---|---|---|---|
| 0, the scratch network | 465,361 ± 1,916 | 43.8% | | 550,001 ± 6,063 | 58.0% | |
| 0.05 | 466,262 ± 1,916 | 44.1% | +901 ± 2,241 | 547,815 ± 6,064 | 56.8% | −2,186 ± 7,632 |
| 0.1 | 461,005 ± 1,902 | 42.7% | −4,356 ± 2,236 | 550,460 ± 6,139 | 57.4% | +459 ± 7,682 |
| 0.25 | 452,391 ± 1,861 | 40.5% | −12,970 ± 2,211 | | | |
| 0.5 | 445,339 ± 1,817 | 38.5% | −20,022 ± 2,193 | | | |
| 1, the repaired network | | | | 532,429 ± 6,059 | 53.0% | −17,572 ± 7,760 |

- Greedy falls with every step from 0.1 on. The two networks' errors do not cancel in a mean: the repaired network is the weaker one and its share costs in proportion.
- At depth 3 the two blends played are level with the scratch network, and nothing reaches the bar for 4,000 more seeds (10,000 on one measure, or 5,000 on both). The blends of 0.25 and 0.5 were not played at depth 3, being 13,000 and 20,000 down at greedy.
- Closed. Not tried: the mean of two searches' move values, which costs two searches a move.

### The split a size or two up (`split128`, `split256`, `split512`): 128 is level with 64, and 256 and 512 are both about 17,000 ahead at 500,000 games and at 1,000,000 (10 December)

The 8 December roadmap's B1. `split64` leaves 32 and smaller alone, halves 128 and larger and reads the 64 as symbol 15. Nothing fixes the split at 64: three more rules put it a size up each time, with smaller tiles left alone, larger ones halved and no two sizes read alike (`bb.downgrade`, tests in `tests/test_stage_downgrade.py`):

| Rule | Left alone | Reads as symbol 15 | Halved |
|---|---|---|---|
| `split64` | 32 and smaller | 64 | 128 and larger |
| `split128` | 64 and smaller | 128 | 256 and larger |
| `split256` | 128 and smaller | 256 | 512 and larger |
| `split512` | 256 and smaller | 512 | 1024 and larger |

Each trains from scratch with the `split64` run's command, settings, seed and schedule (`NTUPLE_DOWNGRADE_RULE=split128 … scripts/methods.py scratch-stall --tag small-three-split128 --until 500000`; `experiments/boundaries/run.log`, `status.py`). The rules read alike until a board holds a 16384. At 500,000 games, the network alone at greedy on seeds 0 to 999, as the `split64` run was evaluated then:

| Rule | Greedy | ≥16384 | ≥32768 | Minus `split64`, paired | Training score, games 400,000 to 500,000 | Moves trained |
|---|---|---|---|---|---|---|
| `split64` | 308,614 ± 4,860 | 66.2% | 14.4% | | 313,014 | 4,298M |
| `split128` | 312,892 ± 4,819 | 68.0% | 14.0% | +4,278 ± 6,926 | 315,750 | 4,387M |
| `split256` | 326,216 ± 4,780 | 73.5% | 15.9% | +17,603 ± 6,833 | 328,792 | 4,456M |
| `split512` | 327,332 ± 4,658 | 73.1% | 15.1% | +18,718 ± 6,578 | 326,533 | 4,378M |

- `split128` is level with `split64` at 500,000 games. Its training score ran 9,000 above over games 139,000 to 239,000 and 2,700 above over the last 100,000.
- `split256` is 17,603 ± 6,833 above `split64` and 13,325 ± 6,756 above `split128`, 2.6 and 2.0 standard errors. The gain is in reaching the 16384 (73.5% of games against 66.2% and 68.0%); its 16384 games and its 32768 games score what the others' do. Its training score led `split64`'s by 13,000 over games 173,000 to 273,000 and by 15,800 over the last 100,000, where `split128`'s lead shrank.
- This is a first screen only: one run a rule, greedy, the network alone, and early. `split64` itself was first measured against `from64` at 2M games (+39,323 greedy, +32,944 at depth 3). The `split64` run kept no network from 500,000 games, so there is nothing to play at depth 3 against; the three new runs' are kept (`games_500000.npz`, sha256 `fa884c0a…`, `fa3fb891…` and `4e401469…`).
- `split512` is level with `split256` (+1,115 ± 6,689) and 14,440 ± 6,771 above `split128`. It gets there late: over games 200,000 to 250,000 it made the 32768 in 0.3% of training games where the other three made it in 5.0% to 6.4%, and over 400,000 to 500,000 in 14.8% against `split256`'s 15.8%. Its symbol 15 sits inside the chain of large tiles a 32768 is built from, which no board before the first 16384 has shown the network.
- So the two rules that split at 256 or above are each about 18,000 ahead of the two that split below, in the evaluation and in training alike, and both by reaching the 16384 more often (73% of games against 66% and 68%).
- Not known at 500,000 games: whether the lead is a faster start or a better finish, and which of 256 and 512 ends ahead. Any of the runs carries on from its 500,000 games with the same command and a later `--until`.

`split256` and `split512` then carried on to 1,000,000 games with the same command (`--until 1000000`), where the `split64` run has an evaluation on the same seeds. Network alone, greedy, seeds 0 to 999:

| Rule | Greedy | Median | ≥16384 | ≥32768 | Minus `split64`, paired | Training score, games 900,000 to 1,000,000 | Moves trained |
|---|---|---|---|---|---|---|---|
| `split64` | 362,619 ± 4,990 | 373,966 | 78.1% | 24.7% | | 363,269 | 10,298M |
| `split256` | 379,809 ± 4,763 | 380,720 | 83.8% | 26.4% | +17,189 ± 7,008 | 375,555 | 10,624M |
| `split512` | 378,903 ± 4,629 | 378,098 | 83.6% | 24.9% | +16,284 ± 6,677 | 378,615 | 10,580M |

- `split256`'s lead is the one it had at 500,000 games (+17,603 ± 6,833 then), 2.5 standard errors on each occasion, so it is not a faster start that `split64` then catches. `split512`'s is the same (+18,718 ± 6,578 then, +16,284 ± 6,677 now).
- It is still mostly in reaching the 16384: 83.8% and 83.6% of games against 78.1%. Their 16384 games score 352,911 and 354,419 against 347,841 and their 32768 games 585,712 and 587,649 against 586,706.
- In training `split256`'s lead over `split64` at the same games stayed between 11,500 and 13,200 in every 50,000-game window from 600,000 on.
- `split512` against `split256`: level in the evaluation (−905 ± 6,689), which cannot see less than about 13,000. In training `split512` averaged 2,471 more over games 500,000 to 1,000,000 and was ahead in every 50,000-game window after the first, by 1,750 to 5,070; the games within a run put about 400 on that mean, and what a second run of either rule would put on it is not measured. Its late start on the 32768 left no deficit.
- Both networks at 1,000,000 games are kept as `games_1000000.npz` (sha256 `e466ff19…` and `bbda9142…`).

`split512` is the one carried on, by its training average. At 1,500,000 and 2,000,000 games, the same evaluation:

| Games | `split64` | `split512` | Difference, paired | ≥16384 | 32768 from a 16384 |
|---|---|---|---|---|---|
| 1,500,000 | 379,702 ± 4,939 | 398,406 ± 4,750 | +18,704 ± 6,892 | 80.3% and 85.9% | 35.2% and 37.3% |
| 2,000,000 | 391,511 ± 4,954 | 402,260 ± 4,937 | +10,749 ± 6,989 | 82.2% and 85.0% | 38.0% and 38.5% |

- Its training average over games 1,500,000 to 2,000,000 is 400,237 against `split64`'s 386,198 (+14,038), with the 16384 in 85.8% of games against 80.9%; the lead stayed between 13,400 and 15,500 in every 50,000-game window watched from 1,100,000 on. The evaluation's smaller lead at 2,000,000 is `split64`'s 1,000 games reaching the 16384 in 82.2% there against 81% in training.
- Games that reach the 16384 still score the same under both rules (448,922 and 444,423 at 2,000,000 games): the lead is in getting there.
- The network at 2,000,000 games is kept as `games_2000000.npz` (sha256 `81b590e9…`), and the run carries on to the end of its schedule. Depth 3 on it is not yet played.

On through its schedule (11 December). Its phases began at 0, 3.3M, 4.6M and 5.6M games, `split64`'s at 0, 3.2M, 4.4M and 5.4M:

| Games | `split64` | `split512` | Difference, paired | ≥16384 | 32768 from a 16384 |
|---|---|---|---|---|---|
| 2,500,000 | 391,470 ± 5,021 | 404,469 ± 4,618 | +12,999 ± 6,901 | 80.8% and 87.2% | 39.1% and 36.7% |
| 3,000,000 | 397,295 ± 5,111 | 406,736 ± 4,795 | +9,441 ± 7,080 | 81.3% and 86.7% | 42.4% and 38.9% |
| 3,500,000 | 398,333 ± 4,904 | 402,332 ± 4,870 | +3,998 ± 6,982 | 83.7% and 85.5% | 40.5% and 38.7% |
| 4,000,000 | 402,287 ± 5,078 | 414,074 ± 4,719 | +11,786 ± 6,909 | 82.1% and 87.4% | 42.6% and 40.4% |
| 4,500,000 | 420,228 ± 4,940 | 419,016 ± 4,741 | -1,212 ± 6,939 | 85.8% and 87.9% | 46.3% and 41.2% |
| 5,000,000 | 411,582 ± 4,864 | 438,489 ± 4,459 | +26,907 ± 6,426 | 84.9% and 91.3% | 43.2% and 45.1% |
| 5,500,000 | 409,253 ± 4,967 | 432,682 ± 4,589 | +23,429 ± 6,602 | 83.9% and 90.9% | 43.6% and 42.5% |
| 6,000,000 | 408,359 ± 4,986 | 426,772 ± 4,584 | +18,413 ± 6,655 | 83.5% and 88.8% | 42.6% and 41.8% |

- Over the three evaluations from 5,000,000 games on, `split512` is +22,917 ± 3,788 above `split64`: it makes the 16384 in 90.3% of games against 84.1%, and from a 16384 it makes the 32768 as often (43.1% against 43.2%). The main network alone makes the 16384 in 91.0% of these 1,000 seeds.
- The evaluations at 3,500,000 and 4,500,000 games fall where the two schedules are out of step: `split512` is 200,000 games into its reset at the first, and `split64` has had its first rate cut and `split512` has not at the second.
- Its training average was 12,000 to 16,000 above `split64`'s at the same games throughout, and about 427,000 against 412,000 after the first rate cut.
- The run ended on a stall in its last phase at 6,600,000 games (`split64`'s at 6,400,000). At 6,500,000 it scores 422,357 ± 4,718 with the 16384 in 88.8% of games; `split64`'s finished network scores 414,823 ± 4,970. Its training average over its last 100,000 games before 6,400,000 is 425,019 against `split64`'s 410,537, with the 16384 in 89.0% of games against 83.9%.
- The finished network is `stall_6600000.npz` (sha256 `a9668d82…`); the run also kept its networks at 3.3M, 4.6M and 5.6M games and where it would have moved on without the phases' minimum lengths (5.2M and 6.1M).

The finished network in the player (`two_nets.py`, development seeds; `experiments/boundaries/final.log`). Greedy, seeds 0 to 9,999:

| Player | Greedy | ≥16384 | 32768 from a 16384 | Its 16384 games | Its 32768 games |
|---|---|---|---|---|---|
| Main network alone | 446,636 ± 1,793 | 90.6% | 37.9% | 364,872 | 664,139 |
| `split64` alone | 446,897 ± 2,002 | 84.5% | 44.5% | 362,951 | 673,771 |
| `split512` alone | 458,208 ± 1,930 | 88.6% | 41.8% | 372,978 | 674,636 |
| Main, then `split64` | 465,361 ± 1,916 | 90.6% | 43.8% | 362,674 | 673,864 |
| Main, then `split512` | 466,036 ± 1,887 | 90.6% | 41.9% | 374,200 | 674,238 |

Depth 3 with the main network first, seeds 0 to 3,999 from the cached handover:

| Second network | Depth 3 | ≥16384 | 32768 from a 16384 | Its 16384 games | Its 32768 games |
|---|---|---|---|---|---|
| `split64` | 546,120 ± 3,032 | 95.8% | 56.7% | 374,924 | 705,990 |
| `split512` | 549,962 ± 2,984 | 95.8% | 55.8% | 390,638 | 706,449 |

- Alone, `split512` is 11,311 ± 2,756 above `split64` at greedy: one network, the same schedule, the 16384 in 88.6% of games against 84.5%. It is still 7,154 ± 2,734 below the two-network player (`split64` alone is 18,464 ± 2,763 below), because the main network makes the 16384 in 90.6%.
- As the second network it is level with `split64`: +675 ± 2,226 at greedy and +3,842 ± 3,850 at depth 3, under the screening bar on both. It makes the 32768 from a 16384 a point or two less often and its games that end at the 16384 score 11,500 more at greedy and 15,700 more at depth 3.
- Alone at depth 3 for the whole game (seeds 0 to 999) it scores 546,690 ± 5,948 and makes the 16384 in 95.9% of games, the main network's 95.8%, where `split64` alone makes it in 92.6%. It makes the 32768 from 53.6% of them (`split64` alone 59.3%, the two-network player 58.0% on these seeds). Against `split64` alone that is +5,971 ± 8,740 and against the two-network player −3,311 ± 8,493: 1,000 games do not separate them.
- So the split at 512 is worth its gain before the 16384, where the two-network player does not use this network. The best player is unchanged.

### Checkpoints from partway through the two runs: none better than the finished networks (11 December)

Both runs' evaluations on seeds 0 to 999 were highest partway (`split512` 438,489 at 5.0M games against 422,357 at 6.5M; `split64` 420,228 at 4.5M against 414,823 at the end), and only the finished networks had been put in the player. The checkpoints kept at each phase change and stall check, at greedy on seeds 0 to 9,999 (`two_nets.py`; `experiments/boundaries/mid.log`), with the paired difference from the finished network in the same place:

| Network | Alone | Against its finished network | After the main network | Against its finished network | Against the best player |
|---|---|---|---|---|---|
| `split512`, 4.6M | 454,329 | −3,878 ± 2,727 | 461,540 | −4,496 ± 2,180 | −3,822 ± 2,234 |
| `split512`, 5.2M | 460,007 | +1,799 ± 2,712 | 467,070 | +1,034 ± 2,229 | +1,709 ± 2,258 |
| `split512`, 5.6M | 462,237 | +4,030 ± 2,684 | 467,776 | +1,740 ± 2,204 | +2,415 ± 2,241 |
| `split512`, 6.1M | 457,747 | −461 ± 2,701 | 466,840 | +804 ± 2,216 | +1,479 ± 2,241 |
| `split64`, 4.4M | 434,386 | −12,511 ± 2,825 | 460,889 | −4,472 ± 2,246 | −4,472 ± 2,246 |
| `split64`, 5.4M | 442,574 | −4,323 ± 2,839 | 463,576 | −1,786 ± 2,247 | −1,786 ± 2,247 |

The high points were the 1,000 seeds' noise: over 10,000 games no checkpoint is as much as two standard errors above its finished network, and none is near the bar as a second network. The best player is unchanged.

### `split512` with no late starts: ahead at 500,000 games, level at 1,000,000 (`--no-late-starts`, 11 December)

The main network makes the 16384 in 90.6% of greedy games and `split512` in 88.6%. The question was whether late starts cost `split512` those games. The `split512` run's command with `--no-late-starts`, so every game starts from an empty board (`experiments/nolate/run.log`), against the `split512` run at the same games, the network alone at greedy on seeds 0 to 999:

| Games | Late starts | Greedy | ≥8192 | ≥16384 | ≥32768 |
|---|---|---|---|---|---|
| 500,000 | yes | 327,332 ± 4,658 | 93.9% | 73.1% | 15.1% |
| 500,000 | no | 342,894 ± 4,572 | 95.1% | 77.8% | 17.6% |
| | no minus yes | +15,563 ± 6,507 | +1.2 ± 1.0 | +4.7 ± 2.0 | +2.5 ± 1.6 |
| 1,000,000 | yes | 378,903 ± 4,629 | 97.3% | 83.6% | 24.9% |
| 1,000,000 | no | 387,126 ± 4,763 | 96.0% | 84.5% | 28.5% |
| | no minus yes | +8,223 ± 6,709 | −1.3 ± 0.8 | +0.9 ± 1.7 | +3.6 ± 2.0 |

- At like games the run without late starts has played about 10% more moves. At like moves the two runs' training rates of games making the 16384 are about a point apart throughout.
- The main network's own run, with the old reading and late starts, made the 16384 in 80.6% of these seeds at 500,000 games and 85.6% at 1,000,000, above both rows here. Its last 1M games, at 0.005 with no late starts, took its training rate from 89.3% to 90.3%. So about a point of its lead before the 16384 is the late starts' and the rest is the reading's.
- Stopped at 1,000,000 games: to matter it has to pass the main network's 90.6%, and it is level with a run that ended at 88.6%. One run. The checkpoint is kept.

### The two stages pull the shared weights opposite ways, and no move is the worse for it (`experiments/interference/`, 11 December)

The 8 December roadmap's B2, and the check it asks for before B3. Both ran on a second machine; its summaries are recorded here.

**The conflict (`measure.py`).** The scratch `split64` network (6.4M games), frozen, plays 20,000 greedy games as training plays them (seeds from 50,000,000). Each TD error is added to every weight its update would touch, apart for moves made from boards below 16384 (early) and from boards holding one (late), and for games with even and odd seeds (halves A and B, which share no games). The games average 411,940 and make the 16384 in 84.4%, with 145.8M early updates and 155.9M late.

- The mean error an update is +11.5 early and −9.7 late (absolute: 260.9 and 372.3). The late errors of a game sum to what it scores after its first 16384 less the value it had there, so that value is about 90,000 too high (9,240 late updates a game that makes the 16384).
- 9.1M weights are visited early, 17.8M late and 6.2M in both. The 2,022,784 with at least 20 visits in each stage take 97.7% of early visits and 69.4% of late ones. On those:

| Measure | All | Tuple tables | Small-tile tables | Noise alone |
|---|---|---|---|---|
| Weights | 2,022,784 | 1,176,534 | 846,250 | |
| Late visits on weights whose stages' errors oppose, with the same signs in both halves | 52.2% | 53.7% | 46.4% | 12.5% |
| Late visits on weights whose stages' errors agree, the same in both halves | 15.8% | 14.7% | 20.0% | 12.5% |
| Share of the two stages' error sums that cancels | 61.3% | 63.2% | 51.7% | 7.3% and 10.1% between the halves of one stage |
| Correlation of a weight's early and late bias, noise removed | −0.86 | −0.86 | −0.66 | 0 |
| A weight's bias that both halves show, as a share of absolute error | 7.2% early, 5.4% late | 7.2%, 5.4% | 7.4%, 5.5% | 0 |

- So the conflict is real and repeatable: early boards want the shared weights higher, late boards want them lower, and it sits on under 1% of the weights. It is a small part of each update's error.

**Does it change the move? (`decisions.py`)** 3,000 boards from the 16384 stage of the network's own games (about ten a game, seeds from 80,000,000). On each, greedy play's first and second choices are each played on by greedy play to the first 32768 or the game's end, 32 times on shared spawns. A decision's tilt is how far the conflicted weights favour the first choice: the second choice's summed late bias less the first's, over the 2.0M weights' stable and opposed ones.

- Over all 3,000 the first choice makes the 32768 in 47.0% and the second in 44.8%: +2.18 ± 0.24 points, and +3,731 ± 324 of score by the end of the lap.
- Split by the margin between the two moves' values, then by tilt and by the share of reads on conflicted weights (load), the first choice's lead in making the 32768:

| Margin | Lowest third of tilt | Highest third of tilt | Lowest third of load | Highest third of load |
|---|---|---|---|---|
| Closest third (median 45) | −0.22 ± 0.53 | +0.18 ± 0.55 | +0.55 ± 0.55 | +0.82 ± 0.52 |
| Middle third (median 250) | −0.40 ± 0.54 | +0.11 ± 0.52 | −0.69 ± 0.50 | +0.01 ± 0.54 |
| Widest third | +10.23 ± 1.01 (median margin 9,356) | +5.01 ± 0.94 (3,486) | +10.87 ± 1.07 (12,711) | +2.03 ± 0.67 (2,507) |

- If the conflict cost play, the first choice would do worse where the tilt favours it. At like margins it does not, and nor does it where a board reads mostly conflicted weights. In the widest third the lead follows the margin.
- In two-thirds of decisions the two moves are level to within half a point. The network's lead is all in the third with the widest margins.
- **So B3 is not run.** `specialise.py` holds it ready: a late-only correction on 500,000 chosen weights of the frozen network, with arms for the conflicted, the most visited and random weights, and a test that plays the base's own game to the first 16384. A correction of this kind made the values truer and the play far worse on the 2M network ([stage 3](../README.md#stage-3-correcting-the-late-game-values)), and here the weights it would correct do not mislead the choice.

**After the 32768 the player already does as well as in the 16384 stage.** Of the best player's depth-3 games that make the 32768 (54.4% of seeds 0 to 3,999, averaging 705,990), 57.9% end holding a second 16384 (773,051), 38.4% with an 8192 second (622,143) and 3.6% with a 4096. Its 16384 boards make the 32768 in 56.7%, so the halving at the root leaves the board after the 32768 as hard as the 16384 stage and no harder. At greedy the two are 44.0% and 43.8%. The roadmap's A3 has little to find; making the 32768 from a 16384 pays on both laps.

### The mean of `split64` and `split512` at every leaf: 7,000 down at greedy, level at depth 3 (`dual.py`, 11 December)

`blend.py`'s mean was of the scratch network and a weaker one. The finished `split64` (6.4M games) and `split512` (6.6M) networks are level as the second network and trained apart, so their errors might cancel where the weaker network's did not. They read boards by different rules, so no one set of weights is their mean: `dual.py` values every afterstate at the search's horizon with both, each by its own rule, and takes half of each, in one search with twice the evaluations. With all the weight on either network it replays that network's saved games score for score (300 seeds each). As the two-network player's second part on the development seeds (`experiments/dual/run.log`), paired with each network on its own:

| Second part | Greedy, 10,000 seeds | 16384→32768 | Depth 3, 1,000 seeds | 16384→32768 | Its 16384 games | Its 32768 games |
|---|---|---|---|---|---|---|
| `split64` | 465,361 ± 1,916 | 43.8% | 550,001 ± 6,063 | 58.0% | 376,705 | 705,115 |
| `split512` | 466,036 ± 1,887 | 41.9% | 544,982 ± 5,933 | 55.0% | 390,205 | 702,621 |
| Half of each | 458,168 ± 1,877 | 41.0% | 546,955 ± 5,992 | 56.6% | 383,909 | 702,449 |
| Half of each, minus `split64` | −7,193 ± 2,217 | | −3,046 ± 7,603 | | | |
| Half of each, minus `split512` | −7,867 ± 2,200 | | +1,974 ± 7,453 | | | |

- At greedy the mean is worse than either network, by more than three standard errors, and converts less often than either.
- At depth 3 it sits between the two on every column: the search gets nothing from the second opinion that either network does not give alone.
- Handing over from `split512` to `split64` partway through the lap would not do it either. By tile sum, the lap from the 16384 to the 32768 in quarters, the two lose 0.3%, 2.0%, 3.1% and 40.1% (`split64`) and 0.2%, 1.4%, 2.8% and 41.7% (`split512`) of the depth 3 games alive at each quarter's start (seeds 0 to 3,999, 3,833 arrivals). `split512`'s rates for the first three quarters and `split64`'s for the last give a conversion of 57.4% against 56.7%, about 2,000 points.
- Closed. The player would have cost 4.8M + 6.4M + 6.6M = 17.8M training games.

### One more move of search in the last quarter of the lap: +10,124 ± 7,061, under two points of it before the 32768 (`DEEP=4,12`, 11 December)

By tile sum, the lap from the 16384 to the 32768 in quarters, the best player loses 0.3%, 2.0%, 3.1% and 40.1% of the depth 3 games alive at each quarter's start, and 78% of the last quarter's losses fall in its own last quarter (greedy: 0.8%, 5.0%, 6.0% and 50.5%). `two_nets.py`'s `DEEP=4,12` has the second network search four moves ahead once its root holds the 16384, 8192 and 4096, and three otherwise: a diagnostic of whether the last quarter wants look-ahead or better values, and not a fixed-depth player. The root after a 32768 is the halved one, so the fourth move is also searched in the last quarter of the lap to the second 16384. Seeds 0 to 999 from the cached handovers (`experiments/deep/run.log`), paired with the best player:

| Player | Depth 3 score | 32768 from a 16384 | Lost in the last quarter | Its 32768 games | A second 16384 in |
|---|---|---|---|---|---|
| Best player | 550,001 ± 6,063 | 58.0% | 39.2% | 705,115 | 57.9% |
| With a fourth move in the last quarter | 560,126 ± 6,224 | 59.7% | 37.4% | 714,711 | 62.1% |
| Difference | +10,124 ± 7,061 | +1.7 ± 2.1 points | | | |

- Before the 32768 the fourth move is worth 1.7 ± 2.1 points of conversion: not detected, and far from the 6 or 7 points that would close the gap to 563,316. On the from-64 network depths 4 and 5 added +0.4 ± 1.9 and −0.3 ± 1.9 from last-stretch boards; this network is the same.
- After the 32768 the 360 games that both players convert score 12,901 ± 6,011 more with it, with a second 16384 in 62.1% of converted games against 57.9%. That is where most of the +10,124 is, and it is 1.4 standard errors in all.
- So the last quarter is not short of look-ahead before the 32768. What is left there is the values. The 1,000 games took 74 minutes against about 28 for the best player's part after the handover, with other jobs sharing the machine for some of it.

### Learning along the depth 3 player's own games in the last quarter: worse at depth 3 (`follow.py`, 12 December)

The 11 December roadmap's B2: the second network learned its values on greedy play and the search reads them on the boards depth 3 play reaches, so it might serve the search better after learning there. `follow.py` carries `split64` at 6.4M games on from last-quarter boards alone: every game starts from one of 7,877 boards holding the 16384, 8192 and 4096 (the two-network greedy player's, seeds from 3,000,000, `two_nets.py`'s `UNTIL=12`) on a tile stream of its own, each move is chosen by a full-width depth 3 search with the network as it then is, and the afterstates learn by TD(0) with temporal coherence towards the next chosen move's reward and value (0 at a death). The game ends at its first 32768, whose afterstate is a target and is not itself learned. Depth 1 in place of 3 is the control, the same learning on greedy play (`experiments/follow/run.log`).

With no learning, depth 3 carries 60.6% of the boards to a 32768 (500 games) and greedy 50.1% (20,000). The error of an update averages −32 on depth 3 play and −48 on greedy play; its size averages 2,265 and 745, so the network's values agree with each other from one move to the next three times worse along the search's games than along its own.

The checkpoint's coherence sums hold 6.4M games of errors: on these boards a read weight's coherence averages 0.020 (median 0.004), so at the run's last rate (0.00125 a weight) a board's value moves by 0.0018 of its error, and by 0.093 with the sums started afresh.

| Arm | Games | In training, make the 32768 | The network at depth 3 from the benchmark's arrivals | Minus `split64` |
|---|---|---|---|---|
| No learning | | 60.6% at depth 3, 50.1% greedy | 60.7% ± 0.8% | |
| Depth 3 play, fresh sums, 0.00125 | 1,500, stopped | 47.9% | | |
| Depth 3 play, sums kept, 0.005 | 10,000 | 59.2% over the first 6,000, 55.4% over 6,500 to 11,500 | 58.9% ± 0.8% | −1.8 ± 1.1 points, rewards −2,645 ± 861 |
| Greedy play, sums kept, 0.005 | 10,000 | 49.2% (no learning, the same games: 50.8%) | 60.9% ± 0.8% | +0.3 ± 1.2 points, rewards +792 ± 857 |
| Greedy play, sums kept, 0.00125 | 20,000 | 49.6% (no learning: 50.1%) | | |

- Fresh sums lose 12 points of conversion inside 1,500 games: every weight steps at the full rate again, as at the long runs' resets.
- With the sums kept, 10,000 games of the search's own play leave the network 1.8 ± 1.1 points and 2,645 ± 861 in rewards worse at depth 3 from the benchmark's arrivals (below), paired on the same boards and tile streams. The same learning on greedy play leaves it level.
- So values learned on the search's boards do not serve the search better; in this form they serve it worse. As with the search weights and the late correction before it, the values moved towards what the games paid and the play did not follow. Closed in this form. Not tried: a correction with weights of its own on a frozen network (the reviewer's form), which the search weights were.
- The networks at 10,000 games are `checkpoints/ntuple/follow-d3-kept/games_10000.npz` and `follow-g-kept/games_10000.npz`.

### The mean of a run's last checkpoints: +2,524 ± 1,582 at greedy over two seed sets, level at depth 3 (`average.py`, 12 December)

The mean of `split64` and `split512` and the mean of the scratch and repaired networks were of networks trained apart. Checkpoints of one run share every game up to the earliest, so their mean is that run with the last steps' noise averaged out, as stochastic weight averaging does, at no more training games than the latest. The checkpoints' values differ by 360 to 380 a board (values near 171,000), about half of what tells a board's moves apart at depth 3. `average.py` writes the mean and checks its value is the mean of theirs (within 0.01). As the two-network player's second network:

| Second network | Greedy, seeds 0 to 9,999 | Minus the best player | Held-out, 100,000 to 109,999 | Minus the best player |
|---|---|---|---|---|
| `split64` at 6.4M (the best player) | 465,361 ± 1,916 | | 461,538 ± 1,911 | |
| Mean of `split64` at 5.4M and 6.4M | 469,276 ± 1,929 | +3,914 ± 2,262 | 462,671 ± 1,916 | +1,133 ± 2,213 |
| Mean of `split64` at 4.4M, 5.4M and 6.4M | 465,004 ± 1,919 | −358 ± 2,245 | | |
| Mean of `split512` at 5.6M, 6.1M and 6.6M | 465,532 ± 1,881 | +171 ± 2,203 | | |

- The two-checkpoint mean is +2,524 ± 1,582 over the two seed sets together, 1.6 standard errors and under the bar. At depth 3 from the benchmark's arrivals it makes the 32768 from 61.1% against 60.7% (+0.4 ± 1.1 points).
- The run kept one checkpoint a phase, so these are means of two or three networks 0.5M to 1M games apart, the 4.4M one from before the last rate cut. A mean over many checkpoints of the last phase is not tested: it needs a run that keeps them.

### A benchmark from the start of the last quarter (`UNTIL=12`, `TO32=1`, `quarter.py`, 12 December)

Whole games at depth 3 cost 28 minutes a thousand from the handover and tell two players apart by about 15,000 points over 1,000 seeds, and nearly every game lost after the 16384 is lost in the lap's last quarter. `two_nets.py`'s `UNTIL=12` plays the best player on from the cached handovers and stops each game at its first board holding the 16384, 8192 and 4096 with no 32768, saving the score, board and generator there (`arrivals-q4-d3-4000-from0.pkl`: 3,585 of seeds 0 to 3,999 arrive, 89.6%). `FROM=` that file carries the same games on with any second network, and `TO32=1` ends each at its first 32768. Carried on as whole games the first 400 are the saved depth 3 games score for score. One player takes about 10 minutes for the 3,585 arrivals, and a paired difference in the share making the 32768 has a standard error of 1.1 points (about 3,500 in score); for players that differ only near the 32768, 0.2.

`quarter.py`, every player paired with `split64` on the same boards and tile streams (`experiments/quarter/run.log`). Rewards to the first 32768 are no measure between players that make it at different moments: a player that merges sooner ends its game with fewer small tiles collected.

| Second network from the arrival on | Makes the 32768 (± 1 se) | Minus `split64` |
|---|---|---|
| `split64`, depth 3 | 60.7% ± 0.8% | |
| `split64`, depth 3, a 32768 at the horizon read as the player will read it (below) | 62.6% ± 0.8% | +2.0 ± 0.2 points |
| Mean of `split64` at 5.4M and 6.4M, depth 3 | 61.1% ± 0.8% | +0.4 ± 1.1 points |
| `split64` after 10,000 last-quarter games of its own depth 3 play (`follow.py`) | 58.9% ± 0.8% | −1.8 ± 1.1 points |
| `split64` after 10,000 last-quarter games of greedy play | 60.9% ± 0.8% | +0.3 ± 1.2 points |
| `split512`, depth 3 | 58.7% ± 0.8% | −1.9 ± 1.1 points |
| `split512`, depth 3, with the same reading of a 32768 at the horizon | 64.5% ± 0.8% | +3.8 ± 1.1 points |
| Mean of `split512` at 5.6M, 6.1M and 6.6M, depth 3 | 58.5% ± 0.8% | −2.1 ± 1.2 points |
| Guei's released network, depth 3 | 58.5% ± 0.8% | −2.2 ± 1.1 points |
| `split64`, depth 2 | 59.4% ± 0.8% | −1.2 ± 1.1 points |
| `split64`, greedy | 50.9% ± 0.8% | −9.8 ± 1.2 points |

- The reading of a 32768 at the horizon is worth more to `split512` than to `split64`: +5.8 ± 0.4 points over plain `split512`, and with it `split512` is 1.9 ± 1.1 points above `split64` with it. Plain `split512` collects 6,769 ± 945 more than `split64` before its first 32768 while making it less often: it puts the merge off.
- From here the third move of search is worth 1.2 ± 1.1 points over the second, and the second and third together 9.8 over greedy.
- Guei's released network makes the 32768 from these boards no more often than `split512` does and less often than `split64`.

### A 32768 at the search's horizon read as the player will read it: +5,732 ± 1,399 at depth 3, +5,981 ± 1,423 held out (`BOUNDARY=1`, 12 December)

The 11 December roadmap's A3. Once a board holds a 32768 the player searches it halved above its largest missing tile (`root_down.py`, +8,451), so the board after the first 32768 is played as a 16384-stage board. Inside a search that starts before the 32768, an afterstate that makes it is valued as the network was trained: in the stage of the board the move was made from, with the 32768 read as a symbol of its own that training reached late and seldom. On 2,000 boards just after the best player's first 32768:

| | Value |
|---|---|
| As trained | 180,550 |
| Halved above the missing tile, as the player reads it from then on | 276,235 |
| What the best player goes on to earn | 251,427 |

The halved reading is above the trained one on every board, by 95,685 on average (sd 15,413). So a search three moves from the 32768 marks the lines that make it about 96,000 below the lines that do not, three times the merge's own reward. `dual.py`'s `BOUNDARY=1` values an afterstate at the horizon that holds a 32768, while the board searched from holds none, on its halved form in the 16384 stage. Nothing else changes: full-width depth 3, the same networks, the same halving at the root after the 32768. Without it `dual.py` replays the best player's saved games score for score.

From the benchmark's arrivals it makes the 32768 from 62.6% against 60.7%, +2.0 ± 0.2 points. Whole games (`experiments/boundary/run.log`; depth 3 from the cached handovers, greedy from the start), paired with the best player:

| | Best player | With the boundary reading | Difference |
|---|---|---|---|
| Depth 3, seeds 0 to 3,999 | 546,120 ± 3,032 | 551,852 ± 3,070 | +5,732 ± 1,399 |
| 32768 from a 16384 | 56.7% | 58.6% | +1.8 ± 0.2 points of games |
| Its 32768 games | 705,990 | 708,707 | |
| Depth 3, seeds 100,000 to 103,999 | 546,158 ± 3,056 | 552,140 ± 3,090 | +5,981 ± 1,423 |
| 32768 from a 16384 | 56.4% | 58.3% | +1.8 ± 0.2 points of games |
| Its 32768 games | 708,881 | 711,447 | |
| Greedy, seeds 0 to 9,999 | 465,361 ± 1,916 | 465,773 ± 1,914 | +411 ± 582 |
| Greedy, seeds 100,000 to 109,999 | 461,538 ± 1,911 | 462,701 ± 1,912 | +1,163 ± 568 |

- At depth 3 the gain is 4.1 standard errors and is in each thousand seeds apart (+5,153, +6,037, +7,026, +4,713, each ± 2,800). The held-out seeds, played once after the development result, agree: +4,591, +5,051, +7,320, +6,964 by thousand. Over the 8,000 seeds it is +5,857 ± 998 and the player averages 551,996 ± 2,178, 11,320 short of 563,316.
- At greedy the horizon is one move, so the reading matters only on the move that makes the 32768: +787 over the two seed sets together.
- Carried past the 32768 (`OWN=1`: no halving at the root, every afterstate at the horizon halved above its own missing tile) it is 1,458 ± 853 below the boundary reading on seeds 0 to 999 (553,696 against 555,154), with the 32768 games averaging 701,238 against 703,746. Stopped there: the halving at the root is kept after the 32768.
- The same question at the first 16384 has no such gap: on 2,000 boards at the handover the first network values them 293,168 and `split64` 296,727, 3,559 apart (sd 4,168). `HANDOVER=1` (a 16384 at the first network's horizon valued by `split64`) is +893 ± 880 at greedy on seeds 0 to 9,999 and reaches the 16384 exactly as often; not played at depth 3.

### `split512` after the 16384 with that reading: 566,149 ± 3,083 at depth 3 and 476,577 ± 1,958 at greedy on the development seeds (12 December)

The benchmark put `split512` with the boundary reading first (64.5% against 58.7% without it and 62.6% for `split64` with it), so it was played as whole games: the first network to the first 16384, then the finished `split512` (6.6M games) at full-width depth 3 with `BOUNDARY=1`, from the same cached handovers (`experiments/boundary/run.log`).

| Depth 3, seeds 0 to 3,999 | Average (± 1 se) | 32768 from a 16384 | Games ending on a 16384 | 32768 games |
|---|---|---|---|---|
| Best player (`split64`) | 546,120 ± 3,032 | 56.7% | 374,924 | 705,990 |
| `split64`, boundary reading | 551,852 ± 3,070 | 58.6% | 370,929 | 708,707 |
| `split512` | 549,962 ± 2,984 | 55.8% | 390,638 | 706,449 |
| `split512`, boundary reading | 566,149 ± 3,083 | 61.8% | 372,453 | 714,225 |

| `split512` with the boundary reading, minus | Paired difference | By thousand seeds |
|---|---|---|
| `split512` | +16,187 ± 1,574 | +16,276, +14,954, +17,462, +16,057 |
| `split64`, boundary reading | +14,297 ± 3,951 | +6,104, +14,920, +18,832, +17,332 |
| Best player | +20,029 ± 3,908 | +11,256, +20,957, +25,858, +22,045 |

- 566,149 is 2,833 above Guei's 563,316 at the same fixed depth, under one standard error of these 4,000 games.

The held-out seeds, played once (`experiments/boundary/split512-held-out.log`), paired with the best player and with `split64` under the same reading; `split512` without the reading was not played on them:

| Depth 3, seeds 100,000 to 103,999 | Average (± 1 se) | 32768 from a 16384 | Games ending on a 16384 | 32768 games |
|---|---|---|---|---|
| Best player (`split64`) | 546,158 ± 3,056 | 56.4% | 376,449 | 708,881 |
| `split64`, boundary reading | 552,140 ± 3,090 | 58.3% | 372,640 | 711,447 |
| `split512`, boundary reading | 561,792 ± 3,099 | 61.4% | 371,445 | 712,049 |

| `split512` with the boundary reading, minus | Paired difference | By thousand seeds |
|---|---|---|
| `split64`, boundary reading | +9,653 ± 3,903 | +16,049, +5,883, +6,331, +10,347 |
| Best player | +15,634 ± 3,880 | +20,640, +10,934, +13,651, +17,311 |

- Over the 8,000 seeds the player averages 563,971 ± 2,186, +17,832 ± 2,754 over the best player and 655 above 563,316: level with Guei's figure at fixed depth 3, not shown above it.
- Without the reading `split512` puts the merge off: its games that end on a 16384 average 390,638 against the others' 371,000 to 375,000, and it makes the 32768 from 55.8%. With it the 32768 share of games rises 5.8 ± 0.4 points, three times the 1.8 the reading gives `split64`.
- The player is still full-width depth 3 with two networks; the only change from the 11 December `split512` row is the value of a 32768 at the horizon.

At greedy the same player, from the start of the game (`experiments/boundary/greedy.log`), paired with the best greedy player (`split64` after the 16384):

| Greedy | Best player | `split512`, boundary reading | Difference | 32768 |
|---|---|---|---|---|
| Seeds 0 to 9,999 | 465,361 ± 1,916 | 476,577 ± 1,958 | +11,215 ± 2,270 | 42.4% against 39.7% |
| Seeds 100,000 to 109,999 | 461,538 ± 1,911 | 470,487 ± 1,967 | +8,949 ± 2,250 | 40.9% against 39.0% |
| All 20,000 | 463,450 | 473,532 ± 1,388 | +10,082 ± 1,598 | |

- Over plain `split512` on seeds 0 to 9,999 (466,036) it is +10,541 ± 788: at greedy the reading only changes the move that makes the 32768, and `split512` was refusing that move.

Earlier `split512` checkpoints and the mean of three, each as the second network with the boundary reading, paired with the finished one (6.6M) on the benchmark's arrivals at depth 3 and at greedy on seeds 0 to 9,999:

| `split512` | Makes the 32768 from the arrivals | Minus 6.6M | Greedy | Minus 6.6M |
|---|---|---|---|---|
| 6.6M | 64.5% ± 0.8% | | 476,577 ± 1,958 | |
| 6.1M | 64.8% ± 0.8% | +0.3 ± 1.1 points | 476,032 ± 1,962 | −544 ± 2,298 |
| 5.6M | 66.1% ± 0.8% | +1.6 ± 1.1 points | 476,440 ± 1,968 | −137 ± 2,291 |
| Mean of 5.6M, 6.1M and 6.6M | 64.8% ± 0.8% | +0.3 ± 1.1 points | 476,306 ± 1,961 | −270 ± 2,293 |

- No improvement detected from an earlier checkpoint or from their mean; the last million games of the run did not move either measure.

How much of the halved reading the 32768 at the horizon needs (`SHARE=s`: s of the halved value and 1 − s of the trained one). On boards at the first 32768, valued one move ahead, `split512` gives 229,588 as trained and 353,927 halved (`split64` 232,763 and 340,187), and the player goes on to earn about 261,000 (252,000): the halved reading is above what is earned and the trained one below. From the benchmark's arrivals with `split512` at depth 3:

| Share of the halved reading | Makes the 32768 | Rewards to the first 32768, minus the full reading | Games with another score |
|---|---|---|---|
| 1 (`BOUNDARY=1`) | 64.5% ± 0.8% | | |
| 0.75 | 64.5% | +1 ± 0 | 547 of 4,000 |
| 0.5 | 64.5% | +16 ± 1 | 1,622 of 4,000 |
| 0 (as trained) | 58.7% ± 0.8% | +6,592 ± 384 | |

- Half the halved reading makes the 32768 in exactly the same games as all of it, a move or two later in some. The level of the halved value is not a lever; whole games were not played.

The mean of `split64` and `split512` at every leaf (`BETA=0.5`), each by its own rule and both with the boundary reading, from the benchmark's arrivals at depth 3: it makes the 32768 from 63.7% ± 0.8%, between `split64`'s 62.6% and `split512`'s 64.5% (−0.8 ± 1.1 points against `split512`). No improvement detected; whole games were not played.

## The value of the moves greedy does not play (13 December)

The 12 December review asks whether the network values the afterstates of the moves it does not play worse than those of the move it plays, which is what learning every legal afterstate (Wang's TDA-all) would mend. `value_gap.py` measures it with no training: along greedy play of `split512` at 6.6M as the two-network player reads boards, at every 20th board and for every legal move, the value V of the afterstate against T, the mean over every tile that can appear of the best next move's reward plus value. D is T − V. 300 games from the handover boards of seeds 0 on, 166,188 boards and 585,902 afterstates (`experiments/value-gap/run.log`):

| Afterstate | n | V | Mean D | Mean \|D\| | 10% | 90% |
|---|---:|---:|---:|---:|---:|---:|
| The move played | 166,188 | 309,112 | −5 | 171 | −122 | +129 |
| Not played, under 500 behind the played move | 141,583 | 315,574 | +72 | 113 | −52 | +247 |
| Not played, 500 to 2,000 behind | 50,244 | 306,557 | +459 | 630 | −158 | +1,246 |
| Not played, 2,000 to 10,000 behind | 37,214 | 296,593 | +805 | 3,917 | −1,935 | +5,688 |
| Not played, 10,000 or more behind | 190,673 | 119,541 | +55,128 | 59,462 | +835 | +123,262 |

- The move played and the moves close behind it agree with their own backup to a few hundred points. The moves far behind, a third of all afterstates, are valued 55,128 too low: about a third below what one more step says of them.
- The same holds in every part of the game: by greedy's rank, the fourth move is 77,867 too low in the first three quarters after the 16384, 33,488 in the last quarter and 64,071 after the 32768. It holds at any number of empty cells, and in the 200 moves after depth 3's own boards at the start of the last quarter (48,109 too low, 65,002 afterstates) and at the first 32768 (68,271, 65,600).
- The backup picks another move than greedy at 24.1% of boards in the first three quarters, 21.3% in the last and 23.2% after the 32768, for a backed-up gain of 42, 83 and 48 points a board: the changes are among moves that were nearly level, where the values already agree.

So the gap the method would mend is there, and large, but it sits on moves the search already looks two steps past, and one more step of search in the last quarter was not a gain. The measurement is of the network against itself, not against what the moves go on to earn. Played out on the benchmark with `split64`, one step more than greedy (depth 2) makes the 32768 8.5 points more often, and one more again (depth 3) 1.2 ± 1.1: the case for the method is stronger at greedy than at depth 3.

## Training with the 32768 as the end of the game (13 December)

`split512` learns the boards after a 32768 through the same entries as the lap before it, and the boundary reading already plays the merge by the halved board, not by what training made of it. The question was whether the values before the merge were held back by what was learned after it. `experiments/goal/run.sh` trains `split512` again from its own 3.3M checkpoint, as the original run did from there (sums reset, rate 0.02 to 4.6M, 0.005 to 5.6M, 0.00125 to 6.6M, a fifth of the games from late starts), with one change: `NTUPLE_GOAL_TILE=32768 NTUPLE_GOAL_VALUE=260000`, so every training game ends on the move that makes the 32768, worth its reward plus 260,000 exactly (what the boards at the first 32768 go on to earn at depth 3), and nothing after it is learned. 3.3M games, 10 hours on the laptop (`experiments/goal/run.log`).

In its own training games (the last 500,000, late starts included) it makes the 32768 in 41.6% against the original's 36.8%, but the rule alone does part of that: the original network at 6.6M, playing greedily to the same rule, makes it in 39.0% ± 2.0% of 600 games against 35.5% ± 2.0% as trained.

From the benchmark's 3,585 arrivals at depth 3 (`experiments/quarter/run.log`), paired with `split512`:

| Second network | Makes the 32768 | Minus `split512` | Rewards from the arrival on | Minus `split512` |
|---|---|---|---|---|
| `split512` at 6.6M, boundary reading | 64.5% ± 0.8% | — | 76,855 | — |
| Goal network, boundary reading | 64.4% ± 0.8% | −0.1 ± 1.1 points | 76,865 | +10 ± 798 |
| Goal network, every 32768 in the tree worth 260,000 flat (`GOAL=260000`, as it was trained) | 64.3% ± 0.8% | −0.2 ± 1.1 points | 77,448 | +594 ± 806 |

- No improvement detected, read either way. The values before the merge were not held back by the boards after it, so a goal run from scratch is not worth a slot.
- The goal network is no worse either, with 3.3M of its games never seeing a board past the 32768: what those boards teach the lap before is nothing the benchmark can see.

After the 32768 the two are level too. `post32.py` keeps the 2,313 boards where the benchmark's `split512` games made the 32768 (score there 453,052), each with a tile stream of its own, and every player carries on from them to the end of the game at depth 3 (`experiments/post32/run.log`):

| Network after the 32768 | Points added after it | Makes a second 16384 | Minus `split512` |
|---|---|---|---|
| `split512` at 6.6M | 262,827 ± 1,756 | 62.4% | — |
| Goal network | 262,635 ± 1,791 | 62.2% | −192 ± 2,537 |

So there is no part of the game to give to the goal network. A paired difference after the 32768 has a standard error of about 2,500 points over these boards, for 44 minutes a player alone.

## Learning every legal afterstate from the finished network (13 December)

The gap above is what learning every legal afterstate would mend, so the trainer gained `NTUPLE_UPDATE_ALL`: at each board every legal afterstate, played or not, learns towards the mean over every spawn of the best next move's reward plus value, and with `NTUPLE_TARGET_SYNC_GAMES` those values are read from a copy of the weights refreshed every so many games, the current weights choosing each spawn's move (the review's TDA-all with full backups and double learning). Without the copy the weights of small networks grow without bound: a fresh 4x6 network's largest weight at rate 0.0025 is 13,428 after 1,200 games against 117 with the copy refreshed every 100 games and 384 under plain TD(0).

`experiments/update-all/run.sh` carries `split512` on from 6.6M games with it, the original run's last phase otherwise (temporal coherence with its sums kept, a fifth of the games from late starts, 8 threads), the copy refreshed every 100 games. The run's own training games, which scored 424,582 with the 32768 in 36.8% over the original's last 500,000 (`experiments/update-all/run.log`):

| Arm | Games | Score of its games | 16384 | 32768 |
|---|---:|---:|---:|---:|
| Rate 0.00125, stopped at 900 games | first 100 | 278,064 | 58.0% | 16.0% |
| | 800 to 900 | 141,308 | 20.5% | 1.2% |
| Rate 0.000078 (a sixteenth) | first 100 | 350,264 | 76.0% | 23.0% |
| | 700 to 800 | 167,551 | 29.6% | 2.5% |
| Rate 0.00125, 20,000 games (47M boards) | first 4,000 | 110,688 | 9.9% | 0.7% |
| | 8,000 to 12,000 | 43,710 | 0.0% | 0.0% |
| | last 4,000 | 27,843 | 0.0% | 0.0% |

- The network is destroyed within a few hundred games at either rate and does not come back: after 20,000 games it makes a 2048 in 56.7% of its games. Its weights do not run away (root mean square 926.5 against 887.4 before, none non-finite).
- `value_gap.py` on the slow arm after its 800 games shows the trade. The moves 10,000 or more behind are mended, 7,963 too low where they were 55,128, and the move played has paid for it: its mean |D| is 1,578 where it was 171, and 746 for the moves under 500 behind where it was 113. The backup now picks another move at 33.8% of boards for 694 points a board (24.1% and 42 before).
- The moves far behind are not valued through weights training never reached: of the 72.6 weights an afterstate reads, 0.7% are still at 0 for the moves 10,000 or more behind and none for the rest (`unvisited.py`, 97 games, 122,753 afterstates). They read the same trained weights as the boards greedy plays, so a third of the updates arriving with errors 300 times the usual size move the weights the played moves stand on.

So this network cannot be refined this way: the errors it would mend sit on shared weights, and mending them costs the values that choose the move.

### The same from a fresh network: far behind plain TD(0) in every form (13 December)

`split512`'s recipe from a fresh network with `NTUPLE_UPDATE_ALL`, the score of its own training games against the original run's at the same counts:

| Games | Plain TD(0) | Copy of the weights for the targets (tower) | No copy (laptop) |
|---:|---:|---:|---:|
| 5,000 | 42,648 | | 9,243 |
| 8,000 | 53,347 | | 9,155 |
| 10,000 | 59,385 | 12,515 | |
| 20,000 | 80,913 | 15,486 | |
| 50,000 | 130,558 | 21,803 | |
| 100,000 | 179,236 | 27,915 | |

- The tower's run (`split512-all-scratch`, 8 threads, 32 to 50 games a second against plain's 300 or so) was stopped at 100,000 games by its rule, no game having reached an 8192. Its record is on the tower. `NTUPLE_TARGET_SYNC_GAMES=100` with `NTUPLE_LOG_EVERY=1000` refreshed the copy every 1,000 games, since it is refreshed between batches: 100 refreshes in all. What the values know of the future reaches back one move a refresh, so this run tests the copy more than the method.
- With no copy (`split512-all-scratch-online`, `experiments/update-all/run.log`) the score sits at 9,100 to 9,400 from 2,000 games on. Stopped at 8,000 games; the stop saved no weights.

`experiments/update-all/small.py` puts the forms side by side on a fresh 4x6 network, temporal coherence, one thread, 6,000 games each (4,000 at the lower rate):

| Form | Rate | Score at 2,000 games | At 4,000 | At 6,000 | Largest weight at the end |
|---|---:|---:|---:|---:|---:|
| Plain TD(0) | 0.04 | 23,444 | 30,612 | 38,827 | 4,034 |
| Every afterstate, no copy | 0.04 | 6,674 | 6,945 | 6,729 | 9 × 10^31 |
| Every afterstate, no copy | 0.004 | 7,584 | 8,564 | | 21,687 and rising |
| Every afterstate, copy refreshed every 50 games | 0.04 | 12,071 | 15,982 | 20,440 | 1,864 |
| Two networks, each learning from the other's value of its own best move | 0.04 | 9,247 | 10,021 | 10,456 | 8 × 10^7 |
| Two networks | 0.004 | 6,453 | 7,356 | | 4,248 and rising |

- Reading the current weights, the weights run away and the play stays where it started, at either rate. The moves not played learn from boards the game never goes on to, whose values nothing corrects, and raise each other through the shared weights. The big network's flat 9,100 is the same picture.
- Two networks in the manner of double Q-learning slow the growth and do not stop it.
- A copy holds the weights down and learns, at half of plain's score a game on the small network and at about ten times the cost a game.

So learning every legal afterstate towards a full backup is closed here, as a refinement and from scratch: no form of it reaches plain TD(0) at equal games, at several times the cost. Wang's settings were not found, so a form that works may exist that these do not cover.

## Two more seeds of `split512`, and the means of pairs (13 December)

Every figure for `split512` so far rests on one training run, seed 42. Seeds 43 and 44 are the same recipe trained on the tower; the stall rule ended seed 43's last phase at 6.4M games and seed 44's at 6.6M, as seed 42's. Each takes over from the first network at the first 16384 with the boundary reading, as seed 42 does.

Greedy whole games on seeds 0 to 9,999, the same games to the first 16384 (`experiments/seeds/run.log`):

| Second network | Average score | 16384 | 32768 | Score minus seed 42 | 32768 minus seed 42 |
|---|---|---|---|---|---|
| Seed 42 | 476,577 ± 1,958 | 90.6% | 42.4% | — | — |
| Seed 43 | 465,118 ± 1,907 | 90.6% | 39.5% | −11,459 ± 2,255 | −2.9 ± 0.7 points |
| Seed 44 | 469,697 ± 1,934 | 90.6% | 40.5% | −6,879 ± 2,278 | −1.9 ± 0.7 points |
| The mean of 42 and 43 at every leaf (`dual.py`, `BETA=0.5`) | 471,222 ± 1,943 | 90.6% | 40.8% | −5,354 ± 2,284 | −1.6 ± 0.7 points |

The three seeds average 470,464, with a standard deviation between them of 5,768. Seed 44 is 4,579 ± 2,251 above seed 43, and the mean of 42 and 43 is 6,104 ± 2,245 above seed 43.

At depth 3 from the benchmark's 3,585 arrivals (`experiments/quarter/run.log`):

| Second network | Makes the 32768 | Minus seed 42 | Rewards from the arrival on | Minus seed 42 |
|---|---|---|---|---|
| Seed 42 | 64.5% ± 0.8% | — | 76,855 | — |
| Seed 43 | 63.0% ± 0.8% | −1.6 ± 1.1 points | 75,763 | −1,091 ± 795 |
| Seed 44 | 63.3% ± 0.8% | −1.2 ± 1.1 points | 75,876 | −979 ± 815 |
| The mean of 42 and 43 at every leaf | 64.7% ± 0.8% | +0.1 ± 1.1 points | 76,924 | +69 ± 786 |
| The mean of 42 and 44 | 64.7% ± 0.8% | +0.2 ± 1.1 points | 77,092 | +237 ± 778 |
| The mean of 43 and 44 | 62.6% ± 0.8% | −2.0 ± 1.1 points | 75,364 | −1,491 ± 790 |

At depth 3 after the 32768, from the 2,313 boards (`experiments/post32/run.log`):

| Network after the 32768 | Points added after it | Makes a second 16384 | Minus seed 42 |
|---|---|---|---|
| Seed 42 | 262,827 ± 1,756 | 62.4% | — |
| Seed 43 | 257,695 ± 1,762 | 60.5% | −5,132 ± 2,457 |
| Seed 44 | 258,276 ± 1,779 | 60.3% | −4,551 ± 2,498 |

- Seed 42 is the best of the three everywhere it was measured: 11,459 and 6,879 ahead at greedy (five and three standard errors), 1.6 and 1.2 points on the benchmark, and 5,132 ± 2,457 and 4,551 ± 2,498 after the 32768. Put together as rate times points, seed 43's two depth 3 rows come to about 7,700 ± 3,000 a whole game from the last quarter on, the first three quarters after the 16384 not measured.
- So the difference between runs of the same recipe is larger than any gain looked for since the boundary reading, and the quoted figures are those of the best of three seeds: the recipe's greedy score is nearer 470,000 than 476,577.
- The mean of two seeds at every leaf is level with its better member at depth 3 (42 with 43, 42 with 44) or a little under both (43 with 44, 0.4 and 0.7 points), as the mean of `split64` and `split512` was, at twice the evaluations, and at greedy it scores halfway between the two. No improvement detected from any pair.
- Along seed 42's greedy play (300 games, 166,188 boards), in the first three quarters after the 16384, the last quarter and after the 32768, seed 43 picks the same move at 83.2%, 87.9% and 85.0% of boards and seed 44 at 87.6%, 89.3% and 88.3%. The seeds differ at one board in seven or eight and the mean still gains nothing.

A second set of arrivals for confirming anything the benchmark passes: seeds 300,000 to 303,999, 3,626 arrivals of 4,000 games, from which seed 42 makes the 32768 in 65.0% ± 0.8% with 77,111 in rewards (`arrivals-q4b-split512-d3-4000-from300000.pkl`, `experiments/arrivals/run.log`), against 64.5% ± 0.8% and 76,855 from the first set.

## A 16384 at the first network's horizon valued by `split512`: no improvement detected at depth 3 (`HANDOVER=1`, 13 December)

The boundary reading values a 32768 at the horizon as the player will read it once it is real. The same step at the first 16384: while the first network searches, an afterstate at its horizon that holds a 16384 is valued by `split512`, which will play it, and not by the first network's own value of a stage it does not play. At greedy with `split64` it was +893 ± 880. Whole games at depth 3 on seeds 0 to 3,999, then `split512` with the boundary reading, paired with the same player without it (`experiments/handover/run.log`):

| Player | Average score | 16384 | 32768 |
|---|---|---|---|
| Plain | 566,149 ± 3,083 | 95.8% | 59.2% |
| With the handover reading | 563,296 ± 3,086 | 95.8% | 58.4% |
| Handover minus plain | −2,853 ± 2,741 | 0.0 | −0.8 ± 0.7 points |

The first 1,000 games were +2,949 ± 5,492 and the other 3,000 took it the other way. The 16384 is reached exactly as often, and half the games differ after it only by the board handed over. Not adopted; the saved handovers stand.

## Next

- Not yet tried: learning from the search player's own positions; the later switch-on with the 9-cell network's search weights. (How much the search fears a death was tried later, in `fear.py`, and is not the lever.)

Still open: depth 6, which other authors report. It costs about 5 hours for 100 games with pruning.

## Files

Scripts, run from the repository root:

| Script | What it does |
|---|---|
| `search_games.py` | Seeded games at a depth, saved beside the paired games (`START` in the environment is the first seed) |
| `split32.py` | The from-64 network carried on under a rule that tells the 32 and the 64 apart, its new entries copied from the old |
| `search_fix.py` | The same with the values at the end of the search corrected (mode 2: one number; mode 3: one for each position), and an optional value for a death with 16384 on top |
| `guei_weights.py` | Guei's released weights as one of our checkpoints |
| `cross.py` | Two networks carrying on from the same boards at the start of the last stretch |
| `calib.py` | The network's value against what the game went on to earn, and the jump when the chain gains a tile |
| `search_root.py` | Search with every board read by the first board's halving |
| `bench_search.py` | Milliseconds a move by depth |
| `disagree.py` | Where depth 3 and greedy differ, both moves played out |
| `stretch.py` | Moves and deaths by chain length |
| `doom.py` | The network's value in the moves before a death, and by empty cells |
| `stage-ninth.sh` | The second stage on the 9-cell network |
| `leaf.py` | Learns the search weights and tests them from `cross.py`'s boards after every round |
| `leaf_games.py` | Whole seeded games with the search weights, on for the whole stage, in the last stretch only, or from a chain length (`GAP`) |
| `see.py` | Which values rank a safe last-stretch board above a doomed one, by moves before the death |
| `leaf_disagree.py` | Where depth 3 with and without the search weights differ, both moves played out |
| `trap.py` | Whether greedy makes the third-largest tile when it can, under 8192 and under 16384 |
| `own.py` | Greedy, depth 2 and depth 3 carrying on from a network's own boards at the start of the last stretch |
| `td.py` | The one-step error between afterstates by stage and by the size of the reward |
| `root_down.py` | Seeded games with the board halved above its missing tile at the search root once it holds a 32768, each seed also played plainly |
| `fear.py` | A constant added to the search's values after a 16384, nothing learned: how much the search should fear a death |
| `gaps.py` | Along depth 3's play through the 16384 stage: where greedy differs, what it costs, and how familiar the boards are |
| `familiar.py` | Greedy play that reads little-visited weights as the mean of a board's familiar ones |
| `truth.py` | The costly disagreements of `gaps.py` played out: real points after the search's move and after greedy's |
| `stage_finisher.py` | The finisher's patch over a wider window with a depth 3 teacher, training only |
| `two_nets.py` | Seeded games with one network until a 16384 and another after, halved at the root after a 32768 |
| `targets.py` | Greedy games through the 16384 stage with depth 3 looking on: the disagreements saved, and the pools of boards to start training games from |
| `targeted.py` | Trains an arm from the finished split64 network with a fifth of its games started from a pool, and reports the arms |
| `blend.py` | One network whose weights are a weighted mean of the scratch and repaired split64 networks', checked against the mean of their values |
| `dual.py` | The two-network player with two networks after the 16384, every leaf valued at a weighted mean of the two, each by its own rule |
| `follow.py` | Carries a network on along its own searched (or greedy) play from last-quarter boards, TD(0) with temporal coherence |
| `average.py` | One network whose weights are the mean of several checkpoints of one run |
| `quarter.py` | The last-quarter benchmark's table: players carried on from the same arrivals to their first 32768, paired with the first |
| `value_gap.py` | A network's value of every legal afterstate against its own one-step backup, by greedy's rank of the move |
| `post32.py` | The boards where a run's games made the 32768, to carry every player on from, and what each adds after it |
| `unvisited.py` | How many of the weights each legal move's afterstate reads were never trained, by how far the move is behind the played one |
| `../interference/measure.py` | A frozen network's TD errors summed by weight, apart for boards below and from 16384 and for two halves of the games |
| `../interference/decisions.py` | Greedy play's first and second choices in the 16384 stage, both played out, by how far the conflicted weights favour the first |
| `../interference/specialise.py` | A late-only correction on chosen weights of a frozen network, with control arms (not run) |

Games are in `experiments/paired-games/games/`, one row a game (score, largest tile), row i played on seed i:

| Files | Player |
|---|---|
| `ninth-nolate-repeat.npy` | Greedy |
| `ninth-nolate-repeat-d2-1000.npy`, `-d3-1000.npy`, `-d4-200.npy` | Depth 2, depth 3 and depth 4 |
| `ninth-fix3x2-d2-1000.npy` | Depth 2 with the link correction |
| `ninth-death93k-fix3x2-d3-400.npy`, `ninth-deathm93k-fix3x2-d3-400.npy` | Depth 3 with the link correction, a death counted as +93,000 and −93,000 |
| `e0-6.65M-repeat-d3-400.npy`, `e8-6.65M-repeat-d1-400.npy`, `e8-6.65M-repeat-d3-400.npy` | The expected-backup pair: control at depth 3, expected backups at greedy and depth 3 |
| `guei-8x6patt-d1-2000.npy`, `-d1-10000.npy`, `-d2-2000.npy` | Guei's released network in our code |
| `cross-guei-8x6patt-2000.npy`, `-2000-top13.npy`, `cross-final-long-stage2-tc0.005-2000.npy` | `cross.py`: one row a board and player (boards from the other network, carried on by the other network, depth, corrected, board, made the next tile, rewards, moves), against Guei's network from 16384 and from 8192, and against the two-stage network |
| `ninth-fix3x2-d3-400.npy`, `ninth-fix3x2-d3-600-from400.npy` | Depth 3, one correction for each position, doubled (seeds 0 to 399 and 400 to 999) |
| `ninth-fix3x2-d4-200.npy` | Depth 4 with the same correction |
| `ninth-fix2-d3-400.npy`, `ninth-fix2-d3-600-from400.npy` | Depth 3, one number for all positions |
| `ninth-stage-5600000-*`, `ninth-stage-5900000-*` | The second stage at greedy (5,000 games) and depth 3 (400) |
| `disagree-*`, `stretch-*` | The saved counts from `disagree.py` and `stretch.py` |
| `leaf-leaf-ninth-GAMES-dN.npy` | `leaf.py`'s test after GAMES learned from: one row a board (made the 32768, rewards, moves) |
| `leaf-ninth-1M-d3-1000.npy`, `-c0-d3-1000.npy`, `-d2-1000.npy` | Whole games with the search weights from the first 16384 on: depth 3, depth 3 with constant 0, depth 2 |
| `leaf-ninth-1M-last-d3-1000.npy`, `-last32-d3-1000.npy` | The same in the last stretch only, and in the last stretch and after a 32768 |
| `leaf-ninth-1M-last-d3-1000-from1000.npy`, `leaf-ninth-1M-last32-d3-1000-from1000.npy`, `ninth-fix3x2-d3-1000-from1000.npy` | Seeds 1,000 to 1,999: last stretch only, last stretch and after a 32768, link correction |
| `leaf-leaf-three-GAMES-dN.npy` | `leaf.py`'s test on the three-table network |
| `leaf-three-1M-last-d3-1000.npy`, `-from1000.npy`, `leaf-three-600k-last-d3-1000.npy`, `three-fix3x2-d3-1000-from1000.npy` | The three-table network with its search weights in the last stretch (1M and 600,000 games), and its link correction on seeds 1,000 to 1,999 |
| `leaf-three-1M-gap10-d3-1000.npy`, `-from1000.npy`, `leaf-three-1M-gap9-d3-1000.npy` | The same with the search weights read once the 1024 is built, and once the 512 is |
| `leaf-three-1M-gap10-down-d3-1000.npy`, `-from1000.npy`, `leaf-ninth-1M-gap10-down-d3-1000.npy` | The 1024 setting with tile-downgrading after the 32768, on the three-table and 9-cell networks |
| `leaf-leaf-three-small-GAMES-dN.npy` | `leaf.py`'s test of the search weights with small-tile tables |
| `see-small-three-nolate-6000.npz`, `see-guei-8x6patt-6000.npz` | `see.py`'s boards and every set of values on them |
| `leaf-disagree-leaf-ninth-600.npy` | The saved rows from `leaf_disagree.py` |
| `three-nolate.npy`, `three-nolate-repeat.npy` and their `-30000-70000` files | The three-table network at greedy, 50,000 games |
| `three-fix3x2-d3-1000.npy` | The three-table network at depth 3 with the link correction |
| `two-three-targeted-ARM-6.5M-d1-10000.npy`, `-d3-1000.npy` and their `-from100000` files (`-d3-4000-from100000.npy` at depth 3) | The two-network player with a `targeted.py` arm at 6.5M games as its second network, depth 3 carried on from the saved prefixes |
| `two-three-targeted-large-6.7M-d1-10000.npy`, `-d3-1000.npy` | The same with the large arm at 300,000 games |
| `two-three-blend-bBETA-d1-10000.npy`, `-d3-1000.npy` | The two-network player with `blend.py`'s network of that share as its second network |
| `dual-split64-split512-beta0.5-d1-10000.npy`, `-d3-1000.npy` | `dual.py`'s player with half of each of the finished `split64` and `split512` networks |
| `two-three-split64-scratch-6.4M-deep4from12-d3-1000.npy` | The best player with `DEEP=4,12`: four moves ahead once the root holds the 16384, 8192 and 4096 |
