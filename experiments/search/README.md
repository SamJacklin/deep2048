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

The setting was chosen on these seeds; the two later settings are not told apart.

### Small-tile tables inside the search weights: no gain

`SMALL=1` in `leaf.py` gives the search weights the base's own small-tile tables beside their 8×6 (288.8M weights in place of 134.2M), learned the same way. Three-table network, 1M games, the rate a quarter after 600,000. Share of the 1,454 boards making the 32768 at depth 3 (± 1.3):

| Games | 200,000 | 400,000 | 600,000 | 800,000 | 1M |
|---|---:|---:|---:|---:|---:|
| 8×6 only (`leaf-three`) | 40.6% | 48.3% | 56.4% | 54.3% | 55.3% |
| With small-tile tables | 42.4% | 45.5% | 55.9% | 52.9% | 55.9% |

Level, so whole games were not played and the weights were not kept.

## Next

- Not yet tried: the constant, which sets how much the search fears a death; learning from the search player's own positions; the later switch-on with the 9-cell network's search weights.

Still open: depth 6, which other authors report. It costs about 5 hours for 100 games with pruning.

## Files

Scripts, run from the repository root:

| Script | What it does |
|---|---|
| `search_games.py` | Seeded games at a depth, saved beside the paired games |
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
| `leaf-three-1M-gap10-d3-1000.npy`, `leaf-three-1M-gap9-d3-1000.npy` | The same with the search weights read once the 1024 is built, and once the 512 is |
| `leaf-leaf-three-small-GAMES-dN.npy` | `leaf.py`'s test of the search weights with small-tile tables |
| `see-small-three-nolate-6000.npz`, `see-guei-8x6patt-6000.npz` | `see.py`'s boards and every set of values on them |
| `leaf-disagree-leaf-ninth-600.npy` | The saved rows from `leaf_disagree.py` |
| `three-nolate.npy`, `three-nolate-repeat.npy` and their `-30000-70000` files | The three-table network at greedy, 50,000 games |
| `three-fix3x2-d3-1000.npy` | The three-table network at depth 3 with the link correction |
