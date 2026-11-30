# Search at play time on the 9-cell network

Written 2026-11-29. Greedy play is the project's headline. This file records how the best greedy network behaves when it is allowed to search, why the gain is smaller than published ones, and what was tried to raise it.

**Search adds about 32k at depth 3, or 47k with a correction to the values at the end of the search. All of that gain is made before the last stretch of the 16384 stage. In that stretch half the games die whether the player is greedy, depth 3 or depth 4, and the only thing that has moved it is a better network.**

The network throughout is `checkpoints/ntuple/small-ninth-nolate/latest.npz` (5.4M training games), played with repeated halving. Depth 3 means the move, the tile that appears, and two more moves with their tiles, which is the published 3-ply.

## Where we stand

| Player | Games | Score | ≥16384 | ≥32768 | 16384→32768 | Minus greedy, same seeds (± 1 se) |
|---|---:|---:|---:|---:|---:|---:|
| Greedy | 50,000 | 433,454 | 88.9% | 32.1% | 36.1% | — |
| Greedy, seeds 0 to 999 | 1,000 | 438,425 | 89.7% | 32.9% | 36.7% | — |
| Depth 3 | 1,000 | 469,960 | 95.9% | 35.4% | 36.9% | +31,535 ± 7,678 |
| Depth 3 with the link correction | 1,000 | 485,685 | 95.9% | 41.6% | 43.4% | +47,260 ± 7,809 |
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
- **Nothing reaches the last stretch.** It holds 58% of greedy's deaths after 16384 and 71% of depth 3's.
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

## What the failure is not

- **Depth 3 is not choosing worse moves than greedy.** Where the two differ in the last 64 moves before a greedy death, each move was played out 32 times (`disagree.py`, 2,000 games). In the last four moves, depth 3's move is worth +1,790 ± 374 in rewards with a 16384 on top and +1,702 ± 605 with an 8192 on top. A rescued game then makes the next tile 7.6% of the time after 16384 and 18.6% before it.
- **Search does not stall.** Depth 3 spends the same number of moves at every chain length as greedy (`stretch.py`), so it is not avoiding the moves that extend the chain.
- **The network is not blind to crowding.** Its error is the same, within about 12k, at every count of empty cells and of equal neighbours (`doom.py`).
- **A constant error is not the cause.** Values after 16384 are about 93k too high everywhere (288k against 194k earned), and before 16384 about 12k too low. A shift that is the same for every move does not change which move is best.

## What the failure is

Deaths on a long chain build over tens of moves. The network marks a doomed board down, but late: 64 moves before a death with a 16384 on top its value is 199k against a stage average of 288k, at 16 moves 145k, and at 4 moves 112k. Boards 17 to 64 moves before a death go on to make a 32768 about 24% of the time, and boards 1 to 4 moves before it about 6%. Three or four moves of search add little to what the network already half sees.

Short chains are different: the deaths there are sudden, and a search of three moves prevents most of them.

So the last stretch is lost by the network's values, and both greedy play and search are capped by it. This is the wall the roadmap already records from the finisher work, where depth 3 was no better than greedy at the edge of the last 64 moves.

## What moves the last stretch

Greedy play, 10,000 games each, share of the games entering each stretch that die in it:

| Network | Score | 16384 alone | 8192 built | 4096 built | 2048 built, to the 32768 |
|---|---:|---:|---:|---:|---:|
| Plain 8×6, 4.6M | 335,284 | 16.6% | 15.6% | 22.3% | 71.6% |
| Strips, 5.8M | 391,833 | 12.3% | 11.6% | 16.1% | 58.5% |
| 9-cell, 5.4M | 434,666 | 8.1% | 8.4% | 12.8% | 50.9% |

Each step up in the small-tile tables lowers every stretch, the last one included. No change to the search has done that.

## Next

The three 9-cell tables read up to 64 are training from zero on the 9-cell network's schedule (`experiments/table-screen/full-three.sh`, started 29 November). When it ends it will be measured at greedy, at depth 3 with the link correction, and stretch by stretch against the table above.

Still open: depth 6, which other authors report. It costs about 5 hours for 100 games with pruning, and nothing above suggests it will convert better.

## Files

Scripts, run from the repository root:

| Script | What it does |
|---|---|
| `search_games.py` | Seeded games at a depth, saved beside the paired games |
| `search_fix.py` | The same with the values at the end of the search corrected (mode 2: one number; mode 3: one for each position) |
| `calib.py` | The network's value against what the game went on to earn, and the jump when the chain gains a tile |
| `search_root.py` | Search with every board read by the first board's halving |
| `bench_search.py` | Milliseconds a move by depth |
| `disagree.py` | Where depth 3 and greedy differ, both moves played out |
| `stretch.py` | Moves and deaths by chain length |
| `doom.py` | The network's value in the moves before a death, and by empty cells |
| `stage-ninth.sh` | The second stage on the 9-cell network |

Games are in `experiments/paired-games/games/`, one row a game (score, largest tile), row i played on seed i:

| Files | Player |
|---|---|
| `ninth-nolate-repeat.npy` | Greedy |
| `ninth-nolate-repeat-d3-1000.npy`, `-d4-200.npy` | Depth 3 and depth 4 |
| `ninth-fix3x2-d3-400.npy`, `ninth-fix3x2-d3-600-from400.npy` | Depth 3, one correction for each position, doubled (seeds 0 to 399 and 400 to 999) |
| `ninth-fix3x2-d4-200.npy` | Depth 4 with the same correction |
| `ninth-fix2-d3-400.npy`, `ninth-fix2-d3-600-from400.npy` | Depth 3, one number for all positions |
| `ninth-stage-5600000-*`, `ninth-stage-5900000-*` | The second stage at greedy (5,000 games) and depth 3 (400) |
| `disagree-*`, `stretch-*` | The saved counts from `disagree.py` and `stretch.py` |
