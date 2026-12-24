# Stream K: can a temporary switch to Split64 improve fixed depth-3 play?

24 December 2026. Frozen checkpoints, no training. Every figure is full-width fixed depth-3 play from a quarter
arrival (the first board holding 16384, 8192 and 4096). Scores are capped as the reference's are: a game stops when
a second 32768 appears, which happened in 1 of the 22,007 games played to the end here.

## Verdict

**No. Close fixed switching and keep Split512 as the late network.**

- **Recommendation.** No candidate advances. No fresh whole-game screen was run and no confirmation is proposed.
- **Paired score gain.** K1 (Split64 for 32,000 ≤ M < 32,512) minus K0 (Split512 throughout) in final score:
  +1,246 [-5,731, +8,222] on panel A and -1,304 [-8,112, +5,504] on panel B. Over both panels' 7,211 arrivals it is
  -36 [-4,910, +4,837], with conversion +0.04 percentage points [-1.30, +1.38].
- **Against the rule.** K1 needed 72 more hits on A and 73 on B, or both score intervals above zero. It has +22 and
  -19, and both intervals straddle zero.
- **Why.** The switch does what it was chosen for: more games reach M = 32,512 alive (+2.3 points on A, +1.5 on
  B). Those extra games are then lost before the tile, whichever network finishes them.
- **Compute.** About 7 machine-hours on the MacBook (Apple M4, 10 threads) of the 17 allotted to the baseline and
  K: 2.5 for the replays of history, 1.9 for K1 on both panels, 0.9 for K2, 1.2 for the crossed pilot and its
  follow-up, 0.5 for tests and parity.
- **Largest remaining uncertainty.** A gain below about 5,000 points cannot be excluded by 7,211 pairs, though
  nothing in the conversion figures points to one. More useful: the games Split64 saves in the window are harder
  to finish for both networks, and this stream cannot say whether a network trained on those boards would finish
  them.

## Every variant tried

| Arm | Route between the first 16384 and the first 32768 | Run on | Result |
|---|---|---|---|
| K0 | Split512 throughout | A, B, to the end | the reference; every row equals the archive |
| K0-sham | K1's routing with Split512 in both slots | A, B, to the 32768 | identical to K0 in all 8,000 source games |
| K1 | Split64 for 32,000 ≤ M < 32,512 | A, B, to the end | level with K0; does not qualify |
| K2 | Split64 for 32,256 ≤ M < 32,512 | A, to the end | -0.33 points of conversion, -3,102 in final score; not repeated on B |
| K5 | Split64 throughout | A, to the 32768 | 2,245 hits against K0's 2,313, as archived |
| D555 to D666 | the crossed pilot's eight paths | 500 sampled arrivals of A, to the end | below |
| D566 | Split64 from M ≥ 32,000 to the tile | A, to the 32768 | 2,228 hits: 85 below K0, 107 below K1 |

K3 (Split64 from 31,744) and K4 (Split64 to M ≥ 32,768) were not run: the pilot and D566 speak against both. The
plan was frozen in `plan.json` at `52663a7`, before any switching arm was run on a panel. K1 is the planned
comparison; K2, the pilot and D566 are exploratory.

## The primary comparison

Differences are the arm minus K0, one value a source game, with 95% intervals (mean ± 1.96 standard errors).

| Panel / arm | N | Live at M ≥ 32,512 | Hits | Δ hit pp [95% CI] | Δ score to stop ± se | Δ post score ± se | Final score | Δ final score [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A / K0 | 3,585 | 2,959 | 2,313 (64.5%) | reference | | | 598,387 | reference |
| A / K1 | 3,585 | 3,042 | 2,335 (65.1%) | +0.61 [-1.30, +2.53] | +437 ± 653 | +808 ± 2,986 | 599,633 | +1,246 [-5,731, +8,222] |
| A / K2 | 3,585 | 3,049 | 2,301 (64.2%) | -0.33 [-2.11, +1.45] | -180 ± 604 | -2,922 ± 2,846 | 595,285 | -3,102 [-9,719, +3,514] |
| B / K0 | 3,626 | 3,008 | 2,357 (65.0%) | reference | | | 596,500 | reference |
| B / K1 | 3,626 | 3,061 | 2,338 (64.5%) | -0.52 [-2.40, +1.35] | -345 ± 640 | -959 ± 2,912 | 595,196 | -1,304 [-8,112, +5,504] |

"Score to stop" is the score at the first 32768 or at the end before it; "post score" is the points after the tile,
zero for a game that never made it; the two sum to the final score. The paired standard deviation of the final-score
difference is 213,000 on A and 209,000 on B.

Counting the games that ended before their arrival as zero difference, over all 4,000 source games of a panel:

| Panel / arm | Whole-game mean score | Δ hit pp [95% CI] | Δ final score [95% CI] |
|---|---:|---:|---:|
| A / K0 | 562,233 | reference | reference |
| A / K1 | 563,350 | +0.55 [-1.16, +2.26] | +1,116 [-5,136, +7,369] |
| B / K0 | 563,461 | reference | reference |
| B / K1 | 562,279 | -0.47 [-2.18, +1.23] | -1,182 [-7,354, +4,990] |

Neither panel is confirmation: both informed earlier research.

## Where the games end

Games crossing each mass, through the first 32768 or the end before it. These are crossings, alive or not.

| Arm | Arrivals | M ≥ 32,000 | M ≥ 32,256 | M ≥ 32,512 | M ≥ 32,768 | Tile made |
|---|---:|---:|---:|---:|---:|---:|
| A / K0 | 3,585 | 3,259 | 3,214 | 2,962 | 2,593 | 2,313 |
| A / K1 | 3,585 | 3,259 | 3,176 | 3,049 | 2,623 | 2,335 |
| A / K2 | 3,585 | 3,259 | 3,214 | 3,050 | 2,582 | 2,301 |
| A / D566 | 3,585 | 3,259 | 3,176 | 3,049 | 2,576 | 2,228 |
| A / K5 | 3,585 | 3,221 | 3,147 | 3,016 | 2,560 | 2,245 |
| B / K0 | 3,626 | 3,280 | 3,231 | 3,011 | 2,646 | 2,357 |
| B / K1 | 3,626 | 3,280 | 3,210 | 3,064 | 2,627 | 2,338 |

Games that end without the tile, by the stretch of mass they end in:

| Arm | Before 32,000 | 32,000 to 32,256 | 32,256 to 32,512 | 32,512 to 32,768 | M ≥ 32,768, no tile | All |
|---|---:|---:|---:|---:|---:|---:|
| A / K0 | 326 | 45 | 252 | 369 | 280 | 1,272 |
| A / K1 | 326 | 83 | 127 | 426 | 288 | 1,250 |
| A / K2 | 326 | 45 | 164 | 468 | 281 | 1,284 |
| A / D566 | 326 | 83 | 127 | 473 | 348 | 1,357 |
| B / K0 | 346 | 49 | 220 | 365 | 289 | 1,269 |
| B / K1 | 346 | 70 | 146 | 437 | 289 | 1,288 |

- K1 halves the losses between 32,256 and 32,512 (A 127 against 252, B 146 against 220), loses more just after the
  entry (A 83 against 45, B 70 against 49), and Split512 then loses more between 32,512 and 32,768 (A 426 against
  369, B 437 against 365). The losses are moved, not removed: -22 in all on A, +19 on B.
- K2 keeps Split512's games to 32,256 and still saves 88 in the window, then loses 99 more after it.

Alive at each mass, K1 minus K0 in percentage points ± one standard error:

| Panel | M ≥ 32,256 | M ≥ 32,512 | M ≥ 32,768 | Tile made |
|---|---:|---:|---:|---:|
| A | -1.06 ± 0.28 | +2.32 ± 0.55 | +0.61 ± 0.87 | +0.61 ± 0.98 |
| B | -0.52 ± 0.24 | +1.46 ± 0.52 | -0.61 ± 0.83 | -0.52 ± 0.96 |

## Paired wins and losses

| Panel | K1 makes the tile, K0 does not | K0 makes it, K1 does not | Both | Neither | K1's final score higher | Lower | Equal |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 622 | 600 | 1,713 | 650 | 1,595 | 1,625 | 365 |
| B | 593 | 612 | 1,745 | 676 | 1,580 | 1,662 | 384 |

A third of the games change sides on the tile and nearly all of them change their score: the switch reshuffles
which games succeed without changing how many.

## The switch itself

| | Panel A | Panel B |
|---|---:|---:|
| Games in which Split64 takes its turn | 3,258 | 3,279 |
| Decisions in the turn, mean | 226 | 226 |
| Handed back to Split512 alive | 3,042 | 3,061 |
| Ended during the turn | 216 | 218 |
| Share of Split64's decisions where Split512 would have moved differently | 16.9% | 17.0% |
| Games with at least one such decision | 3,255 | 3,277 |
| Games where the very first decision differs | 318 | 300 |
| Decisions from the entry to the first difference, quartiles | 3, 9, 14 | 2, 8, 13 |
| Mass at the first difference, median | 32,018 | 32,018 |
| Cost of Split64's move by Split512's own values at the first difference, quartiles | 41, 90, 222 | 39, 90, 214 |

The intervention is real and early: the two networks part within about nine decisions of the entry. The first
disagreements are near-ties by Split512's own values, a median of 90 points where a move is worth about 293,000;
95% or more are under 1,000 points.

## Exit quality: who finishes the boards the window hands over

Split512 finishing from M ≥ 32,512, by which window left the game alive there (K1 against K0, whole panels). The
boards differ between the two windows, so the first two columns describe the boards, not the finisher.

| Panel | Alive under both: Split512 on its own exits | Alive under both: Split512 on Split64's exits | Alive under K1 only: Split512 finishes | Games alive under both / K1 only / K0 only |
|---|---:|---:|---:|---:|
| A | 78.2% | 77.0% | 74.1% | 2,803 / 239 / 156 |
| B | 78.6% | 76.9% | 69.0% | 2,858 / 203 / 150 |

The two finishers on identical boards. On K1's 3,042 live exits of panel A (path D566 against K1):

| Finisher from M ≥ 32,512 to the tile | Makes the 32768 | Δ pp [95% CI] |
|---|---:|---:|
| Split512 (K1) | 2,335 (76.8%) | reference |
| Split64 (D566) | 2,228 (73.2%) | -3.52 [-5.45, -1.58] |

And in the crossed pilot's 500 sampled arrivals of panel A, for all four ways of making an exit board:

| Exit boards made by (preparation → window) | Live exits | Split512 finishes | Split64 finishes | Δ pp [95% CI] | Δ score from the exit [95% CI] |
|---|---:|---:|---:|---:|---:|
| Split512 → Split512 (K0's) | 413 | 79.7% | 73.6% | -6.05 [-11.38, -0.73] | -28,515 [-48,304, -8,725] |
| Split512 → Split64 (K1's) | 427 | 73.1% | 73.3% | +0.23 [-4.99, +5.45] | -1,467 [-21,227, +18,294] |
| Split64 → Split512 | 396 | 74.5% | 76.0% | +1.52 [-3.82, +6.85] | +14,778 [-6,403, +35,960] |
| Split64 → Split64 | 429 | 71.1% | 71.3% | +0.23 [-5.42, +5.89] | +6,365 [-14,605, +27,335] |

- **The handback is not too early.** Split512 is the better finisher of Split64's exit boards on the whole panel,
  by 3.5 points; that is within the ±5 points of the pilot's level figure. Keeping Split64 longer costs hits.
- **The saved games are the hard ones.** The games alive at 32,512 only because of the switch are finished less
  often (74% and 69%) than the rest (77% to 79%), and Split512 finishes Split64's boards a little less often than
  its own even where both windows survive.
- **Preparation by Split64 hurts.** In the pilot, Split64 from the arrival to M = 32,000 costs Split512's path 6.8
  points of conversion [-12.5, -1.1] and 27,900 points [-48,300, -7,500]. Nothing supports an earlier switch.
- **The exit boards look alike on simple descriptors.** A 512 on 99% or more, 1.1 to 1.4 empty cells, 3.2 legal
  moves, 16384 to 2048 in order along an edge in 97%, whichever networks made them. What makes Split64's exits
  harder is not in these counts.

The pilot's eight paths, from the arrival:

| Path | Preparation → window → finish | Alive at M ≥ 32,000 | Alive at M ≥ 32,512 | Make the 32768 | Score gained from the arrival |
|---|---|---:|---:|---:|---:|
| D555 (K0) | Split512 → Split512 → Split512 | 90.8% | 82.6% | 329 (65.8%) | 251,030 |
| D556 | Split512 → Split512 → Split64 | 90.8% | 82.6% | 304 (60.8%) | 227,477 |
| D565 (K1) | Split512 → Split64 → Split512 | 90.8% | 85.4% | 312 (62.4%) | 241,436 |
| D566 | Split512 → Split64 → Split64 | 90.8% | 85.4% | 313 (62.6%) | 240,184 |
| D655 | Split64 → Split512 → Split512 | 90.4% | 79.2% | 295 (59.0%) | 223,108 |
| D656 | Split64 → Split512 → Split64 | 90.4% | 79.2% | 301 (60.2%) | 234,812 |
| D665 | Split64 → Split64 → Split512 | 90.4% | 85.8% | 305 (61.0%) | 229,081 |
| D666 | Split64 → Split64 → Split64 | 90.4% | 85.8% | 306 (61.2%) | 234,542 |

With 500 games a rate is known to about ±5 points and a score to about ±19,000, so the pilot is for the contrasts
within it. In this sample K1 is 3.4 points below K0 [-8.4, +1.6]; on the whole panel it is +0.61.

## After the tile

Split512 plays every arm after the first 32768, from the game's own saved board, score and random stream.

| Panel / arm | Games making the tile | Points after the tile, mean per such game | Δ post score over all arrivals ± se |
|---|---:|---:|---:|
| A / K0 | 2,313 | 264,016 | reference |
| A / K1 | 2,335 | 262,769 | +808 ± 2,986 |
| B / K0 | 2,357 | 258,732 | reference |
| B / K1 | 2,338 | 259,347 | -959 ± 2,912 |

The boards K1 reaches the tile with are worth the same afterwards as K0's. One game in all stopped at a second
32768 (K0, panel A); none of K1's did.

## Two traces

Panel A, the first board in each game where the two networks would move differently, with each network's value of
up, down, left and right.

**Seed 2: K0 makes the tile, K1 does not.** Entry at move 1,483, first difference at move 1,497, M = 32,030; 43 of
Split64's 231 decisions differ.

```
     2      4   1024   2048
     4      8    256   4096
     0      0      8   8192
     2      0      2  16384
```

Split64: 263,081, 262,896, 63,917, 262,781, so up. Split512: 294,096, 294,344, 104,116, 293,941, so down. K0 makes
the 32768 at 452,868 and ends at 795,356. K1 ends at 386,824 between M = 32,512 and 32,768.

**Seed 3: K1 makes the tile, K0 does not.** Entry at move 1,485, first difference at move 1,492, M = 32,016; 43 of
Split64's 240 decisions differ.

```
     4      2      0      4
    32      4      2      0
    32     64    128   1024
 16384   8192   4096   2048
```

Split64: 51,436, 258,548, 257,935, 251,123, so down. Split512: 69,971, 291,554, 292,573, 284,012, so left. K1
makes the 32768 at 452,860 and ends at 792,948. K0 ends at 387,096 with M ≥ 32,768 and no tile.

In both, the networks rank two moves within a few hundred points of each other and the game's fate is decided long
after. Every game's first such board and both value vectors are saved in the K1 and K2 run files.

## Checks

- **Inputs.** The three checkpoints, `dual.py`, both panels and the archived arrays hash to the digests on record
  (`plan.json`, `MANIFEST.md`).
- **History replays.** K0 on A, K5 on A and K0 on B equal the archived arrays in 4,000 of 4,000 source games each
  (score, largest tile, last board). K0 on B to the end equals the reference's own games, with the same generator
  state at the first 32768. K0 after the tile equals the archive in 300 of 300 games from the archive's streams.
- **Sham.** K1's routing with Split512 in both slots equals K0 in every stop, generator state and result of all
  8,000 source games, and takes the switch in every game alive at the entry.
- **Pairing.** Every comparison is on the same seeds, boards, scores and generator states. Games that never enter
  the window are identical between arms. No game has more than one Split64 turn. Mass stops are crossed in order.
  Score to stop plus post score equals final score exactly.
- **Pilot.** Paths that share a prefix are the same game to the fork; D555 is K0's games and D565 is K1's.
- **Tests.** 18 routing tests and 12 replay tests pass (`logs/tests.log`).
- **One difference from the archive, by design.** The archive's games after the tile gave each first-32768 board a
  new random stream. Here each game continues on its own stream, as the runbook asks, so final scores are not row
  for row the archive's. The search after the tile is checked both ways.

## Resource cost

| | Figure |
|---|---|
| Machine | MacBook, Apple M4, 10 threads, 16 GB |
| Checkpoints loaded | three, 3.47 GB each on disk; 41 to 44 s to hash and load |
| Peak resident memory, as the system reports it | 1.4 to 1.7 GB with Split512 alone; up to 2.4 GB for arms that search with both late networks |
| Throughput | 590 to 1,340 decisions a second a thread, varying with the machine's heat and other load, not with the arm |
| K1 without the shadow search, 500 games to the 32768 | 103 s and 889 decisions a second a thread, against 103 s and 883 for K0 on the same games |
| A panel to the 32768 | 8 to 14 minutes |
| A panel to the end | 41 to 57 minutes |
| All of Stream K | about 7 machine-hours |

The hybrid is a three-network player. A search uses one late network, so switching costs no speed, only the second
late network's memory.

## Limits

- **Capped scores.** The wider board for the 65,536 merge is not built. Here it matters to one game in 22,000, but
  an uncapped claim would still need it.
- **Development panels.** Both panels have been looked at before. This is a screen that found nothing, not a
  confirmation of no effect.
- **One pair of networks, one family of windows.** The result is about Split64 inside Split512's game near
  M = 32,000 to 32,768 by a fixed mass rule. It says nothing about a rule that chooses by the board.
- **Resolution.** The pooled interval is ±4,900 points and ±1.3 points of conversion.
- **Pilot and D566 on panel A only.** The finisher contrast was not repeated on panel B; K1's own result is on
  both.

## What this hands on

By the runbook's table, two rows apply.

| Finding | Next action |
|---|---|
| No repeatable gain | Close fixed switching. Carry the logged disagreement states into Stream L and compare against frozen P7 and Split512 controls. |
| More survival with poor handback | Use the matched exit states to assess the value of the boards downstream, and compare both finishers before rewarding survival. |

What is saved for that:

- **Disagreement states.** Each K1 game's first board where the two networks part, with both value vectors: 3,255
  on panel A and 3,277 on panel B; K2 adds 3,176 on A. Only the first such board a game is kept, with the count of
  the rest.
- **Matched exits.** Panel A's 3,042 boards alive at M ≥ 32,512 after Split64's window, each with the outcome
  under both finishers (`A-K1-full.pkl`, `A-D566-to32.pkl`), and the pilot's 413 of K0's exits finished both ways.
- **Every stop.** Each game's board, score and generator state at every mass threshold and at the first 32768, so
  any of these games can be carried on from any stop.

The lesson for a learning experiment: survival to a mass is the wrong target on its own. Split64 buys 2 points of
it in the window and none of it reaches the tile.
