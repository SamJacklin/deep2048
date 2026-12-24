# Stream K: progress

Can a temporary switch to Split64 improve fixed depth-3 play? Frozen weights, no training. The runbook is
`Deep2048_Stream_K.md` (23 December 2026); the frozen plan is `plan.json`. Times are GMT on the MacBook (Apple M4,
10 cores, 16 GB).

## State

| Step | State |
|---|---|
| Branch | `exp/stream-k-short-switch`, made from Stream J's `4769c79` |
| Inventory | done: no earlier Stream K runs; all inputs present and their digests as recorded |
| Routing rule, player, tests | written; see the log |
| Replays of history, sham | done: every row the archive's, the sham a no-op (`logs/parity.log`) |
| Plan frozen (`plan.json`) | done, 23 December 15:55, at `52663a7`, before any switching arm was run on a panel |
| K-A: K1 against K0 on panel A | done: +0.61 points of conversion, +1,246 [-5,731, +8,222] in final score; does not qualify |
| K-B: K1 against K0 on panel B | done: -0.52 points of conversion, -1,304 [-8,112, +5,504] in final score; does not qualify |
| K-C: K2 on panel A | done: -0.33 points of conversion, -3,102 [-9,719, +3,514] in final score; not repeated on B |
| K-D: crossed pilot, 500 games on panel A | done: neither network finishes K1's exit boards better (73.1% against 73.3%), and both finish them less often than Split512 finishes its own (79.7%) |
| The finish on K1's exits, all of panel A (D566) | done: Split64 finishes 73.2% of them against Split512's 76.8%, -3.52 points [-5.45, -1.58] |
| Fresh screen, 2,000 whole-game pairs | not run: no candidate advances. Seeds 800,000 to 801,999 stay unused |
| Verdict | fixed switching closed; Split512 stays the late network. `REPORT.md` |

## Seed blocks found in use (the project has no ledger)

From the game files' names, the scripts and the reports of every stream. A block is counted used from its first seed
to the furthest seed any file or script reaches.

| Seeds | Used by |
|---|---|
| 0 to 3,999 (and files from 1,000, 2,000, 3,000) | whole-game development games; panel A's source games; P7's 2,000 whole games |
| 100,000 to 103,999 | holdout whole games and prefix |
| 200,000 to 209,999 | **final evaluation seeds: never read** |
| 300,000 to 303,999 | panel B's source games; the chain benchmarks |
| 400,000 on, 500,000 to 501,999, 520,000 | table screen and Stream F's evaluations |
| 540,000, 560,000, 580,000 | Stream E |
| 600,000 to 603,999 | Stream J's greedy monitor |
| 700,000 on, 730,000 on | Stream J's diagnostics |
| 1,000,000 to 1,029,999, 2,000,000 on, 3,000,000 to 3,009,999 | greedy pools and arrival sets |
| 50,000,000 to 90,000,000 | interference, overflow and follow experiments |
| **800,000 to 801,999** | **reserved here for Stream K's fresh screen; nothing uses 800,000 to 999,999** |

## Log

**23 December, 11:00. Inventory.** No Stream K directory, run or result existed. The three checkpoints hash to the
digests on record: the main network `73007d74…`, Split512 at 6.6M `a9668d82…` and Split64 `9655030b…`. The Split64
path and digest come from panel A's own generation metadata (`arrivals-q4-d3-4000-from0.pkl`: `late` and
`late_sha256`), not from the directory's name: it is
`checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split64/latest.npz`, the 6.4M network. `dual.py` hashes to
the digest the chain benchmark recorded (`8126ebfd…`). P7 at 6.4M is `f8098772…`; it is not loaded by anything here.

**23 December, 11:30. Routing rule and player.** `policy.py` holds the rule (mass from the real board, the three
choices by mass, the main network before the first 16384 and Split512 after the first 32768). `player.py` plays a game
in legs with `dual.py`'s own search, returning to Python at each mass threshold and at the first 32768 to read the
generator's state. A first smoke run on panel A's first 40 arrivals matched the archive exactly for K0, K5 and the
sham (40 of 40 each: score, largest tile, last board).

**23 December, 12:00. Tests.** `test_policy.py` (18 tests, no checkpoints) and `test_replay.py` (12 tests on panel A's
first 32 arrivals with the real checkpoints) pass. The replay tests cover: K0 and K5 replay the archive; the sham
equals K0 and does take the switch; K1 equals K0 up to the entry and takes one turn; a game carried on from a saved
stop ends the same; workers, order and the shadow change nothing; the search equals a search with no table; whole
games from the deal replay the archive.

**One difference from the archive, by design.** The archive's games after the first 32768
(`post32-split512-beta0-boundary-d3-4000`) gave each first-32768 board a new random stream
(`default_rng([i, 32768])`). The runbook continues each game on its own saved stream, and so does the player. Checked
on seed 0: the reference search from the archive's stream gives 796,084, as archived; from the game's own stream it
gives 699,244, as the player does. So final scores here are not row for row the archive's; the player's search after
the 32768 is checked against the archive from the archive's streams, and against the reference search from its own.

**23 December, 12:00 to 15:20. Replays of history and the sham** (`queue.sh history`; 10 threads).

| Run | Arrivals | Make the 32768 | Score gained to there | Mean final score (capped) | Time | Decisions a second a thread | Peak memory |
|---|---|---|---|---|---|---|---|
| A, K0 to the 32768 | 3,585 | 2,313 (64.5%) | 76,855 | | 702 s | 928 | 1.6 GB |
| A, K0 to the end | 3,585 | 2,313 (64.5%) | 76,855 | 598,387 | 3,424 s | 748 | 1.6 GB |
| A, K5 to the 32768 | 3,585 | 2,245 (62.6%) | 75,425 | | 848 s | 760 | 1.6 GB |
| A, sham to the 32768 | 3,585 | 2,313 (64.5%) | 76,855 | | 551 s | 1,181 | 1.4 GB |
| B, K0 to the 32768 | 3,626 | 2,357 (65.0%) | 77,111 | | 491 s | 1,341 | 1.5 GB |
| B, K0 to the end | 3,626 | 2,357 (65.0%) | 77,111 | 596,500 | 2,484 s | 1,038 | 1.7 GB |
| B, sham to the 32768 | 3,626 | 2,357 (65.0%) | 77,111 | | 508 s | 1,294 | 1.7 GB |

Times exclude a spell asleep during the last run (the lid was shut; a game's clock does not run while the machine
sleeps). The spread in decisions a second is the machine's other load and heat, not the arm.

**23 December, 15:54. Parity** (`parity.py 300`, `logs/parity.log`): every check passes.

| Check | Result |
|---|---|
| A, K0 against the archived array: score, largest tile, last board | 4,000 of 4,000 the same |
| A, K5 against the archived array | 4,000 of 4,000 the same |
| B, K0 against the archived array | 4,000 of 4,000 the same |
| A, sham against K0: every stop, generator state and result | 4,000 of 4,000 the same |
| B, sham against K0 | 4,000 of 4,000 the same |
| B, K0 to the end against the reference's own games (`chain.py`): state at the first 32768 and the end | 4,000 of 4,000 the same |
| A, K0 after the 32768 from the archive's streams against the archive | 300 of 300 the same |

The sham took the switch in every game alive at the entry (A 3,258, B 3,279), about 225 decisions each, and handed
back in 2,959 and 3,008. The counts by mass equal the archive's and the runbook's:

| Through the first 32768 or the end before it | Arrivals | M ≥ 32,000 | M ≥ 32,256 | M ≥ 32,512 | M ≥ 32,768 | Tile made |
|---|---:|---:|---:|---:|---:|---:|
| A, K0 | 3,585 | 3,259 | 3,214 | 2,962 | 2,593 | 2,313 |
| A, K5 | 3,585 | 3,221 | 3,147 | 3,016 | 2,560 | 2,245 |
| B, K0 | 3,626 | 3,280 | 3,231 | 3,011 | 2,646 | 2,357 |

**23 December, 15:55. Plan frozen.** `plan.json` was written at `52663a7`, after the replays of history and before
any switching arm was run on a panel. It lists what had been seen by then: the archived counts above, Split512's
final scores on both panels, and a 200-game trial of the analysis script on K5 against K0. K1 had been played only by
the replay tests, on panel A's first 32 arrivals, read as pass or fail.

**23 December 15:55 to 24 December 01:35. K-A and K-B: K1 against K0** (`queue.sh primary`, with the shadow search).
The queue was stopped at the user's word at 17:34 with panel A's full run at 1,200 of 4,000 source games and resumed
at 00:12; the saved shards were reused. The machine also slept from about 16:20 to 17:34. From this resume the queue
holds the system awake on mains power (`caffeinate -is`).

| Run | Time | Decisions a second a thread | Peak memory |
|---|---|---|---|
| A, K1 to the 32768 | 520 s | 1,255 | 2.1 GB |
| A, K1 to the end | 1,365 s for the first 1,200 source games, 1,742 s for the other 2,800 | 853 | 1.6 GB |
| B, K1 to the 32768 | 558 s | 1,181 | 2.0 GB |
| B, K1 to the end | 2,506 s | 1,002 | 1.7 GB |

**K1 does not qualify on either panel.** Final scores are capped as the archive's. Differences are K1 minus K0 over
the panel's arrivals, with 95% intervals (`logs/analysis-A-K1.log`, `logs/analysis-B-K1.log`).

| Panel / arm | N | Live at M ≥ 32,512 | Hits | Δ hit pp [95% CI] | Δ score to stop ± se | Δ post score ± se | Final score | Δ final score [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A / K0 | 3,585 | 2,959 | 2,313 (64.5%) | reference | | | 598,387 | reference |
| A / K1 | 3,585 | 3,042 | 2,335 (65.1%) | +0.61 [-1.30, +2.53] | +437 ± 653 | +808 ± 2,986 | 599,633 | +1,246 [-5,731, +8,222] |
| B / K0 | 3,626 | 3,008 | 2,357 (65.0%) | reference | | | 596,500 | reference |
| B / K1 | 3,626 | 3,061 | 2,338 (64.5%) | -0.52 [-2.40, +1.35] | -345 ± 640 | -959 ± 2,912 | 595,196 | -1,304 [-8,112, +5,504] |

The rule asked for 72 more hits on A and 73 on B, or both final-score intervals above zero; K1 has +22 and -19, and
both intervals straddle zero. The turn does change the games (Split512 would have moved differently on 17% of
Split64's decisions, in all but a handful of games), and it moves where games end:

| Games crossing each mass | M ≥ 32,000 | M ≥ 32,256 | M ≥ 32,512 | M ≥ 32,768 | Tile made | End in [32,256, 32,512) |
|---|---:|---:|---:|---:|---:|---:|
| A, K0 | 3,259 | 3,214 | 2,962 | 2,593 | 2,313 | 252 |
| A, K1 | 3,259 | 3,176 | 3,049 | 2,623 | 2,335 | 127 |
| B, K0 | 3,280 | 3,231 | 3,011 | 2,646 | 2,357 | 220 |
| B, K1 | 3,280 | 3,210 | 3,064 | 2,627 | 2,338 | 146 |

K1 loses games before 32,256 (A -1.06 ± 0.26 points, B -0.58 ± 0.24), saves more than it loses by 32,512 (alive
there A +2.32 ± 0.55, B +1.46 ± 0.52), and Split512 then loses the extra games before the tile (alive at 32,768
A +0.61 ± 0.87, B -0.61 ± 0.83). Of the games alive at 32,512 under K1 only, Split512 finishes 74.1% on A and 69.0%
on B, against about 78% of its own.

Two rows of the frozen table apply: "K1 loses games before 32,256" (K2) and "K1 reaches 32,512 more often but loses
afterwards" (the crossed pilot, then K4 if indicated). In the table's order, K2 runs first, on panel A.

**24 December, 01:36 to 02:29. K-C: K2 on panel A** (Split64 only for 32,256 ≤ M < 32,512; with the shadow search).
To the 32768 in 519 s, to the end in 2,551 s, 990 decisions a second a thread, peak memory 1.7 GB.
`logs/analysis-A-K1-K2.log`.

| Panel / arm | N | Live at M ≥ 32,512 | Hits | Δ hit pp [95% CI] | Δ score to stop ± se | Δ post score ± se | Final score | Δ final score [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A / K0 | 3,585 | 2,959 | 2,313 (64.5%) | reference | | | 598,387 | reference |
| A / K1 | 3,585 | 3,042 | 2,335 (65.1%) | +0.61 [-1.30, +2.53] | +437 ± 653 | +808 ± 2,986 | 599,633 | +1,246 [-5,731, +8,222] |
| A / K2 | 3,585 | 3,049 | 2,301 (64.2%) | -0.33 [-2.11, +1.45] | -180 ± 604 | -2,922 ± 2,846 | 595,285 | -3,102 [-9,719, +3,514] |

| Games crossing each mass | M ≥ 32,000 | M ≥ 32,256 | M ≥ 32,512 | M ≥ 32,768 | Tile made | End in [32,256, 32,512) |
|---|---:|---:|---:|---:|---:|---:|
| A, K0 | 3,259 | 3,214 | 2,962 | 2,593 | 2,313 | 252 |
| A, K1 | 3,259 | 3,176 | 3,049 | 2,623 | 2,335 | 127 |
| A, K2 | 3,259 | 3,214 | 3,050 | 2,582 | 2,301 | 164 |

Delaying the switch does keep Split512's games to 32,256 (the same 3,214) and K2 still has 90 more alive at 32,512
(+2.51 ± 0.38 points), in half the decisions (113 a game against 226). Split512 then loses all of them and a few
more before the tile: alive at 32,768 -0.28 ± 0.78 points, 12 fewer hits. Of the 138 games alive at 32,512 under K2
only, Split512 finishes 63.0%. K2 does not qualify and is not promising, so it is not repeated on B. The early loss
was not what held K1 back; the games saved in the window are lost after the handback. That is the table's row
"reaches 32,512 more often but loses afterwards": the crossed pilot, on panel A, 500 arrivals drawn with
`default_rng(731)` before any pilot game was played (`data/pilot-A-seeds.json`).

**24 December, 02:30 to 03:43. K-D: the crossed pilot on panel A** (`crossed.py`; 500 arrivals, eight paths, each to
the 32768 and to the end; no shadow search). About 70 to 110 s a path to the 32768 and 320 to 630 s to the end; peak
memory 1.6 to 2.4 GB. `logs/pilot-A.log`, `data/pilot-A.json`. Checked: paths that share a prefix are the same game
to the fork, D555 is K0's games and D565 is K1's.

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

The finish on identical exit boards, Split64 minus Split512 from M ≥ 32,512 to the first 32768:

| Preparation | Window | Live exits | Split512 makes the 32768 | Split64 makes it | Δ pp [95% CI] | Δ score from the exit [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| Split512 | Split512 | 413 | 79.7% | 73.6% | -6.05 [-11.38, -0.73] | -28,515 [-48,304, -8,725] |
| Split512 | Split64 | 427 | 73.1% | 73.3% | +0.23 [-4.99, +5.45] | -1,467 [-21,227, +18,294] |
| Split64 | Split512 | 396 | 74.5% | 76.0% | +1.52 [-3.82, +6.85] | +14,778 [-6,403, +35,960] |
| Split64 | Split64 | 429 | 71.1% | 71.3% | +0.23 [-5.42, +5.89] | +6,365 [-14,605, +27,335] |

What the pilot says, with 500 games' precision (about ±5 points on a rate, ±19,000 on a score):

- **The window.** Split64 keeps more games alive to 32,512 after either preparation (+2.8 points after Split512's,
  +6.6 [+3.6, +9.6] after Split64's), as on the whole panel.
- **The finish.** On the boards Split64's window hands over, the two networks finish equally often (73.1% against
  73.3%), and both less often than Split512 finishes its own exits (79.7%). On Split512's own exits Split64 is the
  worse finisher by 6 points. So the handback is not too early: keeping Split64 to the tile (D566) makes 313 against
  K1's 312. The boards the window saves are harder to finish for either network.
- **The extra survivors.** Of the 37 games alive at 32,512 under Split64's window only, Split512 finishes 51% and
  Split64 68%; in the 390 alive under both, Split512 finishes 75.1% of Split64's exit boards against 79.7% of its
  own. On the whole panel that last gap is smaller (77.0% against 78.2% on A, 76.9% against 78.6% on B).
- **The preparation.** Split64 from the arrival to 32,000 costs Split512's path 6.8 points of conversion
  [-12.5, -1.1] and 27,900 points [-48,300, -7,500]: nothing supports an earlier switch (K3).
- **The exit boards look alike** on the descriptors: a 512 on nearly all, 1.1 to 1.4 empty cells, 3.2 legal moves,
  16384 to 2048 in order on an edge in 97%. The difference between them is not in these counts.

In this sample K1 is 3.4 points below K0 [-8.4, +1.6]; on the whole panel it is +0.61. The sample is for the
contrasts within it, not for K1 against K0.

K4 is not indicated by the pilot, but the finisher's interval on K1's exits (±5 points) cannot exclude the 2 to 3
points K4 would need. That one contrast is being expanded to the whole of panel A: path D566 to the 32768, on the
same 3,042 exit boards as K1.

**24 December, 03:44 to 03:53. The finish on K1's exits, all of panel A** (path D566 to the 32768; 485 s). D566 is
K1 with Split64 kept from M ≥ 32,512 to the tile, so its 3,042 live exits are K1's, board for board (checked).

| Finisher from M ≥ 32,512 | Makes the 32768 | Of the 3,042 live exits | Δ pp on those exits [95% CI] |
|---|---:|---:|---:|
| Split512 (K1) | 2,335 | 76.8% | reference |
| Split64 (D566) | 2,228 | 73.2% | -3.52 [-5.45, -1.58] |

Against K0 over all 3,585 arrivals D566 is -2.37 points [-4.36, -0.38]. A later handback is worse, so K4 is not
run. Of the 239 exits alive under K1 only, the two finish alike (74.1% and 73.6%); of the 2,803 alive under both
windows Split512 finishes 77.0% of Split64's boards and Split64 73.2%, against Split512's 78.2% of its own.

**24 December, 04:00. Closed.** No arm qualifies and no row of the frozen table points to another variant: K2
answered the early loss, the pilot and D566 the handback, and the pilot's preparation contrast speaks against K3.
No fresh screen and no confirmation. Pooled over both panels' 7,211 arrivals K1 minus K0 is -36 points
[-4,910, +4,837] and +0.04 points of conversion [-1.30, +1.38]. About 7 machine-hours in all. `REPORT.md` has the
tables; `MANIFEST.md` the inputs and commands.
