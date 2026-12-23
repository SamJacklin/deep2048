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
| Replays of history, sham | pending |
| Plan frozen (`plan.json`) | pending, before any switching arm is run on a panel |
| K-A: K1 against K0 on panel A | pending |
| K-B: K1 against K0 on panel B | pending |
| K-C, K-D | only as the K1 result indicates |
| Fresh screen, 2,000 whole-game pairs | only if a candidate advances |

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
