# Stream L: manifest

What Stream L reads, writes and reserves. The frozen plan is `plan.json`, written before any model was fitted to an
outcome and before any new game was played; later changes are dated entries in `PROGRESS.md`. Nothing here changes a
checkpoint, and the final evaluation seeds 200,000 to 209,999 are never read.

## Inputs (read only)

| Role | File | sha256 |
|---|---|---|
| Main: plays to the first 16384 | `checkpoints/ntuple/small-three-nolate/latest.npz` | `73007d74…5681739a` |
| Split512 at 6.6M: the incumbent late network | `checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/stall_6600000.npz` | `a9668d82…cda5118` |
| Split64 at 6.4M: the other expert of L1 and L2 | `checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split64/latest.npz` | `9655030b…f06c2955` |
| P7 at 6.4M: L3's frozen base, 265,256,590 late weights | `checkpoints/ntuple/stream-j-p7-r5-two-eights-128-seed42/games_6400000.npz` | `f8098772…a40c28d1f` |
| The search | `experiments/search/dual.py` through `experiments/audit/ref.py`, unchanged | `8126ebfd…feafc0e` |
| Stream K's paired games (commit `b6afeac`) | `experiments/stream-k/data/{A,B}-K{0,1}-full.pkl`, `A-K2-full.pkl`, `A-D566-to32.pkl`, `pilot-A-seeds.json` | in `dataset.py` and `plan.json` |
| The chain512 boards and their results | `experiments/paired-games/games/arrivals-chain512-split512-d3-4000-from300000.pkl`, `chain512-split512-beta0-boundary-to32-d3-4000-from300000.npy`, `experiments/stream-j/data/screen-chain512-p7-6400000.npy` | read by `evaluate.py` |

A Stream K file is loaded only if its sha256 is the one pinned in `dataset.py`. Checkpoints are hashed before they
are loaded and P7's arrays again after training.

## Seeds and random streams

| Use | Seeds or stream |
|---|---|
| L1 folds | sha256 of `stream-l/v1/outer/<canonical board>` and `…/inner/…`; no random numbers |
| L2 sample of roots | `default_rng([20261224, 20, panel index])` |
| L2 new futures | `default_rng([20261224, 21, panel index, source seed, future index])`, the same for every arm |
| L3 training games | 6,000,000 to 6,001,535; held-out training games 6,001,536 to 6,001,791 |
| L3 development | 6,010,000 on until 512 gate arrivals (at most 6,010,999); second block 6,020,000 to 6,020,639 |
| L3 training continuations | `default_rng([20261224, 30, source seed, replicate])` |
| L3-C sample of roots | `default_rng([20261224, 32])` |
| L3-C forced continuations | `default_rng([20261224, 31, source seed, root move, future])` |
| L4 whole-game screen, reserved | 6,500,000 to 6,501,999 |

Nothing in the repository uses 6,000,000 to 6,999,999. Stream K's ledger said 800,000 to 999,999 was free; in fact
`scripts/stage8.py` used 800,000 to 800,999 (its `dev` split) and names 801,000, 900,000 and 902,000 for others, so
Stream K's reserved block is not used here. Panels A (seeds 0 to 3,999) and B (300,000 to 303,999) are development
data: both have been looked at.

## Storage

Committed: code, the plan, the reports, the compact arrays and JSON under `data/` (decisions, outcomes, fold
assignments, predictions, aggregates, run summaries). Not committed: checkpoints, residual tables (`*.npy` under
`data/residuals/`, 32 MiB each), shards and large raw game files; their digests and the commands that regenerate
them are in `README.md` and the run summaries.
