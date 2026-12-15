# Stream F: manifest

Branch `exp/stream-f-scratch-representations`, from `c46e37c` (Streams D and E). Laptop: Apple M4, 10 cores, 16 GB,
macOS 27.2, Python 3.11.13, numpy 2.4.3, numba 0.68.1. Started 15:40 on 14 December 2026.

## Commits

| Commit | Holds |
|---|---|
| `1729761` | The network changes (`lap_tables`, `global_features`), their tests, table selection, preflight, parity and smoke tests. Every training session of Stream F ran on this code or a later commit that leaves `deep_2048/` unchanged; each run's `manifest.json` records its own commit |
| The commit that adds this file | The training, evaluation and diagnostic scripts written while the control trained (`train.sh`, `phase1.sh`, `phase2.sh`, `evaluate.sh`, `monitor.py`, `diagnose.py`, `steps.py`, `curves.py`, `global_tables.py`, `throughput.py`, `common.py`), every log, the saved per-game and per-board results under `data/`, the four runs' own manifests and this report. It does not touch `deep_2048/` |

## Reference checkpoints (read only)

| File | sha256 | Role |
|---|---|---|
| `checkpoints/ntuple/small-three-nolate/latest.npz` | `73007d74400bb4cec3ea21eb7c201649fcd53f9751a2334d9f88072b5681739a` | Main network, 4.8M games |
| `checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/stall_6600000.npz` | `a9668d825c2f3b7d6c0f44a57ed6c8afe261014712da57b036a74ed26cda5118` | Split512 seed 42, 6.6M games: the reference's second network |
| `…/games_500000.npz` | `4e401469e46937559c4b512e5dda3bd5dbed307ba835a47cf543fe43807abb5b` | Historical Split512 at 500,000 games |
| `…/games_1000000.npz` | `bbda914240bcc43293e533d2844b2e3450a00011a32c82c6d394658ba670788f` | at 1M |
| `…/games_2000000.npz` | `81b590e93d7205ac34265c462894daccd163fae2b4e53296b3bd67bedd5f36d0` | at 2M |
| `…/stall_3300000.npz` | `7d173d6eb558cc22b9db6e36a34fcfbefea9d27103326ef7654d6df44eccc9ad` | at 3.3M |

Hashes taken at 15:51 on 14 December (`logs/preflight.log`) and again at the end (below). The historical run kept no
checkpoint at 100,000 or 300,000 games.

## Settings

The original run's, from session 0 of `experiments/methods-8x6-scratch-stall-small-three-split512/manifest.json`,
every one named in `arms.sh` (`RECIPE`) and checked key by key by `preflight.py`:

```
NTUPLE_LEARNING_RATE=0.02 NTUPLE_BOARD_SIZE=4 NTUPLE_NUM_TILE_LEVELS=16 NTUPLE_SEED=42 NTUPLE_NETWORK=8x6 NTUPLE_OPTIMIZER=tc
NTUPLE_TEMPORAL_COHERENCE=true NTUPLE_TC_DECAY=1.0 NTUPLE_LAMBDA=0.0 NTUPLE_LATE_START_FRACTION=0.2 NTUPLE_LATE_START_TILE=8192
NTUPLE_LATE_START_POOL=10000 NTUPLE_AFTERSTATE_POOL_FRACTION=0.0 NTUPLE_DOWNGRADE_TILE=16384 NTUPLE_DOWNGRADE_REPEAT=false
NTUPLE_DOWNGRADE_RULE=split512 NTUPLE_SMALL_TABLES=true NTUPLE_SMALL_OVERFLOW=0 NTUPLE_SMALL_OVERFLOW_RATE=1.0
NTUPLE_SMALL_LIMIT_TILE=128 NTUPLE_SMALL_CONTEXTS=1 NTUPLE_SMALL_NINTH=false
NTUPLE_SMALL_SHAPES=0-1-2-3-4-5-6-7-8@64,0-1-2-3-4-5-6-7-9@64,0-1-2-4-5-6-8-9-10@64 NTUPLE_SCALE_FEATURE=false NTUPLE_GOAL_VALUE=0.0
NTUPLE_GUIDE_DEPTH=0 NTUPLE_RANK_STEP=0.0 NTUPLE_EXPECTED_BACKUP_EMPTY=0 NTUPLE_THREADS=8 NTUPLE_THREADS_AFTER=10000
NTUPLE_LOG_EVERY=1000 NTUPLE_CHECKPOINT_EVERY=10000
```

- Left unset, so at the values that switch them off: `LEARNING_RATE_END`, `LAMBDA_END`, `START_POOL`, `AFTERSTATE_POOL`,
  `STAGE_TILE`, `STAGE_DOWNGRADE_TILE`, `GOAL_TILE` (all `None`); `UPDATE_ALL` (`False`) and `TARGET_SYNC_GAMES` (0),
  which the trainer gained after the original run. No setting is switched off by the string "0".
- Added by arm: partial `NTUPLE_LAP_TILE=16384 NTUPLE_LAP_TABLES=1,5`; full `NTUPLE_LAP_TILE=16384`; global
  `NTUPLE_GLOBAL_FEATURES=true`; control nothing.
- Every session: `uv run python -u scripts/train_ntuple.py --run RUN --games N [--resume checkpoints/ntuple/RUN/latest.npz]`,
  N rising by 100,000, the first with no `--resume`. Each session seeds the spawns with 42 + games played and starts its
  late-start pool empty, as the original run's sessions did.

## Commands

```
uv run python experiments/stream-f/select_tables.py                         # logs/select_tables.log
bash experiments/stream-f/preflight.sh                                      # logs/preflight.log
uv run python experiments/stream-f/parity.py                                # logs/parity.log
bash experiments/stream-f/smoke.sh                                          # logs/smoke.log
uv run pytest tests -q                                                      # 334 passed
bash experiments/stream-f/train.sh ARM STOP                                 # logs/train-ARM.log
bash experiments/stream-f/evaluate.sh ARM GAMES [KIND ...]                  # logs/eval-ARM.log
uv run python experiments/stream-f/diagnose.py NAME=CHECKPOINT ...          # logs/diagnose-*.log
uv run python experiments/stream-f/steps.py CHECKPOINT NAME                 # logs/steps.log
uv run python experiments/stream-f/curves.py                                # logs/curves.log
bash experiments/stream-f/phase1.sh ARM                                     # train to 500,000, evaluate at 100,000, 300,000, 500,000, steps, diagnose
bash experiments/stream-f/phase2.sh ARM 1000000                             # carry on to 1M and evaluate there
uv run python experiments/stream-f/monitor.py CHECKPOINT@noglobal NAME 4000 --against ...   # logs/ablation-global-500000.log
uv run python experiments/stream-f/global_tables.py CHECKPOINT NAME         # logs/global-tables.log
uv run python experiments/stream-f/throughput.py NAME=CHECKPOINT ...        # logs/throughput.log
```

## Seeds

| Seeds | Use |
|---|---|
| 42 + games played | The trainer's own seed, every arm and session |
| 600,000 to 603,999 | Greedy play of each checkpoint, alone and in the reference player (`monitor.py`); Stream E's range, so its files compare game for game |
| 610,000 to 610,199 | Greedy games for the board-level step sizes (`steps.py`) |
| 590,000 to 590,399 | The reference Split512's greedy games whose first-16384 and first-32768 boards `diagnose.py` reads (Stream E's) |
| 500,000 to 501,999 | Stream E's sample of the reference Split512's greedy games: the later-stage boards of `diagnose.py`, the errors of `select_tables.py` |
| 300,000 to 303,999 | The chain, chain512 and quarter-b benchmarks, screens only |
| 0 to 3,999 | The quarter and post-32768 benchmarks and whole games, screens only |

The final evaluation seeds 200,000 to 209,999 were not used, and no file made from them was read. No benchmark board
or outcome was used in training: every arm trains on its own games from the first board and on late starts made from
its own games.

## What was run, in order

| When (14 to 15 December) | Command | Result |
|---|---|---|
| 15:59 to 17:48 | `phase1.sh control` (the training started by `train.sh control 500000`, the evaluation by `phase1.sh control evaluate`) | Control to 500,000, evaluated with the historical 500,000 |
| 17:48 to 19:04 | `phase1.sh partial` | F1 to 500,000, evaluated, closed |
| 19:05 to 20:18 | `phase1.sh full` | F2 to 500,000, evaluated |
| 20:18 to 21:08 | `phase1.sh global` | F3 to 500,000, evaluated, closed; then the ablation and `global_tables.py` |
| 21:10 to 23:00 | `phase2.sh control 1000000` | Control to 1M, evaluated with the historical 1M |
| 23:00 to 00:31 | `phase2.sh full 1000000` | F2 to 1M, evaluated, closed; then `throughput.py` and `curves.py` |

One large trainer at a time. Nothing was stopped early. The control's first session was started from a shell that
lowers the priority of background jobs (nice 5); every later session ran at normal priority. Chrome's tab processes
were ended at about 18:15 on 14 December, with the user's permission, to relieve memory pressure.

## Checkpoints kept

Weights only, compressed, written by `train.sh` when a run passes a milestone; `checkpoints/` is not in git. Each run's
`latest.npz` (weights and coherence sums, resumable) is kept beside them: control 3.47 GB at 1M, partial 3.87 GB at
500,000, full 5.08 GB at 1M, global 3.47 GB at 500,000.

| File under `checkpoints/ntuple/` | Games | Transitions | Bytes | sha256 |
|---|---:|---:|---:|---|
| `stream-f-control-split512-seed42/games_100000.npz` | 100,000 | 473,971,037 | 141,037,512 | `9c600421c667ec02da53ee61852befca46f18ca30506a01ed6b210a633b46dbc` |
| `stream-f-control-split512-seed42/games_300000.npz` | 300,000 | 2,242,401,342 | 205,018,632 | `c48e5b1050c0ed851144a1536f26c926dc7b0e53173a4f6e5ddee0fe1c60f24e` |
| `stream-f-control-split512-seed42/games_500000.npz` | 500,000 | 4,443,240,964 | 240,602,296 | `833b5d146321571963af5f42799df0b19aad8e92ed0b47fa4a41dcfcbc9c84b6` |
| `stream-f-control-split512-seed42/games_1000000.npz` | 1,000,000 | 10,661,791,616 | 290,218,204 | `3bbf5374cb64513e81b559793e44632239963a45a5b81a2cf13a645c459f4297` |
| `stream-f-partial-lap-2x6-seed42/games_100000.npz` | 100,000 | 458,576,536 | 149,318,629 | `9b8936b89af69b92b66e77b322b32b01bcd8845a4894eef7d26b78743dfe33ba` |
| `stream-f-partial-lap-2x6-seed42/games_300000.npz` | 300,000 | 2,057,046,091 | 214,248,434 | `8dfd4df4bc85fce886c078dfd8982a3ae0f854c1a6d84f7a1933174f474d124f` |
| `stream-f-partial-lap-2x6-seed42/games_500000.npz` | 500,000 | 3,922,931,388 | 245,144,549 | `5177be02624df80ec1d909b8aaf9ea73027333a85e90750437b2f6f24925e4a6` |
| `stream-f-full-lap-seed42/games_100000.npz` | 100,000 | 430,817,183 | 161,822,946 | `4f69409850ec2aad338df4df90d135257b0fdb9d775a6159a1dd70434e5c0c1f` |
| `stream-f-full-lap-seed42/games_300000.npz` | 300,000 | 1,780,632,180 | 245,225,290 | `41ae233b8d12c751e55f57746f84356b5232adaeddbe636c05caca199d25bf5d` |
| `stream-f-full-lap-seed42/games_500000.npz` | 500,000 | 3,352,791,637 | 297,388,122 | `562b6febc2ffa8a1424ad9cb1be1359ae579fb1ba8730fc582ec08bb68f0c10d` |
| `stream-f-full-lap-seed42/games_1000000.npz` | 1,000,000 | 8,286,803,947 | 361,059,138 | `4410766525586fd753f63d31e3a2918ba163765ac69c9a2ea6eb3fc5d83c9fdb` |
| `stream-f-global-geometry-seed42/games_100000.npz` | 100,000 | 309,710,628 | 169,900,808 | `149de9d1ec3d3705f652be072ad85facde1bf8f080548befd711274307eb783d` |
| `stream-f-global-geometry-seed42/games_300000.npz` | 300,000 | 1,318,615,526 | 234,556,482 | `0837ec1e624087f4ce3b35c290c5de66559eb2c38732c1b05e3009be807e57f2` |
| `stream-f-global-geometry-seed42/games_500000.npz` | 500,000 | 2,307,469,512 | 262,699,957 | `b281ce1c43b839acbec81d0c1599829e687815ed742fbdecda0a31a28174f594` |

## At the end

- The six reference and historical checkpoints above hash the same at 00:35 on 15 December as at 15:51 on 14
  December. No existing checkpoint was written to; every Stream F run wrote only under its own new directories.
- No Stream F network was merged into, or loaded by, the reference player's configuration.
- No trainer or evaluation was left running.
- 43 GiB of disk free.
