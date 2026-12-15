# Stream G manifest

## Code

| What | Commit |
|---|---|
| Base (Stream B) | `7e8deda` |
| Stream B8 and C | `596f503` |
| Genuine quarter restarts in the trainer (`QUARTER_START_FRACTION`, `QUARTER_POOL`, `QUARTER_MIN_POOL`; `play_games_quarter`, `is_quarter_arrival`, `category_history.csv`, `quarter_pool_<games>.npz`) | `f4ec6d0` |
| Orchestration scripts as run (`g.sh` evaluations at 1M and 2M), report, logs | the commit that adds this file |

Every training session ran at `f4ec6d0` with a clean tree, except the control's first session (0 to 100,000). That
session ran from the uncommitted working tree that became `f4ec6d0`, on base `7e8deda` (`git_dirty: true` in its
manifest). The option was off in that session (`QUARTER_START_FRACTION=0`); see REPORT.md.

## Commands

    bash experiments/stream-g/train.sh ARM TARGET            # one arm to TARGET games, in 100,000-game sessions
    bash experiments/stream-g/g.sh FROM TARGET               # round robin over $ARMS, with eval.sh at 300k/500k/1M/2M
    bash experiments/stream-g/eval.sh TAG CHECKPOINT         # greedy alone, Main + arm, chain, chain512
    bash experiments/stream-g/eval-late.sh TAG CHECKPOINT    # q4, q4b, after the 32768
    uv run python experiments/stream-g/compare.py AGES...
    uv run python experiments/stream-g/compare_late.py AGES...
    uv run python experiments/stream-g/summary.py [--visitation N]

Invocations, in order: see REPORT.md, Reproduce. The 2M late benchmarks used a copy of `eval-late.sh` with
`taskset -c 0-7` in place of `8-15`.

## Settings

The settings are in `train.sh`, exported explicitly. The resolved settings of every session, including the command,
environment, commit, resumed checkpoint and its sha256, CPU seconds and peak memory, are in
`experiments/stream-g-split512-{control,late40,quarter20}-42/manifest.json`.

The arms share:
- `SEED=42`, `NETWORK=8x6`, `DOWNGRADE_TILE=16384` with `DOWNGRADE_RULE=split512` (no repeat);
- `OPTIMIZER=tc`, `TEMPORAL_COHERENCE=true`, `TC_DECAY=1.0`, `LAMBDA=0`;
- `SMALL_TABLES=true`, `SMALL_LIMIT_TILE=128`, `SMALL_SHAPES=0-1-2-3-4-5-6-7-8@64,0-1-2-3-4-5-6-7-9@64,0-1-2-4-5-6-8-9-10@64`;
- `LATE_START_TILE=8192`, `LATE_START_POOL=10000`;
- `THREADS=8` after 10,000 games;
- `LEARNING_RATE=0.02` (every session here is at or before 3.3M);
- a checkpoint every 10,000 games and a snapshot `games_<n>.npz` at every 100,000.

| Arm | `LATE_START_FRACTION` | `QUARTER_START_FRACTION` | `QUARTER_POOL` / `QUARTER_MIN_POOL` |
|---|---:|---:|---|
| control | 0.2 | 0.0 | |
| late40 | 0.4 | 0.0 | |
| quarter20 | 0.2 | 0.2 | 10,000 / 256 |

## Seeds

| Use | Seeds |
|---|---|
| Training | `NTUPLE_SEED=42` for every arm |
| Greedy whole games (alone and Main + arm) | 600,000 to 601,999 |
| chain, chain512 arrivals | source games 300,000 to 303,999 |
| Independent quarter (q4b) arrivals | source games 300,000 to 303,999 |
| Original quarter (q4) arrivals, and the 2,313 post-32768 boards | source games 0 to 3,999 |
| Final evaluation seeds 200,000 to 209,999 | **not used** |

## Inputs (sha256, first 16 hex)

| File | sha256 |
|---|---|
| Reference, split512 seed 42 at 6.6M: `checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/stall_6600000.npz` | `a9668d825c2f3b7d` |
| Main (composite, to the first 16384): `checkpoints/ntuple/small-three-nolate/latest.npz` | `73007d74400bb4ce` |
| `experiments/paired-games/games/arrivals-chain-split512-d3-4000-from300000.pkl` | `7d5da520907252e0` |
| `experiments/paired-games/games/arrivals-chain512-split512-d3-4000-from300000.pkl` | `bc31776e78b77696` |
| `experiments/paired-games/games/arrivals-q4-d3-4000-from0.pkl` | `3abca536c47ccf82` |
| `experiments/paired-games/games/arrivals-q4b-split512-d3-4000-from300000.pkl` | `1baca7e14911d159` |
| `experiments/paired-games/games/post32-q4-split512-beta0-boundary-to32-d3-4000.pkl` | `576f7e8a009c55e2` |

## Checkpoints (not in git)

These are local only, at `checkpoints/ntuple/stream-g-split512-{control,late40,quarter20}-42/games_<n>.npz`. They are
about 3.47 GB each: one every 100,000 games, plus `latest.npz`. The full sha256 of each checkpoint evaluated is in
`checkpoint-hashes.txt`:
- control: 100k, 200k, 300k, 400k, 500k, 800k, 900k, 1M, 1.7M, 2M;
- late40: 100k to 1M;
- quarter20: 100k, 300k, 500k, 1M, 2M.

Disk use: control 68 GB, late40 36 GB, quarter20 68 GB.

## Results

| File | Contents |
|---|---|
| `experiments/stream-g-split512-*-42/{manifest.json, training_history.csv, category_history.csv}` | Per-session settings and provenance; per-1,000-game training log; per-block games, moves, rewards and reach rates by start category |
| `experiments/stream-g-split512-quarter20-42/quarter_pool_<games>.npz` | The quarter pool at each session end: boards, donor game, age, reuse; `retired_reuse` of the boards evicted that session |
| `experiments/streamb/games/g-<arm>-<age>-{alone,main}-d1-2000-from600000.npz` | Greedy whole games |
| `experiments/paired-games/games/g-{chain,chain512}-<arm>-<age>-d3-4000-from300000*.npy` | chain and chain512 outcomes |
| `experiments/paired-games/games/g-q4-<tag>-d3-4000-from0.npy`, `g-q4b-<tag>-d3-4000-from300000.npy`, `post32-g-<tag>-d3-4000.npy` | Late benchmarks |
| `experiments/stream-g/logs/` | Training and evaluation logs; `compare-*.log`, `compare-late-*.log`, `compare-equal-transitions.log`, `learning-curves.log`, `summary-final.log`, `visitation-1M.log` |
