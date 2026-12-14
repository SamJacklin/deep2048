# Stream E: manifest

Branch `exp/stream-de-learning-representation`. Laptop: Apple M4, 10 cores, 16 GB. All commands from the repository
root; logs under `experiments/stream-e/logs/`, datasets under `experiments/stream-e/data/`. Times are 14 December, GMT.

## Commits

| Commit | Holds |
|---|---|
| `bcc80ab` | The branch point: the Stream A follow-up |
| `c6dfc5e` | Stream D |
| `cea2cb6` | E1 to E3 (scripts, logs, datasets), the lap tables (`NTUPLE_LAP_TILE`) and their tests, the baseline screens |
| the commit after `cea2cb6` | E5 and E6 (monitors, screens, logs, the two runs' histories), the report and this manifest |

The measurements of E1 and E3 ran on the code of `c6dfc5e` (the network code unchanged from `bcc80ab`); parity, the
baselines and the training on the code of `cea2cb6`.

## Checkpoints

| Checkpoint | sha256 | Role |
|---|---|---|
| `checkpoints/ntuple/small-three-nolate/latest.npz` | `73007d74400bb4cec3ea21eb7c201649fcd53f9751a2334d9f88072b5681739a` | Main network (4.8M games), read only |
| `checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/stall_6600000.npz` | `a9668d825c2f3b7d6c0f44a57ed6c8afe261014712da57b036a74ed26cda5118` | Split512 seed 42, the reference player's second network, read only |
| `…/stall_3300000.npz` | `7d173d6eb558cc22b9db6e36a34fcfbefea9d27103326ef7654d6df44eccc9ad` | Start of both training arms, read only |
| `…/stall_4600000.npz` | `5cad7af07ba66112cf7ef5edacd58e7440ce433ab32f6a8059855bca89695e72` | Original lineage at +1.3M, screened as a baseline, read only |
| `checkpoints/ntuple/stream-e-lap-from3.3M/start.npz` | `530d0b4ff755ee693f5e53a2070217caaa45744a8a62585ec33882838f0706a8` | The 3.3M network with the second copy of the tuple tables, no coherence sums |
| `checkpoints/ntuple/stream-e-lap-from3.3M/games_3400000.npz` | `10eda1d949a09065306ea0750b2d5ef7bd94edeecaadafb55438fee9416c611d` | Lap arm at +100,000 games, weights only |
| `checkpoints/ntuple/stream-e-lap-from3.3M/games_3600000.npz` | `409efd7c213ebeb0eb7c2f90b8ce883a7a1e8ef1bd6a9ba11d846b9d4fbd979d` | Lap arm at +300,000, weights only |
| `checkpoints/ntuple/stream-e-lap-from3.3M/latest.npz` | `5c519ace838ac337c221776207e99ed6bca7b81014bf58804e760a7c0d60db17` | Lap arm at +300,000 with its coherence sums (5.08 GB) |
| `checkpoints/ntuple/stream-e-control-from3.3M/games_3400000.npz` | `c1d63ee3259e6ac6e053f85da0c0191b6c70285c5b1c14da38c47e1dd29e1238` | Control at +100,000, weights only |
| `checkpoints/ntuple/stream-e-control-from3.3M/latest.npz` | `fd646491da6977fb5a51291eaa59f6f6d30b6354a701e8e808b868edc378d2a8` | Control at +100,000 with its sums (3.47 GB) |

No reference checkpoint was written to. The new checkpoints are in directories of their own and are not in git
(`checkpoints/` is not tracked).

## Seeds

| Seeds | Used for |
|---|---|
| 500,000 to 501,999 | E1: Split512's own greedy games (`e1.py split512`) |
| 520,000 to 520,999 | E1.3: the main network's own greedy games (`e1.py main`) |
| 540,000 with (board, repetition) | E1.2: streams of the exact pairs' continuations (`e1_alias.py`) |
| 560,000 with (board, repetition) | E1.2: streams of the ranking test's continuations (`e1_rank.py`) |
| 580,000 with (board, repetition) | E1.2: streams of the depth-3 continuations (`e1_d3.py`) |
| 590,000 to 590,399 | E2, E5: boards where a greedy game makes its first 16384 and 32768 (`parity.py`, `e5_boundary.py`) |
| 600,000 to 603,999 | E5: greedy play of each checkpoint, alone and in the reference player (`monitor.py`) |
| 400,000 on | Stream D's roots, reused for the reference player's own boards (`parity.py`, `e1_d3.py`) |
| 300,000 to 303,999 | The chain and chain512 benchmarks (follow-up of Stream A), screens only |
| 0 to 3,999 | The quarter and post-32768 benchmarks and whole games (E6), screens only |
| 42 + games played | The trainer's own seed (`NTUPLE_SEED` default), both arms |

The final evaluation seeds 200,000 to 209,999 were not used, and no file made from them was read. No benchmark board
or outcome was used for training or for fitting the features: E3's regressions use the games of seeds 500,000 on.

## Datasets

| File | sha256 | Holds |
|---|---|---|
| `data/e1-split512.npz` | `85f6d12519a787a44e9a6c55b8064bb85a6e5aff43ecd5991444acd211f1d89e` | 300 sampled moves a game of the 2,000 games: board, afterstate, value, rewards afterwards, TD error, game, move, cell, lap; each game's score and where its laps end |
| `data/e1-main.npz` | `b1f56c5afa2bd2618b2bed3637c458531ffcc5e709cccbbb9e7c54e11694d5bf` | The same for the main network's 1,000 games |
| `data/e1-split512-bias.npz` (not in git, 56 MB) | `04edf84cd58d1b92badd728e22ba9672cecd07cb457b3e2ecf0c8a827417f8ef` | Each lap's error sums and visits, by half, on the 998,040 weights two laps visit 20 times or more; `e1.py` rewrites it |
| `data/e1-main-bias.npz` (not in git, 34 MB) | `76a9d45d2c02b00f5808ddb8e288fc318e170a5d8a689301649f89a6c79be130` | The same for the main network |
| `data/e1-alias.npz` | `83b4449bdcb128288241bc4169380108957eb54e26f92feed1bac7f018ae6a41` | The 6,000 pairs and every continuation's outcome |
| `data/e1-rank.npz` | `dfb6c1a8a551186e900555604116198e47ef39bc1908acbc509376dbfa0b0e1d` | The 7,211 roots, both moves, every continuation's outcome, the pull |
| `data/e1-d3.npz` | `a35573d383294681b7dc54081ebafd874517bf5fcb7a087675dd477c01c52b09` | The 600 depth-3 roots, both moves, every continuation's outcome |
| `data/monitor-NAME.npz` | | Each monitored checkpoint's greedy scores by seed, alone and in the reference player |
| `data/screen-KIND-NAME.npy` | | Each screened checkpoint's (score, largest tile) by benchmark board |

## Commands, in the order run

```
uv run python experiments/stream-e/e1.py split512 2000                  # logs/e1-split512.log   11:03, about 2 min
uv run python experiments/stream-e/e1.py main 1000                      # logs/e1-main.log       11:05, about 1 min
uv run python experiments/stream-e/e1_rank.py 2000 16                   # logs/e1_rank.log       11:06, 752 s of play
uv run python experiments/stream-e/e1_alias.py 1500 8                   # logs/e1_alias.log      11:19, 305 s of play
uv run python experiments/stream-e/geometry.py                          # the symmetry check
uv run python experiments/stream-e/e3.py                                # logs/e3.log            11:25, 19 s
uv run python experiments/stream-e/parity.py                            # logs/parity.log        11:26, 44 s
uv run python experiments/stream-e/e1_d3.py 300 8                       # logs/e1_d3.log         11:27, 489 s of play
uv run pytest tests/test_lap_table.py tests/test_ntuple_network.py tests/test_split_downgrade.py tests/test_stage_downgrade.py tests/test_ntuple_stages.py
uv run python experiments/stream-e/monitor.py CHECKPOINT NAME 1000 [--against NAME ...]      # logs/baselines.log, 11:36
uv run python experiments/stream-e/screen.py CHECKPOINT NAME [chain chain512] [--against NAME ...]
bash experiments/stream-e/train.sh 3400000 >> experiments/stream-e/logs/train.log 2>&1       # both arms, 11:42 to 12:27
uv run python experiments/stream-e/e5_boundary.py NAME=CHECKPOINT ...                         # logs/e5_boundary-*.log
bash experiments/stream-e/train.sh 3600000 lap >> experiments/stream-e/logs/train.log 2>&1   # the lap arm alone, from 12:28
uv run python experiments/stream-e/monitor.py CHECKPOINT NAME 4000 [--against NAME ...]      # logs/baselines-4000.log, 12:30
uv run python experiments/stream-e/steps.py checkpoints/ntuple/stream-e-control-from3.3M/latest.npz checkpoints/ntuple/stream-e-lap-from3.3M/latest.npz   # logs/steps.log
uv run python experiments/stream-e/screen.py checkpoints/ntuple/stream-e-lap-from3.3M/games_3400000.npz lap-3400000 quarter post32       # logs/e6.log, 13:13
uv run python experiments/stream-e/screen.py checkpoints/ntuple/stream-e-control-from3.3M/games_3400000.npz control-3400000 quarter --against lap-3400000
uv run python experiments/stream-e/screen.py checkpoints/ntuple/stream-e-lap-from3.3M/games_3400000.npz lap-3400000 whole --games 300
uv run python experiments/stream-e/screen.py checkpoints/ntuple/stream-e-control-from3.3M/games_3400000.npz control-3400000 whole --games 300 --against lap-3400000
```

`train.sh` holds the trainer's exact settings: `NTUPLE_NETWORK=8x6 NTUPLE_LEARNING_RATE=0.02 NTUPLE_OPTIMIZER=tc
NTUPLE_TEMPORAL_COHERENCE=true NTUPLE_DOWNGRADE_TILE=16384 NTUPLE_DOWNGRADE_RULE=split512 NTUPLE_SMALL_TABLES=true
NTUPLE_SMALL_SHAPES='0-1-2-3-4-5-6-7-8@64,0-1-2-3-4-5-6-7-9@64,0-1-2-4-5-6-8-9-10@64' NTUPLE_LATE_START_FRACTION=0.2
NTUPLE_LATE_START_TILE=8192 NTUPLE_THREADS=8 NTUPLE_CHECKPOINT_EVERY=100000 NTUPLE_LOG_EVERY=1000`, the original run's
second phase, with `NTUPLE_LAP_TILE=16384` for the lap arm. Each run's own manifest and history are in
`experiments/stream-e-lap-from3.3M/` and `experiments/stream-e-control-from3.3M/`.

## Compute

| | Amount |
|---|---|
| Stream E wall-clock | 3 h 15 min of the 12 hours (10:52 to 14:07); Streams D and E together 3 h 30 min of the 16 (from 10:38) |
| Experimental training (none adopted) | 400,000 games: lap arm 300,000 (953 s and 2,410 s, 6.5 CPU-hours), control 100,000 (1,319 s, 2.8 CPU-hours) |
| Simulation, E1 | 3,000 greedy whole games (46.5M moves); 96,000 and 230,752 greedy continuations (698M and 1,629M moves); 9,600 depth-3 continuations (489 s) |
| Simulation, E2, E5 and E6 | Greedy: 4,000 games alone and 4,000 in the reference player for each of six checkpoints, 1,000 of each for three. Depth 3: chain and chain512 for five checkpoints, quarter for two, post-32768 for one, 300 whole games for two |
| Adopted ancestry | Unchanged: 11.4M games. Nothing from Stream D or E is adopted |
| Peak resident memory | Trainer 5.36 GB (lap arm), 4.29 GB (control); `e1.py` holds three visit counts of 288.8M weights (3.5 GB) beside the weights |
| Disk | 73 GiB free at 11:42, 59 GiB at 13:20 and at the end; the two runs' checkpoints take 14.8 GB |

## Limits

- One training run, one seed, one rate and one way of starting the second copy (an exact copy, sums at zero).
- The control ran to +100,000 games only; past that the original lineage's history stands in for it.
- E1's rankings and E3 are on the training policy's boards (greedy Split512 alone) except where the deployed policy is
  named; the depth-3 subset is 600 boards from 53 games.
- Chain, chain512 and quarter-b share source games (seeds 300,000 on); chain and chain512 were used as one screen.
- The whole-game depth-3 screens are 300 games each: enough to see a collapse, not to rank healthy candidates.
