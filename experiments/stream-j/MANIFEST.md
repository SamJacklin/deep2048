# Stream J: manifest

What was run, with what, and where its outputs are. Results are in `REPORT.md`; the running log is `PROGRESS.md`.

## Branch and code

| Item | Value |
|---|---|
| Branch | `exp/stream-j-tuple-optimisation`, made from `exp/stream-f-scratch-representations` at `0192344` |
| Trainer change | `1e61cc7`: `NTUPLE_SMALL_STRIPS` (`both`, `top`, `middle`, `none`) chooses which of the two default eight-cell tables a network has. Existing checkpoints load and save unchanged |
| Tests | `tests/test_small_strips.py` (12 tests); whole suite 346 passed (`logs/tests.log`) |
| Machine | MacBook, Apple M4, 10 cores (4 performance, 6 efficiency), 16 GB; Python 3.11.13, numpy 2.4.3, numba 0.68.1 |
| Budget | 24 hours from 15:54 GMT on 15 December 2026 |

## Reference checkpoints (read only, never written)

| Role | Path | Games | sha256 |
|---|---|---:|---|
| Main network | `checkpoints/ntuple/small-three-nolate/latest.npz` | 4.8M | `73007d74400bb4cec3ea21eb7c201649fcd53f9751a2334d9f88072b5681739a` |
| Mature Split512 | `checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/stall_6600000.npz` | 6.6M | `a9668d825c2f3b7d6c0f44a57ed6c8afe261014712da57b036a74ed26cda5118` |
| Control (R0, F5) | `checkpoints/ntuple/stream-f-control-split512-seed42/games_{100000,300000,500000,1000000}.npz` | to 1M | Stream F's manifest |

The reference player is the main network to the first 16384 and the second network after it, `BOUNDARY=1`, `BETA=0`, full-width fixed depth 3 (`experiments/audit/player.py`).

## Seeds

| Use | Seeds |
|---|---|
| Training, every arm | `NTUPLE_SEED=42`; each 100,000-game session seeds the spawns with 42 + games played and starts its late-start pool empty (the original run's convention) |
| Greedy evaluation of a milestone (`monitor.py`) | 600,000 to 603,999, the same for every arm and for Stream F's control |
| Chain and chain512 conversion (`screen.py`) | the audit's benchmark boards, from source games of seeds 300,000 on |
| J1 decision boards (`j1_data.py`) | 700,000 on for new games; Stream E's saved sample (500,000 on) for the mature Split512 alone |
| J1 learning-dynamics play (`j1_learning.py`) | 730,000 on |
| Final evaluation seeds 200,000 to 209,999 | never used, nor any position derived from them |

Selection and confirmation halves of the J1 boards are split by source game: even seeds select, odd seeds confirm.

## Training recipe

Every arm trains from zero with the original Split512 run's settings (`arms.sh`, `RECIPE`), which `preflight.py` compares key by key with session 0 of `experiments/methods-8x6-scratch-stall-small-three-split512/manifest.json`; only the small-tile tables' own settings differ (`logs/preflight.log`).

| Setting | Value |
|---|---|
| Network | 8x6: eight six-cell tables on Split512's board (`DOWNGRADE_TILE=16384`, `DOWNGRADE_RULE=split512`, `DOWNGRADE_REPEAT=false`) |
| Learning | afterstate TD(0), temporal coherence (`OPTIMIZER=tc`, `TC_DECAY=1.0`), rate 0.02, `LAMBDA=0`, zero initial weights |
| Training distribution | `LATE_START_FRACTION=0.2`, `LATE_START_TILE=8192`, `LATE_START_POOL=10000` |
| Threads | 8 from 10,000 games (`THREADS=8`, `THREADS_AFTER=10000`) |
| Sessions | 100,000 games each, resumed from the last |
| Not used | optimistic initialisation, solvers, tablebases, search-guided training, global features, branching, stage separation |

## Arms

Cells are numbered 4 x row + column. Six-cell tables read every tile; `@64` and `@128` are the largest tile a small-tile table reads.

| Arm | Run | Small-tile tables | Weights | Settings added to the recipe |
|---|---|---|---:|---|
| R0 / F5 | `stream-f-control-split512-seed42` | E8-A, E8-B, N9-A, N9-B, N9-C | 288,832,981 | none (Stream F trained it) |
| R1 | `stream-j-r1-two-nines-seed42` | E8-A, E8-B, N9-A, N9-B | 248,479,374 | `NTUPLE_SMALL_SHAPES=0-1-2-3-4-5-6-7-8@64,0-1-2-3-4-5-6-7-9@64` |
| R2 | `stream-j-r2-no-outer-eight-seed42` | E8-B, three nines | 272,055,765 | `NTUPLE_SMALL_STRIPS=middle` |
| R3 | `stream-j-r3-no-central-eight-seed42` | E8-A, three nines | 272,055,765 | `NTUPLE_SMALL_STRIPS=top` |
| R4 | `stream-j-r4-no-eights-seed42` | three nines | 255,278,549 | `NTUPLE_SMALL_STRIPS=none` |
| R5 | `stream-j-r5-outer-eight-two-nines-seed42` | E8-A, N9-A, N9-B | 231,702,158 | `NTUPLE_SMALL_STRIPS=top NTUPLE_SMALL_SHAPES=0-1-2-3-4-5-6-7-8@64,0-1-2-3-4-5-6-7-9@64` |
| F1 | `stream-j-f1-a8-64-seed42` | R1's + 0-1-2-4-5-6-9-10@64 | 254,244,175 | R1's shapes and the added one |
| F2 | `stream-j-f2-b8-64-seed42` | R1's + 0-1-5-6-7-9-10-11@64 | 254,244,175 | as F1 |
| F3 | `stream-j-f3-a8-128-seed42` | R1's + 0-1-2-4-5-6-9-10@128 | 265,256,590 | as F1 |
| F4 | `stream-j-f4-b8-128-seed42` | R1's + 0-1-5-6-7-9-10-11@128 | 265,256,590 | as F1 |
| F6 | `stream-j-f6-b9-64-seed42` | R1's + 0-1-2-5-6-7-9-10-11@64 | 288,832,981 | as F1 |
| F7 | `stream-j-f7-a9-128-seed42` | R1's + 0-1-2-4-5-6-8-9-10@128 | 382,697,102 | as F1 |
| F8 | `stream-j-f8-b9-128-seed42` | R1's + 0-1-2-5-6-7-9-10-11@128 | 382,697,102 | as F1 |
| P1 | `stream-j-p1-two-eights-128-seed42` | R1's + 0-1-2-4-5-6-9-10@128 + 0-1-5-6-7-9-10-11@128 | 282,033,806 | `NTUPLE_SMALL_SHAPES=$BACKGROUND,$A8@128,$B8@128` |
| P3 | `stream-j-p3-compact-a8-128-seed42` | outer eight, N9-A, N9-B + 0-1-2-4-5-6-9-10@128 | 248,479,374 | `NTUPLE_SMALL_STRIPS=top NTUPLE_SMALL_SHAPES=$BACKGROUND,$A8@128` |
| P7 | `stream-j-p7-r5-two-eights-128-seed42` | E8-A, N9-A, N9-B + 0-1-2-4-5-6-9-10@128 + 0-1-5-6-7-9-10-11@128 | 265,256,590 | `NTUPLE_SMALL_STRIPS=top NTUPLE_SMALL_SHAPES=$BACKGROUND,$A8@128,$B8@128` |
| P8 | `stream-j-p8-r5-three-eights-128-seed42` | P7's + 0-1-2-3-4-5-8-9@128 | 282,033,806 | `NTUPLE_SMALL_STRIPS=top NTUPLE_SMALL_SHAPES=$BACKGROUND,$A8@128,$B8@128,0-1-2-3-4-5-8-9@128` |

Table names: E8-A 0-1-2-3-4-5-6-7, E8-B 4-5-6-7-8-9-10-11 (both to 128); N9-A 0-1-2-3-4-5-6-7-8, N9-B 0-1-2-3-4-5-6-7-9, N9-C 0-1-2-4-5-6-8-9-10 (all to 64). The choices of the removed nine and of geometries A and B are in `choices.sh`, written by `j5_select.py` before any arm they affect trained (`logs/j5-select.log`).

## Commands

All from the repository root.

| Step | Command | Output |
|---|---|---|
| Tests | `uv run pytest` | `logs/tests.log` |
| Preflight | `bash experiments/stream-j/preflight.sh ARM ...` | `logs/preflight.log` |
| Smoke run (2,000 games, save, resume to 3,000) | `bash experiments/stream-j/smoke.sh ARM ...` | `logs/smoke.log` |
| Train and evaluate one arm | `bash experiments/stream-j/phase1.sh ARM STOP` | `logs/train-ARM.log`, `logs/eval-ARM.log`, `logs/learning-ARM-STOP.log` |
| Queue of arms, one at a time | `bash experiments/stream-j/queue.sh` reading `queue.txt` | `logs/queue.log` |
| Carry an arm on | `bash experiments/stream-j/phase1.sh ARM NEW_STOP` (resumes `latest.npz`) | the same logs |
| J1 patterns, boards, tables, redundancy, depth 3, report | `j1_patterns.py`, `j1_data.py`, `j1_tables.py`, `j1_redundancy.py`, `j1_depth3.py`, `j1_report.py`, `j1_reading.py` | `logs/j1-*.log`, `data/j1-*` |
| J1 learning dynamics | `j1_learning.py CHECKPOINT NAME [GAMES or tables]` | `logs/j1-learning-*.log`, `data/j1-learning-*.json` |
| J2 shapes, coverage, rankings, collections | `j2_shapes.py`, `j2_coverage.py`, `j2_report.py`, `j2_collections.py` | `logs/j2-*.log`, `data/j2-*` |
| Geometry choice | `j5_select.py` | `logs/j5-select.log`, `choices.sh` |
| P8's third eight | `uv run python experiments/stream-j/p8_select.py` | `logs/p8-select.log`, `data/p8-select.json` |
| Inference speed | `bash experiments/stream-j/throughput.sh` | `logs/throughput.log` |
| Whole games at depth 3 in the reference player (seeds 0 on) | `uv run python experiments/stream-j/screen.py CHECKPOINT NAME whole --games 700 [--against NAME]` | `logs/whole-1000000.log`, `data/screen-whole-NAME.npy` |
| Search uplift on identical seeds: greedy whole games on the seeds a depth-3 whole run played | `uv run python experiments/stream-j/uplift.py CHECKPOINT NAME GAMES [--against NAME ...]` | `logs/uplift.log`, `data/greedy-whole-NAME.npy` |
| P7's maturity runs: the original Split512 run at 2M and 3.3M, then at its phase ends and would-have points (4.6M, 5.2M, 5.6M, 6.1M, 6.6M); P7 to 2M, to 3.3M, then through the later phases by the original's stall rule (stalls at 4.4M and 5.4M, the end at 6.4M); whole games at depth 3; uplift | `caffeinate -i bash experiments/stream-j/maturity.sh` (2M), `maturity33.sh` (3.3M), `maturity_stall.sh` (the later phases by the original's stall rule, `stall.py`; phase starts in `data/p7-phase-starts.txt`; `maturity66.sh`, fixed ages, was stopped before training), `>> logs/queue.log` | `logs/eval-historical.log`, `logs/eval-p7.log`, `logs/stalls-p7.log`, `logs/learning-p7-G.log`, `logs/whole-2000000.log`, `logs/whole-3300000.log`, `logs/whole-6600000.log` (P7's end, 6.4M, 2,000 games), `logs/uplift.log` |
| Results, contrasts, curves | `uv run python experiments/stream-j/results.py figures` | `logs/results.log`, `data/results.csv`, `data/contrasts.csv`, `data/results.json`, `figures/` |
| Diagnostics figures | `uv run python experiments/stream-j/figures.py` | `figures/` |

## Checkpoints

Not in git. Each run's folder under `checkpoints/ntuple/` holds `games_N.npz` at each milestone (weights only, compressed) and `latest.npz` (weights and coherence sums, resumable; saved again compressed when a phase ends, every array checked equal). The run's own manifest, with every session's settings, times, memory and the hash of what it resumed from, is `experiments/RUN/manifest.json`.

<!-- checkpoints -->
| Arm | Games | Transitions | File | Holds | Weights not zero | Size | sha256 when written |
|---|---:|---:|---|---|---:|---:|---|
| F1 | 100,000 | 483,003,184 | `checkpoints/ntuple/stream-j-f1-a8-64-seed42/games_100000.npz` | weights | 29,760,418 | 0.14 GB | `f76a9b269e659165164a10685918589961cac3c48e7dcd74f07612b2163b20aa` |
| F1 | 300,000 | 2,230,464,494 | `checkpoints/ntuple/stream-j-f1-a8-64-seed42/games_300000.npz` | weights | 43,929,287 | 0.20 GB | `a24b9c760076b7a31f8abe89881cf6556552abe72ef2beb9f0ad6e7311a8b125` |
| F1 | 500,000 | 4,403,594,624 | `checkpoints/ntuple/stream-j-f1-a8-64-seed42/games_500000.npz` | weights | 53,231,244 | 0.24 GB | `9fd32f6b1a71ad405cd51de60ed8c802846b1088572d4a23dc073444922e164d` |
| F1 | 500,000 |  | `checkpoints/ntuple/stream-j-f1-a8-64-seed42/latest.npz` | weights and coherence sums, resumable |  | 0.70 GB | `4014b99c91a081e7c04c7d00451479c18644fd79f34a107e0e7493ce8c7dc2d9` |
| F2 | 100,000 | 469,875,371 | `checkpoints/ntuple/stream-j-f2-b8-64-seed42/games_100000.npz` | weights | 29,010,483 | 0.13 GB | `6bd388e6a8a72f1f310004e1c8dcee2a8242442c4738bc6a7b92e8d1d1d45011` |
| F2 | 300,000 | 2,154,737,893 | `checkpoints/ntuple/stream-j-f2-b8-64-seed42/games_300000.npz` | weights | 43,657,766 | 0.20 GB | `390bd48b6171011c6ac7fe278bb0c21e48446d848a7c16d758c98fb43e72a3a7` |
| F2 | 500,000 | 4,309,793,831 | `checkpoints/ntuple/stream-j-f2-b8-64-seed42/games_500000.npz` | weights | 52,681,488 | 0.23 GB | `e0a64c7feccd7f8b34da85b90a694a5781286d87d2994cb05123dd5cf741d7e3` |
| F2 | 500,000 |  | `checkpoints/ntuple/stream-j-f2-b8-64-seed42/latest.npz` | weights and coherence sums, resumable |  | 0.69 GB | `5a1a2b0e2c5dcc112a174671de30429b565c18c7026ee2644f466e14322c3ec7` |
| F3 | 100,000 | 474,897,245 | `checkpoints/ntuple/stream-j-f3-a8-128-seed42/games_100000.npz` | weights | 30,188,797 | 0.14 GB | `e4c149e6812eee3f03aa4bbb46389028fd656f376c7a0af769bce035abf0a747` |
| F3 | 300,000 | 2,243,246,038 | `checkpoints/ntuple/stream-j-f3-a8-128-seed42/games_300000.npz` | weights | 45,603,535 | 0.20 GB | `b31a24c273674b7bf20b8543ef57696b11d826bdca9ddd6d65caf36efd345348` |
| F3 | 500,000 | 4,448,494,829 | `checkpoints/ntuple/stream-j-f3-a8-128-seed42/games_500000.npz` | weights | 54,267,502 | 0.24 GB | `ad2e602affc3ed318c690a7426af69bc799ce5372cd8b82ecee29b92b8e73acb` |
| F3 | 1,000,000 | 10,671,805,001 | `checkpoints/ntuple/stream-j-f3-a8-128-seed42/games_1000000.npz` | weights | 66,435,225 | 0.29 GB | `cf925626da0ae79a43ca028e870b273a94eefdf1ba98a011bbce25937e7f5f70` |
| F3 | 1,000,000 |  | `checkpoints/ntuple/stream-j-f3-a8-128-seed42/latest.npz` | weights and coherence sums, resumable |  | 0.86 GB | `40ebec78dbc634f2343f995d980a38cd8e7c54db7dbdeda88bfa2d5eb1742c60` |
| F4 | 100,000 | 475,849,275 | `checkpoints/ntuple/stream-j-f4-b8-128-seed42/games_100000.npz` | weights | 29,508,968 | 0.14 GB | `5fb1767d1b957eccc7fccc2b341cd032daccb468fb95946553a03f976077865e` |
| F4 | 300,000 | 2,229,563,623 | `checkpoints/ntuple/stream-j-f4-b8-128-seed42/games_300000.npz` | weights | 43,963,316 | 0.20 GB | `9bbff8acc2f96f4f5b8795d51be2d9cfe4601cf9c9de533a32ee551eb5d4cc41` |
| F4 | 500,000 | 4,438,374,067 | `checkpoints/ntuple/stream-j-f4-b8-128-seed42/games_500000.npz` | weights | 53,348,495 | 0.24 GB | `1f416ac31c70281b402cf453faf1f0b2e7de959982e72997ab3b88a99f532242` |
| F4 | 500,000 |  | `checkpoints/ntuple/stream-j-f4-b8-128-seed42/latest.npz` | weights and coherence sums, resumable |  | 0.71 GB | `dbdb5f546215b1de86714fffbb33a1da1d4861f383c727b62ef2394a848026e0` |
| F6 | 100,000 | 469,257,077 | `checkpoints/ntuple/stream-j-f6-b9-64-seed42/games_100000.npz` | weights | 30,086,228 | 0.14 GB | `55025e25fd87840732d62fcb6d5e1d6fc2c9f61202282bf30be9bb89a135811a` |
| F6 | 300,000 | 2,222,470,468 | `checkpoints/ntuple/stream-j-f6-b9-64-seed42/games_300000.npz` | weights | 45,280,573 | 0.20 GB | `af056a122eb517dd6279927f1a561665e64d2b5273fbf9f60ce8117ab617a476` |
| F6 | 500,000 | 4,432,383,603 | `checkpoints/ntuple/stream-j-f6-b9-64-seed42/games_500000.npz` | weights | 54,172,418 | 0.24 GB | `6b1f4e11fea8067ec39dfaff1606dba5a3b227be9a1c0622370f4e00415c1b72` |
| F6 | 500,000 |  | `checkpoints/ntuple/stream-j-f6-b9-64-seed42/latest.npz` | weights and coherence sums, resumable |  | 0.72 GB | `8f0bbf9fd3a9c9ff0cbbc36a51c5b597387b5031b01ad68c509522f6e1af0a37` |
| F7 | 100,000 | 486,449,693 | `checkpoints/ntuple/stream-j-f7-a9-128-seed42/games_100000.npz` | weights | 31,312,707 | 0.15 GB | `d2669f7f944b6fda6417786ce3cb4cde59af0ef36510d70ed250de53e6c3eb1b` |
| F7 | 300,000 | 2,240,533,561 | `checkpoints/ntuple/stream-j-f7-a9-128-seed42/games_300000.npz` | weights | 47,396,943 | 0.22 GB | `b429b260e377c186b9c9ef7fa86cdeb23dfc10c68646e1443ba3edd0f0858761` |
| F7 | 500,000 | 4,437,721,541 | `checkpoints/ntuple/stream-j-f7-a9-128-seed42/games_500000.npz` | weights | 56,742,806 | 0.25 GB | `a4262497f803f427227b7563895bddac14c1d1421359932c0884965df42ddc1e` |
| F7 | 500,000 |  | `checkpoints/ntuple/stream-j-f7-a9-128-seed42/latest.npz` | weights and coherence sums, resumable |  | 0.76 GB | `e56d00e5dea7dd927d9262ac7346236f75228e9e1830a46a8ab86829df6a6d83` |
| F8 | 100,000 | 473,065,710 | `checkpoints/ntuple/stream-j-f8-b9-128-seed42/games_100000.npz` | weights | 30,705,558 | 0.14 GB | `aea9fa8acc94c9b5902a3a1ed3d3b437fcda1eb72a05eefb456e1f67785aae39` |
| F8 | 300,000 | 2,253,580,086 | `checkpoints/ntuple/stream-j-f8-b9-128-seed42/games_300000.npz` | weights | 46,629,309 | 0.21 GB | `3ebbfd396aa312f5beab77d22c0198b2f593eacb7fd0413200da3d88963dedf7` |
| F8 | 500,000 | 4,474,571,806 | `checkpoints/ntuple/stream-j-f8-b9-128-seed42/games_500000.npz` | weights | 56,072,460 | 0.25 GB | `e8dbe97b25fb2377dd222b1bb9b6ec0bc35ff94e024550f4a3f5665001d87a9c` |
| F8 | 500,000 |  | `checkpoints/ntuple/stream-j-f8-b9-128-seed42/latest.npz` | weights and coherence sums, resumable |  | 0.75 GB | `e54d0782b4d7f593b3100cc6351178204a6c6f58d59ad9f21b669bd8a0720b38` |
| P1 | 100,000 | 470,676,633 | `checkpoints/ntuple/stream-j-p1-two-eights-128-seed42/games_100000.npz` | weights | 31,584,125 | 0.15 GB | `85d534fb415dc085e950a3f1ae2a272a3032a45bf790c96e63239665b4f387b8` |
| P1 | 300,000 | 2,237,964,794 | `checkpoints/ntuple/stream-j-p1-two-eights-128-seed42/games_300000.npz` | weights | 46,763,247 | 0.21 GB | `9bee95bce1681ac35f7b66b53f6ec8117e4c8b254f463e439a03945579e2a494` |
| P1 | 500,000 | 4,492,110,244 | `checkpoints/ntuple/stream-j-p1-two-eights-128-seed42/games_500000.npz` | weights | 55,819,475 | 0.25 GB | `455861f0eeb6f6870616c832298a971d248b0cefea65ce643967e00423728097` |
| P1 | 1,000,000 | 10,905,578,359 | `checkpoints/ntuple/stream-j-p1-two-eights-128-seed42/games_1000000.npz` | weights | 68,315,221 | 0.30 GB | `cc76d71d55b3021c2c8433cc56bb6d07677b272b1b8572a7ef6c70cb7f5dd441` |
| P1 | 1,000,000 |  | `checkpoints/ntuple/stream-j-p1-two-eights-128-seed42/latest.npz` | weights and coherence sums, resumable |  | 0.89 GB | `ff177676b1d7704b791e6154e7480ff49b043b9af2f66e1d64a95935bb8b994a` |
| P3 | 100,000 | 475,900,421 | `checkpoints/ntuple/stream-j-p3-compact-a8-128-seed42/games_100000.npz` | weights | 28,903,616 | 0.13 GB | `0147b0efbb7141a88911a2de01f0d5fbb938c06aa1bd88df74a34cb97d72127b` |
| P3 | 300,000 | 2,204,389,371 | `checkpoints/ntuple/stream-j-p3-compact-a8-128-seed42/games_300000.npz` | weights | 43,305,484 | 0.19 GB | `1a9bf1f4d737ad7954d4e7923c6e76663198041c32b2d6d8fdff73f2037ff06e` |
| P3 | 500,000 | 4,385,980,345 | `checkpoints/ntuple/stream-j-p3-compact-a8-128-seed42/games_500000.npz` | weights | 52,093,828 | 0.23 GB | `ef778b53de3ad4c219900854db29539b39e6d434372d1ac5b21c49d428276c61` |
| P3 | 500,000 |  | `checkpoints/ntuple/stream-j-p3-compact-a8-128-seed42/latest.npz` | weights and coherence sums, resumable |  | 0.69 GB | `16d2c5353cfcd82c72c3c6073213f841869c372d496386a6cc5571c9907bd735` |
| P7 | 100,000 | 492,791,260 | `checkpoints/ntuple/stream-j-p7-r5-two-eights-128-seed42/games_100000.npz` | weights | 30,347,522 | 0.14 GB | `e8ed823b41b222b016b6e72029d5c8441143eba20350e0c0a1e87cfbc2f2f067` |
| P7 | 300,000 | 2,303,237,176 | `checkpoints/ntuple/stream-j-p7-r5-two-eights-128-seed42/games_300000.npz` | weights | 45,627,988 | 0.21 GB | `cd93a8f6ed03da53e8f1b2ada97df65ff4c6dd2bffbe24e0679914c0819278e0` |
| P7 | 500,000 | 4,567,079,014 | `checkpoints/ntuple/stream-j-p7-r5-two-eights-128-seed42/games_500000.npz` | weights | 54,208,648 | 0.24 GB | `25db1d0ed46ab10a639d523de7b35f92b08e2bf49bab16f54d14d1c767edd55e` |
| P7 | 1,000,000 | 10,962,900,639 | `checkpoints/ntuple/stream-j-p7-r5-two-eights-128-seed42/games_1000000.npz` | weights | 66,281,364 | 0.29 GB | `ae3424b0653b97862d53eb7177e6e2c13ea9c7a72ae886dd217749b486d3baf1` |
| P7 | 1,500,000 | 17,703,996,327 | `checkpoints/ntuple/stream-j-p7-r5-two-eights-128-seed42/games_1500000.npz` | weights | 73,118,787 | 0.31 GB | `92b45d9de6af2a62b6623abede889fb74757479d34c43ac4f3e778fdc5345967` |
| P7 | 2,000,000 | 24,571,935,605 | `checkpoints/ntuple/stream-j-p7-r5-two-eights-128-seed42/games_2000000.npz` | weights | 77,644,376 | 0.33 GB | `835e2f83a140100e610e247e2d810d639f7afc63df83f8974842fca47f680119` |
| P7 | 3,300,000 | 42,690,340,479 | `checkpoints/ntuple/stream-j-p7-r5-two-eights-128-seed42/games_3300000.npz` | weights | 84,998,229 | 0.36 GB | `b4ad9a6cc1696d52396a5ba7905d648f69afbe5bc50b52cab63ffb9e5a286ef3` |
| P7 | 4,600,000 | 60,861,378,881 | `checkpoints/ntuple/stream-j-p7-r5-two-eights-128-seed42/games_4600000.npz` | weights | 89,949,833 | 0.38 GB | `8806691a0ca993cca8d64465848d063495912bd6cbba7cfe472444f56e948e25` |
| P7 | 5,600,000 | 75,159,164,591 | `checkpoints/ntuple/stream-j-p7-r5-two-eights-128-seed42/games_5600000.npz` | weights | 92,566,936 | 0.39 GB | `39b235052ec47d6813401ffa10173c1706d2ba1dc437466fdfa6c9da94e9e5c3` |
| P7 | 6,400,000 |  | `checkpoints/ntuple/stream-j-p7-r5-two-eights-128-seed42/latest.npz` | weights and coherence sums, resumable |  | 1.08 GB | `62f06ffeb6500f7f41e47589ab7e3241747be6f02a7cb07aba953669fd19d48b` |
| P8 | 100,000 | 480,644,817 | `checkpoints/ntuple/stream-j-p8-r5-three-eights-128-seed42/games_100000.npz` | weights | 31,062,850 | 0.14 GB | `71181c595dca06fb7a9947763ddaaae6b1930ac52764101763627befe8cf61b6` |
| P8 | 300,000 | 2,279,689,879 | `checkpoints/ntuple/stream-j-p8-r5-three-eights-128-seed42/games_300000.npz` | weights | 46,338,079 | 0.21 GB | `f56ca8a0688fd4a76651eb24049dc05104eca5897279882dbdccd6db4ec18957` |
| P8 | 500,000 | 4,530,187,262 | `checkpoints/ntuple/stream-j-p8-r5-three-eights-128-seed42/games_500000.npz` | weights | 55,364,363 | 0.25 GB | `ccc21830d7bf8c2ed7a18752e00549deadfc086e6a3f8868579590f7f433f027` |
| P8 | 500,000 |  | `checkpoints/ntuple/stream-j-p8-r5-three-eights-128-seed42/latest.npz` | weights and coherence sums, resumable |  | 0.73 GB | `f1682e322aa719959d3ed38dfdbb7f451d188c170be29ba667ce09938d4a5b8b` |
| R1 | 100,000 | 469,851,466 | `checkpoints/ntuple/stream-j-r1-two-nines-seed42/games_100000.npz` | weights | 28,352,437 | 0.13 GB | `b16394fdcf605372118362497e1efaa121a2252b5c24986d22be60528b6b0abc` |
| R1 | 300,000 | 2,200,109,519 | `checkpoints/ntuple/stream-j-r1-two-nines-seed42/games_300000.npz` | weights | 43,110,414 | 0.19 GB | `a1f04a354d128e3e0498e47c14bf784f0e61630daf3940694c75e6b30cbf9e37` |
| R1 | 500,000 | 4,369,188,730 | `checkpoints/ntuple/stream-j-r1-two-nines-seed42/games_500000.npz` | weights | 51,703,756 | 0.23 GB | `a8c978b366ec2854a37b51c990fc82e26ce56558e791745074ea007da6613f26` |
| R1 | 500,000 |  | `checkpoints/ntuple/stream-j-r1-two-nines-seed42/latest.npz` | weights and coherence sums, resumable |  | 0.68 GB | `69626dbbc651a13ba3251a98cd594697c244afe471a88fa38914c3bd97faa45a` |
| R2 | 100,000 | 461,894,885 | `checkpoints/ntuple/stream-j-r2-no-outer-eight-seed42/games_100000.npz` | weights | 28,524,570 | 0.13 GB | `c962377886e241480809a80d5d71f727468d8f77fb0dc7b77e7fa16982bac0ef` |
| R2 | 300,000 | 2,186,984,392 | `checkpoints/ntuple/stream-j-r2-no-outer-eight-seed42/games_300000.npz` | weights | 43,076,617 | 0.19 GB | `2bae622ad3835ca912aeb4954234349c8f94fa78a9c9394bd1f7865de0b64ea2` |
| R2 | 500,000 | 4,346,879,600 | `checkpoints/ntuple/stream-j-r2-no-outer-eight-seed42/games_500000.npz` | weights | 52,084,785 | 0.23 GB | `711404f043f87c2d04e7143ae9701b021dc2185c1bdc3beedd57538bd7b99d49` |
| R2 | 500,000 |  | `checkpoints/ntuple/stream-j-r2-no-outer-eight-seed42/latest.npz` | weights and coherence sums, resumable |  | 0.69 GB | `6fe164cfe2e1bc16ecd4f64ebdc416d3bbfd195e01878f8cbcaa344ce87dcec3` |
| R3 | 100,000 | 471,736,121 | `checkpoints/ntuple/stream-j-r3-no-central-eight-seed42/games_100000.npz` | weights | 28,407,127 | 0.13 GB | `1aeb0d13ca9e0bf6a2947c5d7ce5227cd4d3d609a207e6b38aaafdcbc58f2a7f` |
| R3 | 300,000 | 2,203,243,886 | `checkpoints/ntuple/stream-j-r3-no-central-eight-seed42/games_300000.npz` | weights | 43,300,129 | 0.19 GB | `b6d67975184314044996a47267423f8102c035af5b9824ee20274e3f02aa4977` |
| R3 | 500,000 | 4,364,385,021 | `checkpoints/ntuple/stream-j-r3-no-central-eight-seed42/games_500000.npz` | weights | 51,917,138 | 0.23 GB | `80e15ca23d274e3ea3a9fb14923c354c9f1dbb7e344feb0d24c10f3a3feb0933` |
| R3 | 500,000 |  | `checkpoints/ntuple/stream-j-r3-no-central-eight-seed42/latest.npz` | weights and coherence sums, resumable |  | 0.69 GB | `46105701dbfd1be7ca22157a782f980a716358ab70a98e9d2a71082cdb09d903` |
| R4 | 100,000 | 461,723,290 | `checkpoints/ntuple/stream-j-r4-no-eights-seed42/games_100000.npz` | weights | 27,599,572 | 0.13 GB | `3c7fe2a242d87531484496d7efdce379ee05fd1bbeb7a224315d95c8e3edaa79` |
| R4 | 300,000 | 2,186,987,843 | `checkpoints/ntuple/stream-j-r4-no-eights-seed42/games_300000.npz` | weights | 41,788,151 | 0.19 GB | `421755195ed49e17390cd7b16e33a787b4aa4cf95043c78fe0d27867a90dbdcb` |
| R4 | 500,000 | 4,328,568,637 | `checkpoints/ntuple/stream-j-r4-no-eights-seed42/games_500000.npz` | weights | 50,057,474 | 0.22 GB | `0a5ebedde3c6736fa676bed978b2ce801dcd28357e447888cf9a43c46b1a33c6` |
| R4 | 500,000 |  | `checkpoints/ntuple/stream-j-r4-no-eights-seed42/latest.npz` | weights and coherence sums, resumable |  | 0.66 GB | `726a6ede4672532553af0e181eba89ebc690dcb87d9ffa525188d264191eafe2` |
| R5 | 100,000 | 462,761,457 | `checkpoints/ntuple/stream-j-r5-outer-eight-two-nines-seed42/games_100000.npz` | weights | 27,232,011 | 0.13 GB | `56c08a406839e0adf6786936d0fb159ed55e668d8c6ec6689703753852dc9aa6` |
| R5 | 300,000 | 2,148,569,637 | `checkpoints/ntuple/stream-j-r5-outer-eight-two-nines-seed42/games_300000.npz` | weights | 40,865,855 | 0.18 GB | `fbcca8f12f8ecf52aaa84ed2cecba23b47e2d74f2bea536eb65e43c5046dd9d5` |
| R5 | 500,000 | 4,259,148,134 | `checkpoints/ntuple/stream-j-r5-outer-eight-two-nines-seed42/games_500000.npz` | weights | 49,529,506 | 0.22 GB | `ba82ce147aaf682ee6ea10028569175c35858d9412f0a5787e8b383a9161442f` |
| R5 | 500,000 |  | `checkpoints/ntuple/stream-j-r5-outer-eight-two-nines-seed42/latest.npz` | weights and coherence sums, resumable |  | 0.65 GB | `35ad5e49c527aad160eae2f8020bd330748d5cbcd6b7982eb20e7efd21f09d93` |
<!-- end checkpoints -->
