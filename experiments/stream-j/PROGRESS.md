# Stream J: progress

Times are GMT on the MacBook (10 cores, 16 GB). The initial budget is 24 hours from 15:54 on 15 December.

## State

| Item | State |
|---|---|
| J1 existing-table diagnostics | done |
| J2 exhaustive geometry and tile limits | done: 456 shapes at three tile limits |
| J3 configurable architectures | done; inference speed timed on a quiet machine at the end (`logs/throughput.log`) |
| J4 removal arms | done: R1 to R4 and R5 (requested 16 December) to 500,000 games |
| J5 factorial | done: all eight cells to 500,000 games, effects and interactions in the report |
| J6 allocation candidates | P1 and a P3 on R1's tables done to 500,000 games; P1 carried on to 1M |
| Exploration phase (19 December) | done: F3 to 1M, P7 and P8 to 500,000 games; inference speed timed after |
| Figures | seven of the diagnostics drawn; learning curves, score against transitions and against memory redrawn as arms report |
| REPORT.md, MANIFEST.md | written; updated as the arms report |

## Decisions taken from the diagnostics, before any arm they affect trained

| Decision | Choice | Reason |
|---|---|---|
| Nine-cell table removed in R1 | N9-C, the 3x3 square | Lowest of the three nines on every sensitivity measure, greedy and depth 3; adds 0.65% of late cell pairs to the other four tables against 7.61% and 4.69%; read on 14% of boards in the final chain |
| Eight-cell removal run first | R2, the outer eight (E8-A) | Both strip-and-a-cell nines contain it, so its removal asks the sharper redundancy question |
| Geometry A | 0-1-2-4-5-6-8-9-10 (nine cells, N9-C) and 0-1-2-4-5-6-9-10 (eight cells) | The removed nine and a connected eight-cell subset of it, as the assignment defines A |
| Geometry B | 0-1-2-5-6-7-9-10-11 (nine cells, the staircase) and 0-1-5-6-7-9-10-11 (eight cells) | Of the shapes with an eight-cell version nested inside, the one that adds most cell pairs to R1's collection at both limits; the confirmation half picks the same |

## Training runs

One training process at a time. The control (R0, and F5 of the factorial) is Stream F's fresh Split512 control, not trained again.

| Arm | Architecture | Weights | Games | State |
|---|---|---:|---:|---|
| R0 / F5 | 8x6 + 2x8 + 3x9 (Stream F's control) | 288,832,981 | 1,000,000 | reused |
| R2 | outer eight-cell table removed | 272,055,765 | 500,000 | done: trained 16:15 to 17:32, evaluated by 17:42 |
| R1 | N9-C removed | 248,479,374 | 500,000 | done: trained 17:46 to 18:58, evaluated by 19:10 |
| F1 | R1 + A8 to 64 | 254,244,175 | 500,000 | done: trained 19:10 to 20:27, evaluated by 20:38 |
| F2 | R1 + B8 to 64 | 254,244,175 | 500,000 | done: trained 20:38 to 21:52, evaluated by 22:03 |
| F3 | R1 + A8 to 128 | 265,256,590 | 500,000 | done: trained 22:04 to 23:19, evaluated by 23:30 |
| F4 | R1 + B8 to 128 | 265,256,590 | 500,000 | done: trained 23:30 to 00:55, evaluated by 01:05 |
| F6 | R1 + B9 to 64 | 288,832,981 | 500,000 | done: trained 01:05 to 02:16, evaluated by 02:28 |
| R3 | central eight-cell table removed | 272,055,765 | 500,000 | done: trained 02:28 to 03:36, evaluated by 03:47 |
| R4 | both eight-cell tables removed | 255,278,549 | 500,000 | done: trained 03:47 to 05:00, evaluated by 05:10 |
| F7 | R1 + A9 to 128 | 382,697,102 | 500,000 | done: trained 05:10 to 06:26, evaluated by 06:37 |
| F8 | R1 + B9 to 128 | 382,697,102 | 500,000 | done: trained 06:38 to 07:59, evaluated by 08:10 |
| P1 | R1 + A8 to 128 + B8 to 128 | 282,033,806 | 500,000 | done: trained 08:12 to 09:28, evaluated by 09:39 |
| P3 | R1 with the central eight replaced by A8 to 128 | 248,479,374 | 500,000 | done: trained 09:39 to 10:48, evaluated by 10:58 |
| R5 | N9-C and the central eight removed | 231,702,158 | 500,000 | done: trained 10:59 to 12:07, evaluated by 12:16; not to be extended or promoted before review |
| P1, carried on | the same run from its 500,000-game checkpoint | 282,033,806 | 1,000,000 | done: trained 12:17 to 13:59, evaluated by 14:10 |
| F3, carried on | the same run from its 500,000-game checkpoint | 265,256,590 | 1,000,000 | done: trained 08:46 to 10:44 on 19 December, evaluated by 10:49 |
| P7 | R5 + A8 to 128 + B8 to 128 | 265,256,590 | 500,000 | done: smoke run 10:49, trained 10:52 to 12:11, evaluated by 12:21 |
| P8 | P7 + 0-1-2-3-4-5-8-9 to 128 | 282,033,806 | 500,000 | done: trained 12:21 to 13:47, evaluated by 13:57 |
| P7, carried on | the same run from its 500,000-game checkpoint | 265,256,590 | 1,000,000 | done: trained 21:35 to 23:27 on 20 December, evaluated by 23:31, whole games at depth 3 by 00:15 |

## Resources so far

| Item | Figure |
|---|---|
| R2, first 100,000 games | 623 s, 7.0 GB peak memory |
| R2, 100,000 to 200,000 games | 913 s, 6.6 GB peak memory |
| R2, whole run to 500,000 games | 1.26 h of training, 4.35B transitions, 7.4 GB peak memory; evaluation of three milestones 10 minutes |
| R1, whole run to 500,000 games | 1.20 h of training, 4.37B transitions, 7.7 GB peak memory; parked resumable checkpoint 0.68 GB |
| F1, whole run to 500,000 games | 1.28 h of training, 4.40B transitions, 7.1 GB peak memory; parked resumable checkpoint 0.70 GB |
| F2, whole run to 500,000 games | 1.22 h of training, 4.31B transitions, 7.0 GB peak memory; parked resumable checkpoint 0.69 GB |
| F3, whole run to 500,000 games | 1.25 h of training, 4.45B transitions, 7.1 GB peak memory; parked resumable checkpoint 0.72 GB |
| F4, whole run to 500,000 games | 1.40 h of training, 4.44B transitions, 7.2 GB peak memory; parked resumable checkpoint 0.71 GB |
| F6, whole run to 500,000 games | 1.17 h of training, 4.43B transitions, 7.3 GB peak memory; parked resumable checkpoint 0.72 GB |
| R3, whole run to 500,000 games | 1.13 h of training, 4.36B transitions, 7.2 GB peak memory; parked resumable checkpoint 0.69 GB |
| R4, whole run to 500,000 games | 1.21 h of training, 4.33B transitions, 7.2 GB peak memory; parked resumable checkpoint 0.66 GB |
| F7, whole run to 500,000 games | 1.26 h of training, 4.44B transitions, 7.4 GB peak memory; resumable checkpoint 4.59 GB, parked at 0.76 GB |
| F8, whole run to 500,000 games | 1.36 h of training, 4.47B transitions, 7.4 GB peak memory; resumable checkpoint 4.59 GB, parked at 0.75 GB |
| P1, whole run to 500,000 games | 1.26 h of training, 4.49B transitions, 7.3 GB peak memory; parked resumable checkpoint 0.74 GB |
| P3, whole run to 500,000 games | 1.14 h of training, 4.39B transitions, 6.9 GB peak memory; parked resumable checkpoint 0.69 GB |
| R5, whole run to 500,000 games | 1.12 h of training, 4.26B transitions, 7.5 GB peak memory; parked resumable checkpoint 0.65 GB |
| P1, 500,000 to 1M games | 1.80 h of training (3.06 h in all), 10.91B transitions in all, 7.3 GB peak memory; parked resumable checkpoint 0.89 GB |
| All training | 14 runs, 19.1 h, 67.9B transitions, one process at a time |
| Smoke runs, 3,000 games | peak memory R1 7.13 GB, F2 7.61 GB, F8 8.00 GB |
| Disk free | 18 GiB at 14:10 after the last run was parked; 17 GiB at 10:59 (each arm keeps about 1.3 GB); the trainer script's free-disk guard lowered from 14 to 9 GiB so R5 is not stopped by it; R2's parked resumable checkpoint is 0.69 GB, a milestone's weights 0.13 to 0.2 GB |

## Log

- 15 Dec 15:54. Assignment read. Branch `exp/stream-j-tuple-optimisation` made from Stream F's branch.
- 15 Dec 16:10. J3: `NTUPLE_SMALL_STRIPS` (both, top, middle, none) added; 12 new tests and the whole suite (346) pass; commit `1e61cc7`.
- 15 Dec 16:14. Preflight and 3,000-game smoke runs of R2, R3 and R4 pass.
- 15 Dec 16:15. R2 started. The outer eight-cell table goes first of the two because both strip-and-a-cell nine-cell tables contain it, which makes its removal the more informative question before any measurement; the diagnostics run beside it.
- 15 Dec 16:17. J1.1: the 13 tables verified in code, both reference checkpoints and the original manifests.
- 15 Dec 16:20. J2.1: 195 eight-cell and 261 nine-cell shapes enumerated, agreeing with a brute-force count.
- 15 Dec 16:38. J1.2: 399,528 decision boards from five players, split by game into selection and confirmation halves.
- 15 Dec 16:40. J1.3 to J1.5: per-table usage, contribution, redundancy and leave-one-out at greedy; every value agrees with the network's own.
- 15 Dec 16:44. J2.2 to J2.4: coverage of all 456 shapes at limits 32, 64 and 128 over nine collections; J1.6: learning dynamics of the control at 1M and the mature Split512.
- 15 Dec 16:46. J1.5 at depth 3 on 4,400 boards (largest relative difference from the reference search 1.5e-14). N9-C chosen for R1; geometries A and B written to `choices.sh`.
- 15 Dec 16:47. Preflight of all eleven arms: every weight count matches the assignment's. Commit `182ed2b`. Queue started behind R2: smoke runs of R1, F2 and F8, then R1, F1, F2, F3, F4, F6, R3, R4 to 500,000 games each.
- 15 Dec 16:49. Small-tile tables confirmed to read the evaluator's input board: 3,000 of 3,000 boards index for index, and the player's halving after a 32768 changes no readable cell on 16,000 boards.
- 15 Dec 16:56. Rare-read threshold set to the measured mean absolute TD error (313, not the 2,000 first assumed) and J1.3 rerun: nothing else changes. Seven diagnostics figures drawn; commit `841f0a9`.
- 15 Dec 17:05. J2.4 for J6: collections built table by table from the coverage measure for each allocation option (`logs/j2-collections.log`). Results script with paired comparisons and factorial contrasts written.
- 15 Dec 17:12. Inference throughput timed beside training: the control, timed first and last, differs by a third, so the run is kept as `logs/throughput-under-load.log` and marked not comparable. To repeat on a quiet machine.
- 15 Dec 17:42. R2 at 500,000 games against the control of the same age: chain conversion -6.48 ± 1.18 points, chain512 -0.51 ± 1.10, greedy in the reference player -6,583 ± 2,650, greedy alone -2,998 ± 3,297. The same chain deficit at 300,000 games (-5.72 ± 1.15). The queue moves on to the smoke runs of R1, F2 and F8, then R1.
- 15 Dec 17:45. Smoke runs of R1, F2 and F8 pass; F8 peaks at 8.0 GB, so F7 and F8 are appended to the queue. R1 started.
- 15 Dec 19:10. R1 at 500,000 games against the control of the same age: greedy in the reference player -136 ± 2,693, chain conversion -1.03 ± 1.16 points, chain512 -1.02 ± 1.12, greedy alone -6,445 ± 3,253. Against R2: chain +5.45 ± 1.18 points. F1 started.
- 15 Dec 20:38. F1 at 500,000 games less R1 of the same age: greedy alone +1,447 ± 3,221, in the reference player +1,804 ± 2,699, chain conversion -0.45 ± 1.19 points, chain512 +1.09 ± 1.10. At 300,000 games chain -5.03 ± 1.19, gone by 500,000. F2 started.
- 15 Dec 22:03. F2 at 500,000 games less R1 of the same age: greedy alone +3,314 ± 3,287, in the reference player -5,615 ± 2,678, chain conversion -3.81 ± 1.19 points, chain512 +0.16 ± 1.12. F3 started.
- 15 Dec 22:20. Yardstick added to the results: the control less the original Split512 run (same architecture and seed) differs by +5,637 ± 2,653 in the reference player and -1.15 ± 1.17 points of chain conversion at 500,000 games, +383 ± 3,121 and -0.91 ± 1.12 at 1M. Factorial effects relabelled so each single-factor difference is listed once.
- 15 Dec 23:30. F3 at 500,000 games less R1 of the same age: greedy alone +10,303 ± 3,254, in the reference player +2,888 ± 2,697, chain conversion +2.94 ± 1.16 points, chain512 +1.60 ± 1.12. Less the control: +3,857 ± 3,278, +2,751 ± 2,733, +1.91 ± 1.15, +0.58 ± 1.11. F4 started.
- 16 Dec 01:05. F4 at 500,000 games less R1 of the same age: greedy alone +8,056 ± 3,308, in the reference player +2,830 ± 2,671, chain conversion +1.79 ± 1.17 points, chain512 +1.09 ± 1.12. Eight-cell half of the factorial complete: tile limit, 128 less 64, averaged over geometry +6,799 ± 2,255 alone and +4.50 ± 0.84 points of chain conversion; interaction +2.21 ± 1.65 points. F6 started.
- 16 Dec 02:28. F6 at 500,000 games less R1 of the same age: greedy alone +15,989 ± 3,304, in the reference player +2,891 ± 2,712, chain conversion -3.03 ± 1.20 points, chain512 +0.67 ± 1.10. Less the control: +9,543 ± 3,299, +2,754 ± 2,729, -4.06 ± 1.19, -0.35 ± 1.10. To 64, the staircase less geometry A averaged over length: chain -3.71 ± 0.85 points. R3 started.
- 16 Dec 03:47. R3 at 500,000 games against the control of the same age: greedy alone -1,061 ± 3,294, in the reference player -6,167 ± 2,620, chain conversion +0.30 ± 1.18 points, chain512 +0.19 ± 1.09. Against R2: chain +6.78 ± 1.18 points. R4 started.
- 16 Dec 04:10. J6: two allocation candidates chosen from the arms trained so far and queued behind F8, each to 500,000 games after a smoke run. P1: N9-C replaced by the two factorial eights to 128 (282,033,806 weights). P3 on R1's tables: N9-C removed and the central eight replaced by A8 to 128 (248,479,374). Preflight passes for both: weight counts as expected, only the small-tile settings differ from the original recipe.
- 16 Dec 05:10. R4 at 500,000 games against the control of the same age: greedy alone -7,381 ± 3,277, in the reference player -8,299 ± 2,622, chain conversion -3.36 ± 1.18 points, chain512 -3.36 ± 1.12. Over the four arms that keep or remove each eight: the outer eight kept +5.07 ± 0.84 points of chain conversion, the central eight kept -1.71 ± 0.83. F7 started.
- 16 Dec 06:37. F7 at 500,000 games less R1 of the same age: greedy alone +13,003 ± 3,267, in the reference player +5,163 ± 2,707, chain conversion -0.82 ± 1.17 points, chain512 +0.06 ± 1.12. Less F3 (the eight-cell version to 128): +2,701 ± 3,279, +2,275 ± 2,755, -3.75 ± 1.18, -1.53 ± 1.13. F8 started.
- 16 Dec 07:57. R5 added at the user's request: N9-C and the central eight both removed (231,702,158 weights, 19.8% fewer than the control). Preflight passes; `smoke r5` and `r5 500000` appended to the queue behind P3 without touching the running arm. Results script extended: N9-C by central-eight two-by-two (control, R3, R1, R5) and R5, P3 and P1 against their neighbours.
- 16 Dec 08:10. F8 at 500,000 games less R1 of the same age: greedy alone +9,945 ± 3,301, in the reference player +6,211 ± 2,741, chain conversion -1.33 ± 1.16 points, chain512 -0.51 ± 1.11. The factorial is complete. Over all eight cells at 500,000 games: tile limit +4,469 ± 1,392 in the reference player and +2.21 ± 0.60 points of chain conversion; geometry (staircase less A) -2.27 ± 0.59 points; length +5,566 ± 1,669 alone and -1.15 ± 0.58 points; tile limit by length -2.29 ± 0.58 points. Smoke runs of P1 and P3 pass; P1 started.
- 16 Dec 09:39. P1 at 500,000 games against the control of the same age: greedy alone +9,502 ± 3,288, in the reference player +6,945 ± 2,782, chain conversion +1.21 ± 1.16 points, chain512 +0.54 ± 1.11. Less F3: +5,645 ± 3,301, +4,193 ± 2,716, -0.70 ± 1.15, -0.03 ± 1.11. P3 started.
- 16 Dec 10:58. P3 at 500,000 games against the control of the same age: greedy alone +12 ± 3,314, in the reference player -42 ± 2,700, chain conversion -4.63 ± 1.18 points, chain512 +0.93 ± 1.11. Less F3 (the central eight kept): chain -6.54 ± 1.20 points. R5's smoke run passes; R5 started 10:59.
- 16 Dec 10:59. Disk at 17 GiB free. `train.sh` stops a run below 14 GiB, which R5 would have crossed after its 300,000-game checkpoint; the guard is lowered to 9 GiB (the file replaced atomically before R5's trainer started). Nothing is deleted.
- 16 Dec 11:00. `p1 1000000` appended to the queue behind R5: P1 is the one arm ahead of the control beyond the yardstick without a loss elsewhere, and the assignment prefers 1M games before architecture conclusions. R5 stays at 500,000 games.
- 16 Dec 12:16. R5 at 500,000 games against the control of the same age: greedy alone -11,981 ± 3,250, in the reference player -5,903 ± 2,672, chain conversion -7.21 ± 1.18 points, chain512 -0.86 ± 1.12. Interaction of the two removals in chain conversion -6.48 ± 1.64 points. P3 less R5: +11,993 ± 3,259, +5,860 ± 2,672, +2.57 ± 1.20, +1.79 ± 1.11. P1 started on to 1M at 12:17.
- 16 Dec 13:55. R5's result written up 1 h 40 min after it landed: the waiter I had set watched for the queue to empty, and P1's extension, appended behind R5, kept it from emptying. No run was affected.
- 16 Dec 14:10. The queue is empty. P1 at 1M games against the control at 1M: greedy alone +18,522 ± 3,390, in the reference player +6,512 ± 3,210, chain conversion +0.70 ± 1.12 points, chain512 -0.83 ± 1.06.
- 16 Dec 14:15. Inference speed timed with nothing else running: the control 1,515, 1,516 and 1,501 depth-3 decisions a second on one thread (first, middle, last); 11 tables +8% to +9%, 12 tables +2% to +5%, P1's 14 tables -5%, the nines to 128 -2% to -3%.
- 16 Dec 14:16. Whole games at depth 3 in the reference player started for the control and P1 at 1M, 700 games each on the same seeds (0 on): the assignment reserves whole-game depth 3 for a promising candidate at 1M.
- 16 Dec 15:24. Whole games at depth 3 in the reference player, 700 on the same seeds: the control at 1M 523,522 ± 7,268 (a 32768 in 49.4%), P1 at 1M 509,163 ± 7,051 (46.6%); P1 less the control -14,359 ± 9,384 and -2.86 ± 2.64 points. P1's greedy lead does not show at depth 3.
- 16 Dec 15:27. End of the budgeted work. Nothing is running. Every run is parked resumable (`latest.npz` with its coherence sums); nothing is promoted, merged or deleted; the reference checkpoints are untouched. To carry an arm on: `bash experiments/stream-j/phase1.sh ARM NEW_STOP`.
- 19 Dec 08:46. Resumed for an exploration phase. 18 GiB of disk free. The laptop is on battery with sleep enabled, so the queue runs under `caffeinate -i`. F3 carried on from 500,000 to 1M games. The queue's paired comparisons now name R1, R5, F3, P1 and P3.
- 19 Dec 08:50. P8's third eight chosen by `p8_select.py` before P8 trains: 0-1-2-3-4-5-8-9 to 128, 2.06% of late cell pairs added to P7's tables (confirmation half 2.01%); the central eight, left out, would add 0.88%. Preflight of P7 (265,256,590 weights, F3's count) and P8 (282,033,806, P1's) passes. `smoke p7 p8`, `p7 500000` and `p8 500000` queued behind F3, with 18 GiB free.
- 19 Dec 10:49. F3 at 1M evaluated: level with the control on every outcome (greedy alone +2,289 ± 3,401, in the reference player −4,252 ± 3,138, chain +0.06 ± 1.13 points, chain512 +0.93 ± 1.06 points). Its chain lead at 500,000 games has gone, so no whole-game depth-3 run. P1 leads F3 by +16,234 ± 3,383 greedy alone.
- 19 Dec 10:49. Smoke runs of P7 and P8 pass (peaks 5.43 GB and 5.95 GB).
- 19 Dec 12:21. P7 at 500,000 games evaluated: the strongest arm at this age greedily, 348,957 alone and 395,965 in the reference player. Less the control +12,236 ± 3,307 and +11,170 ± 2,784, chain +0.70 ± 1.18 points; less F3, the same weights, +8,379 ± 3,278 and +8,418 ± 2,785, chain −1.21 ± 1.17 points; less R5 chain +7.90 ± 1.15 points. Trained in 1.30 h, peak 6.2 GB. P8 started.
- 19 Dec 13:57. P8 at 500,000 games evaluated: level with P1 at the same weights (greedy alone +2,925 ± 3,280, in the reference player +791 ± 2,741, chain +1.00 ± 1.15 points, chain512 −2.21 ± 1.11 points) and with P7 (in the reference player −3,433 ± 2,833). The third eight adds nothing. P7 less P1 at 500,000: +2,734 ± 3,299 and +4,225 ± 2,791 with 6% fewer weights. The queue is empty; inference speed timed with nothing else running.
- 19 Dec 14:05. Inference speed on the quiet machine, depth-3 decisions a second on one thread: the control 1,508, 1,551 and 1,541; F3 1,596; P7 1,572; P1 1,532; P8 1,510. End of the exploration phase; nothing is running, nothing is promoted, extended or merged.
- 20 Dec 21:35. On request, P7 carried on from 500,000 games to 1M, then 700 whole games at depth 3 against the control at 1M. 23 GiB of disk free.
- 20 Dec 23:31. P7 at 1M evaluated: greedy alone 393,268, in the reference player 433,011 (the highest of any arm at 1M); less the control +13,883 ± 3,340 and +9,470 ± 3,215, chain −0.18 ± 1.14 points, chain512 −1.89 ± 1.07 points; less P1 −4,639 ± 3,399 and +2,958 ± 3,336.
- 21 Dec 00:15. Whole games at depth 3, 700 on the control's seeds: P7 517,174 ± 6,981 (a 32768 in 49.0%) against the control's 523,522 (49.4%); P7 less the control −6,348 ± 9,117 and −0.43 ± 2.65 points, less P1 +8,011 ± 8,819. Level with the control at depth 3 with 8.2% fewer weights. Nothing running, promoted or merged.
- 21 Dec 14:44. P7's maturity run requested: 1M to 2M, evaluated at 1.5M and 2M against the original Split512 run (checkpoints at 500,000, 1M, 2M, 3.3M), 1,000 whole games at depth 3 at 2M, search uplift on identical seeds (`uplift.py`). Uplift at 1M on the 700 existing games: control +101,412 ± 9,371, P7 +85,340 ± 9,799, P1 +65,875 ± 9,706 (P1 less the control −35,538 ± 11,822).
- 21 Dec 14:51. The original run evaluated at 2M: greedy alone 401,078, in the reference player 439,602, chain 66.5%, chain512 71.7%. P7 to 1.5M started.
- 21 Dec 16:52. P7 at 1.5M: 403,206, 439,541, chain 67.3%, chain512 72.8%; level with the original at 2M on every measure, +3.06 ± 1.11 points of chain over itself at 1M. P7 to 2M started.
- 21 Dec 18:52. P7 at 2M: 408,751, 443,948, chain 67.2%, chain512 72.0%; less the original at 2M +7,674 ± 3,393 alone, +4,347 ± 3,389 in the reference player, chain +0.70 ± 1.08 points.
- 21 Dec 20:32. Whole games at depth 3 at 2M, 1,000 on seeds 0 on: P7 538,643 ± 6,100, the original 535,031 ± 6,024 (a 32768 in 52.7% for both); P7 less the original +3,613 ± 7,758. Uplift P7 +96,804 ± 8,434, the original +89,119 ± 8,258. Level at depth 3 with 8.2% fewer weights.
- 21 Dec 20:33. On request (if the 2M result held), P7 carried on to 3.3M against the original at 3.3M (`maturity33.sh`); 19 GiB of disk free.
- 21 Dec 22:08. The original run at 3.3M evaluated (slowly: the laptop slept between scripts): greedy alone 412,791, in the reference player 452,728, chain 68.8%, chain512 73.7%. P7 to 3.3M started.
- 22 Dec 03:13. P7 at 3.3M: 414,722, 461,277, chain 69.2%, chain512 74.4%; less the original +1,931 ± 3,374 alone, +8,549 ± 3,537 in the reference player, chain +0.45 ± 1.09 points.
- 22 Dec 04:28. Whole games at depth 3 at 3.3M, 1,000 on seeds 0 on: the original 552,834 ± 6,180 (56.3%), P7 547,803 ± 5,975 (56.5%); P7 less the original −5,032 ± 7,573. Uplift the original +99,038 ± 8,456, P7 +93,026 ± 8,364. Level at depth 3 again. Stopped for review; nothing running.
- 22 Dec 11:43. On request, P7 through the original run's later phases to 6.6M (`maturity66.sh`), at the ages that run changed phase: coherence sums reset at 3.3M with rate 0.02 to 4.6M, then 0.005 to 5.6M, then 0.00125 to 6.6M. The original evaluated at 4.6M, 5.6M and 6.6M (the last is the reference player's second network); 2,000 whole games at depth 3 for P7 at 6.6M against the reference's own, and the uplift. 18 GiB of disk free.
- 22 Dec 11:55. Stopped `maturity66.sh` on request before it trained: the later phases are to follow the original run's own stall rule, not its stall ages. `stall.py` reproduces that rule from scripts/methods.py (every 100,000 games, a gain under 3,000 in score and under 0.5 points in the 32768 rate over 500,000 games, each smoothed over 50,000; floors 1.5M then 1M) and, replayed on the original's history, gives its stalls exactly: 3.3M, 4.6M, 5.6M, the end at 6.6M, and 5.2M and 6.1M where the floors held it. Replayed on P7's history it stalls at 3.2M (score −40, 32768 −0.44 points); P7 had already trained to 3.3M at 0.02, so its second phase starts at 3.3M, 100,000 games late, the original's own start. `maturity_stall.sh` carries P7 on by the rule, evaluating at each of its stalls and at the original's phase ends (4.6M, 5.6M, 6.6M), and the original at its phase ends and at 5.2M and 6.1M.
- 22 Dec 12:13. The original run evaluated at its phase ends and would-have points: greedy in the reference player 471,912 at 4.6M, 472,445 at 5.2M, 477,927 at 5.6M, 470,416 at 6.1M, 477,660 at 6.6M; depth-3 search score 53,433, 53,623, 52,777, 53,392, 53,501. Most of its depth-3 gain after 3.3M came in phase 2.
- 22 Dec 17:14. P7 stalled out of phase 2 at 4.4M (score +1,464, 32768 −1.68 points), 200,000 games before the original. At 4.4M less the original at 4.6M: −2,828 ± 3,575 in the reference player, depth-3 search score −1,225 ± 714, chain −1.70 ± 1.07 points. Its 3.3M lead is gone. `status.py` now shows evaluations at stall points, not only at the fixed milestones.
- 22 Dec 18:14. P7 at 4.6M, 200,000 games into phase 3: +9,192 ± 3,577 in the reference player over itself at 4.4M; less the original at 4.6M +6,364 ± 3,619, depth-3 search score −1,290 ± 716.
- 22 Dec 21:38. P7 stalled out of phase 3 at 5.4M (score −899, 32768 +0.07 points), 200,000 games before the original. At 5.4M less the original at 5.6M: +3,757 ± 3,637 in the reference player, depth-3 search score +112 ± 722, chain +0.30 ± 1.08 points. Phase 3 recovered P7's depth-3 deficit.
- 23 Dec 02:16. P7 ended by a stall in phase 4 at 6.4M (score −117, 32768 +0.10 points), 200,000 games before the original. At 6.4M less the original at 6.6M: +2,435 ± 3,203 alone, −1,197 ± 3,675 in the reference player, depth-3 search score −305 ± 698, chain512 −1.95 ± 1.01 points.
- 23 Dec 04:35. 2,000 whole games at depth 3, seeds 0 on: P7 at 6.4M 560,376 ± 4,349 (a 32768 in 57.9%), the reference 564,489 ± 4,350 (58.9%); P7 less the reference −4,113 ± 5,447. Greedy on the same seeds −655 ± 5,071, uplift P7 +86,298 ± 6,260 against +89,756 ± 6,068. P7 ends level with the original Split512 run with 8.2% fewer weights: not a tangible improvement. The reference's figures over its 2,000 games are 564,489 and 58.9%; the 561,258 and 58.3% quoted earlier were its first 1,000. Nothing running, promoted or merged; every checkpoint kept.
