# Stream J: progress

Times are GMT on the MacBook (10 cores, 16 GB). The initial budget is 24 hours from 15:54 on 15 December.

## State

| Item | State |
|---|---|
| J1 existing-table diagnostics | running |
| J2 exhaustive geometry and tile limits | shapes enumerated, coverage to run |
| J3 configurable architectures | done |
| J4 removal arms | R2 training |
| J5 factorial | not started |
| J6 allocation candidates | not started |

## Training runs

One training process at a time. The control (R0, and F5 of the factorial) is Stream F's fresh Split512 control, not trained again.

| Arm | Architecture | Weights | Games | State |
|---|---|---:|---:|---|
| R0 / F5 | 8x6 + 2x8 + 3x9 (Stream F's control) | 288,832,981 | 1,000,000 | reused |
| R2 | outer eight-cell table removed | 272,055,765 | to 500,000 | training since 16:15 on 15 December |

## Log

- 15 Dec 15:54. Assignment read. Branch `exp/stream-j-tuple-optimisation` made from Stream F's branch.
- 15 Dec 16:10. J3: `NTUPLE_SMALL_STRIPS` (both, top, middle, none) added; 12 new tests and the whole suite (346) pass; commit `1e61cc7`.
- 15 Dec 16:14. Preflight and 3,000-game smoke runs of R2, R3 and R4 pass.
- 15 Dec 16:15. R2 started. The outer eight-cell table goes first of the two because both strip-and-a-cell nine-cell tables contain it, which makes its removal the more informative question before any measurement; the diagnostics run beside it.
- 15 Dec 16:17. J1.1: the 13 tables verified in code, both reference checkpoints and the original manifests.
- 15 Dec 16:20. J2.1: 195 eight-cell and 261 nine-cell shapes enumerated, agreeing with a brute-force count.
