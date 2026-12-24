# Stream L: progress

Learning from disagreements at depth 3. The assignment is dated 24 December 2026; the frozen plan is `plan.json`.
Times are GMT on the MacBook (Apple M4, 10 threads, 16 GB).

## State

| Step | State |
|---|---|
| Branch | `exp/stream-l-disagreement-learning`, from Stream K's `b6afeac` |
| L0: Stream K's records rebuilt | done: every figure on record reproduced (`dataset.py`, `data/l0.json`) |
| Plan frozen | done, `16c5e98`, before any gate was fitted or any new game played |
| L1: gates at the first disagreement | done: no learned gate qualifies; the margin rule is a diagnostic only (`L1_REPORT.md`) |
| L2: new futures from the first disagreement | pilot done (128 roots, 4,096 branches): no arm ahead of Split512; not expanded (`data/l2-pilot.json`) |
| L3: correction to frozen P7 | done: arms A, B, C all below P7 on the 512 development arrivals; B worse at 50,000 and 100,000; none advances (`data/l3.json`) |
| L4: whole games | not run: no arm met the advance rule; seeds 6,500,000 to 6,501,999 unused |
| Tests | Stream L 30 of 30; repository 346 of 346 |
| Report | `REPORT.md` |

## Log

**24 December, 10:23. Start.** Tree clean, `origin/exp/stream-k-short-switch` at `b6afeac`, no Stream L branch
locally or on the remote; branch made with `git switch --no-track -c`. The four checkpoints hash to their pinned
digests. Read: Stream K's manifest, plan, report, player and tests; Stream J's manifest and report (P7); the
residual, search-teacher, fine-fit and rollout reports, including those on `origin/exp/tower-b8-c-g`.

**10:35. L0.** `dataset.py` loads Stream K's run files only if their sha256 is the committed one, joins K0 and K1
game for game, checks the starts, the window entries and the non-arrivals, and reproduces every figure on record
(arrivals 3,585 / 3,626, disagreements 3,255 / 3,277, hits, final scores, the margin rule's 4,384 selections, +48
hits and +2,345 points, the pooled survival split, D566 from K1's exits). The 6,532 first disagreements fall on
2,267 distinct boards up to symmetry.

**10:40. Two findings before the plan.** The rare chain512 positions check out from the committed files: 45 source
games, 44 distinct boards, 0 hits by P7 at 6.4M, 33 by Split512. Stream K's seed ledger was wrong about 800,000 to
999,999 (`scripts/stage8.py` used 800,000 to 800,999), so Stream L's new seeds are in 6,000,000 to 6,999,999,
which nothing uses. Main then P7 through Stream K's player equals Stream J's saved P7 games in 20 of 20.

**10:42. Plan frozen** (`plan.json`, `16c5e98`). `selectors.py` is named `gates.py` here: a module of that name
shadows Python's own `selectors` once the folder is on the path.

**10:45 to 10:52. L1.** `gates.py`: ridge and boosting gates under five grouped folds with the setting chosen
inside each training fold, and transfer A to B and B to A. Out of fold, pooled: ridge +225 points an arrival
[-3,111, +3,561], boosting +1,015 [-2,519, +4,549], the margin rule +2,345 [-1,630, +6,320], a random switch at
ridge's rate -63. Transfer: ridge +232 and -413, boosting -35 and +212. No learned gate qualifies. The margin rule
on K2's window gains nothing (-282). The margin gate played online equals the historical path it chooses in 64 of
64 games. `L1_REPORT.md`.

**10:55 to 11:47. L2 pilot.** `counterfactual.py run pilot`: 128 roots (64 a panel), each restored to its recorded
first disagreement (board, mass and both value vectors equal in 128 of 128) and its own future replayed (R0 equals
K0 and RW equals K1 in 128 of 128), then 8 new futures under R0, R1, R8 and RW; 4,096 branches, 2,937 s on 10
shared threads. Pooled, against R0: R1 -2.25 points of conversion [-5.53, +1.04] and -1,511 points to the first
32768 or the end; R8 -0.39 [-3.63, +2.85], -233; RW +2.34 [-1.28, +5.97], +1,598 [-823, +4,019]. To the end of the
game (2 futures a root): R1 -21,232 [-40,925, -1,540], R8 -10,328, RW -8,771 [-33,658, +16,116]. RW by panel: A
+3.71 points, B +0.98. The original futures do not carry over: where K1 alone made the tile originally the new
futures give RW +1.6 points, where K0 alone did +4.3; correlation over roots -0.04. An arm named on half a root's
futures and scored on the other half gains nothing (-0.39 points for R0 or RW).

**11:48. L2 is not expanded.** The rule asks for a conversion difference positive on both panels and a pooled
full-score difference that is not negative. R1 and R8 are negative pooled; RW is positive on both panels in
conversion but its full-score estimate is -8,771. No named uncertainty would change the training target: the
plan's reading is "unstable", so L3 leans on model-based targets from natural P7 play and L3-C is reported as a
single-action ablation.

**11:10 to 11:55. L3 code and parity.** `residual.py` (the eight hashed tables and the corrected search),
`train.py` (arms A, B, C), `evaluate.py` (screens, chain512, report). With a table of zeros the corrected player
equals unmodified P7 on 128 of 128 gate arrivals (57,050 corrected searches), 128 of 128 chain512 boards against
Stream J's saved results, and 45 of 45 rare positions (`data/l3-parity.json`). P7 takes no stage from the state it
is read from (`stage_exponent` 0), so an afterstate's value needs only the afterstate. Stream L's tests: 30 of 30
pass (`test_data.py` 14, `test_replay.py` 8, `test_residual.py` 8).

**11:48. Power.** The laptop has been on battery since about 10:55 (48% at 11:48). Every run is in shards and
resumes from them with the same command.

**11:57 to 12:13. Interruption.** A VS Code update ended the session and its background jobs (the natural
positions at 768 of 1,536 training games, the Split512 baseline part finished). Restarted as one detached queue,
`queue.sh`, which skips finished steps and resumes the rest from their shards. The laptop was on battery
from about 10:55 to about 12:50 and may have slept; the queue carried on by itself.

**12:49 to 13:12. L3 pilots.** Natural positions: 1,298 training arrivals, 217 held-out, 542 development (the
first 512 used), 540 second block. A (10,000 continuations, 19 s), B (10,000, 43 s), C (1,024 roots; labels 1,020
s). Development screens against P7's 69.5%: A 64.5% (-5.1 points [-10.7, +0.5]), B 66.8% (-2.7 [-8.2, +2.7]),
C 65.4% (-4.1 [-9.5, +1.3]). Only B is inside the viability rule.

**13:09. Arm C's first run diverged** (largest correction 3 × 10^17): a root whose two moves rest on almost the
same leaves gave a direction of vanishing norm, and the step divides by it. Fixed in `02fb85a`: such a root is
skipped (9 or 10 of 1,024 a pass) and no cell moves by more than 500 a step. The labels were kept; the table was
refitted (largest correction 8,806) and the screen above is of the refitted table. The first run's log is
`logs/train-C-1024-first-run.log`. STEP 0.25 and 16 passes are choices of the implementation, set before any
screen.

**13:15 to 13:40. B at 50,000 and 100,000** (each from zeros, two rounds): 63.9% (-5.7 [-11.3, -0.0]) and 61.7%
(-7.8 [-13.5, -2.1]). No arm is viable at its last size, so A and C were not enlarged, no correction was finished
to the end of the game or run on the second block, and L4 is not run. Chain512 (3,129 boards) against P7's 73.4%:
A +0.1 points, B at 10,000 +0.6, C -1.2, B at 100,000 -2.3 [-4.4, -0.3]; rare positions 0 of 45 for every
correction (Split512 33).

**13:41 to 14:20. Second block, baselines only.** P7 and Split512 from the 540 second-block arrivals, finished to
the end: 74.6% each; compact P7 minus Split512 in final score +476 [-18,680, +19,630] (development -3,448
[-23,610, +16,710]). A use of the second block the plan did not list: it was meant for an advancing arm.

**14:25. Checks.** Whole games from the deal through `residual.play` with a table of zeros equal Stream J's saved
P7 games in 16 of 16 (the path L4 would take). Stream L's tests 30 of 30 on the final code; the repository's 346
of 346. `REPORT.md` written.
