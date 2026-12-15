# Stream G: from-scratch training distribution

Branch `exp/tower-b8-c-g`. Trainer change in `f4ec6d0`; Stream B8/C in `596f503`. Run on the tower (AMD Ryzen 7 9850X3D,
8 cores / 16 threads, 27 GB) from 14 December 2026, 19:12 to 15 December 2026, 08:55. ± is one standard error, paired
game for game (or arrival for arrival) on the same seeds. The reference player and the champion were not changed.
No reference checkpoint was overwritten. No training used evaluation arrival boards. The final evaluation seeds
200,000 to 209,999 were not touched. Nothing here is adopted as a new player.

## Answers

- **Does increasing synthetic late-start frequency help? No.** Late40 (40% synthetic 8192 late starts) trails the
  control at every equal-games age. At 1M it is −10.6k ± 5.7k greedy alone and −2.0 ± 1.1 points on chain. At 500k it
  looked ahead at equal transitions: late40@500k against control@400k gave +14.6k ± 4.9k greedy and +4.6 ± 1.2 chain.
  That edge did not last. Late40@1M against control@900k (9.36B against 9.34B transitions) gives −6.9k ± 5.6k greedy and
  −1.0 ± 1.2 chain. Nor does it help late play, the thing it trains more of: at 1M it is −1.1 ± 1.2 and −2.4 ± 1.2 points on the two
  quarters and −5.4k ± 2.6k after the 32768, at equal games. (Late benchmarks were not run for the control at 900k, so
  there is no equal-transition late comparison.)
- **Do genuine quarter restarts help? Not enough to matter.** Quarter20 (20% synthetic plus 20% restarts from real
  quarter arrivals) gains on the benchmark it is closest to, chain, at every age: +3.3, +4.2, +2.2 and +1.8 points at
  300k, 500k, 1M and 2M, at equal games, each ± 1.1 to 1.2. That gain does not carry over to:
  - chain512 (−1.5 ± 1.0 at 2M);
  - the original or independent quarter (+0.4 ± 1.2 and −0.7 ± 1.1 at 1M; −1.0 ± 1.1 and +0.6 ± 1.1 at 2M);
  - play after the 32768 (+1.4k ± 2.6k at 1M, +23 ± 2,528 at 2M);
  - whole games (greedy alone −5.4k ± 6.1k, Main + arm −6.0k ± 4.7k at 2M).
- **Which start distribution learns most efficiently?** None, clearly. Per transition, quarter20's chain lead persists
  (+1.6 ± 1.1 against control@1.7M at 2M), and nothing else does. Per game, the control is best on whole games. Late40
  was most efficient per transition at 500k only. The three arms reach 2M (or 1M) with weight visitation within 0.4
  points of each other (22.8 to 23.2% at 1M).
- **Does extra late-game training damage early play?** Early in training, at equal games, yes: at 300k quarter20's
  ordinary games reached 16384 52.8% of the time against the control's 61.8%. Greedy alone was −27k for quarter20 and
  −23k for late40. At equal transitions, no. The deficit is about the ordinary games the arm did not play, and it
  shrinks with training:
  - quarter20@500k against control@400k: +3.5k ± 4.8k;
  - at 2M, quarter20 is −5.4k ± 6.1k at equal games and +3.6k ± 6.1k at equal transitions;
  - standalone 16384 rates at 2M: 84.5% against 85.0%.
- **Does any benefit persist at equivalent transitions?** Only quarter20's chain gain, at +1.6 to +3.2 points across
  four control ages (not independent comparisons), with chain512 mixed in sign. Late40's 500k edge reversed by 1M.
- **Is a maturity run justified? No.** No arm separated from the control on whole games or on more than one late
  benchmark at 2M. A maturity lineage (G8) would cost another 24 h to chase a +1.8 ± 1.1 point gain on one benchmark.
  It was not run.

## Arms

All arms use seed 42 and are trained from zero weights. Each uses the original Split512 recipe (8x6 network, small three
tables, temporal coherence, split512 downgrade at 16384) in 100,000-game sessions. Each session resumes `latest.npz`,
and all start pools are empty when a session begins (the original convention). Each game draws its start category once:

| Arm | Synthetic 8192 late start | Genuine quarter restart | Ordinary start |
|---|---:|---:|---:|
| control | 20% | 0 | 80% |
| late40 | 40% | 0 | 60% |
| quarter20 | 20% | 20% | 60% |

A genuine restart is drawn from a pool. The pool holds the first board of an ordinary training game that has a 16384,
an 8192 and a 4096 and no 32768 (`is_quarter_arrival`). It is a FIFO of 10,000 boards, used once it holds 256. The
restarted game begins from that board as it is, with no extra tile; rewards count from zero. Restarted games and
synthetic games do not donate. If the chosen pool is empty, the game starts ordinarily. Synthetic late starts are the
trainer's existing `LATE_START_TILE=8192` mechanism.

Learning rate, the original schedule: 0.02 to 3.3M, then a coherence reset (never reached here).

Tests (`test_g.py`, 6 pass) check:
- the arrival test against plain Python;
- that the harvest is the first arrival and changes no move;
- that a restart has no extra spawn;
- exclusive categories, fallback when a pool is empty, and no donation from restarts;
- that with the option off, play is identical to the original;
- the settings validation.

## Learning curves (`logs/learning-curves.log`, `logs/compare-*.log`)

Greedy: 2,000 whole games at depth 1, seeds 600,000 to 601,999.
- "Alone": the checkpoint plays the whole game.
- "Main + arm": Main (4.8M) plays to the first 16384, then the checkpoint.

chain and chain512: the benchmarks' arrivals (3,303 and 3,129, from seeds 300,000 onward), played to the first 32768
at depth 3 by the checkpoint alone.

| Arm | Games | Transitions | Greedy alone | 16384 / 32768 | Main + arm | chain | chain512 |
|---|---:|---:|---:|---|---:|---:|---:|
| control | 200k | 1.28B | 250,189 ± 2,431 | 57.2% / 0.1% | 317,974 | 1.0% | 1.0% |
| control | 300k | 2.23B | 295,640 ± 3,172 | 66.0% / 9.2% | 351,040 | 39.7% | 61.4% |
| control | 400k | 3.29B | 320,233 ± 3,377 | 71.7% / 13.1% | 368,822 | 51.2% | 66.2% |
| control | 500k | 4.42B | 341,190 ± 3,666 | 74.7% / 16.4% | 383,386 | 54.8% | 67.7% |
| control | 800k | 8.07B | 384,731 ± 3,912 | 82.0% / 24.2% | 408,263 | 64.3% | 69.7% |
| control | 900k | 9.34B | 394,617 ± 4,053 | 82.8% / 26.1% | 415,251 | 63.2% | 68.9% |
| control | 1M | 10.63B | 398,298 ± 3,993 | 83.2% / 26.8% | 419,436 | 64.2% | 70.0% |
| control | 1.7M | 19.92B | 417,255 ± 4,186 | 85.0% / 30.8% | 439,428 | 67.2% | 73.5% |
| control | 2M | 23.96B | 426,330 ± 4,306 | 85.0% / 32.8% | 442,131 | 67.0% | 73.4% |
| late40 | 300k | 1.89B | 272,259 ± 3,072 | 58.8% / 7.0% | 346,038 | 21.9% | 56.4% |
| late40 | 500k | 3.82B | 334,794 ± 3,638 | 72.5% / 15.6% | 382,092 | 55.8% | 64.8% |
| late40 | 1M | 9.36B | 387,670 ± 3,945 | 82.4% / 24.6% | 412,523 | 62.1% | 69.4% |
| quarter20 | 300k | 1.82B | 268,520 ± 2,816 | 58.9% / 4.9% | 335,582 | 43.0% | 59.7% |
| quarter20 | 500k | 3.53B | 323,771 ± 3,361 | 71.3% / 13.4% | 368,684 | 58.9% | 66.2% |
| quarter20 | 1M | 8.68B | 388,787 ± 3,913 | 82.2% / 24.9% | 422,463 | 66.4% | 71.9% |
| quarter20 | 2M | 19.89B | 420,896 ± 4,357 | 84.5% / 32.8% | 436,087 | 68.8% | 71.9% |
| reference (seed 42 at 6.6M) | | | 468,141 ± 4,343 | 90.9% / 39.6% | 476,400 | 71.4% | 75.3% |

At 2M the control is still 41.8k ± 5.9k behind the reference on greedy alone and 4.3 ± 1.1 points behind on chain.
It is still improving: +9k greedy from 1.7M to 2M.

## Arm minus control

**At equal games:**

| Arm | Games | Greedy alone | Main + arm | chain (points) | chain512 (points) |
|---|---:|---:|---:|---:|---:|
| late40 | 300k | −23.4k | −5.0k | −17.8 ± 1.1 | −5.0 |
| late40 | 500k | −6.4k ± 5.2k | −1.3k | +1.1 ± 1.2 | −2.8 ± 1.1 |
| late40 | 1M | −10.6k ± 5.7k | −6.9k ± 4.4k | −2.0 ± 1.1 | −0.6 ± 1.1 |
| quarter20 | 300k | −27.1k | −15.5k | +3.3 ± 1.2 | −1.8 |
| quarter20 | 500k | −17.4k | −14.7k | +4.2 ± 1.2 | −1.5 |
| quarter20 | 1M | −9.5k ± 5.6k | +3.0k ± 4.5k | +2.2 ± 1.1 | +1.9 ± 1.0 |
| quarter20 | 2M | −5.4k ± 6.1k | −6.0k ± 4.7k | +1.8 ± 1.1 | −1.5 ± 1.0 |

**At about equal environment transitions** (`logs/compare-equal-transitions.log`). Transitions are all training moves,
in every category.

| Arm | Control | Transitions | Greedy alone | Main + arm | chain | chain512 |
|---|---|---|---:|---:|---:|---:|
| late40@500k | control@400k | 3.82B vs 3.29B | +14,561 ± 4,931 | +13,270 ± 3,604 | +4.6 ± 1.2 | −1.3 ± 1.2 |
| late40@1M | control@800k | 9.36B vs 8.07B | +2,939 ± 5,564 | +4,260 ± 4,318 | −2.2 ± 1.1 | −0.3 ± 1.1 |
| late40@1M | control@900k | 9.36B vs 9.34B | −6,947 ± 5,586 | −2,728 ± 4,379 | −1.0 ± 1.2 | +0.5 ± 1.1 |
| quarter20@500k | control@400k | 3.53B vs 3.29B | +3,538 ± 4,782 | −138 ± 3,355 | +7.7 ± 1.2 | +0.0 ± 1.1 |
| quarter20@1M | control@800k | 8.68B vs 8.07B | +4,055 ± 5,576 | +14,200 ± 4,412 | +2.1 ± 1.1 | +2.3 ± 1.1 |
| quarter20@1M | control@900k | 8.68B vs 9.34B | −5,830 ± 5,612 | +7,212 ± 4,474 | +3.2 ± 1.1 | +3.0 ± 1.1 |
| quarter20@2M | control@1.7M | 19.89B vs 19.92B | +3,641 ± 6,065 | −3,341 ± 4,785 | +1.6 ± 1.1 | −1.6 ± 1.1 |

The 500k rows favour the arm. In both, the control has fewer transitions (3.29B against 3.53B and 3.82B), and the curve
is steep there (control 400k to 500k: +21k greedy). The best-matched rows are late40@1M against control@900k and
quarter20@2M against control@1.7M (within 0.3%). In both, nothing exceeds 1.5 standard errors.

## Late-game benchmarks (`logs/compare-late-*.log`)

Each benchmark is played by the checkpoint alone at depth 3:
- **Quarter**: the original q4 arrivals, 3,585 boards from seeds 0 to 3,999, played to the first 32768.
- **Independent quarter**: q4b, 3,626 arrivals from seeds 300,000 onward, played to the first 32768.
- **After the 32768**: mean final score of the 2,313 post-32768 games (boards from the q4 games).

| Arm | Games | Quarter | vs control | Independent quarter | vs control | After 32768 | vs control |
|---|---:|---:|---:|---:|---:|---:|---:|
| control | 1M | 56.9% | | 57.2% | | 693,726 | |
| quarter20 | 1M | 57.3% | +0.4 ± 1.2 | 56.6% | −0.7 ± 1.1 | 695,132 | +1,407 ± 2,552 |
| late40 | 1M | 55.8% | −1.1 ± 1.2 | 54.9% | −2.4 ± 1.2 | 688,375 | −5,351 ± 2,583 |
| control | 2M | 61.3% | | 61.0% | | 705,514 | |
| quarter20 | 2M | 60.3% | −1.0 ± 1.1 | 61.6% | +0.6 ± 1.1 | 705,536 | +23 ± 2,528 |
| reference 6.6M | | 64.5% | | 65.0% | | 715,878 | |

At 1M, both arms are about 7.7 points below the 6.6M reference on both quarters and about 21k below it after the
32768. By 2M, the control has closed half of that gap: 3.2 ± 1.2 and 4.0 ± 1.1 points, and 10.4k ± 2.5k. Quarter20 is
no closer: 4.2 ± 1.1, 3.4 ± 1.1 and 10.3k ± 2.5k. On these benchmarks, the gap closes with ordinary training, not with
genuine restarts.

## Training distribution and pool use (`logs/summary-final.log`, per 100,000-game block)

Cumulative, by start category:

| Arm | Games | Ordinary | Synthetic | Quarter restart | Transitions: ordinary / synthetic / quarter |
|---|---:|---:|---:|---:|---|
| control | 2M | 1,604,872 (80.2%) | 395,128 (19.8%) | | 20.95B / 3.02B (87.4 / 12.6%) |
| late40 | 1M | 605,512 (60.6%) | 394,488 (39.4%) | | 6.77B / 2.58B (72.4 / 27.6%) |
| quarter20 | 1M | 622,809 (62.3%) | 197,785 (19.8%) | 179,406 (17.9%) | 6.86B / 1.28B / 0.53B (79.1 / 14.8 / 6.1%) |
| quarter20 | 2M | 1,226,700 (61.3%) | 395,995 (19.8%) | 377,305 (18.9%) | 15.56B / 2.99B / 1.34B (78.2 / 15.0 / 6.7%) |

**Realised start shares.** These fall below the targets early in each session, while the pools fill; a game whose pool
is empty starts ordinarily.
- In the first 100,000 games, quarter20 made 3.0% restarts: its pool reached only 566 boards, because few ordinary games
  reached a quarter arrival yet.
- From 500k on, quarter20's restarts are 19.4 to 20.0% of games in each block.
- Synthetic starts are 19 to 20% (control, quarter20) and 38 to 40% (late40) throughout.

**Quarter pool.** From about 400k the pool is full (10,000 boards) by the end of every session. At 2M, a session adds
about 41,900 boards and evicts about 31,900. Across the 2M-game session, boards were used a mean of 0.47 times:
- the retired (evicted) boards 0.55 times, with 58% never used;
- the 10,000 still in the pool 0.22 times, with 81% never used;
- the most-used board, 4 times.

A restart is short: 124k rewards and 4,200 moves on average at 2M, against 398k and 14,700 for an ordinary game. So
restarts were 19% of games but 6.7% of transitions.

**Ordinary games** reached a 16384 / 32768 in training at 2M: control 85.6% / 32.4%, quarter20 84.7% / 32.0%.

**Visitation** (weights not zero, of 288,832,981):

| Games | control | late40 | quarter20 |
|---|---:|---:|---:|
| 100k | 10.41% | 10.38% | 10.36% |
| 500k | 18.71% | 18.99% | 18.66% |
| 1M | 23.03% | 23.18% | 22.81% |

## Throughput, memory, compute

The arms trained one at a time, round robin by 100,000-game session, on 8 threads (`NTUPLE_THREADS=8`). Evaluations ran
beside them, niced, on CPUs 8 to 15 (CPUs 0 to 7 for the 2M late benchmarks).

| Arm | Games | Session wall (sum) | CPU hours | Games a second, per session (lowest to highest) | Peak memory |
|---|---:|---:|---:|---|---:|
| control | 2M | 5.3 h | 38.0 | 77 to 179 | 8.47 GB |
| late40 | 1M | 2.4 h | 16.8 | 92 to 238 | 8.47 GB |
| quarter20 | 2M | 4.3 h | 29.9 | 95 to 231 | 8.53 GB |

Speed never fell below 40 games a second. Memory stayed below 9 GB of 27. No session failed (every exit code was 0;
`logs/train-*.log`). Quarter20 cost 21% less CPU than the control for the same games, because its restarts are short.
Evaluation: each `eval.sh` takes about 5 minutes; each `eval-late.sh` 60 to 80 minutes beside training, mostly the post-32768 games.

## Ancestry

Each G network is a lineage of its own from zero weights: control and quarter20 have 2M games, late40 has 1M. The
"Main + arm" composite uses Main (4.8M games) to the first 16384, so it carries 4.8M plus the arm's games. The
reference used for scale is Split512 seed 42 at 6.6M games (its own lineage).

## Negative, skipped and aborted

- **Late40** was stopped at 500k (21:58) with no promotion signal at equal games. At 06:10 it was re-extended to 1M as
  one bounded check of its 500k equal-transition edge. The edge did not persist. Its late benchmarks were run at 1M.
- **No G8 maturity run**, because no arm separated at 2M.
- **No paired whole-game (1,000 game) evaluation at 2M**, because there was no candidate to separate.
- **Late benchmarks** were run at 1M and 2M only, and for late40 at 1M only. They were not run at 300k or 500k, or for
  the control at 900k.
- **No arm beyond 2M**, and no other seeds. Every arm is seed 42 only, so these are single-seed comparisons: an arm
  difference includes seed-path variation that a second seed would be needed to separate.
- **The control's first session (0 to 100,000) is dirty.** It ran from an uncommitted working tree on base `7e8deda`
  (the quarter-restart code before it was committed as `f4ec6d0`; the manifest records `git_dirty: true`). With
  `QUARTER_START_FRACTION=0` the code path is the original trainer's. Before any arm ran, a 3,000-game single-thread
  run with the option off was bit-identical to `7e8deda`'s trainer; see also the test
  `test_with_it_off_play_games_is_the_original`. Every later session of every arm is `f4ec6d0`, clean.
- **The control is a fresh seed 42 run**, not an existing lineage. Seed 44 has no checkpoints below 3.3M, so it could not
  serve as a matched control.
- **The 2M late benchmarks ran on CPUs 0 to 7**, through a copy of `eval-late.sh` with the CPU set changed, while CPUs 8
  to 15 were busy. Results do not depend on the CPU set.

## Reproduce

See `MANIFEST.md` for commits, settings, hashes and seed ranges.

    uv run pytest experiments/stream-g/test_g.py -q
    bash experiments/stream-g/g.sh 100000 500000 > experiments/stream-g/logs/g.log 2>&1        # all arms to 500k
    ARMS="control quarter20" bash experiments/stream-g/g.sh 600000 1000000 > experiments/stream-g/logs/g-1M.log 2>&1
    ARMS="control quarter20" bash experiments/stream-g/g.sh 1100000 2000000 > experiments/stream-g/logs/g-2M.log 2>&1
    ARMS=late40 bash experiments/stream-g/g.sh 600000 1000000 > experiments/stream-g/logs/g-late40-1M.log 2>&1
    bash experiments/stream-g/eval.sh TAG CHECKPOINT        # extra ages: control 200k, 400k, 800k, 900k, 1.7M; reference
    bash experiments/stream-g/eval-late.sh TAG CHECKPOINT   # control, quarter20 at 1M and 2M; late40 at 1M
    uv run python experiments/stream-g/compare.py 300k 500k 1000k 2000k
    uv run python experiments/stream-g/compare_late.py 1000k 2000k
    uv run python experiments/stream-g/summary.py --visitation 1000000
