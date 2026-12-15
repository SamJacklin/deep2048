# Tower programme progress (B8 -> C -> G)

Branch: exp/tower-b8-c-g (from streamb/gameplay-tower 7e8deda). Started 2026-12-14 18:49 GMT.
Budget: B8+C 4 h initial (used ~0.4 h, closed), G 24 h from 19:12.

## Current (07:50 15 Dec: training finished; last late benchmarks running)
All training done: control and quarter20 at 2M, late40 at 1M. Running: eval-late control-2000k (CPUs 0-7, task bzpkyf9zo),
eval-late late40-1000k (CPUs 8-15, task bgclxgzmt). Then: fill REPORT late table, commit, push exp/tower-b8-c-g, stop.
Resume rule: g.sh FROM TARGET skips sessions already done (train.sh reads latest.npz's games_played).

## Completed
- Setup: chain/chain512 files from origin/exp/stream-a-search-audit, sha256 match MANIFEST (18:50).
- B8.0 (18:50-18:55): milestone bug latent, 0 affected rows in all 5 rollout files; 48/48 continuations replay
  exactly; Stream B README amended (B6 r, last-quarter wording); guard added to rollouts.py.
- B8.2 screen (18:53-19:11): chain and chain512, ref/once/sparse/all. Outcome C (neither sparse policy helps). B8 closed;
  no independent-quarter extension (no positive signal).
- C4 checks: parity 400/400 bit-exact, gradients 924/924, slow search 3/3.
- C1/C5: 1,068 pairs / 499 games; no model beats M0 on held-out loss; M2 not better than M1; C6 candidate not built.
  C closed (19:00).
- G5 tests: 6/6 pass; trainer bit-identical to 7e8deda with G2 off (3,000-game single-thread run); G2 smoke run
  (from a copy of the mature network, scratch dir, deleted) exercised pool growth, activation, eviction, categories.
- G3: seed 44 has no checkpoints below 3.3M -> fresh matched seed 42 control (G0) on the tower.

## Remaining
Late tables (2M; late40 1M) into stream-g/REPORT.md, commit, push.

## Active processes
eval-late control-2000k (bzpkyf9zo), eval-late late40-1000k (bgclxgzmt). No training.

## Decisions
- B8: Outcome C, closed without extension (19:11).
- C: no signal beyond M1; no gameplay candidate; closed (19:05).
- G: seed 42 + fresh control; arms run one at a time, round robin by 100k sessions; evals niced on CPUs 8-15.
- 20:41 300k evals (logs/compare-300k.log): late40 behind control everywhere (chain -17.8 ± 1.1); quarter20 chain +3.3 ± 1.2
  but greedy alone -27k, composite -15k, ordinary-game 16384 reach 52.8% vs 61.8%. Transitions in 200-300k block:
  control 956M, late40 844M, quarter20 730M. Both continue to 500k (G6: every valid arm gets 500k).
- 21:56 all arms at 500k (logs/compare-500k.log, summary-500k.log). Equal games: late40 chain +1.1 ± 1.2, chain512 -2.8 ± 1.1,
  greedy -6.4k; quarter20 chain +4.2 ± 1.2, chain512 -1.5, greedy -17.4k, composite -14.7k. Transitions: control 4.42B,
  late40 3.82B, quarter20 3.53B. quarter20@500k vs control@400k (3.29B): greedy +3.5k, composite -0.1k, chain +7.7,
  chain512 0.0.
- DECISION 21:58 (G7): quarter20 and control to 1M; late40 stopped at 500k (no promotion signal).
- 00:20 both at 1M (logs/compare-1M.log): quarter20 vs control chain +2.2 ± 1.1, chain512 +1.9 ± 1.0, composite +3.0k ± 4.5k,
  alone -9.5k ± 5.6k; transitions 8.68B vs 10.63B. vs control@800k (8.07B): chain +2.1, chain512 +2.2, composite +14k, alone +4k.
- DECISION 00:22 (G7): quarter20 = principal arm, to 2M with the matched control. 1M quarter/q4b/post32 evals on CPUs 8-15.
- 02:58 1M late benchmarks (logs/compare-late-1M.log): quarter20 vs control quarter +0.42 ± 1.16, q4b -0.66 ± 1.14,
  post32 +1,407 ± 2,552 -> no gain beyond chain/chain512. Both ~7.7 pts below the 6.6M reference on quarter.
- 05:58 both at 2M (logs/compare-2M.log): quarter20 vs control chain +1.8 ± 1.1, chain512 -1.5 ± 1.0, greedy -5.4k, composite -6.0k.
  Equal transitions (logs/compare-equal-transitions.log): quarter20@2M vs control@1.7M all within 1.5 se (chain +1.6 ± 1.1).
- DECISION 06:10: no G8 maturity run; no 2M whole-game run (no separation). late40 extended to 1M (one bounded check: equal-
  transition evidence at 500k was positive, +14.6k greedy, +4.6 chain vs control@400k, biased by 14% fewer control moves).
  2M late benchmarks running on CPUs 0-7 (logs/eval-late-*-2000k.log).
- 07:40 late40@1M (logs/compare-1M-late40.log, compare-equal-transitions.log): -10.6k greedy, -2.0 ± 1.1 chain vs control@1M; vs control@900k (9.36B vs 9.34B) -6.9k, -1.0 ± 1.2. The 500k edge did not persist. Running eval-late late40-1000k (CPUs 8-15) for q4/q4b/post32.
