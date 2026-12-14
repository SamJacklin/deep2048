# Tower programme progress (B8 -> C -> G)

Branch: exp/tower-b8-c-g (from streamb/gameplay-tower 7e8deda). Started 2026-12-14 18:49 GMT.
Budget: B8+C 4 h initial (used ~0.4 h, closed), G 24 h from 19:12.

## Current
G: round-robin training, control / late40 / quarter20, seed 42, to 500k (experiments/stream-g/g.sh, log logs/g.log,
per-arm logs logs/train-ARM.log). Evaluations at 300k and 500k launched by g.sh (logs/eval-ARM-Nk.log).
Reference evaluation (logs/eval-ref-6.6M.log) running.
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
G 100k review (start distribution, pool, visitation), 300k/500k evaluations, promotion to 1M / 2M per G7, reports.

## Active processes
bash g.sh (background task bgtjqtf7e); eval.sh ref (background task b4thr9j55).

## Decisions
- B8: Outcome C, closed without extension (19:11).
- C: no signal beyond M1; no gameplay candidate; closed (19:05).
- G: seed 42 + fresh control; arms run one at a time, round robin by 100k sessions; evals niced on CPUs 8-15.
