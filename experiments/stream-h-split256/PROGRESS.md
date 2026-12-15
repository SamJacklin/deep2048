# Stream H (Split256 maturity) progress

Branch exp/stream-h-split256 (from exp/tower-b8-c-g 757ea5a). Started 2026-12-15 ~09:10 GMT on the tower. Budget 24 h.

## Current
Training stream-h-split256-42 from 1M to 6.6M (task b8roa413y, log logs/train.log; ~106 games/s, ~16 min a session).
watch.sh 1500000 2000000 (logs/watch-2M.log): evaluates each snapshot as it completes (eval.sh; at 2M also late, d3 1,000, anatomy).
Resume rule: `bash experiments/stream-h-split256/train.sh 6600000` resumes from checkpoints/ntuple/stream-h-split256-42/latest.npz.

## Completed
- Found: tower has only experiments/methods-8x6-scratch-stall-small-three-split256/ (manifest, history, train.log,
  evaluations). MacBook has checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split256/{games_1000000,latest}.npz
  (both sha256 e466ff19…, 3,465,999,620 bytes) + methods.json. Original run: Apple M4, commit ea6ac9c (sessions
  500k-1M), 891d9eb/81e31fb earlier.
- MacBook also has original split512 at 0.5M, 1M, 2M, 3.3M, 4.6M, 5.2M (tower has 5.6M, 6.1M, 6.6M).
- Trainer diff ea6ac9c..HEAD: three opt-in features (GOAL late starts, UPDATE_ALL, QUARTER_START), defaults off.

## Active processes
train.sh (b8roa413y), watch.sh for 1.5M/2M.

- H0 (13:10-13:30): rsync of latest.npz: sha256 e466ff19… = MacBook = README's games_1000000. Full resumable checkpoint:
  weights + coherence_errors + coherence_abs_errors (288,832,981 each, finite, |E| <= A, same nonzero pattern as the
  weights: 66,640,837), metadata 1,000,000 games / 10,623,593,642 moves / rate 0.02 / tc; features split256, the same
  tuples and small tables as split512. History ends at 1,000,000 / 10,623,593,642.
- Identity (logs/identity.log): old trainer (ea6ac9c worktree) and current, 1,000 games single-thread from the 1M
  checkpoint: weights, both coherence sums, metadata and history identical.
- Preflight (logs/preflight.log): 60 original settings, 0 differences (GUIDE_MARGIN_HIGH inf written as null); new
  settings at their off values.
- Rule check (logs/rulecheck.log): split256 and split512 layouts carry their own rule; values equal own-rule rebuild 2000/2000.
- Depth 3 parity (logs/d3-parity.log): whole.py + Main's cached handovers reproduces the champion's saved d3 games 16/16.
- Original split512 copied from the MacBook (13:40): 1M bbda9142…, 2M 81b590e9…, 3.3M 7d173d6e…, 4.6M 5cad7af0…,
  5.2M 41c455bb…; all 8 local split512 files match the MacBook's sha256 (tower's 5.6M/6.1M/6.6M too).
- stall.py reproduces split512's stalls (3.3, 4.6, 5.6, 6.6M) and would-have points (5.2, 6.1M); split256 to 1M: no
  criteria met.

## Decisions
- Training started 13:28 from a copy (checkpoints/ntuple/stream-h-split256-42/latest.npz); the 1M evaluation runs beside
  the first sessions (the 1M file itself is preserved, so the gate is not affected: a broken 1M network would stop it).
- 14:05 1M evaluations (logs/compare-1M.log, 4,000 greedy seeds 600,000+): s256 vs original s512 at 1M: alone +1,092 ± 3,964,
  Main+net -570 ± 3,222, 16384->32768 level; chain -8.4 ± 1.2, chain512 -8.1 ± 1.1 (depth 3). G control at 1M matches s512.
- 14:15 depth dependence (logs/chain-depth1-1M.log, searchvar-1M.log): chain / chain512 at depth 1: s256 54.7 / 61.4,
  s512 54.8 / 62.4 (level); depth 2: 56.6 / 58.6 vs 63.2 / 66.7; depth 3: 57.0 / 62.1 vs 65.4 / 70.2. BOUNDARY=0 at
  depth 3 changes nothing (57.0 and 65.4): not the boundary reading. Search helps split256 far less at 1M.
- DECISION 14:20: depth 3 whole-game screens at 1M for both (1,000 seeds each) to see whether the chain gap is in whole games.
- 15:05 depth 3 whole games after Main, seeds 0-999 (logs/d3-s*-1000k.log): s256@1M 492,235 ± 5,573, s512@1M 507,669 ±
  5,925; paired -15,434 ± 7,414; 32768 rate 42.2% vs 44.9% (-2.7 ± 2.2). Champion (6.6M) on these seeds 561,258.
  Coarse screen, but the chain deficit shows in whole games at depth 3 too. Training continues (H6: at least 3.3M).
- 15:10 a `pkill -f watch.sh` matched its own shell (the self-matching bug); the untracked watcher was stopped, its
  orphan sleep killed by PID; relaunched as a tracked task. Use exact PIDs from now on.

- 15:55 1.5M (logs/compare-1.5M.log, vs same-machine G control): alone -614 ± 4,191, Main+net +1,409 ± 3,248; chain
  -6.8 ± 1.1, chain512 -6.1 ± 1.1.
- 17:35 2M (logs/compare-2M.log, vs original s512@2M): alone -4,458 ± 4,170, Main+net +3,857 ± 3,379; chain -4.6 ± 1.1,
  chain512 -7.0 ± 1.1. G control@2M: chain +0.5, chain512 +1.7 against s512@2M.
- 20:40 2M late (logs/compare-late-2M.log, vs G control@2M): s256 q4 -6.1 ± 1.1, q4b -6.5 ± 1.1, after 32768
  -10,216 ± 2,497; s512@2M q4 -0.1, q4b -2.1, after 32768 -994. Depth 3 whole games after Main, seeds 0-999
  (logs/d3-paired.log): s256@2M 517,034 vs s512@2M 535,031, -17,996 ± 7,542, 32768 -4.4 ± 2.2 points.
- 20:40 anatomy at 2M (logs/anatomy-s*-2000k.log, greedy alone, seeds 700,000+): symbol-15 share in late reads 16.6% vs
  15.7%; cross-stage sharing equal (47.2% vs 47.5%); TD error at the first 16384 similar (+14,366 vs +15,419); late value
  calibration similar. Clearest difference: margins when creating a 512 (median early 2,084 vs 8,640; late 2,647 vs
  6,199) and late 1024 (1,646 vs 3,422): split256's choices at the 512 boundary are less decided. Greedy/depth-3
  agreement on late boards 72.0% vs 70.5% (search changes slightly fewer split256 moves).
- 20:40 post hoc stall rule on split256's history: phase 1 criteria first met at 2.5M (would have moved on at 2.5M;
  fixed schedule 3.3M; recorded, schedule unchanged).
- DECISION 20:40: watcher relaunched for 2.5M, 3.0M, 3.3M, 4.0M, 4.6M (logs/watch-4.6M.log). Training continues to
  3.3M; continuation past 3.3M decided on the 3.3M results.
- 21:10 3.3M reached; the coherence reset was applied to the 3.3M -> 3.4M session as scheduled (train.log line
  "Temporal coherence sums reset"). 2.5M, 3.0M and 3.3M evaluated (logs/compare-3.3M.log, vs original s512 stall_3300000):
  greedy alone -8,590 ± 4,333, Main+net -2,615 ± 3,512; chain -6.4 ± 1.1, chain512 -8.6 ± 1.1. Split256's chain has
  stayed at 61.9-62.3% from 2M to 3.3M (below Split512 at 1M, 65.4%) while Split512 rose from 66.5% to 68.8%.
- DECISION 21:25 (H6): stop at 3.3M for a substantial persistent deficit. The depth-3 deficit (chain -4.6 to -8.4,
  chain512 -6.1 to -9.0 points; depth-3 whole games -15k and -18k) holds at every age from 1M to 3.3M with no trend
  towards closing, under the champion's own search; Split256 is not broadly competitive, so 6.6M is not justified.
  The training loop (PID 375562) and the watcher (405685, its sleep 409483) were stopped by exact PID; the running
  session 3.3M -> 3.4M (PID 408378) is left to finish and save, so latest.npz stays resumable at 3.4M.
  Final characterisation at 3.3M for both networks: final-3.3M.sh (logs/final-3.3M.log).
- 21:45 the 3.3M -> 3.4M session finished (exit 0, wall 19:48, peak RSS 8.3 GB); latest.npz at 3,400,000 games, resumable. No training is running.
- 21:45 Stream H closed by instruction (the depth 3 deficit is sufficient evidence). Split256's 3.3M q4 (54.1%) and q4b
  (56.5%) finished; the after-32768, depth 3 whole-game and Split512 late runs at 3.3M were cancelled (PIDs 409684,
  409685). Anatomy at 3.3M run for both (16 threads). REPORT.md and MANIFEST.md written; deferred evaluations listed there.
