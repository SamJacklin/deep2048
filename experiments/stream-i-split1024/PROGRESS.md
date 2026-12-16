# Stream I progress: Split1024

## State
Training `experiments/stream-i-split1024/train.sh 3300000` from scratch (seed 42), run `stream-i-split1024-42`,
checkpoints `checkpoints/ntuple/stream-i-split1024-42/`. Watcher `watch.sh 500000 ... 3300000`. Baselines
(`baselines.sh`: G control 500k full evaluation; depth 1 chain / chain512 for the comparators).

## Done
- 15 Dec 21:45 branch `exp/stream-i-split1024` from `exp/stream-h-split256` (2fe3b32, Stream H closed and pushed).
- Encoding: `split1024` appended to `bb.DOWNGRADE_RULES` (rule 10, `halved(..., floor=9, both=True)`): tiles of 512
  and smaller as they are, the 1024 read as 15, 2048 and larger halved, on boards holding a 16384. Existing rule
  numbers unchanged. Config Literal, the no-repeat guard and the split-rule tests extended to it.
- Tests: 297 passed (logs/tests.log). `verify.py` (logs/verify.log): every size reads distinctly (1024 -> 15);
  boards below 16384 unchanged; with the 8x6 + three small tables architecture (288,832,981 weights, as split512),
  value = the undowngraded network at the split1024-downgraded board on 4,000 of 4,000; = split512 below 16384 on
  2,000 of 2,000; differs from split512 on all 2,000 where the rules part; save/load keeps the rule; depth 3
  `core.late_values` (rule-agnostic: it calls `evaluate` with the network's layout) identical for loaded and in-memory.
- Preflight (logs/preflight.log): against Stream G control's and the original split512's first sessions the only
  difference is DOWNGRADE_RULE split512 -> split1024 (settings added since the original are at their off values).
- Code committed (aa1586b) before training, so every session records a clean commit.
- 21:54 training started. The first 3,000 games' history is identical to Stream G's control (no 16384 yet, so the
  rules cannot differ): the setup matches.

## Decisions
- Comparators: original split512 (Apple M4; 1M, 2M, 3.3M...), Stream G control (tower; 500k to 2M), Split256 (Stream
  H), the 6.6M champion network. No new Split512 control is trained.
- Evaluation tags use Stream H's harness and file names (`h-s1024-<age>`), so `experiments/stream-h-split256/
  compare.py` and `compare_late.py` read them beside Stream H's.
- Maturity rule as Stream H: at least 3.3M; continue to 6.6M if broadly competitive under depth 3 search; stop for a
  substantial persistent deficit.
- 22:11 baselines done (logs/baselines.log, searchgain-baselines.log). Depth 3 benefit (depth 3 minus depth 1, chain /
  chain512 points): Split512 +10.5 / +7.8 (1M), +8.1 / +6.9 (2M), +9.1 / +6.7 (3.3M); G control +9.7 / +8.1 (1M),
  +8.0 / +7.8 (2M); champion network +8.7 / +6.8; Split256 +2.3 / +0.7 (1M), +3.5 / +2.3 (2M), +5.0 / −0.8 (3.3M).
  At depth 1 Split256 is level with Split512 at every age: its whole deficit is the search benefit. This is the
  yardstick for Split1024.
- 23:05 to 06:26 watcher evaluated 500k, 1M (with depth 3 whole games), 1.5M, 2M (depth 3, late, anatomy), 2.5M, 3.0M.
  07:09 training reached 3.3M (train.sh 3300000 exit 0). Results (logs/compare-paired-3M.log, searchgain-3M.log,
  d3-paired-2M.log, compare-late-2M.log), Split1024 minus Split512 at the same age:
  - 500k: not yet converting (chain 1.9%, greedy 32768 rate 0.5% against G control's 16.5%): slower start.
  - chain / chain512 at depth 3: 1M +0.9 / −2.0 (vs original), +2.1 / −1.8 (vs G); 1.5M +0.1 / +1.2 (G); 2M +1.8 / +0.2
    (orig), +1.2 / −1.5 (G); 3.0M vs Split512 3.3M +1.2 / −2.3. All ± 1.0-1.1.
  - Depth 3 benefit vs Split512: chain +1.7, +0.1, +1.7, +0.5; chain512 −1.2, +3.3, −0.1, −1.5 (± 1.5-1.6). Level.
  - Depth 3 whole games after Main (0-999): 1M −2,703 ± 7,606, 2M +4,475 ± 7,718 (32768 +1.2, +0.3 ± 2.2).
  - Late at 2M vs G control: q4 −1.7, q4b −1.9 ± 1.1, after 32768 −3,166 ± 2,541 (Split512 2M: −0.1, −2.1, −994).
  - Greedy: alone −6,042 to −9,718 (± 4,200), Main + net −12,844 at 1M narrowing to −3,878 at 2M and −4,800 at 3.0M.
  - Anatomy 2M: symbol-15 share 14.9% (Split512 15.7%); late weights also read early 45.4% (47.5%); median margin
    making a 1024 late 9,046 (Split512 3,422), making a 512 late 3,907 (6,199); greedy / depth 3 agreement 71.1% (70.5%).
- DECISION 07:10: Split1024 is broadly competitive under depth 3 (level within noise on every depth 3 benchmark), so
  under the maturity rule it continues to 6.6M: train.sh 6600000 resumed; the 3.3M -> 3.4M session applied the
  coherence reset ("Temporal coherence sums reset"). The watcher (waiting for 3.31M) now proceeds to the 3.3M set.
  Plan: watcher for 4.0, 4.6 (late set), 5.2, 5.6, 6.1, 6.6M; at 6.6M a paired 4,000-game depth 3 comparison with
  the champion and a confirmation on fresh development seeds.
- 10:30 3.3M results (logs/compare-3.3M.log, d3-paired-3.3M.log; Split512 3.3M's depth 3 run, deferred by Stream H,
  done here): Split1024 minus Split512 at 3.3M: greedy alone −9,608 ± 4,280, Main + net −2,088 ± 3,490; chain +2.0 ±
  1.1, chain512 −0.7 ± 1.0; depth 3 benefit +1.1 / +0.4 (± 1.6); depth 3 whole games after Main (0-999) 553,310 vs
  552,834, +475 ± 7,761 (32768 −0.2 ± 2.1); both about −8,000 ± 7,800 behind the champion on these seeds. Anatomy
  3.3M: late 1024 creation margin median 8,188; late 512 2,834; symbol-15 share 14.7%; cross-stage 47.6%; agreement 71.6%.
- 10:35 d3.sh (Stream I copy with a PREFIX choice) and watch2.sh for 4.0-6.6M. Held-out path checked: Main's
  holdout prefix (seeds 100,000+) then the champion network reproduces the champion's saved games 16 of 16
  (logs/d3-holdout-parity.log). watch2 queued behind the first watcher (Split512 3.3M late run still going).
- 11:10 Split512 3.3M late set done (logs/compare-late-3.3M.log). Split1024 minus Split512 at 3.3M: q4 −1.0 ± 1.1,
  q4b +0.1 ± 1.1, after the 32768 −7,973 ± 2,467 (702,857 against 710,830). Split256: −8.3, −5.1, −12,445.
  The after-32768 score is the one late measure where Split1024 trails (about 3 standard errors at 3.3M; −2,171 ±
  ~2,500 against Split512 at 2M, from −3,166 and −994 against the G control).
- 11:15 Stream H correction: its 3.3M after-32768 run, reported as cancelled, had completed (killing the parent
  scripts left the Python child running; finished 22:41 on 15 Dec, while Split1024 training ran on CPUs 0-7). Stream
  H's report corrected and pushed on its branch (57d75a0) and brought here. When stopping evaluations, kill the
  Python child PIDs too.
- 11:10 watch2.sh started (4.0M to 6.6M).
- 14:30 Results to 5.2M (logs/compare-5.2M.log, searchgain-5.2M.log, compare-late-4.6M.log, d3-paired-4.6M.log,
  anatomy-s1024-4600k.log). Split512 has no evaluations between 3.3M and 6.6M, so these are bracketed by Split512 3.3M
  (base) and the 6.6M reference; age-matched Split512 4.6M / 5.2M runs are not yet done.
  - Greedy, vs Split512 3.3M: alone −1,025 (4.0M), +12,432 (4.6M), +20,202 (5.2M) ± 4,300 (ref 6.6M +21,084);
    Main + net +62, +7,339, +10,847 ± 3,500 (ref +24,932).
  - chain / chain512 at depth 3: 4.0M 68.9 / 71.5%, 4.6M 69.6 / 74.0%, 5.2M 70.0 / 73.7% (Split512 3.3M 68.8 / 73.7,
    ref 71.4 / 75.3). Depth 3 benefit +9.0 / +4.6, +8.3 / +6.4, +7.8 / +5.3 (Split512 3.3M +9.1 / +6.7, ref +8.7 / +6.8).
  - Late at 4.6M vs Split512 3.3M: q4 −0.2, q4b +2.2 ± 1.1, after 32768 −3,299 ± 2,476 (707,531; ref 715,878, so
    −8,347 against the ref). The after-32768 gap to Split512 3.3M narrowed from −7,973 at 3.3M.
  - Depth 3 whole games after Main (0-999) at 4.6M: 551,472, −1,362 ± 7,860 vs Split512 3.3M; −9,785 ± 7,768 vs the champion.
  - Anatomy 4.6M: symbol-15 share 14.8%; cross-stage 46.3%; late 1024 creation margin median 7,374; agreement 70.4%.
- 14:30 PAUSED at the user's request, at the next session boundary: train.sh (loop) and watch2.sh stopped; the
  5.3M -> 5.4M session left to finish and save latest.npz at 5,400,000 (full resumable state: weights and both
  coherence sums). Because rate, reset and snapshots follow the game count, resuming reproduces the uninterrupted
  schedule. Resume: `nohup bash experiments/stream-i-split1024/resume.sh > /dev/null 2>&1 &` (training to 6.6M,
  about 3.5 hours; watcher for 5.6, 6.1, 6.6M; the 6.6M set adds about 5 hours of depth 3 and late runs).
- 14:47 Paused: the 5.4M session exited 0 (17 min, peak 8.3 GB); latest.npz at 5,400,000 games. No processes left.
