# Stream N decision and handoff

**Run one conversion test.** Keep Main + Split512 as the fixed-depth-3 benchmark. Defer the post-32,768 D4 experiment and any new training until the result is in.

## Run the missing test

Extract this folder beside the existing experiments directory at the root of the deep2048 checkout containing Stream K. The study used the exp/stream-m-replay-headroom branch. From the repository root run

```bash
uv run python Stream_N/verify.py
uv run python Stream_N/finish.py --check-only
uv run python Stream_N/finish.py --workers 6
```

The first two commands use NumPy and the supplied compressed handoffs. The third needs the three original K checkpoints in the locations checked by experiments/stream-k/player.py. Only Split512 plays here. The runner calls the original K0 player, keeps its full-width three-decision search and stops on the first 32,768 tile or death. The output n-conversions.jsonl is opened exclusively. Choose another --out path for a new run. Keep this development result separate from official benchmark scores.

All 5,729 starts stay in the denominator. There are 5,144 live crossings at board mass 32,768 or higher, 161 earlier live exits where the solver could no longer certify a positive chance under its constraints, and 424 dead boards. Resume all 5,305 live states. For the 424 dead boards record a miss. Preserve score, orientation and the saved PCG64 state including its cached uint32. Do not replay controls or openings. The generator state can contain 128-bit integers. Use Python's JSON reader or an equivalent lossless parser.

**Validation status.** The board solver, seeded replay, upper-bound calculation, handoff file and offline checks ran here. The checkpoint-dependent part of finish.py was reviewed against player.py but could not run here. The trained weights are external to this GitHub checkout.

## Decision rule before seeing conversion results

The primary endpoint is the actual first 32,768 tile. Compare against 4,508 K0 hits, including 2,232 of 2,841 in A and 2,276 of 2,888 in B. Report paired gains, losses and the mean difference with a descriptive 95% interval. Both panels informed development.

- Advance only with at least 4,623 total hits, a positive difference on each panel and a pooled paired 95% lower endpoint above zero. The +115 threshold is a proposed research budget decision. At the historical gap of about 332k between successful and failed late games, 115 extra hits per 8,000 original games would be worth about 4.8k on average if their continuation quality held up. This is a scale estimate.
- If it misses, stop this version. Do not tune the cutoff on these same results. Archive the transitions and investigate training targets for earlier positions.
- If it passes, carry the saved successful candidate arrivals through to game end with K0 using the saved first32 states. Include failures and all untouched games with paired difference zero for untouched games. Check for a positive total score effect before paying for training.
- Only then test whether the knowledge transfers. Use the solved values or action preferences as offline supervision for a small P7 specialist. Require a new evaluation at unchanged full-width D3 against Split512 with no solver, D4, extra online decisions or privileged information. Use fresh untouched seeds for confirmation, report score, uncertainty, first-tile rate, score after the tile, evaluation speed and weight count. A teacher win cannot be reported as a D3 improvement.

## What the experiment measured

The starting point was the first live K0 board at or above mass 32,512, before the tile. Mass is the sum of tile values. After rotation or reflection into the canonical orientation, the first row must read 16,384 / 8,192 / 4,096 / 2,048, and the second row must end 128 / 512 / 1,024. This selects 5,729 of 5,967 live starts. The other 238 stay unchanged. Selection uses only the starting board.

The C++ code solves a restricted stochastic game by memoised recursion, averaging over every empty cell and both spawn values with probabilities 0.9 and 0.1. A move adds no mass. Each new spawn adds 2 or 4, so the recurrence terminates. Up to one of the large top tiles can drop a row and the 512 and 1,024 have limited freedom, as defined by allowed() in model.cpp. The restriction is lifted starting at mass 32,768. The temporary objective is a legal move at mass 32,780 or later. The teacher is an offline experiment with a longer horizon than D3. Neither the recurrence nor the selected formation solves unrestricted 2048.

| Panel | Matched starts | K0 proxy | Teacher proxy | Change in percentage points |
|---|---:|---:|---:|---:|
| A | 2,841 | 2,240 | 2,367 | +4.47 |
| B | 2,888 | 2,285 | 2,416 | +4.54 |
| Combined | 5,729 | 4,525 | 4,783 | +4.50 |

The proxy run followed the teacher through 32,780. The saved handoff for the next test is earlier, at the first crossing of 32,768 mass or the first zero-value exit. That handoff tests whether the prepared board can be finished by the incumbent. No seed was selected by outcome. K0 is credited for actual success or terminal mass above 32,780. One K0 death at 32,782 could have skipped the threshold alive, so this convention may favour the control by one. Paired proxy wins and losses were 917 and 659. The descriptive interval is +3.15 to +5.86 points. It does not account for exploratory model selection. An earlier native build produced +4.36 points. Small numerical differences in tied action values can change trajectories. Use the supplied handoffs to freeze the candidate.

Of the 5,144 live crossings, 2,471 have no exact match under symmetry among the 5,214 live K0 boards at that threshold. Consequently, substituting historical average conversion for new-board continuation is particularly risky. Do not multiply the survival advantage by the historical score gap to claim a score result.

A separate check on all 5,214 K0 live crossings counted a win for reaching the tile or simply surviving four more moves with another legal move available. Optimising this relaxed event over legal moves and the spawn distribution gave an upper bound of 4,696.78 expected successes. K0 actually made the tile 4,670 times. The gap of 26.78 compares an expectation with sampled outcomes. It is not an exact count of preventable losses. It applies to the observed K0 arrival distribution only. A Python implementation and a separate C++ implementation agreed on every board. It supports changing how the boards are reached.

## Reproduction without model weights

The handoffs are already included. Rebuilding requires the two original Stream K pickle files, Python with NumPy 2 and a C++17 compiler. Rebuild from this folder with the paths adjusted to your checkout. The SHA-256 inputs are pinned in rebuild.py. The solver allocates about 3 GiB. Do not disable Python assertions.

```bash
c++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC model.cpp -o model.so
python rebuild.py ../experiments/stream-k/data/A-K0-full.pkl ../experiments/stream-k/data/B-K0-full.pkl
python bound.py ../experiments/stream-k/data/A-K0-full.pkl ../experiments/stream-k/data/B-K0-full.pkl
```

If your checkout uses a nested data folder, supply the actual paths. On macOS replace -shared -fPIC with -dynamiclib and retain the model.so name. Regeneration writes regenerated.jsonl.gz separately. The supplied file is the one used for the counts above. Source, row counts and rebuild hashes are included for review.

## Research basis

- [Hervay, 2048 self-play and solving common formations](https://bence.io/research/2048/). The inspiration for solving common local positions. The solver here uses its own constraints and target.
- [Optimistic Temporal Difference Learning for 2048, Table VIII](https://arxiv.org/pdf/2111.11090). Compare like-for-like search depths.
- [Stream K](https://github.com/SamJacklin/deep2048/blob/exp/stream-m-replay-headroom/experiments/stream-k/REPORT.md) demonstrates why reaching a later threshold needs a separate conversion test.
- [Stream M](https://github.com/SamJacklin/deep2048/blob/exp/stream-m-replay-headroom/experiments/stream-m/REPORT.md) used a sampled replay graph with P7 on exits. This diagnostic enumerates the allowed continuations of a specified subgame, with a terminal survival condition.
