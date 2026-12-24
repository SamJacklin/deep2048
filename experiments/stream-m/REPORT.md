# Stream M: does the replay table itself improve frozen P7 at depth 3?

24 December 2026. One experiment. Stream L's arm B fitted a small correction to a replay table and lost ground to
P7. Here the table is read directly at the leaves of P7's full-width depth-3 search, with no fit in between, and is
also solved to convergence. Stream L's files and all checkpoints were only read.

## Verdict

**No. Neither teacher improves on P7, and solving the table to convergence does not change the answer.** Neither
reached the 11 net conversions needed for the second block, so the experiment stopped after the 512 arrivals.

| Arm | Makes the 32768 | Conversion | Score to the first 32768 or the end |
|---|---:|---:|---:|
| P7 (saved) | 356 of 512 | 69.5% | 432,277 |
| Split512 (saved) | 354 | 69.1% | 432,212 |
| Fitted B-10000 (saved) | 342 | 66.8% | 430,387 |
| M48: L's 48 sweeps | 355 | 69.3% | 432,071 |
| Mexact: the converged table | 359 | 70.1% | 432,596 |

## Paired differences

512 arrivals joined by seed; mean ± 1.96 standard errors.

| Comparison | Net hits (won / lost) | Conversion, pp [95% CI] | Score to stop [95% CI] |
|---|---:|---:|---:|
| **Mexact − P7** (primary) | +3 (96 / 93) | +0.59 [-4.68, +5.85] | +320 [-3,216, +3,855] |
| M48 − B-10000 | +13 (113 / 100) | +2.54 [-3.05, +8.13] | +1,684 [-2,074, +5,442] |
| M48 − P7 | -1 (101 / 102) | -0.20 [-5.65, +5.26] | -205 [-3,870, +3,460] |
| Mexact − M48 | +4 (96 / 92) | +0.78 [-4.47, +6.03] | +525 [-3,002, +4,051] |
| Mexact − Split512 | +5 (107 / 102) | +0.98 [-4.56, +6.52] | +384 [-3,335, +4,104] |

- **Did the fit discard useful knowledge?** Not shown. The table scores 13 hits above its fitted version, which is
  within noise, and that only brings it back level with P7. There was no gain over P7 for the fit to lose.
- **Did convergence matter?** The values moved, the play did not measurably improve.
- **Resolution.** 512 pairs resolve conversion to about ±5.3 points. A small gain or loss is not excluded.

## Was the table really tested?

Partly. It changed play often, but most leaves still used P7.

| | M48 | Mexact |
|---|---:|---:|
| Eligible searches | 224,279 | 224,620 |
| Searches that found at least one leaf in the table | 97.5% | 97.6% |
| Leaves found in the table (not weighted by probability) | 19.7% | 19.9% |
| Decisions that differ from P7's on the same board | 13.2% | 13.8% |
| First actions that differ from P7's, of 512 starts | 184 | 184 |

Mexact by tile mass at the root:

| Mass from | 31,744 | 32,000 | 32,256 | 32,512 | 32,768 |
|---|---:|---:|---:|---:|---:|
| Leaves found | 18.8% | 21.2% | 20.9% | 23.1% | 8.6% |
| Decisions changed | 17.6% | 14.8% | 14.2% | 7.7% | 12.9% |

- About one decision in seven changed with no measurable gain, so this is more than a barely tested teacher.
- It does not measure what a table covering every leaf would do. Each search mixes table values with P7's, and
  Mexact sits 3,086 points above P7 on average over its states. That mixing may itself mislead the search; this
  was not tested separately.

## The two teachers

Both come from one graph: 2,731,126 afterstates and 15,547,283 moves that stay inside the set.

- **M48** is L's 48 synchronous backups from P7's values.
- **Mexact** takes L's same backup once a state, from the largest tile mass down. Every edge inside the set was
  asserted to add 2 or 4. It took 0.85 s.
- **Check.** One further L backup changes Mexact by at most 0: it is the fixed point.
- **Absolute difference, Mexact and M48.** Median 9.1, 99th percentile 12,469, maximum 21,752. 1,497,572 states
  (55%) differ by more than a point, so L's 48 sweeps had not converged.

"Exact" means exact for this sampled graph. Moves that leave the set are still valued by P7, and a 32768 by P7's
boundary reading.

## Reused and rebuilt

- **Reused, not replayed:** L's arrivals, and its saved P7, Split512 and B-10000 results. Seeds, order,
  checkpoints, gate mass and conversion counts were checked. No row needed repair.
- **Rebuilt:** L saved neither the second-round graph nor the first-round table. Both were regenerated with L's own
  functions. All 15 figures L recorded for round 1 and all 7 checked for round 2, including the last sweep's
  change, are equal to the last digit. The second-round fit was skipped.
- **Cached locally:** the graph and both tables, 455 MB in `data/graph/`, outside git. `data/teacher.json` holds
  the sha256 of the states and both tables.
- **Runtime (Apple M4, 10 threads):** 38 s for the graph and both teachers, 44 s and 51 s to play M48 and Mexact.
- **Games played:** 1,024 (two arms of 512). Second block: none.

## Reproduction

From the repository root, with the P7 checkpoint in place:

```sh
uv run python experiments/stream-m/teacher.py            # the graph and both teachers
uv run python experiments/stream-m/screen.py             # both arms and the paired tables
uv run python experiments/stream-m/screen.py --report    # the tables again from the saved outcomes
uv run pytest experiments/stream-m/test_stream_m.py -q
```

Six tests pass. They cover the solver against a direct recursion on a small graph and against repeated sweeps, L's
sweeps, the mass assertion, and the table lookup. With lookup disabled the search returns P7's original action
values on 8 roots, and a table holding P7's own values replays 4 of L's saved P7 games. Per-seed outcomes are in
`data/outcomes-development-{M48,Mexact}.json` and the aggregates in `data/screen.json`.

## Next recommendation

Close the replay-correction line on P7: do not fit, enlarge or blend this table. Keep Split512 as the late network.
