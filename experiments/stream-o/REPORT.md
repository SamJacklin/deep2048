# Stream O: 64 deeper decisions do not improve the first 32768 at any of three stages

**Verdict: no stage found.** Searching K0's next 64 decisions at depth 4 instead of 3 gave slightly fewer 32768 tiles
from every entry point, and every interval includes zero. No arm qualified for panel A, so no confirmation or final-score
games were played. A gain of a point or so from any one probe stays unresolved. A gain of 4.91 points, the brief's
estimate of what 580,000 needs from this stage alone, lies above all three intervals.

## Result

Panel B has 3,626 games that reached the first 16384, and K0 (Split512 at full-width depth 3) makes the 32768 in 2,357.
Each arm takes the same games at one saved point, plays up to 64 decisions at full-width depth 4, then K0 finishes.
Games not alive at the entry keep K0's result and count as zero.

| Entry | Live entries | Hits, K0 2,357 | Rescued / lost | Change over 3,626, points [98.33% CI] | Change over live entries, points [98.33% CI] | Detectable gain, points |
|---|---:|---:|---:|---:|---:|---:|
| Quarter arrival | 3,626 | 2,321 (-36) | 578 / 614 | -0.99 [-3.27, +1.29] | -0.99 [-3.27, +1.29] | 3.08 |
| Mass 31,744 | 3,373 | 2,341 (-16) | 530 / 546 | -0.44 [-2.61, +1.72] | -0.47 [-2.80, +1.85] | 2.93 |
| Mass 32,512 | 3,008 | 2,348 (-9) | 360 / 369 | -0.25 [-2.03, +1.53] | -0.30 [-2.45, +1.85] | 2.41 |

Intervals are 2.394 standard errors either side, for three comparisons. "Detectable" is the change over 3,626 games that
would be found four times in five, given the discordance seen. Score to the tile or death moved by -648 [-2,277, +981],
-288 [-1,743, +1,168] and -166 [-1,344, +1,012].

The rule in `protocol.json`, committed before any game, sends only the strongest arm to panel A, and only if its lower
end is above zero. The strongest arm's change is -0.25.

## What depth 4 did differently

| Entry | Decisions probed | Changed from depth 3 | Games with a change | Median depth-3 margin, changed / kept | Median move of the first change |
|---|---:|---:|---:|---:|---:|
| Quarter arrival | 232,064 | 40,258 (17.3%) | 3,626 | 27 / 105 | 4th |
| Mass 31,744 | 213,307 | 47,080 (22.1%) | 3,338 | 70 / 451 | 11th |
| Mass 32,512 | 187,573 | 11,631 (6.2%) | 2,886 | 318 / 7,556 | 20th |

- **The probe did intervene.** Most games left K0's moves early in the probe, so a lack of disagreement does not explain
  the result.
- **The changes were mostly close calls.** Depth 4 usually overrode depth 3 where depth 3 had little between its moves.
- **Rescues and losses nearly cancel.** A changed move also changes which tiles appear where afterwards, so many games
  switch outcome either way. This noise limits what one continuation a game can show.

Moves chosen, margins and empty cells are broken down in `data/summary-B.json`. Every probed board is in the
`-decisions.npz` files, and each game's first changed board is in its row.

## Checks

- The control matches its archived digest. All 3,626 starts match the source file, and the hits and live entries match
  the protocol's counts.
- Every game's probe replays move for move and draw for draw from its saved generator state. Every hit holds a real
  32768 with a score and generator state that follow from its entry; every miss has no legal move.
- In 157 games depth 4 never changed a move (122 from mass 32,512, 35 from 31,744). All end exactly as K0's archive does.
- Depth 4 equals a separately written search with no cache on 12 real boards, using one table across both depths.
- 8 of 8 tests in `test_stream_o.py` pass. The repository's other suites were not rerun: nothing outside this directory
  changed.
- The brief's own retrospective analysis (its sections 1 to 3) was not re-derived here.

## Limitations

- Each probe covers the first 64 decisions of its region, not the region. Other stretches, longer probes and other
  kinds of help are untested.
- Depth 4 reads the same network at its horizon. This tests more lookahead on Split512's values, not better values.
- Panel B is development data, and the 4.91-point figure rests on the brief's assumption about how new successes finish.
- Depth 4 is a diagnostic. Nothing here is a depth-3 result or a benchmark.

## Next

Stop the deeper-search probes. As the brief sets out, the next diagnostic is to judge competing moves on the same board
over many independent futures, choosing the move on one set and scoring it on another. That measures a decision directly
instead of through one noisy continuation, and shows whether better moves exist to be learned.

## Reproducing

10,007 games took 60 minutes on 8 threads of an Apple M4: 5, 12 and 43 minutes from mass 32,512, mass 31,744 and the
quarter. A depth-4 decision, with the depth-3 search beside it, took 10 to 51 ms. The 32-seed pilots are included in the
counts. From the repository root, with Stream K's checkpoints and panel files in place:

```
uv run python experiments/stream-o/probe.py B 32512 31744 quarter
uv run python experiments/stream-o/analyse.py B 32512 31744 quarter
uv run pytest experiments/stream-o/test_stream_o.py
```

Games are deterministic; only the timings differ. `data/B-*.jsonl` holds a row a game, with the state after the probe
and at the tile. `data/B-*-manifest.json` holds the digests of the inputs, code and outputs, and the commit.
