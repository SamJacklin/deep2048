# Stream P: replacing depth 3's move with its runner-up does not help near the first 32768

**Verdict: negative, and this line is closed.** On the 199 boards where 32 paired futures favoured depth 3's second
choice, 256 fresh futures favoured its first: 78.87% of futures reach the 32768 after the runner-up and 79.58% after
the best move, a change of -0.71 points [-1.24, -0.17]. The rule needed the lower end above zero, so panel A was not
played. The incumbent (K0: Split512 at full-width depth 3) is unchanged, and no final scores were played.

## Question and method

Stream O's single continuations were too noisy to judge a decision. Here each decision is judged directly:

1. **Draw.** Take two decisions at random from each K0 game on panel B, between its first live board of mass 32,512 or
   more and the first 32768 or death: 3,008 games, 6,016 decisions, 6,015 with a second legal move.
2. **Screen.** Play 32 futures after each of depth 3's best two moves, K0 finishing every one. Both moves get the same
   random streams.
3. **Test.** Where the runner-up leads by 4 or more, play 256 fresh futures after each move. Only these count.

The region, rule and thresholds were committed in `protocol.json` before any future was played.

## Result

| Boards | Futures a move | Best move converts | Runner-up converts | Runner-up minus best, points [95% CI] |
|---|---:|---:|---:|---:|
| **Switched, fresh test futures (primary)** | 256 | 79.58% | 78.87% | **-0.71 [-1.24, -0.17]** over 199 |
| Switched, the screen that chose them | 32 | 70.84% | 85.79% | +14.95 [+14.48, +15.42] over 199 |
| Every board, screen | 32 | 84.32% | 72.66% | -11.65 [-12.30, -11.00] over 6,015 |

- **The screen's 15-point lead was selection luck.** None of it survives on fresh futures, on average.
- **Scaled to whole games, switching costs conversions.** Summed over the region's 142 decisions a game, it comes to
  -2.87 points [-4.94, -0.81] over all 3,626 arrivals at the first 16384. The brief needs +4.91 from this stage. The sum
  is a first-order estimate, not a played result.
- **Depth 4 is no better a guide.** Where it prefers the runner-up, the screen gives +0.43 [-0.13, +0.98] over 410 boards.

| Depth-3 margin | Boards screened | Screen, points | Switched | Fresh test, points |
|---|---:|---:|---:|---:|
| Under 100 | 208 | +0.17 [-0.50, +0.83] | 7 | +1.40 [-1.02, +3.81] |
| 100 to 1,000 | 1,147 | -0.14 [-0.46, +0.19] | 40 | +0.51 [-0.56, +1.57] |
| 1,000 to 10,000 | 2,235 | -0.63 [-0.92, -0.34] | 117 | -0.35 [-0.94, +0.24] |
| 10,000 or more | 2,425 | -28.27 [-29.59, -26.96] | 35 | -3.71 [-5.27, -2.14] |

Depth 3's margin is informative: the wider it is, the more its first choice is worth.

## Single mistakes do exist, but are rare here

This part was looked at after the result, and decides nothing.

| Board | Best move | Runner-up | Futures only the runner-up / only the best move converts |
|---|---:|---:|---:|
| Seed 300334, decision 114, margin 36,114 | 85.2% | 95.3% | 26 / 0 |
| Seed 301529, decision 103, margin 824 | 15.6% | 29.3% | 62 / 27 |

These two pass a threshold corrected for 199 comparisons, so K0 almost certainly chose the worse move on both. Their
margins differ widely, and depth 4 agreed with depth 3 both times, so neither signal would have flagged them.

## Checks

- Every drawn game replays from its saved state to its archived end.
- A future matches the reference's own `game` function, and no two streams coincide.
- On synthetic data the analysis does not take selection luck for a gain, and does find a real one.
- `analyse.py` confirms that every future is present and that exactly the boards named by the rule were tested.
- 8 of 8 tests in `test_stream_p.py` pass. The repository's other suites were not rerun: nothing outside this directory
  changed.
- The first pilot stopped on an integer-type error before producing any outcome. The fix is its own commit, `a2c68c9`.

## Limitations

- **The screen misses most small gains.** A runner-up truly 5 points better passes it only 19 to 28% of the time, and
  one 10 points better 43 to 46%, at typical noise. This rules out a gain from switching by this rule. It does not show
  that K0's moves are the best available.
- Only the top two moves, and only this last stretch, were judged. Earlier decisions are untested.
- K0 finishes every future, so a move that needs different play afterwards is undervalued.
- Panel B is development data. Nothing here is a benchmark.

## Next

Stop looking for local fixes to K0's late moves, and do not train on these switched moves. Switching networks (K),
learned corrections (L), direct replay values (M), solver-prepared boards (N), deeper search (O) and now the
runner-up have all failed to improve on Split512. The next step to decide is whether to spend the budget on a stronger
network: write a costed plan for one longer training run, with its checkpoints and stopping rule fixed in advance,
before starting anything.

## Reproducing

The screen took 98 minutes and the test 31 on 8 threads of an Apple M4, for about 37.5 million depth-3 decisions. From
the repository root, with Stream K's checkpoints and panel files in place:

```
uv run python experiments/stream-p/futures.py B
uv run python experiments/stream-p/analyse.py B
uv run pytest experiments/stream-p/test_stream_p.py
```

`data/B.jsonl` holds a row a decision with every future's outcome, `data/summary-B.json` the analysis, and
`data/B-manifest.json` the digests of the inputs, code and output, and the commit that ran.
