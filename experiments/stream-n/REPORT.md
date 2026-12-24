# Stream N: the solver's extra survivors do not become 32768 tiles

**Verdict: negative, and this version is closed.** Boards prepared by the offline solver and finished by the
incumbent at full-width depth 3 make the 32768 in 4,168 of 5,729 games, against 4,508 for the incumbent alone:
340 fewer, -5.93 points [-7.43, -4.44]. All three conditions of the frozen rule fail. The solver's survival gain
(4,783 against 4,525) did not carry over to the tile. No final scores were played, and the incumbent is unchanged.

## Result

Each start is an incumbent (K0) game of Stream K at its first live board of mass 32,512 or more, in the selected
formation. The solver plays to mass 32,768 or to its last certified position; K0 (Split512, depth 3, its usual
boundary handling) then plays to the first actual 32768 or death. The control is K0's archived result on the same seed.

| Panel | Starts | K0 hits | Candidate hits | Wins / losses | Net hits | Conversion, points [95% CI] | Score to the tile or death [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 2,841 | 2,232 (78.6%) | 2,049 (72.1%) | 396 / 579 | -183 | -6.44 [-8.58, -4.30] | -4,302 [-5,715, -2,890] |
| B | 2,888 | 2,276 (78.8%) | 2,119 (73.4%) | 403 / 560 | -157 | -5.44 [-7.53, -3.34] | -3,655 [-5,038, -2,271] |
| Combined | 5,729 | 4,508 (78.7%) | 4,168 (72.8%) | 799 / 1,139 | -340 | -5.93 [-7.43, -4.44] | -3,976 [-4,964, -2,988] |

Differences are candidate minus K0 on each seed, with 1.96 sample standard errors either side.

| Condition, frozen in `decision.json` before any game | Needed | Found | |
|---|---:|---:|---|
| Combined hits | at least 4,623 | 4,168 | fails |
| Hits on A, on B | more than 2,232 and 2,276 | 2,049 and 2,119 | fails |
| Lower end of the combined interval | above 0 | -7.43 | fails |

## Where the tiles are lost

| Solver's exit | Starts | Candidate hits | K0 hits on the same seeds |
|---|---:|---:|---:|
| Alive at mass 32,768 or more | 5,144 | 4,141 (80.5%) | 4,122 |
| Alive, handed back earlier | 161 | 27 (16.8%) | 108 |
| Dead | 424 | 0 | 278 |

- **More boards cross, but fewer of them convert.** The solver brings 5,144 boards alive to mass 32,768 against K0's
  5,031 on the same starts. K0 finishes 80.5% of the solver's and 89.6% of its own (4,508 of 5,031).
- **The solver's goal was not the tile.** It maximises having a legal move at mass 32,780. A board can satisfy that
  without its large tiles being placed to merge, which is consistent with the lower conversion.
- **This does not separate poor boards from poor finishing.** The supplied four-move bound on the solver's crossings is
  4,783 (93.0%), far above the 4,141 made. It counts surviving four moves as success, close to what the solver
  optimised, so it does not show that those tiles were there to be made.

The last table groups by the solver's own outcome, so its rows describe the loss and are not separate paired tests.
This section was added after seeing the result and plays no part in the decision.

## Checks

- The handoffs match their pinned digest and `verify.py`'s counts: 5,144 live crossings, 161 fallbacks, 424 dead.
- All 5,729 join one to one to Stream K's archived games. Selecting from the archive again gives the same starts, and
  every control hit, score to the tile and final score agrees.
- All three checkpoints match Stream K's pinned digests.
- Each of the 4,168 successes holds exactly one 32768, and its points, mass and generator state follow from its exit
  in the recorded number of moves. This covers the restored cached uint32. The runner saves no last board for a failure,
  so failures have no such check.
- One exit is K0's own saved state, and it ends exactly as the archive does.
- 13 of 13 tests in `test_stream_n.py` pass. The repository's other suites were not rerun: nothing outside this
  directory changed.

The runner needed no integration fix. `--resume`, progress lines and a record of input digests were added to it; the
supplied version is in this branch's first commit. Resuming a copy cut at 5,000 rows gave a byte-identical file.
The supplied `README.md` is unchanged, so its commands still use the old directory name.

## Limitations

- Both panels are development data, and the interval ignores the choice of solver made on them.
- The result covers this solver, formation and objective, with this finisher. It does not show that a solver aimed at
  the tile itself would fail.
- The solver plays with a longer horizon than depth 3, so none of this is a depth-3 benchmark.

## Next

Do not train on this solver's values or moves. If the solver line continues, the one change worth testing is its
objective: the actual 32768 in place of a legal move at mass 32,780, as a new stream with its own frozen rule.

## Reproducing

5,305 games and 116,863 moves took 32 s on 6 threads of an Apple M4, plus loading the networks. The run used commit
`ca3bcea62ffa9cca2f5bc5a6ad0d6e6a4b48e699`. From the repository root, with Stream K's checkpoints in place:

```
uv run python experiments/stream-n/verify.py
uv run python experiments/stream-n/finish.py --workers 6 --out experiments/stream-n/data/n-conversions.jsonl
uv run python experiments/stream-n/analyse.py
uv run python experiments/stream-n/explain.py
uv run pytest experiments/stream-n/test_stream_n.py
```

The runner refuses to overwrite a finished file; give another `--out` to repeat it.

| File | sha256 |
|---|---|
| `exits.jsonl.gz`, the frozen candidate | `61afcfde6d937d0d6754e57addb9d7aadb4d7ef325b495a16c22f7ed6d3d493e` |
| `data/n-conversions.jsonl`, one row a start with the state at the tile | `75dc9ae56601aa3d105b8f0056363c40cc2d480ceed5d73f171cf315437191db` |
| `data/summary.json`, the figures above | `09b38d42188a07be5a05cafd2d56272f5e875709bdb8b2ef27efc12cc4acb636` |
| Stream K's `A-K0-full.pkl` | `a3171343fca61957b5bdfa9fa82c6b7a36beb88f9309a03be3a5579fa6983a42` |
| Stream K's `B-K0-full.pkl` | `b7ed94bf647c03bd6d272a4fa9493bb0b8da49f115e88a1eecadfebcc536454b` |

`data/n-conversions.jsonl.inputs.json` holds the full digests of the checkpoints and the player's code.
