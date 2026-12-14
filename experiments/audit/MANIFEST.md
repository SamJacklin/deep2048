# Stream A candidate manifest

No candidate is promoted. The reference player is unchanged. This file is what is needed to reproduce each candidate
that was benchmarked. The findings are in [REPORT.md](REPORT.md).

To read this branch on another machine without stopping or changing anything there:

    git fetch origin exp/stream-a-search-audit
    git show origin/exp/stream-a-search-audit:experiments/audit/REPORT.md

## Reference

| | |
|---|---|
| Reviewed commit | `cc847d7390e2374154fae66d6e0245aeb252ef03` |
| Branch | `exp/stream-a-search-audit`, made from that commit |
| Main network | `checkpoints/ntuple/small-three-nolate/latest.npz`, 4.8M games, sha256 `73007d74400bb4cec3ea21eb7c201649fcd53f9751a2334d9f88072b5681739a` |
| Split512 seed 42 | `checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/stall_6600000.npz`, 6.6M games, sha256 `a9668d825c2f3b7d6c0f44a57ed6c8afe261014712da57b036a74ed26cda5118` |
| Player | main network to the first 16384, then Split512; `BOUNDARY=1`, `BETA=0`, no `HANDOVER` or `OWN`; depth 3, cutoff 0 |
| Seeds | development seeds only. Final evaluation seeds 200,000 to 209,999 were not touched |

## Code

Nothing outside `experiments/audit/` was changed (result files go to `experiments/paired-games/games/`). The reference search (`experiments/search/dual.py`) is loaded
unchanged by `ref.py`. The candidates are in `player.py`, which is the reference player written again with corrections
switched on by a sum of flags. With flags 0 it is the reference move for move (`a2.py`: 7,749 of 7,749 roots bit for
bit; `roots.py`: 100 of 100 whole games as saved).

| Flag | Value | Search semantics |
|---|---:|---|
| `TERMINAL` | 1 | An afterstate at the horizon after which every tile that can spawn ends the game is worth 0, not the network's value |
| `REAL` | 2 | After a 32768, where the tree could make a tile the size of the root's gap (`could_part`), the tree is the real board's. Rewards are on the root's halved scale, computed from the real merges (`moved`). A leaf is read halved above the root's gap. Elsewhere the reference's search runs unchanged. Candidate B |
| `FRESH` | 4 | With `REAL`: a leaf is read halved above its own gap. Candidate C is 6 |
| `REAL_REWARDS` | 8 | With `REAL`: real rewards. Candidate D is 14. Not benchmarked: its units are not consistent |
| `ALIAS` | 16 | A leaf the second network reads with the 16384, 8192, 4096, 2048 and 1024 and no 512 is lowered by 53,619; with the chain to the 2048 only, by 5,616. A diagnostic, with constants measured once and not tuned |

Every candidate keeps exactly three player decisions in the search.

## Tests

    uv run pytest experiments/audit/test_audit.py -q        23 tests, about 6 s, no network needed

They cover the terminal test in every symmetry and against a plain reference on random boards, the slow reference's
moves against the bitboard with the potential identity, the cell-by-cell move and its halved-scale rewards, the
potential identity on the halved scale, the test that says where the trees cannot part, the synthetic false merge, and
the boards `ALIAS` applies to. With the networks: `a2.py` (the player against the original code and a slow search) and
`a3_check.py` (the real-tree search against one with no table and no test, 93,784 boards).

## Results

| Candidate | Flags | Benchmark | Reference | Candidate | Difference, game for game | Result file |
|---|---:|---|---:|---:|---:|---|
| TERMINAL | 1 | quarter, 3,585 arrivals | 64.5% | 64.2% | −0.36 ± 0.11 points | `audit-quarter-terminal.npy` |
| B | 2 | after the 32768, 2,313 boards | 262,827 | 263,731 | +905 ± 698 | `audit-post32-real.npy` |
| C | 6 | after the 32768, 2,313 boards | 262,827 | 260,824 | −2,002 ± 724 | `audit-post32-real-fresh.npy` |
| ALIAS | 16 | quarter, 3,585 arrivals | 64.5% | 65.3% | +0.81 ± 1.03 points | `audit-quarter-alias.npy` |
| ALIAS | 16 | second quarter set, 3,626 arrivals | 65.0% | 64.1% | −0.85 ± 1.01 points | `audit-quarter-b-alias.npy` |

Result files are in `experiments/paired-games/games/`, each with a `-boards.npy` beside it (first board with a 16384,
last board), in the reference files' order.

## Commands

From the repository root, with both checkpoints in place:

    uv run python experiments/audit/a0.py 20 200 100                 hashes, provenance, replays of saved games
    uv run python experiments/audit/roots.py                         the sampled roots (data/roots.npz)
    uv run python experiments/audit/a1.py                            terminal leaves at the sampled roots
    uv run python experiments/audit/a2.py 100                        the player against the original code and a slow search
    uv run python experiments/audit/a3.py                            the halved tree beside the real one, sampled roots
    uv run python experiments/audit/a3_fills.py 100                  the same at every root that can fill the gap
    uv run python experiments/audit/a3_check.py 10                   the real-tree search checked
    uv run python experiments/audit/a4.py 24                         the evaluator by table, residuals by transition
    uv run python experiments/audit/a4_alias.py 200 600              the lap alias
    uv run python experiments/audit/a5.py 40 1500                    the size of one update, 7 checkpoints
    uv run python experiments/audit/bench.py quarter 1 terminal
    uv run python experiments/audit/bench.py post32 2 real
    uv run python experiments/audit/bench.py post32 6 real-fresh
    uv run python experiments/audit/bench.py quarter 16 alias
    uv run python experiments/audit/bench.py quarter-b 16 alias
    uv run python experiments/audit/a3_report.py real real-fresh     the table after the 32768
    uv run python experiments/audit/speed.py                         decisions a second by candidate

A benchmark takes 8 to 17 minutes (quarter) or about 45 minutes (after the 32768) on 10 cores.

## Last-stretch benchmark (follow-up)

Real boards from the reference player's own depth 3 games, development seeds 300,000 to 303,999, generated in one run
by `chain.py` from the second quarter set's arrivals. Figures and limits are in section 6 of the report.

| File in `experiments/paired-games/games/` | Holds | sha256 |
|---|---|---|
| `arrivals-chain-split512-d3-4000-from300000.pkl` | 3,303 boards: the first, before any 32768, holding the 16384, 8192, 4096, 2048 and 1024 | `7d5da520907252e041cc199608c7a6e913546ca7d71dc8dbcdd2fb0878483caa` |
| `arrivals-chain512-split512-d3-4000-from300000.pkl` | 3,129 boards: the first from there on holding a 512 as well | `bc31776e78b7769667c25e75fa198be364af135101ae447b64a0f7afef12d23c` |
| `chain-split512-d3-4000-from300000-reference.pkl` | every game at the arrival, both stops, its first 32768 and its end | `5bd9ac23dade24d6834f4a3fdc2c190938020fa49c928eab347d1114b3ae1688` |
| `chain-split512-beta0-boundary-to32-d3-4000-from300000.npy`, `chain512-split512-beta0-boundary-to32-d3-4000-from300000.npy` | the reference's games from each stop to the first 32768 (score, largest tile), the same bytes in both | `f486c81506219291ffbac44f8a9dca27ea1d173c5d2a8457aef66c1e4da3fab4` |

Each stop file is keyed by source seed: (score, largest tile, real board, real board, generator's state), or the game's
result with board 0 if it ended before the stop. Beside the games each `.pkl` holds both checkpoints' paths and sha256,
the source arrivals file and its sha256, `dual.py`'s sha256, the player's configuration, the stop rule, the commit and
the time of the run. The commit they record is `1ec8662`, the tree the run started from: `chain.py` was written on top
of it and first committed in `b8e3ffe`, unchanged since the run.

| | `chain` | `chain512` |
|---|---:|---:|
| Boards | 3,303 | 3,129 |
| Reference makes the 32768 | 71.4% ± 0.8% | 75.3% ± 0.8% |
| Rewards to the first 32768 or the end before it | 53,501 ± 529 | 52,302 ± 513 |
| Rewards to the end of the game | 238,131 ± 2,857 | 247,198 ± 2,838 |
| Moves to the first 32768 or the end before it | 456 | 235 |
| Runtime to the first 32768, 10 cores | 2 to 4 minutes | 1 to 2 minutes |
| Replays exact | 4,000 of 4,000 games | 4,000 of 4,000 games |

    uv run python experiments/audit/chain.py                         the generating run, about 82 minutes
    uv run python experiments/audit/chain_report.py                  the reference figures
    uv run python experiments/audit/chain_check.py 100 150 4000      exact replay, about 12 minutes
    FROM=experiments/paired-games/games/arrivals-chain-split512-d3-4000-from300000.pkl TO32=1 BOUNDARY=1 BETA=0 START=300000 \
      uv run python experiments/search/dual.py MAIN.npz SECOND.npz SECOND.npz chain-NAME 3 4000
    uv run python experiments/audit/bench.py chain FLAGS NAME        a correction of player.py; chain512 likewise

Logs: `chain.log`, `chain-bench.log`, `chain_check.log`, `chain_report.log`.

## Limitations

- Each benchmark is one screen on development seeds. None was confirmed on whole games, because none passed its screen.
- B and C change the search at 0.45% of roots after the 32768; a gain or loss under about 2,500 points after the 32768
  cannot be told from zero with 2,313 boards.
- `ALIAS` uses two constants measured in Split512 seed 42's own greedy games. They are not a model of the step, and a
  different second network needs them measured again.
- `player.py` plays the reference configuration only (one network after the first 16384, `BETA=0`, `BOUNDARY`).
  `dual.py`'s other switches are not in it.
- The `a4.py`, `a4_alias.py` and `a5.py` residuals are one-step: reward plus next value less the value before, over
  the moves the networks themselves play. They say where values disagree with each other, not which value is wrong or
  what a player goes on to score. The only values set against scores are in section 6 of the report.
- The benchmarks bound the four corrections tested. They are not a bound on other changes to the search at depth 3.
- The last-stretch benchmark measures the moves made after its stop, on the reference player's boards and one set of
  seeds. Where failing games end is not evidence of where they were lost.
