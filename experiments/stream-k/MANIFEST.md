# Stream K: manifest

What Stream K reads, what it writes and how to rerun it. The frozen plan is `plan.json` (written 23 December 2026 at
`52663a7`, before any switching arm was run on a panel); it holds every digest in full. Nothing here trains or
changes a checkpoint, and the final evaluation seeds 200,000 to 209,999 are not read.

## Inputs (read only)

| Role | File | Size | sha256 |
|---|---|---:|---|
| Main: plays to the first 16384 in every arm | `checkpoints/ntuple/small-three-nolate/latest.npz` | 3.47 GB | `73007d74…5681739a` |
| Split512 at 6.6M: the incumbent late network, and every arm's network after the first 32768 | `checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/stall_6600000.npz` | 3.47 GB | `a9668d82…cda5118` |
| Split64 at 6.4M: the temporary expert | `checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split64/latest.npz` | 3.47 GB | `9655030b…f06c2955` |
| The search | `experiments/search/dual.py`, loaded unchanged through `experiments/audit/ref.py` | | `8126ebfd…feafc0e` |
| Panel A: 4,000 source games from seed 0, 3,585 quarter arrivals played to by Split64 | `experiments/paired-games/games/arrivals-q4-d3-4000-from0.pkl` | | `3abca536…93d346de` |
| Panel B: 4,000 source games from seed 300,000, 3,626 quarter arrivals played to by Split512 | `experiments/paired-games/games/arrivals-q4b-split512-d3-4000-from300000.pkl` | | `1baca7e1…ba8b62f7` |
| Archived results the replays are checked against | the `q4-…`, `q4b-…`, `post32-…` arrays and `chain-split512-d3-4000-from300000-reference.pkl` in `experiments/paired-games/games/` | | in `plan.json` |

Split64's path and digest are the ones panel A's own generation metadata records (`late`, `late_sha256`).

P7 at 6.4M (`checkpoints/ntuple/stream-j-p7-r5-two-eights-128-seed42/games_6400000.npz`, `f8098772…`) is frozen for
later work and is not loaded by anything here.

## Code

| File | What it does |
|---|---|
| `policy.py` | The routing rule: the board's mass and the network that searches a real board in each arm |
| `player.py` | A game in legs with `dual.py`'s own search, stopping at each mass and at the first 32768 to save the board, score and generator state |
| `run.py` | An arm's games on a panel, in shards of 200 written whole and reused by a rerun |
| `queue.sh` | The runs in order, one at a time, each logged |
| `parity.py` | The replays against the archive, row by row, and the sham against K0 |
| `analyse.py` | Each arm against K0 game for game: the pairing checks, the tables and the intervals |
| `crossed.py` | The crossed pilot: its sample, its checks and its tables |
| `freeze.py` | Writes `plan.json` once |
| `test_policy.py`, `test_replay.py` | 18 tests of the rule without checkpoints; 12 replay tests on panel A's first 32 arrivals |

## Outputs

| Files | Content |
|---|---|
| `data/PANEL-ARM-to32.pkl` | Each source game to its first 32768 or its end before it, with every stop's board, score and generator state |
| `data/PANEL-ARM-full.pkl` | The same games carried on from their own saved states to the end with Split512 |
| `data/PANEL-ARM-STOP-pilot.pkl`, `data/pilot-PANEL-seeds.json` | The crossed pilot's paths and its sampled seeds |
| `data/analysis-PANEL.json`, `data/pilot-PANEL.json` | The analyses' figures |
| `logs/` | Each run's progress, the parity check, the tests and the analyses as printed |
| `REPORT.md`, `PROGRESS.md` | The result and the dated log of how it was reached |
| `data/shards/` | Not committed: the merged run files hold the same games |

Every run file records its inputs' digests, the commit, the timings, the workers, the machine and the peak memory.
Scores are capped as the reference's are: a game stops when a second 32768 appears.

## Rerunning

```
uv run pytest experiments/stream-k/test_policy.py experiments/stream-k/test_replay.py
experiments/stream-k/queue.sh history     # the replays of history, the sham, then parity.py
experiments/stream-k/queue.sh primary     # K1 against K0 on panels A and B, then the analysis
experiments/stream-k/queue.sh A K2 to32 --shadow     # one run
uv run python experiments/stream-k/analyse.py A K1 K2
uv run python experiments/stream-k/crossed.py A sample     # the pilot's 500 seeds, drawn once
uv run python experiments/stream-k/run.py A D565 full --seeds experiments/stream-k/data/pilot-A-seeds.json --tag pilot     # each of D555 to D666
uv run python experiments/stream-k/crossed.py A
experiments/stream-k/queue.sh A D566 to32     # the Split64 finish on K1's exits, the whole panel
```

Games are deterministic given the panel, the arm and the checkpoints, so a rerun reproduces every record; only the
timings differ.

## Seeds

Panel A uses seeds 0 to 3,999 and panel B 300,000 to 303,999; both informed earlier research and neither is
confirmation. Seeds 800,000 to 801,999 are reserved for a fresh whole-game screen and are unused so far.
`PROGRESS.md` lists every seed block found in use across the project.
