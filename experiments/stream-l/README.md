# Stream L: learning from disagreements at depth 3

Can anything be learned from the moves where Split64 and Split512 part, at full-width depth 3? Three questions in
order: a gate at the first disagreement (L1), what the disagreement is worth under new spawns (L2), and a compact
correction to frozen P7 trained under its own search (L3). The verdict and figures are in `REPORT.md`; the plan
frozen before any outcome was modelled is `plan.json`; inputs, seeds and streams are in `MANIFEST.md`; the dated
log is `PROGRESS.md`.

Every command runs from the repository root. Nothing writes to a checkpoint, and no script reads seeds 200,000 to
209,999.

## Files

| File | What it does |
|---|---|
| `dataset.py` | L0: Stream K's paired games rebuilt from its committed files and checked against every figure on record |
| `features.py`, `gates.py` | L1: the features of a first disagreement and the ridge and boosting gates, scored out of fold |
| `replay.py` | the window player: Split64 for a budget of moves inside 32,000 ≤ M < 32,512, or by the margin gate |
| `counterfactual.py` | L2: roots restored from Stream K's records, four arms on new futures; L1's online replay |
| `natural.py` | L3: Main then frozen P7 from the deal to the gate arrival (16384 the largest tile, M ≥ 31,744) |
| `residual.py` | L3: the correction (8 hashed tables of 2^20 float32) and the corrected depth-3 search |
| `train.py` | L3: arms A (TD on the correction), B (model-based replay), C (search-aware preference) |
| `evaluate.py` | L3: zero-correction parity, paired screens from gate arrivals, chain512, the report |
| `common.py`, `freeze.py` | pinned checkpoints, random streams, shards; the plan's writer |
| `queue.sh` | the L3 steps in the order they were run, detached and resumable |
| `test_data.py`, `test_replay.py`, `test_residual.py` | the tests |

## Without checkpoints: L0 and L1

Needs only the files Stream K committed (`experiments/stream-k/data/`); about 30 seconds.

```sh
uv run python experiments/stream-l/dataset.py     # data/decisions.npz, outcomes.npz, l0.json
uv run python experiments/stream-l/gates.py       # data/l1.json, l1_predictions.npz, the tables of L1_REPORT.md
uv run pytest experiments/stream-l/test_data.py -q
```

## With checkpoints

The four checkpoints of `MANIFEST.md` must be in place; each is hashed against its pinned digest before it is
loaded. Times are for an Apple M4 with 10 threads to itself.

### Smoke tests (about 10 minutes)

```sh
uv run pytest experiments/stream-l -q                                   # 30 tests
uv run python experiments/stream-l/counterfactual.py gate                # the margin gate online, 64 games
uv run python experiments/stream-l/counterfactual.py run pilot --roots 16   # the first shard of the pilot
uv run python experiments/stream-l/evaluate.py parity                    # a table of zeros is P7 (needs natural.py development)
uv run python experiments/stream-l/train.py A --sizes 1000              # a short training run (needs natural.py training)
```

### L2: new futures from the first disagreement (about 25 minutes)

```sh
uv run python experiments/stream-l/counterfactual.py sample     # refuses if data/l2-roots.json exists: drawn once
uv run python experiments/stream-l/counterfactual.py run pilot
uv run python experiments/stream-l/counterfactual.py analyse pilot
```

### L3: natural positions (about 75 minutes)

```sh
for block in development training held-out second; do uv run python experiments/stream-l/natural.py $block; done
```

### L3: training, one arm at a time

```sh
uv run python experiments/stream-l/train.py A --sizes 10000 50000 100000   # continuations; minutes
uv run python experiments/stream-l/train.py B --sizes 10000 50000 100000    # continuations; minutes
uv run python experiments/stream-l/train.py C --sizes 1024                 # labelled roots; about 15 minutes
```

A table is saved as `data/residuals/ARM-SIZE.npy` (32 MiB, not committed) with its facts and sha256 in
`data/residual-ARM-SIZE.json` (committed). P7's file and arrays are hashed before and after.

### L3: evaluation

```sh
uv run python experiments/stream-l/evaluate.py screen P7 --finish split512 p7       # the control
uv run python experiments/stream-l/evaluate.py screen Split512 --finish split512    # the reference
uv run python experiments/stream-l/evaluate.py screen A-10000                       # to the first 32768 or the end
uv run python experiments/stream-l/evaluate.py screen A-10000 --finish split512 p7  # then to the end of the game
uv run python experiments/stream-l/evaluate.py screen A-10000 --block second
uv run python experiments/stream-l/evaluate.py chain A-10000                        # chain512 and the rare positions
uv run python experiments/stream-l/evaluate.py report                               # data/l3.json and the tables
```

Every arm starts from the same gate arrivals with each arrival's own board, score and generator state, so arms are
paired game for game.

All of L3 in one detached job, skipping steps already done:

```sh
nohup experiments/stream-l/queue.sh > /dev/null 2>&1 &     # progress in experiments/stream-l/logs/queue.log
```

## Resuming

`counterfactual.py run`, `natural.py` and `evaluate.py screen` and `chain` write their work in shards under
`data/shards/` (not committed). Run the same command again after an interruption: a shard whose key and items
match is read, the rest is played. `train.py` restarts an arm from zeros; arm C keeps its labels in
`data/l3-labels-C-SIZE.pkl` and reuses them.

## Tests

```sh
uv run pytest experiments/stream-l -q     # Stream L: 30 tests, about 12 minutes; 16 need checkpoints and skip without
uv run pytest                             # the repository's own tests
```
