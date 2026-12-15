# Stream H manifest

## Code

| What | Commit |
|---|---|
| Original Split256 0 → 1M (Apple M4) | `891d9eb`, `81e31fb`, `ea6ac9c` (clean) |
| Training 1M → 3.4M (tower) | `757ea5a`, clean tree, every session |
| Scripts, report, logs | the commit that adds this file |

## Commands

See REPORT.md, Reproduce. Order run: `identity.sh`, `preflight.py`, `rulecheck.py`, `train.sh 6600000` (stopped after
the 3.4M session), `watch.sh 1500000 2000000`, `watch.sh 2500000 3000000 3300000 4000000 4600000` (stopped after 3.3M),
`final-3.3M.sh` (stopped after Split256's q4 and q4b), `anatomy.py` at 3.3M for both (16 threads). The 1M evaluations,
`d3.sh` at 1M and the depth 1 / 2 and BOUNDARY=0 chain runs (`searchvar.py`, `vote.py` with `DEPTH=1`) were run by hand.

## Settings

All in `train.sh`; the resolved settings, command, commit, resumed checkpoint sha256, CPU seconds and peak memory of
every session are in `experiments/stream-h-split256-42/manifest.json` (the original 10 sessions, then 24).
Rate: 0.02 throughout (all sessions ≤ 3.4M); `--reset-coherence` on the 3.3M → 3.4M session only.

## Seeds

| Use | Seeds |
|---|---|
| Training | `NTUPLE_SEED=42` |
| Greedy whole games | 600,000 to 603,999 |
| chain, chain512, q4b arrivals | source games 300,000 to 303,999 |
| q4 arrivals, the 2,313 after-32768 boards | source games 0 to 3,999 |
| Depth 3 whole games after Main | 0 to 999 (`prefix-main-d3-4000-from0.pkl`) |
| Anatomy | 700,000 to 701,999 |
| Final evaluation seeds 200,000 to 209,999 | **not used** |

## Checkpoints (not in git; full sha256 in `checkpoint-hashes.txt`)

| File | sha256 (16) |
|---|---|
| `checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split256/latest.npz` (original 1M, from the MacBook) | `e466ff19f5fafeba` |
| `checkpoints/ntuple/stream-h-split256-42/games_1500000.npz` | `2c4532959aa14bb2` |
| `…/games_2000000.npz` | `d4d923c222b59bc5` |
| `…/games_2500000.npz` | `dc3252a0ba854fb2` |
| `…/games_3000000.npz` | `ae9b9ddf035e669b` |
| `…/games_3300000.npz` | `6751453ce268380d` |
| `…/latest.npz` (3.4M) | `287d545a0dd87c36` |
| Split512 originals (from the MacBook; hashes match it): `games_1000000`, `games_2000000`, `stall_3300000`, `stall_4600000`, `would_stall_5200000`, `stall_5600000`, `would_stall_6100000`, `stall_6600000` | `bbda9142…`, `81b590e9…`, `7d173d6e…`, `5cad7af0…`, `41c455bb…`, `cd89ece3…`, `b7b6a1d7…`, `a9668d82…` |
| Main, `small-three-nolate/latest.npz` | `73007d74400bb4ce` |

## Results

| File | Contents |
|---|---|
| `experiments/stream-h-split256-42/{manifest.json, training_history.csv, category_history.csv}` | Per-session provenance; training log every 1,000 games (original 0 → 1M rows included) |
| `experiments/streamb/games/h-<tag>-{alone,main}-d1-4000-from600000.npz`, `h-<tag>-main-d3-1000-from0.npz` | Greedy and depth 3 whole games |
| `experiments/paired-games/games/g-{chain,chain512}-h-<tag>-*`, `g-q4-h-*`, `g-q4b-h-*`, `post32-g-h-*` | Conversion benchmarks |
| `experiments/stream-h-split256/searchvar/` | Depth 2 and BOUNDARY=0 chain runs at 1M |
| `experiments/stream-h-split256/logs/` | All logs and comparison tables |
| `experiments/stream-h-split256/anatomy/*.npz` | Per-move anatomy records (1.2 GB, **not in git**) |
