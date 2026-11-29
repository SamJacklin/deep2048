#!/bin/bash
# The 9-cell design's full run, on the path that made the best small-tile network: scratch-stall's first two phases (TC
# at 0.02 to a stall, then 0.02 with the sums reset to a stall), then 1M games at 0.005 with no late starts (as
# small-4.8m-nolate did from the small-tile run's second stall, 4.8M to 5.8M), then 50,000 paired games against that
# network. Copies are kept only at the second stall and the end: each is 3.6 GB. Rerunning resumes.
set -uo pipefail
cd "$(dirname "$0")/../.."
RUN=methods-8x6-scratch-stall-small-ninth; C=checkpoints/ntuple/$RUN
N=small-ninth-nolate; NC=checkpoints/ntuple/$N
state() { uv run python -c "import json; print(json.load(open('$C/methods.json'))$1)" 2>/dev/null; }
games() { uv run python -c "import json,numpy as np; print(json.loads(str(np.load('$1')['metadata']))['games_played'])" 2>/dev/null || echo 0; }

if [ "$(state "['phase']")" -lt 2 ]; then
  NTUPLE_SMALL_TABLES=true NTUPLE_SMALL_NINTH=true uv run python scripts/methods.py scratch-stall --tag small-ninth &
  methods=$!
  until [ "$(state "['phase']")" -ge 2 ]; do
    kill -0 $methods 2>/dev/null || { echo "methods.py stopped before the second stall"; exit 1; }
    rm -f $C/would_stall_*.npz  # the points a phase would have moved on without its floor: not used here
    /bin/sleep 60
  done
  # the copy at the second stall is what carries on: the session methods.py has just begun (0.005 with late starts) isn't
  kill $methods 2>/dev/null; pkill -9 -f -- "--run $RUN --"; wait $methods 2>/dev/null
fi
B=$(state "['phase_starts'][2]"); A=$(state "['phase_starts'][1]")
echo "stalls at $A and $B games"
[ -f $C/stall_$B.npz ] || { echo "no copy at the second stall"; exit 1; }
rm -f $C/latest.npz $C/latest.npz.tmp $C/stall_$A.npz $C/would_stall_*.npz

export NTUPLE_NETWORK=8x6 NTUPLE_SMALL_TABLES=true NTUPLE_SMALL_NINTH=true NTUPLE_TEMPORAL_COHERENCE=true NTUPLE_OPTIMIZER=tc NTUPLE_DOWNGRADE_TILE=16384
export NTUPLE_LATE_START_FRACTION=0 NTUPLE_LATE_START_TILE=8192 NTUPLE_LATE_START_POOL=10000 NTUPLE_THREADS=8 NTUPLE_THREADS_AFTER=10000 NTUPLE_SEED=42 NTUPLE_LEARNING_RATE=0.005
for ((g = B + 100000; g <= B + 1000000; g += 100000)); do
  from=$NC/latest.npz; [ -f $from ] || from=$C/stall_$B.npz
  [ "$(games $from)" -ge $g ] && continue
  uv run python scripts/train_ntuple.py --run $N --games $g --resume $from || exit 1
done
echo "CHAIN DONE at $((B + 1000000)) games"
for seeds in "" 30000:70000; do
  SEEDS=$seeds uv run python experiments/paired-games/compare.py small-nolate-5800000=x small-nolate-5800000-repeat=x ninth-nolate=$NC/latest.npz ninth-nolate-repeat=$NC/latest.npz \
    ninth-nolate:small-nolate-5800000 ninth-nolate-repeat:small-nolate-5800000-repeat
done
echo COMPARE DONE
