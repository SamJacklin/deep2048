#!/bin/bash
# The full run of the three 9-cell tables read up to 64 (the end-cell, middle-cell and 3x3 shapes beside the two strips),
# on full-ninth.sh's path: scratch-stall's first two phases, then 1M games at 0.005 with no late starts, then 50,000
# paired games against the 9-cell network. Each copy is about 3.5 GB and the disk is short, so the first stall's copy
# goes as soon as training has moved past it. Rerunning resumes.
set -uo pipefail
cd "$(dirname "$0")/../.."
RUN=methods-8x6-scratch-stall-small-three-ninth; C=checkpoints/ntuple/$RUN
N=small-three-nolate; NC=checkpoints/ntuple/$N
state() { uv run python -c "import json; print(json.load(open('$C/methods.json'))$1)" 2>/dev/null || echo 0; }  # 0 before the run has a state
games() { uv run python -c "import json,numpy as np; print(json.loads(str(np.load('$1')['metadata']))['games_played'])" 2>/dev/null || echo 0; }

if [ "$(state "['phase']")" -lt 2 ]; then
  NTUPLE_SMALL_TABLES=true NTUPLE_SMALL_SHAPES=0-1-2-3-4-5-6-7-8@64,0-1-2-3-4-5-6-7-9@64,0-1-2-4-5-6-8-9-10@64 uv run python scripts/methods.py scratch-stall --tag small-three-ninth &
  methods=$!
  until [ "$(state "['phase']")" -ge 2 ]; do
    kill -0 $methods 2>/dev/null || { echo "methods.py stopped before the second stall"; exit 1; }
    rm -f $C/would_stall_*.npz  # the points a phase would have moved on without its floor: not used here
    if [ "$(state "['phase']")" -ge 1 ]; then first=$C/stall_$(state "['phase_starts'][1]").npz
      [ -f $first ] && [ "$(games $C/latest.npz)" -gt "$(games $first)" ] && rm -f $first; fi
    /bin/sleep 60
  done
  # the copy at the second stall is what carries on: the session methods.py has just begun (0.005 with late starts) isn't
  kill $methods 2>/dev/null; pkill -9 -f -- "--run $RUN --"; wait $methods 2>/dev/null
fi
B=$(state "['phase_starts'][2]"); A=$(state "['phase_starts'][1]")
echo "stalls at $A and $B games"
[ -f $C/stall_$B.npz ] || { echo "no copy at the second stall"; exit 1; }
rm -f $C/latest.npz $C/latest.npz.tmp $C/stall_$A.npz $C/would_stall_*.npz

export NTUPLE_NETWORK=8x6 NTUPLE_SMALL_TABLES=true NTUPLE_SMALL_SHAPES=0-1-2-3-4-5-6-7-8@64,0-1-2-3-4-5-6-7-9@64,0-1-2-4-5-6-8-9-10@64 NTUPLE_TEMPORAL_COHERENCE=true NTUPLE_OPTIMIZER=tc NTUPLE_DOWNGRADE_TILE=16384
export NTUPLE_LATE_START_FRACTION=0 NTUPLE_LATE_START_TILE=8192 NTUPLE_LATE_START_POOL=10000 NTUPLE_THREADS=8 NTUPLE_THREADS_AFTER=10000 NTUPLE_SEED=42 NTUPLE_LEARNING_RATE=0.005
for ((g = B + 100000; g <= B + 1000000; g += 100000)); do
  from=$NC/latest.npz; [ -f $from ] || from=$C/stall_$B.npz
  [ "$(games $from)" -ge $g ] && continue
  uv run python scripts/train_ntuple.py --run $N --games $g --resume $from || exit 1
done
echo "CHAIN DONE at $((B + 1000000)) games"
for seeds in "" 30000:70000; do
  SEEDS=$seeds uv run python experiments/paired-games/compare.py ninth-nolate=x ninth-nolate-repeat=x three-nolate=$NC/latest.npz three-nolate-repeat=$NC/latest.npz \
    three-nolate:ninth-nolate three-nolate-repeat:ninth-nolate-repeat
done
echo COMPARE DONE
