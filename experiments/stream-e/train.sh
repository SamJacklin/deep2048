#!/bin/bash
# Stream E's one training experiment: Split512 carried on from its 3.3M checkpoint as the original run's second phase
# played it (TC rate 0.02, the coherence sums reset, a fifth of the games started late), in two arms to the same game counts:
#   lap      a second copy of the tuple tables for afterstates holding a 16384 or more (NTUPLE_LAP_TILE=16384), copied
#            from the first by add_lap.py so every board starts at the value it had
#   control  the network as it was
# From the repository root:   bash experiments/stream-e/train.sh STOP [ARM ...] >> experiments/stream-e/logs/train.log 2>&1
# trains each arm (default: lap control) on to STOP games in all, keeps the weights at STOP as games_STOP.npz (no
# coherence sums: latest.npz holds them for resuming), then runs monitor.py and screen.py on each.
STOP=$1; shift
ARMS=${*:-lap control}
BASE=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/stall_3300000.npz
for arm in $ARMS; do
  R=stream-e-$arm-from3.3M
  C=checkpoints/ntuple/$R/latest.npz
  extra=""; [ "$arm" = lap ] && extra="NTUPLE_LAP_TILE=16384"
  if [ -f "$C" ]; then
    from="$C"
  elif [ "$arm" = lap ]; then
    mkdir -p checkpoints/ntuple/$R
    uv run python experiments/stream-e/add_lap.py $BASE checkpoints/ntuple/$R/start.npz --drop-coherence 2>&1 | grep -v "Warning\|warn"
    from="checkpoints/ntuple/$R/start.npz"
  else
    from="$BASE --reset-coherence"
  fi
  free=$(df -g . | tail -1 | awk '{print $4}')
  if [ "$free" -lt 15 ]; then echo "== $(date '+%H:%M') stopped before $arm to $STOP: only $free GiB of disk free"; exit 1; fi
  echo "== $(date '+%H:%M') $R to $STOP games at TC rate 0.02 from $from ($free GiB of disk free)"
  env $extra NTUPLE_NETWORK=8x6 NTUPLE_LEARNING_RATE=0.02 NTUPLE_OPTIMIZER=tc NTUPLE_TEMPORAL_COHERENCE=true NTUPLE_DOWNGRADE_TILE=16384 \
  NTUPLE_DOWNGRADE_RULE=split512 NTUPLE_SMALL_TABLES=true NTUPLE_SMALL_SHAPES='0-1-2-3-4-5-6-7-8@64,0-1-2-3-4-5-6-7-9@64,0-1-2-4-5-6-8-9-10@64' \
  NTUPLE_LATE_START_FRACTION=0.2 NTUPLE_LATE_START_TILE=8192 NTUPLE_THREADS=8 NTUPLE_CHECKPOINT_EVERY=100000 NTUPLE_LOG_EVERY=1000 \
  /usr/bin/time -l uv run python -u scripts/train_ntuple.py --run $R --games $STOP --resume $from 2>&1 \
    | grep --line-buffered -v "Warning\|warn\|pedantic\|numba/issues\|^  $\|^$" | grep --line-buffered -v '^ *"\|^ *[][{}],*$\|page\|swaps\|signals\|context switches\|messages\|block .*put operations\|instructions retired\|cycles elapsed\|shared text\|unshared'  
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "== $(date '+%H:%M') the trainer stopped short of $STOP"; exit 1; fi
  uv run python - <<P 2>&1 | grep -v "Warning\|warn"
import json, numpy as np
z = np.load("$C")
assert json.loads(str(z["metadata"]))["games_played"] == $STOP
np.savez("checkpoints/ntuple/$R/games_$STOP.npz", weights=z["weights"], tuples=z["tuples"], features=z["features"], metadata=z["metadata"])
print("kept checkpoints/ntuple/$R/games_$STOP.npz, weights only")
P
done
for arm in $ARMS; do
  R=stream-e-$arm-from3.3M
  others=""; [ "$arm" = control ] && [ -f experiments/stream-e/data/monitor-lap-$STOP.npz ] && others="--against lap-$STOP"
  echo "== $(date '+%H:%M') monitor and screen, $arm at $STOP"
  uv run python experiments/stream-e/monitor.py checkpoints/ntuple/$R/games_$STOP.npz $arm-$STOP 4000 $others 2>&1 | grep -v "Warning\|warn\|pedantic\|numba/issues\|^  $\|^$"
  uv run python experiments/stream-e/screen.py checkpoints/ntuple/$R/games_$STOP.npz $arm-$STOP chain chain512 $others 2>&1 | grep -v "Warning\|warn\|pedantic\|numba/issues\|^  $\|^$"
done
echo "== $(date '+%H:%M') stop $STOP done"
