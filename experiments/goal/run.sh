#!/bin/bash
# split512's last three phases again from its 3.3M checkpoint, every game ending on the move that makes the 32768
# (worth 260,000 after its reward). The run's own phase points and rates, in its sessions of 100,000 games, and the
# temporal coherence sums reset at 3.3M as they were. From the repository root:
#     bash experiments/goal/run.sh >> experiments/goal/run.log 2>&1
# Rerun to resume. Only latest.npz is kept: a checkpoint is 3.5 GB.
R=split512-goal260k-from3.3M
C=checkpoints/ntuple/$R/latest.npz
BASE=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/stall_3300000.npz
for ((t = 3400000; t <= 6600000; t += 100000)); do
  if [ -f "$C" ]; then
    played=$(uv run python -c "import json, numpy as np; print(json.loads(str(np.load('$C')['metadata']))['games_played'])")
    [ "$played" -ge "$t" ] && continue
    from="$C"
  else
    from="$BASE --reset-coherence"
  fi
  free=$(df -g . | tail -1 | awk '{print $4}')
  if [ "$free" -lt 5 ]; then echo "== $(date '+%H:%M') stopped before $t: only $free GiB of disk free"; exit 1; fi
  rate=0.02; [ "$t" -gt 4600000 ] && rate=0.005; [ "$t" -gt 5600000 ] && rate=0.00125
  echo "== $(date '+%H:%M') to $t games at TC rate $rate"
  NTUPLE_NETWORK=8x6 NTUPLE_LEARNING_RATE=$rate NTUPLE_OPTIMIZER=tc NTUPLE_TEMPORAL_COHERENCE=true NTUPLE_DOWNGRADE_TILE=16384 \
  NTUPLE_DOWNGRADE_RULE=split512 NTUPLE_SMALL_TABLES=true NTUPLE_SMALL_SHAPES='0-1-2-3-4-5-6-7-8@64,0-1-2-3-4-5-6-7-9@64,0-1-2-4-5-6-8-9-10@64' \
  NTUPLE_LATE_START_FRACTION=0.2 NTUPLE_LATE_START_TILE=8192 NTUPLE_THREADS=8 NTUPLE_CHECKPOINT_EVERY=50000 \
  NTUPLE_GOAL_TILE=32768 NTUPLE_GOAL_VALUE=260000 \
  uv run python -u scripts/train_ntuple.py --run $R --games $t --resume $from | grep --line-buffered -v "^  saved\|^{\|^}\|^  \""
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "== $(date '+%H:%M') the trainer stopped short of $t"; exit 1; fi
done
echo "== $(date '+%H:%M') goal run done"
