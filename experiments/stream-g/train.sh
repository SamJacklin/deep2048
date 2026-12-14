#!/bin/bash
# Stream G: from-scratch Split512 training-distribution arms, seed 42, on the tower. From the repository root:
#   bash experiments/stream-g/train.sh ARM TARGET      ARM: control | late40 | quarter20; TARGET: total games (multiple of 100,000)
# Trains ARM in 100,000-game sessions (the original convention: each session resumes latest.npz; synthetic and genuine
# pools start empty at every session) until it reaches TARGET, saving games_<n>.npz at every 100,000. Every setting is
# passed explicitly; the resolved settings are in experiments/stream-g-split512-ARM-42/manifest.json.
# Learning-rate schedule (original): 0.02 to 3.3M, coherence reset once at 3.3M, 0.02 to 4.6M, 0.005 to 5.6M, 0.00125 after.
set -u
ARM=$1; TARGET=$2
NAME=stream-g-split512-$ARM-42
CK=checkpoints/ntuple/$NAME
export NTUPLE_SEED=42 NTUPLE_BOARD_SIZE=4 NTUPLE_NUM_TILE_LEVELS=16 NTUPLE_NETWORK=8x6 \
  NTUPLE_DOWNGRADE_TILE=16384 NTUPLE_DOWNGRADE_REPEAT=false NTUPLE_DOWNGRADE_RULE=split512 \
  NTUPLE_OPTIMIZER=tc NTUPLE_TEMPORAL_COHERENCE=true NTUPLE_TC_DECAY=1.0 \
  NTUPLE_LAMBDA=0.0 \
  NTUPLE_SMALL_TABLES=true NTUPLE_SMALL_OVERFLOW=0 NTUPLE_SMALL_OVERFLOW_RATE=1.0 NTUPLE_SMALL_LIMIT_TILE=128 NTUPLE_SMALL_CONTEXTS=1 \
  NTUPLE_SMALL_NINTH=false NTUPLE_SMALL_SHAPES=0-1-2-3-4-5-6-7-8@64,0-1-2-3-4-5-6-7-9@64,0-1-2-4-5-6-8-9-10@64 \
  NTUPLE_SCALE_FEATURE=false NTUPLE_GUIDE_DEPTH=0 NTUPLE_RANK_STEP=0.0 \
  NTUPLE_EXPECTED_BACKUP_EMPTY=0 NTUPLE_AFTERSTATE_POOL_FRACTION=0.0 NTUPLE_UPDATE_ALL=false \
  NTUPLE_LATE_START_TILE=8192 NTUPLE_LATE_START_POOL=10000 \
  NTUPLE_THREADS=8 NTUPLE_THREADS_AFTER=10000 NTUPLE_LOG_EVERY=1000 NTUPLE_CHECKPOINT_EVERY=10000
# null settings: left unset so the defaults (None) apply
unset NTUPLE_LEARNING_RATE_END NTUPLE_LAMBDA_END NTUPLE_STAGE_TILE NTUPLE_STAGE_DOWNGRADE_TILE NTUPLE_GOAL_TILE NTUPLE_START_POOL NTUPLE_AFTERSTATE_POOL
case $ARM in
  control)   export NTUPLE_LATE_START_FRACTION=0.2 NTUPLE_QUARTER_START_FRACTION=0.0 ;;
  late40)    export NTUPLE_LATE_START_FRACTION=0.4 NTUPLE_QUARTER_START_FRACTION=0.0 ;;
  quarter20) export NTUPLE_LATE_START_FRACTION=0.2 NTUPLE_QUARTER_START_FRACTION=0.2 NTUPLE_QUARTER_POOL=10000 NTUPLE_QUARTER_MIN_POOL=256 ;;
  *) echo "unknown arm $ARM"; exit 2 ;;
esac
while true; do
  DONE=0
  [ -f $CK/latest.npz ] && DONE=$(uv run python -c "import numpy as np,json; print(json.loads(str(np.load('$CK/latest.npz')['metadata']))['games_played'])")
  [ "$DONE" -ge "$TARGET" ] && break
  NEXT=$((DONE + 100000))
  if   [ "$NEXT" -le 3300000 ]; then RATE=0.02
  elif [ "$NEXT" -le 4600000 ]; then RATE=0.02
  elif [ "$NEXT" -le 5600000 ]; then RATE=0.005
  else RATE=0.00125; fi
  RESET=""; [ "$DONE" -eq 3300000 ] && RESET="--reset-coherence"
  RESUME=""; [ "$DONE" -gt 0 ] && RESUME="--resume $CK/latest.npz"
  echo "== $(date '+%F %T') $NAME $DONE -> $NEXT, rate $RATE $RESET"
  NTUPLE_LEARNING_RATE=$RATE /usr/bin/time -v uv run python scripts/train_ntuple.py --run $NAME --games $NEXT $RESUME $RESET --snapshot-at $NEXT 2>&1 \
    | grep --line-buffered -v -E "Numba|numba|pedantic|^\s*$|report the warning|minimal reproducer|github.com/numba|_learn\(weights|^\s+(Page|Volun|Invol|Swap|File|Socket|Signal|Average|Minor|Major|Percent|User|System)"
  RC=${PIPESTATUS[0]}
  [ "$RC" -eq 0 ] || { echo "== $(date '+%F %T') session FAILED (exit $RC)"; exit 3; }
done
echo "== $(date '+%F %T') $NAME at $TARGET"
