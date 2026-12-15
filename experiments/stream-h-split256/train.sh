#!/bin/bash
# Stream H: Split256 (seed 42) carried on from the recovered original 1M checkpoint through the champion Split512's
# fixed schedule, in 100,000-game sessions (each resumes latest.npz). From the repository root:
#   bash experiments/stream-h-split256/train.sh TARGET
# Schedule (H2, fixed by age, not by stalls): 0.02 to 3.3M; the coherence sums reset once as the 3.3M->3.4M session
# resumes; 0.02 to 4.6M; 0.005 to 5.6M; 0.00125 to 6.6M. Full checkpoints (weights and both coherence sums) are kept
# as games_<n>.npz at the H3 ages and every 500,000; latest.npz is always the newest resumable state.
# Run: experiments/stream-h-split256-42 (manifest, history: the original's 10 sessions copied in first, then these),
# checkpoints/ntuple/stream-h-split256-42. The original files are never written to.
set -u
TARGET=$1
NAME=stream-h-split256-42
CK=checkpoints/ntuple/$NAME
KEEP=" 1500000 2000000 2500000 3000000 3300000 3500000 4000000 4500000 4600000 5000000 5200000 5500000 5600000 6000000 6100000 6500000 6600000 "
export NTUPLE_SEED=42 NTUPLE_BOARD_SIZE=4 NTUPLE_NUM_TILE_LEVELS=16 NTUPLE_NETWORK=8x6 \
  NTUPLE_DOWNGRADE_TILE=16384 NTUPLE_DOWNGRADE_REPEAT=false NTUPLE_DOWNGRADE_RULE=split256 \
  NTUPLE_OPTIMIZER=tc NTUPLE_TEMPORAL_COHERENCE=true NTUPLE_TC_DECAY=1.0 NTUPLE_LAMBDA=0.0 \
  NTUPLE_SMALL_TABLES=true NTUPLE_SMALL_OVERFLOW=0 NTUPLE_SMALL_OVERFLOW_RATE=1.0 NTUPLE_SMALL_LIMIT_TILE=128 NTUPLE_SMALL_CONTEXTS=1 \
  NTUPLE_SMALL_NINTH=false NTUPLE_SMALL_SHAPES=0-1-2-3-4-5-6-7-8@64,0-1-2-3-4-5-6-7-9@64,0-1-2-4-5-6-8-9-10@64 \
  NTUPLE_SCALE_FEATURE=false NTUPLE_GUIDE_DEPTH=0 NTUPLE_RANK_STEP=0.0 \
  NTUPLE_EXPECTED_BACKUP_EMPTY=0 NTUPLE_AFTERSTATE_POOL_FRACTION=0.0 NTUPLE_UPDATE_ALL=false NTUPLE_QUARTER_START_FRACTION=0.0 \
  NTUPLE_LATE_START_FRACTION=0.2 NTUPLE_LATE_START_TILE=8192 NTUPLE_LATE_START_POOL=10000 \
  NTUPLE_THREADS=8 NTUPLE_THREADS_AFTER=10000 NTUPLE_LOG_EVERY=1000 NTUPLE_CHECKPOINT_EVERY=10000
unset NTUPLE_LEARNING_RATE_END NTUPLE_LAMBDA_END NTUPLE_STAGE_TILE NTUPLE_STAGE_DOWNGRADE_TILE NTUPLE_GOAL_TILE NTUPLE_START_POOL NTUPLE_AFTERSTATE_POOL
[ -f $CK/latest.npz ] || { echo "no $CK/latest.npz: run setup first"; exit 2; }
while true; do
  DONE=$(uv run python -c "import numpy as np,json; print(json.loads(str(np.load('$CK/latest.npz')['metadata']))['games_played'])")
  [ "$DONE" -ge "$TARGET" ] && break
  NEXT=$((DONE + 100000))
  if   [ "$NEXT" -le 4600000 ]; then RATE=0.02
  elif [ "$NEXT" -le 5600000 ]; then RATE=0.005
  else RATE=0.00125; fi
  RESET=""; [ "$DONE" -eq 3300000 ] && RESET="--reset-coherence"
  SNAP=""; [[ "$KEEP" == *" $NEXT "* ]] && SNAP="--snapshot-at $NEXT"
  echo "== $(date '+%F %T') $NAME $DONE -> $NEXT, rate $RATE $RESET $SNAP"
  NTUPLE_LEARNING_RATE=$RATE /usr/bin/time -v uv run python scripts/train_ntuple.py --run $NAME --games $NEXT --resume $CK/latest.npz $RESET $SNAP 2>&1 \
    | grep --line-buffered -v -E "Numba|numba|pedantic|^\s*$|report the warning|minimal reproducer|github.com/numba|_learn\(weights|^\s+(Page|Volun|Invol|Swap|File|Socket|Signal|Average|Minor|Major|Percent|User|System)"
  RC=${PIPESTATUS[0]}
  [ "$RC" -eq 0 ] || { echo "== $(date '+%F %T') session FAILED (exit $RC)"; exit 3; }
done
echo "== $(date '+%F %T') $NAME at $TARGET"
