#!/bin/bash
# Stream H0: the current trainer resumes the recovered Split256 1M checkpoint exactly as the original trainer (ea6ac9c)
# does. Both play GAMES (default 1000) games from it on one thread with the H1 settings; weights and both coherence sums
# are compared bit for bit. Outputs go to scratch directories (deleted after); the recovered checkpoint is only read.
#   bash experiments/stream-h-split256/identity.sh OLD_WORKTREE SCRATCH [GAMES]
set -u
OLD=$1; SCR=$2; GAMES=${3:-1000}
CK=$(pwd)/checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split256/latest.npz
TARGET=$((1000000 + GAMES))
export NTUPLE_SEED=42 NTUPLE_BOARD_SIZE=4 NTUPLE_NUM_TILE_LEVELS=16 NTUPLE_NETWORK=8x6 NTUPLE_LEARNING_RATE=0.02 \
  NTUPLE_DOWNGRADE_TILE=16384 NTUPLE_DOWNGRADE_REPEAT=false NTUPLE_DOWNGRADE_RULE=split256 \
  NTUPLE_OPTIMIZER=tc NTUPLE_TEMPORAL_COHERENCE=true NTUPLE_TC_DECAY=1.0 NTUPLE_LAMBDA=0.0 \
  NTUPLE_SMALL_TABLES=true NTUPLE_SMALL_OVERFLOW=0 NTUPLE_SMALL_OVERFLOW_RATE=1.0 NTUPLE_SMALL_LIMIT_TILE=128 NTUPLE_SMALL_CONTEXTS=1 \
  NTUPLE_SMALL_NINTH=false NTUPLE_SMALL_SHAPES=0-1-2-3-4-5-6-7-8@64,0-1-2-3-4-5-6-7-9@64,0-1-2-4-5-6-8-9-10@64 \
  NTUPLE_LATE_START_FRACTION=0.2 NTUPLE_LATE_START_TILE=8192 NTUPLE_LATE_START_POOL=10000 \
  NTUPLE_THREADS=1 NTUPLE_THREADS_AFTER=10000 NTUPLE_LOG_EVERY=1000 NTUPLE_CHECKPOINT_EVERY=10000
for side in old new; do
  D=$SCR/$side; mkdir -p $D
  SRC=$([ $side = old ] && echo $OLD || pwd)
  ( cd $SRC && NTUPLE_OUTPUT_DIR=$D/out NTUPLE_CHECKPOINT_DIR=$D/ck uv run python scripts/train_ntuple.py --games $TARGET --resume $CK 2>&1 | grep -v -i numba | tail -3 )
done
uv run python - "$SCR" <<'PY'
import sys, numpy as np, glob
s = sys.argv[1]
a, b = np.load(glob.glob(f"{s}/old/ck/latest.npz")[0]), np.load(glob.glob(f"{s}/new/ck/latest.npz")[0])
for k in ("weights", "coherence_errors", "coherence_abs_errors"):
    print(k, "identical" if np.array_equal(a[k], b[k]) else f"DIFFERENT ({np.count_nonzero(a[k] != b[k]):,} entries)")
print("metadata", str(a["metadata"]) == str(b["metadata"]), str(b["metadata"]))
ha = open(glob.glob(f"{s}/old/out/training_history.csv")[0]).read().splitlines()[-1].split(",")[:4]
hb = open(glob.glob(f"{s}/new/out/training_history.csv")[0]).read().splitlines()[-1].split(",")[:4]
print("history last row", ha == hb, hb)
PY
