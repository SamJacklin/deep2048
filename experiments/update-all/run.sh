#!/bin/bash
# Carry split512 on from 6.6M games with every legal afterstate learning towards its expectation (UPDATE_ALL), the
# original run's last phase otherwise. From the repository root: RATE=0.00125 bash experiments/update-all/run.sh NAME GAMES SYNC [trainer options]
R=split512-all-$1
RATE=${RATE:-0.00125}
BASE=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/stall_6600000.npz
echo "== $(date '+%H:%M') $R: $2 games from 6.6M at TC rate $RATE, a frozen copy refreshed every $3 games, ${*:4}"
NTUPLE_NETWORK=8x6 NTUPLE_LEARNING_RATE=$RATE NTUPLE_OPTIMIZER=tc NTUPLE_TEMPORAL_COHERENCE=true NTUPLE_DOWNGRADE_TILE=16384 NTUPLE_DOWNGRADE_RULE=split512 \
NTUPLE_SMALL_TABLES=true NTUPLE_SMALL_SHAPES='0-1-2-3-4-5-6-7-8@64,0-1-2-3-4-5-6-7-9@64,0-1-2-4-5-6-8-9-10@64' \
NTUPLE_LATE_START_FRACTION=0.2 NTUPLE_LATE_START_TILE=8192 NTUPLE_THREADS=8 NTUPLE_CHECKPOINT_EVERY=10000000 NTUPLE_LOG_EVERY=100 \
NTUPLE_UPDATE_ALL=true NTUPLE_TARGET_SYNC_GAMES=$3 \
uv run python -u scripts/train_ntuple.py --run $R --games $((6600000 + $2)) --resume $BASE "${@:4}" | grep --line-buffered -v "^  saved\|^{\|^}\|^  \""
echo "== $(date '+%H:%M') $R done"
