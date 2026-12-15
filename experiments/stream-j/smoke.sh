#!/bin/bash
# Stream J, smoke test: each arm named trained from zero for 2,000 games, saved, resumed and trained to 3,000, in runs
# named stream-j-smoke-ARM that are removed afterwards. Eight threads from 1,000 games so the threaded path and a
# resume are both exercised; the experiment's own runs start again from zero with the recipe unchanged.
#   bash experiments/stream-j/smoke.sh ARM [ARM ...] >> experiments/stream-j/logs/smoke.log 2>&1
source experiments/stream-j/arms.sh
for arm in "$@"; do
  R=stream-j-smoke-$arm
  rm -rf experiments/$R checkpoints/ntuple/$R
  for g in 2000 3000; do
    from=""; [ $g = 3000 ] && from="--resume checkpoints/ntuple/$R/latest.npz"
    env $RECIPE $(arm_settings $arm) NTUPLE_THREADS_AFTER=1000 NTUPLE_CHECKPOINT_EVERY=1000 NTUPLE_LOG_EVERY=500 /usr/bin/time -l uv run python -u scripts/train_ntuple.py --run $R --games $g $from 2>&1 \
      | grep "^Training\|^Resuming\|saved\|maximum resident\| real " | tail -4
  done
  uv run python experiments/stream-j/smoke_check.py $arm checkpoints/ntuple/$R/latest.npz experiments/$R 2>&1 | grep -v "Warning\|warn"
  rm -rf experiments/$R checkpoints/ntuple/$R
done
