#!/bin/bash
# Stream F, phase I: one arm from zero to 500,000 games, then its prescribed evaluation at 100,000, 300,000 and
# 500,000, its step sizes and the fixed-board diagnostics beside the control's. From the repository root:
#   bash experiments/stream-f/phase1.sh ARM [evaluate]       `evaluate` skips the training (already done)
# The control goes first: it also evaluates the historical Split512 at 500,000 games, which the others are paired with.
source experiments/stream-f/arms.sh
ARM=$1; L=experiments/stream-f/logs; R=$(arm_run $ARM) || exit 1
H=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512
F="Warning\|warn\|pedantic\|numba/issues\|^  $"
if [ "$2" != evaluate ]; then
  bash experiments/stream-f/train.sh $ARM 500000 >> $L/train-$ARM.log 2>&1 || exit 1
fi
if [ "$ARM" = control ]; then bash experiments/stream-f/evaluate.sh historical 500000 >> $L/eval-historical.log 2>&1; fi
for g in 100000 300000 500000; do bash experiments/stream-f/evaluate.sh $ARM $g >> $L/eval-$ARM.log 2>&1; done
uv run python experiments/stream-f/steps.py checkpoints/ntuple/$R/latest.npz $ARM-500000 2>&1 | grep -v "$F" >> $L/steps.log
C=checkpoints/ntuple/$(arm_run control)
if [ "$ARM" = control ]; then
  nets="control-100000=$C/games_100000.npz control-300000=$C/games_300000.npz control-500000=$C/games_500000.npz historical-500000=$H/games_500000.npz reference=$H/stall_6600000.npz"
else
  nets="$ARM-100000=checkpoints/ntuple/$R/games_100000.npz $ARM-300000=checkpoints/ntuple/$R/games_300000.npz $ARM-500000=checkpoints/ntuple/$R/games_500000.npz control-500000=$C/games_500000.npz"
fi
uv run python experiments/stream-f/diagnose.py $nets 2>&1 | grep -v "$F" > $L/diagnose-$ARM-500000.log
echo "== $(date '+%d %b %H:%M:%S') phase I of $ARM done" >> $L/eval-$ARM.log
