#!/bin/bash
# Stream F, phases II and III: carry one arm's own run on to STOP games (1,000,000, 1,500,000 or 2,000,000), then
# its evaluation there, its step sizes and the fixed-board diagnostics beside the control's. From the repository root:
#   bash experiments/stream-f/phase2.sh ARM STOP [evaluate]       `evaluate` skips the training (already done)
# The control goes first: it also evaluates the historical Split512 of that age, where the original run kept one.
source experiments/stream-f/arms.sh
ARM=$1; STOP=$2; L=experiments/stream-f/logs; R=$(arm_run $ARM) || exit 1
H=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512
F="Warning\|warn\|pedantic\|numba/issues\|^  $"
if [ "$3" != evaluate ]; then
  bash experiments/stream-f/train.sh $ARM $STOP >> $L/train-$ARM.log 2>&1 || exit 1
fi
if [ "$ARM" = control ] && [ -f $H/games_$STOP.npz ]; then bash experiments/stream-f/evaluate.sh historical $STOP >> $L/eval-historical.log 2>&1; fi
bash experiments/stream-f/evaluate.sh $ARM $STOP >> $L/eval-$ARM.log 2>&1
uv run python experiments/stream-f/steps.py checkpoints/ntuple/$R/latest.npz $ARM-$STOP 2>&1 | grep -v "$F" >> $L/steps.log
C=checkpoints/ntuple/$(arm_run control)
if [ "$ARM" = control ]; then
  nets="control-$STOP=$C/games_$STOP.npz"
  [ -f $H/games_$STOP.npz ] && nets="$nets historical-$STOP=$H/games_$STOP.npz"
  nets="$nets reference=$H/stall_6600000.npz"
else
  nets="$ARM-500000=checkpoints/ntuple/$R/games_500000.npz $ARM-$STOP=checkpoints/ntuple/$R/games_$STOP.npz"
  [ -f $C/games_$STOP.npz ] && nets="$nets control-$STOP=$C/games_$STOP.npz"
fi
uv run python experiments/stream-f/diagnose.py $nets 2>&1 | grep -v "$F" > $L/diagnose-$ARM-$STOP.log
echo "== $(date '+%d %b %H:%M:%S') $ARM at $STOP evaluated" >> $L/eval-$ARM.log
