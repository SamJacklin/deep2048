#!/bin/bash
# Stream J: one arm from zero to STOP games (default 500,000), its evaluation at each milestone it passed on the
# way that has not been evaluated yet, and how its tables are being trained at STOP (j1_learning.py, J7.1's
# effective step). From the repository root:
#   bash experiments/stream-j/phase1.sh ARM [STOP] [evaluate]       `evaluate` skips the training (already done)
source experiments/stream-j/arms.sh
ARM=$1; STOP=${2:-500000}; L=experiments/stream-j/logs; R=$(arm_run $ARM) || exit 1
if [ "$3" != evaluate ]; then
  bash experiments/stream-j/train.sh $ARM $STOP >> $L/train-$ARM.log 2>&1 || exit 1
fi
for g in 100000 300000 500000 1000000 1500000 2000000 3300000 4600000 5600000 6600000; do
  [ $g -le $STOP ] && [ -f checkpoints/ntuple/$R/games_$g.npz ] && [ ! -f experiments/stream-j/data/monitor-$ARM-$g.npz ] && bash experiments/stream-j/evaluate.sh $ARM $g >> $L/eval-$ARM.log 2>&1
done
echo "== $(date '+%d %b %H:%M:%S') $ARM evaluated to $STOP" >> $L/eval-$ARM.log
if [ ! -f experiments/stream-j/data/j1-learning-$ARM-$STOP.json ]; then
  uv run python experiments/stream-j/j1_learning.py checkpoints/ntuple/$R/latest.npz $ARM-$STOP 2>&1 | grep -v "Warning\|warn" > $L/learning-$ARM-$STOP.log
fi
exit 0
