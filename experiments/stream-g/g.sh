#!/bin/bash
# Stream G orchestrator, round robin by 100,000-game sessions: control, late40, quarter20 to TARGET (default 500,000).
# Evaluations (eval.sh) at 300,000, 500,000, 1M and 2M run in the background on CPUs 8-15 and are waited for at the end.
# From the repository root: bash experiments/stream-g/g.sh [FROM] [TARGET] > experiments/stream-g/logs/g.log 2>&1
set -u
FROM=${1:-100000}; TARGET=${2:-500000}
mkdir -p experiments/stream-g/logs
EVALS=()
for T in $(seq $FROM 100000 $TARGET); do
  for ARM in ${ARMS:-control late40 quarter20}; do
    bash experiments/stream-g/train.sh $ARM $T >> experiments/stream-g/logs/train-$ARM.log 2>&1 || { echo "$(date '+%F %T') $ARM to $T FAILED"; exit 3; }
    echo "$(date '+%F %T') $ARM at $T"
    if [ $T -eq 300000 ] || [ $T -eq 500000 ] || [ $T -eq 1000000 ] || [ $T -eq 2000000 ]; then
      bash experiments/stream-g/eval.sh $ARM-$((T / 1000))k checkpoints/ntuple/stream-g-split512-$ARM-42/games_$T.npz > experiments/stream-g/logs/eval-$ARM-$((T / 1000))k.log 2>&1 &
      EVALS+=($!); echo "$(date '+%F %T') eval $ARM $T pid $!"
    fi
  done
done
for p in "${EVALS[@]}"; do wait $p; echo "$(date '+%F %T') eval pid $p exit $?"; done
echo "$(date '+%F %T') g.sh done"
