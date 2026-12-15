#!/bin/bash
# Stream H: full characterisation at the stopping age, 3.3M, for Split256 and the original Split512's stall_3300000
# (the LATE-age set of watch.sh: late benchmarks, 1,000 depth 3 whole games after Main on seeds 0-999, anatomy).
set -u
H=experiments/stream-h-split256; L=$H/logs
for X in "s256-3300k checkpoints/ntuple/stream-h-split256-42/games_3300000.npz" \
         "s512-3300k checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/stall_3300000.npz"; do
  read -r T P <<< "$X"
  bash experiments/stream-g/eval-late.sh h-$T $P > $L/late-$T.log 2>&1; echo "$(date '+%F %T') late $T exit $?"
  bash $H/d3.sh $T $P 0 1000 > $L/d3-$T.log 2>&1; echo "$(date '+%F %T') d3 $T exit $?"
  THREADS=8 nice -n 10 taskset -c 8-15 uv run python $H/anatomy.py $P $T 2000 > $L/anatomy-$T.log 2>&1; echo "$(date '+%F %T') anatomy $T exit $?"
done
echo "$(date '+%F %T') final-3.3M done"
