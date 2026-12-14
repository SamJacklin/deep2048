#!/bin/bash
# Stream B with the reference's own checkpoints (split512 seed 42, pulled from the MacBook on 14 December).
# Lane 1 (CPUs 0-7): B1, the 5.6M and 6.1M checkpoints on the independent quarter benchmark (q4b, seeds 300,000-) and
# 5.6M after the 32768; then B4 with seed 42 as the reference and seeds 44 and 43 as the other networks.
# Lane 2 (CPUs 8-15): B2, Main then seed 42 against seed 42 from the start, depth 3, seeds 0-999.
# From the repository root: bash experiments/streamb/seed42.sh LANE
M=checkpoints/ntuple/small-three-nolate/latest.npz
S=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512
G=experiments/paired-games/games
S43=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512-seed43/stall_6400000.npz
S44=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512-seed44/stall_6600000.npz
if [ "$1" = 1 ]; then
  C=0-7
  for T in 5.6M:stall_5600000 6.1M:would_stall_6100000; do
    echo "== $(date '+%F %T') B1 ${T%%:*} on the independent quarter benchmark"
    FROM=$G/arrivals-q4b-split512-d3-4000-from300000.pkl START=300000 BETA=0 BOUNDARY=1 TO32=1 \
      taskset -c $C uv run python experiments/search/dual.py $M $S/${T#*:}.npz $S/${T#*:}.npz q4b-split512-${T%%:*} 3 4000 || exit 3
  done
  echo "== $(date '+%F %T') B1 5.6M after the 32768"
  FROM=$G/post32-q4-split512-beta0-boundary-to32-d3-4000.pkl BETA=0 BOUNDARY=1 \
    taskset -c $C uv run python experiments/search/dual.py $M $S/stall_5600000.npz $S/stall_5600000.npz post32-split512-5.6M 3 4000 || exit 3
  TAG=ref42 REF=$S/stall_6600000.npz NETS="$S/stall_6600000.npz $S44 $S43" CPUS=$C bash experiments/streamb/b4.sh || exit 3
elif [ "$1" = 2 ]; then
  C=8-15
  echo "== $(date '+%F %T') B2 Main to the first 16384 (cached handovers), then seed 42, depth 3, seeds 0-999"
  FROM=$G/prefix-main-d3-4000-from0.pkl taskset -c $C uv run python experiments/streamb/whole.py $M $S/stall_6600000.npz sb2-main-seed42 1000 || exit 3
  echo "== $(date '+%F %T') B2 seed 42 from the start, depth 3, seeds 0-999"
  taskset -c $C uv run python experiments/streamb/whole.py $S/stall_6600000.npz $S/stall_6600000.npz sb2-seed42-alone 1000 || exit 3
fi
echo "== $(date '+%F %T') lane $1 done"
