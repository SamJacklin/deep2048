#!/bin/bash
# Stream B, B2 replicate on split512 seed 44 (seed 42's checkpoints are not on the tower): Main then seed 44 against
# seed 44 from the start, depth 3, BOUNDARY=1, seeds 0 to 999. From the repository root, pinned to CPUS (default 8-15).
CPUS=${CPUS:-8-15}
M=checkpoints/ntuple/small-three-nolate/latest.npz
L=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512-seed44/stall_6600000.npz
P=experiments/paired-games/games/prefix-main-d3-4000-from0.pkl
echo "== $(date '+%F %T') B2 seed 44 reference: Main to the first 16384 (cached handovers), then seed 44, depth 3, seeds 0-999, CPUs $CPUS"
FROM=$P taskset -c $CPUS uv run python experiments/streamb/whole.py $M $L sb2-main-seed44 1000
echo "== $(date '+%F %T') B2 seed 44 candidate: seed 44 from the start, depth 3, seeds 0-999, CPUs $CPUS"
taskset -c $CPUS uv run python experiments/streamb/whole.py $L $L sb2-seed44-alone 1000
echo "== $(date '+%F %T') B2 seed 44 done"
