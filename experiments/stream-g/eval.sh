#!/bin/bash
# Stream G evaluation of one checkpoint (or the reference). From the repository root:
#   bash experiments/stream-g/eval.sh TAG CHECKPOINT.npz
# 1. standalone greedy: the checkpoint alone, whole games at depth 1 (whole.py, EARLY = LATE), seeds 600,000-601,999
# 2. composite greedy: Main to the first 16384, then the checkpoint, depth 1, the same seeds
# 3. chain and 4. chain512: the checkpoint alone at depth 3 from the benchmarks' arrivals to the first 32768 (vote.py,
#    one network, BOUNDARY, halved root), seeds 300,000-303,999 arrivals
# Development seeds only; never 200,000-209,999. CPUs 8-15, 8 threads, niced so training keeps priority.
set -u
TAG=$1; C=$2
M=checkpoints/ntuple/small-three-nolate/latest.npz
G=experiments/paired-games/games
run() { nice -n 10 taskset -c 8-15 "$@" 2>&1 | grep -v -E "Numba|numba|pedantic|^\s*$|report the warning|minimal reproducer|github.com/numba" ; }
echo "== $(date '+%F %T') eval $TAG ($C, sha256 $(sha256sum $C | cut -c1-16))"
START=600000 DEPTH=1 THREADS=8 run uv run python experiments/streamb/whole.py $C $C g-$TAG-alone 2000
START=600000 DEPTH=1 THREADS=8 run uv run python experiments/streamb/whole.py $M $C g-$TAG-main 2000
for B in chain chain512; do
  THREADS=8 run uv run python experiments/streamb/vote.py $G/arrivals-$B-split512-d3-4000-from300000.pkl g-$B-$TAG $C
done
echo "== $(date '+%F %T') eval $TAG done"
