#!/bin/bash
# chain and chain512 at depth 1 (greedy) for one checkpoint: g-{chain,chain512}-h-TAG-depth1-d1-4000-from300000.npy.
#   bash experiments/stream-i-split1024/depth1.sh TAG CHECKPOINT.npz
set -u
TAG=$1; C=$2
G=experiments/paired-games/games
for B in chain chain512; do
  [ -f $G/g-$B-h-$TAG-depth1-d1-4000-from300000.npy ] && continue
  DEPTH=1 THREADS=8 nice -n 10 taskset -c 8-15 uv run python experiments/streamb/vote.py $G/arrivals-$B-split512-d3-4000-from300000.pkl g-$B-h-$TAG-depth1 $C 2>&1 \
    | grep -v -E "Numba|numba|pedantic|^\s*$|report the warning|minimal reproducer|github.com/numba"
done
