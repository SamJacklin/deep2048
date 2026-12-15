#!/bin/bash
# Stream G7 late-game benchmarks of one checkpoint: original quarter (arrivals-q4-d3-4000-from0.pkl, seeds 0-3,999),
# independent quarter (arrivals-q4b-…-from300000.pkl) to the first 32768 (vote.py, one network), and after the first
# 32768 (switch.py, one network, the 2,313 boards of post32-q4-split512-…). CPUs 8-15, niced.
#   bash experiments/stream-g/eval-late.sh TAG CHECKPOINT.npz
set -u
TAG=$1; C=$2; G=experiments/paired-games/games
run() { nice -n 10 taskset -c 8-15 "$@" 2>&1 | grep -v -E "Numba|numba|pedantic|^\s*$|report the warning|minimal reproducer|github.com/numba" ; }
echo "== $(date '+%F %T') late eval $TAG ($C)"
THREADS=8 run uv run python experiments/streamb/vote.py $G/arrivals-q4-d3-4000-from0.pkl g-q4-$TAG $C
THREADS=8 run uv run python experiments/streamb/vote.py $G/arrivals-q4b-split512-d3-4000-from300000.pkl g-q4b-$TAG $C
THREADS=8 run uv run python experiments/streamb/switch.py $C g-$TAG
echo "== $(date '+%F %T') late eval $TAG done"
