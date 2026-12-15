#!/bin/bash
# Stream H whole games at full-width depth 3: Main to the first 16384 (its cached depth 3 handovers,
# prefix-main-d3-4000-from0.pkl, seeds 0 to 3,999), then the checkpoint with BOUNDARY=1 and the halved root after a
# 32768: the champion's player with the second network replaced. Game for game the same as the champion's saved games
# (two-three-split512-beta0-boundary-d3-2000*.npy) up to the handover (checked: logs/d3-parity.log). CPUs 8-15, niced.
#   bash experiments/stream-h-split256/d3.sh TAG CHECKPOINT.npz START GAMES      (START + GAMES <= 4,000)
set -u
TAG=$1; C=$2; S=$3; N=$4
G=experiments/paired-games/games
echo "== $(date '+%F %T') depth 3 $TAG ($C, sha256 $(sha256sum $C | cut -c1-16)), seeds $S to $((S + N - 1))"
FROM=$G/prefix-main-d3-4000-from0.pkl START=$S DEPTH=3 THREADS=8 nice -n 10 taskset -c 8-15 uv run python experiments/streamb/whole.py \
  checkpoints/ntuple/small-three-nolate/latest.npz $C h-$TAG-main $N 2>&1 | grep -v -E "Numba|numba|pedantic|^\s*$|report the warning|minimal reproducer|github.com/numba"
echo "== $(date '+%F %T') depth 3 $TAG done"
