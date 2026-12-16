#!/bin/bash
# Stream I depth 3 whole games after Main (Stream H's d3.sh with a choice of Main's cached depth 3 handovers):
#   bash experiments/stream-i-split1024/d3.sh TAG CHECKPOINT.npz START GAMES [PREFIX]
# PREFIX main (default): prefix-main-d3-4000-from0.pkl, seeds 0-3,999; holdout: prefix-holdout-d3-4000-from100000.pkl,
# seeds 100,000-103,999 (development seeds; the champion's games on them are two-three-...-from100000/from102000).
set -u
TAG=$1; C=$2; S=$3; N=$4; P=${5:-main}
G=experiments/paired-games/games
case $P in main) F=$G/prefix-main-d3-4000-from0.pkl;; holdout) F=$G/prefix-holdout-d3-4000-from100000.pkl;; *) echo "bad prefix"; exit 2;; esac
echo "== $(date '+%F %T') depth 3 $TAG ($C, sha256 $(sha256sum $C | cut -c1-16)), $P seeds from $S, $N games"
FROM=$F START=$S DEPTH=3 THREADS=8 nice -n 10 taskset -c 8-15 uv run python experiments/streamb/whole.py \
  checkpoints/ntuple/small-three-nolate/latest.npz $C h-$TAG-main $N 2>&1 | grep -v -E "Numba|numba|pedantic|^\s*$|report the warning|minimal reproducer|github.com/numba"
echo "== $(date '+%F %T') depth 3 $TAG done"
