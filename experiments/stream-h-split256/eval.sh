#!/bin/bash
# Stream H evaluation of one checkpoint, on CPUs 8-15 (niced, so training keeps priority). From the repository root:
#   bash experiments/stream-h-split256/eval.sh TAG CHECKPOINT.npz [GAMES]
# 1. standalone greedy: the checkpoint alone, whole games at depth 1, seeds 600,000 to 600,000+GAMES-1 (default 4,000)
# 2. composite greedy: Main to the first 16384, then the checkpoint (BOUNDARY=1, halved root after a 32768), the same seeds
# 3. chain and 4. chain512: the checkpoint alone at depth 3 from the benchmarks' arrivals to the first 32768 (vote.py)
# Results: experiments/streamb/games/h-TAG-{alone,main}-d1-GAMES-from600000.npz, experiments/paired-games/games/g-{chain,chain512}-h-TAG-*.
# Development seeds only; the scripts refuse 200,000 to 209,999.
set -u
TAG=$1; C=$2; N=${3:-4000}
M=checkpoints/ntuple/small-three-nolate/latest.npz
G=experiments/paired-games/games
run() { nice -n 10 taskset -c 8-15 "$@" 2>&1 | grep -v -E "Numba|numba|pedantic|^\s*$|report the warning|minimal reproducer|github.com/numba" ; }
echo "== $(date '+%F %T') eval $TAG ($C, sha256 $(sha256sum $C | cut -c1-16))"
START=600000 DEPTH=1 THREADS=8 run uv run python experiments/streamb/whole.py $C $C h-$TAG-alone $N
START=600000 DEPTH=1 THREADS=8 run uv run python experiments/streamb/whole.py $M $C h-$TAG-main $N
for B in chain chain512; do
  THREADS=8 run uv run python experiments/streamb/vote.py $G/arrivals-$B-split512-d3-4000-from300000.pkl g-$B-h-$TAG $C
done
echo "== $(date '+%F %T') eval $TAG done"
