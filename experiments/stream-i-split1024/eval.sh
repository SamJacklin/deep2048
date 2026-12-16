#!/bin/bash
# Stream I evaluation of one checkpoint: Stream H's eval.sh (4,000 greedy whole games alone and after Main, seeds
# 600,000+; chain and chain512 at depth 3), plus chain and chain512 at depth 1 (the incremental depth 3 benefit is
# depth 3 minus depth 1 on the same arrivals). CPUs 8-15, niced. Results use Stream H's file names (h-TAG), so Stream
# H's compare.py reads them beside the Split256 and Split512 results.
#   bash experiments/stream-i-split1024/eval.sh TAG CHECKPOINT.npz [GAMES]
set -u
TAG=$1; C=$2; N=${3:-4000}
G=experiments/paired-games/games
bash experiments/stream-h-split256/eval.sh $TAG $C $N
bash experiments/stream-i-split1024/depth1.sh $TAG $C
