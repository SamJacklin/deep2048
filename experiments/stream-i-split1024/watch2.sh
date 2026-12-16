#!/bin/bash
# Stream I, 4.0M to 6.6M: as watch.sh, at 4.0, 4.6, 5.2, 5.6, 6.1 and 6.6M (the schedule's stall and rate points).
#   every age: eval.sh s1024-K; 4.6M: depth 3 whole games (seeds 0-999), late benchmarks, anatomy;
#   6.6M: depth 3 whole games on seeds 0-3,999 and on the held-out development seeds 100,000-103,999 (paired with the
#   champion's saved games), late benchmarks, anatomy.
set -u
D=experiments/stream-i-split1024; H=experiments/stream-h-split256; L=$D/logs
CK=checkpoints/ntuple/stream-i-split1024-42
games() { uv run python -c "import numpy as np,json; print(json.loads(str(np.load('$CK/latest.npz')['metadata']))['games_played'])" 2>/dev/null || echo 0; }
done_at() { [ "$(games)" -ge $(( $1 + 10000 )) ] || grep -q "at 6600000" $L/train.log; }
for AGE in "$@"; do
  K=$((AGE / 1000))k; T=s1024-$K
  until done_at $AGE; do sleep 120; done
  F=$CK/games_$AGE.npz
  [ -f $F ] || { echo "$(date '+%F %T') MISSING $F"; exit 3; }
  echo "$(date '+%F %T') $AGE: $(sha256sum $F)"
  bash $D/eval.sh $T $F > $L/eval-$T.log 2>&1; echo "$(date '+%F %T') eval $T exit $?"
  case $AGE in
    4600000) bash $D/d3.sh $T $F 0 1000 > $L/d3-$T.log 2>&1; echo "$(date '+%F %T') d3 $T exit $?" ;;
    6600000) bash $D/d3.sh $T $F 0 4000 > $L/d3-$T.log 2>&1; echo "$(date '+%F %T') d3 $T exit $?"
             bash $D/d3.sh $T $F 100000 4000 holdout > $L/d3-$T-holdout.log 2>&1; echo "$(date '+%F %T') d3 holdout $T exit $?" ;;
  esac
  case $AGE in 4600000|6600000)
    bash experiments/stream-g/eval-late.sh h-$T $F > $L/late-$T.log 2>&1; echo "$(date '+%F %T') late $T exit $?"
    THREADS=8 nice -n 10 taskset -c 8-15 uv run python $H/anatomy.py $F $T 2000 > $L/anatomy-$T.log 2>&1; echo "$(date '+%F %T') anatomy $T exit $?" ;;
  esac
done
echo "$(date '+%F %T') watch2 done: $*"
