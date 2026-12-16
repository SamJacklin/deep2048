#!/bin/bash
# Stream I: evaluate Split1024 snapshots as training reaches them. From the repository root:
#   bash experiments/stream-i-split1024/watch.sh AGE [AGE ...]
# Waits until latest.npz has passed AGE + 10,000 games, then on CPUs 8-15:
#   every age: eval.sh s1024-K (greedy alone and after Main, chain and chain512 at depth 3 and depth 1);
#   1M, 2M, 3.3M: depth 3 whole games after Main, seeds 0-999 (and, at 3.3M, the original Split512 at 3.3M, deferred
#   by Stream H);
#   2M, 3.3M: late benchmarks (q4, q4b, after the 32768) and anatomy (and Split512 3.3M's late benchmarks at 3.3M).
set -u
D=experiments/stream-i-split1024; H=experiments/stream-h-split256; L=$D/logs
CK=checkpoints/ntuple/stream-i-split1024-42; S5=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512
games() { uv run python -c "import numpy as np,json; print(json.loads(str(np.load('$CK/latest.npz')['metadata']))['games_played'])" 2>/dev/null || echo 0; }
AGES="$*"
for AGE in $AGES; do
  K=$((AGE / 1000))k; T=s1024-$K
  while [ "$(games)" -lt $((AGE + 10000)) ]; do sleep 120; done
  F=$CK/games_$AGE.npz
  [ -f $F ] || { echo "$(date '+%F %T') MISSING $F"; exit 3; }
  echo "$(date '+%F %T') $AGE: $(sha256sum $F)"
  bash $D/eval.sh $T $F > $L/eval-$T.log 2>&1; echo "$(date '+%F %T') eval $T exit $?"
  case $AGE in 1000000|2000000|3300000)
    bash $H/d3.sh $T $F 0 1000 > $L/d3-$T.log 2>&1; echo "$(date '+%F %T') d3 $T exit $?" ;;
  esac
  case $AGE in 2000000|3300000)
    bash experiments/stream-g/eval-late.sh h-$T $F > $L/late-$T.log 2>&1; echo "$(date '+%F %T') late $T exit $?"
    THREADS=8 nice -n 10 taskset -c 8-15 uv run python $H/anatomy.py $F $T 2000 > $L/anatomy-$T.log 2>&1; echo "$(date '+%F %T') anatomy $T exit $?" ;;
  esac
  if [ $AGE -eq 3300000 ]; then
    bash $H/d3.sh s512-3300k $S5/stall_3300000.npz 0 1000 > $L/d3-s512-3300k.log 2>&1; echo "$(date '+%F %T') d3 s512-3300k exit $?"
    bash experiments/stream-g/eval-late.sh h-s512-3300k $S5/stall_3300000.npz > $L/late-s512-3300k.log 2>&1; echo "$(date '+%F %T') late s512-3300k exit $?"
  fi
done
echo "$(date '+%F %T') watch done: $AGES"
