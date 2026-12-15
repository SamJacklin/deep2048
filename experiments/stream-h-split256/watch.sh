#!/bin/bash
# Stream H: evaluate Split256 snapshots as training reaches them, with the matching Split512 checkpoints.
#   bash experiments/stream-h-split256/watch.sh AGE [AGE ...]      AGE in games, e.g. 1500000 2000000
# Waits until latest.npz has passed AGE + 10,000 games (so games_AGE.npz is complete), then runs, on CPUs 8-15:
#   every age: eval.sh (4,000 greedy alone and after Main, chain, chain512) for Split256 and for each Split512 at that
#   age (original run, Stream G control) that exists;
#   2M, 4.6M, 6.6M (LATE ages): eval-late (quarter, independent quarter, after the 32768) for each, depth 3 whole games
#   after Main (1,000 seeds, 0-999; 4,000 at 6.6M) for Split256 and the original Split512, and anatomy.py for both.
set -u
H=experiments/stream-h-split256; L=$H/logs
CK=checkpoints/ntuple/stream-h-split256-42; S5=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512; GC=checkpoints/ntuple/stream-g-split512-control-42
s512_of() { case $1 in 1000000|2000000) echo $S5/games_$1.npz;; 3300000|4600000|5600000|6600000) echo $S5/stall_$1.npz;; 5200000|6100000) echo $S5/would_stall_$1.npz;; esac; }
games() { uv run python -c "import numpy as np,json; print(json.loads(str(np.load('$CK/latest.npz')['metadata']))['games_played'])" 2>/dev/null || echo 0; }
AGES="$*"
for AGE in $AGES; do
  K=$((AGE / 1000))k
  while [ "$(games)" -lt $((AGE + 10000)) ]; do sleep 120; done
  F=$CK/games_$AGE.npz
  [ -f $F ] || { echo "$(date '+%F %T') MISSING $F"; exit 3; }
  echo "$(date '+%F %T') $AGE: $(sha256sum $F)"
  bash $H/eval.sh s256-$K $F > $L/eval-s256-$K.log 2>&1; echo "$(date '+%F %T') eval s256-$K exit $?"
  O=$(s512_of $AGE); [ -n "$O" ] && [ -f "$O" ] && { bash $H/eval.sh s512-$K $O > $L/eval-s512-$K.log 2>&1; echo "$(date '+%F %T') eval s512-$K exit $?"; }
  [ -f $GC/games_$AGE.npz ] && [ ! -f experiments/streamb/games/h-gctl-$K-alone-d1-4000-from600000.npz ] && { bash $H/eval.sh gctl-$K $GC/games_$AGE.npz > $L/eval-gctl-$K.log 2>&1; echo "$(date '+%F %T') eval gctl-$K exit $?"; }
  case $AGE in 2000000|4600000|6600000)
    N=1000; [ $AGE -eq 6600000 ] && N=4000
    bash experiments/stream-g/eval-late.sh h-s256-$K $F > $L/late-s256-$K.log 2>&1; echo "$(date '+%F %T') late s256-$K exit $?"
    [ $AGE -ne 6600000 ] && [ -n "$O" ] && { bash experiments/stream-g/eval-late.sh h-s512-$K $O > $L/late-s512-$K.log 2>&1; echo "$(date '+%F %T') late s512-$K exit $?"; }
    bash $H/d3.sh s256-$K $F 0 $N > $L/d3-s256-$K.log 2>&1; echo "$(date '+%F %T') d3 s256-$K exit $?"
    [ $AGE -ne 6600000 ] && [ -n "$O" ] && { bash $H/d3.sh s512-$K $O 0 $N > $L/d3-s512-$K.log 2>&1; echo "$(date '+%F %T') d3 s512-$K exit $?"; }
    for X in "s256-$K $F" "s512-$K ${O:-}"; do read -r T P <<< "$X"; [ -n "${P:-}" ] || continue
      THREADS=8 nice -n 10 taskset -c 8-15 uv run python $H/anatomy.py $P $T 2000 > $L/anatomy-$T.log 2>&1; echo "$(date '+%F %T') anatomy $T exit $?"; done ;;
  esac
done
echo "$(date '+%F %T') watch done: $AGES"
