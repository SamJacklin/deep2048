#!/bin/bash
# Stream I comparators not yet evaluated: the Stream G control at 500k (full eval: greedy, chain, chain512, depth 1),
# and chain / chain512 at depth 1 for the Split512, G control, Split256 and reference checkpoints already evaluated
# at depth 3 by Stream H.
set -u
D=experiments/stream-i-split1024; S5=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512
GC=checkpoints/ntuple/stream-g-split512-control-42; S2=checkpoints/ntuple/stream-h-split256-42
bash $D/eval.sh gctl-500k $GC/games_500000.npz > $D/logs/eval-gctl-500k.log 2>&1; echo "$(date '+%F %T') eval gctl-500k exit $?"
for X in "gctl-1000k $GC/games_1000000.npz" "gctl-1500k $GC/games_1500000.npz" "gctl-2000k $GC/games_2000000.npz" \
         "s512-2000k $S5/games_2000000.npz" "s512-3300k $S5/stall_3300000.npz" "ref-6600k $S5/stall_6600000.npz" \
         "s256-2000k $S2/games_2000000.npz" "s256-3300k $S2/games_3300000.npz"; do
  read -r T P <<< "$X"
  bash $D/depth1.sh $T $P >> $D/logs/depth1-baselines.log 2>&1; echo "$(date '+%F %T') depth1 $T exit $?"
done
