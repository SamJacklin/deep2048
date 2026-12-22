#!/bin/bash
# Stream J: P7 through the original Split512 run's later phases to 6.6M (requested 22 December), at the ages that run
# changed phase: from 3.3M rate 0.02 with the coherence sums reset, from 4.6M rate 0.005, from 5.6M rate 0.00125, to
# 6.6M, where the original (the reference player's second network) stopped. Each phase's end is evaluated against
# the original's checkpoint of that age; at 6.6M, 2,000 whole games at depth 3 against the reference's own and the
# search uplift. From the repository root:
#   caffeinate -i bash experiments/stream-j/maturity66.sh >> experiments/stream-j/logs/queue.log 2>&1
L=experiments/stream-j/logs; D=experiments/stream-j/data
O=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512
P=checkpoints/ntuple/stream-j-p7-r5-two-eights-128-seed42
F="Warning\|warn\|pedantic\|numba/issues\|^  $\|^$"
stamp() { date '+%d %b %H:%M:%S'; }
echo "== $(stamp) maturity to 6.6M: $(df -g . | tail -1 | awk '{print $4}') GiB of disk free"
for g in 4600000 5600000 6600000; do
  [ -f $D/screen-chain512-historical-$g.npy ] && continue
  echo "== $(stamp) historical $g"
  { echo "== $(stamp) historical-$g"
    uv run python experiments/stream-j/monitor.py $O/stall_$g.npz historical-$g 4000 --against reference 2>&1 | grep -v "$F"
    uv run python experiments/stream-j/screen.py $O/stall_$g.npz historical-$g chain chain512 2>&1 | grep -v "$F" | grep -v "^  [0-9,]* of"
    echo "== $(stamp) historical-$g done"; } >> $L/eval-historical.log
done
at=$(uv run python -c "import json,numpy as np; print(json.loads(str(np.load('$P/latest.npz')['metadata']))['games_played'])" 2>/dev/null)
if [ "$at" -lt 3400000 ]; then
  echo "== $(stamp) coherence sums reset at 3.3M, rate 0.02"; echo "== $(stamp) p7 3400000"
  RESET=1 RATE=0.02 bash experiments/stream-j/train.sh p7 3400000 >> $L/train-p7.log 2>&1 || { echo "== $(stamp) p7 3400000 failed: stopping"; exit 1; }
fi
for phase in "4600000 0.02" "5600000 0.005" "6600000 0.00125"; do
  set -- $phase
  echo "== $(stamp) rate $2 to $1"; echo "== $(stamp) p7 $1"
  RATE=$2 OTHERS="historical" bash experiments/stream-j/phase1.sh p7 $1 || { echo "== $(stamp) p7 $1 failed: stopping"; exit 1; }
done
[ -f $P/games_6600000.npz ] || { echo "== $(stamp) no $P/games_6600000.npz: stopping"; exit 1; }
if [ ! -f $D/screen-whole-p7-6600000.npy ]; then
  echo "== $(stamp) p7-6600000 whole"
  { echo "== $(stamp) p7-6600000 whole, 2,000 games, against the reference's own"
    uv run python experiments/stream-j/screen.py $P/games_6600000.npz p7-6600000 whole --games 2000 2>&1 | grep --line-buffered -v "$F"
    echo "== $(stamp) done"; } >> $L/whole-6600000.log
fi
echo "== $(stamp) uplift at 6.6M"
{ echo "== $(stamp) search uplift at 6.6M, 2,000 games, seeds 0 on"
  uv run python experiments/stream-j/uplift.py $O/stall_6600000.npz reference 2000
  uv run python experiments/stream-j/uplift.py $P/games_6600000.npz p7-6600000 2000 --against reference p7-3300000
} 2>&1 | grep -v "$F" >> $L/uplift.log
echo "== $(stamp) maturity to 6.6M done"
