#!/bin/bash
# Stream J: P7 carried on from 2M to 3.3M (requested 21 December), against the original Split512 run at 3.3M, the end
# of its first phase and the last point at which its recipe is P7's. The same steps as maturity.sh. From the root:
#   caffeinate -i bash experiments/stream-j/maturity33.sh >> experiments/stream-j/logs/queue.log 2>&1
L=experiments/stream-j/logs; D=experiments/stream-j/data
O=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/stall_3300000.npz
P=checkpoints/ntuple/stream-j-p7-r5-two-eights-128-seed42/games_3300000.npz
F="Warning\|warn\|pedantic\|numba/issues\|^  $\|^$"
stamp() { date '+%d %b %H:%M:%S'; }
echo "== $(stamp) maturity to 3.3M: $(df -g . | tail -1 | awk '{print $4}') GiB of disk free"
if [ ! -f $D/screen-chain512-historical-3300000.npy ]; then
  echo "== $(stamp) historical 3300000"
  { echo "== $(stamp) historical-3300000"
    uv run python experiments/stream-j/monitor.py $O historical-3300000 4000 --against reference 2>&1 | grep -v "$F"
    uv run python experiments/stream-j/screen.py $O historical-3300000 chain chain512 2>&1 | grep -v "$F" | grep -v "^  [0-9,]* of"
    echo "== $(stamp) historical-3300000 done"; } >> $L/eval-historical.log
fi
echo "== $(stamp) p7 3300000"
OTHERS="historical" bash experiments/stream-j/phase1.sh p7 3300000 || { echo "== $(stamp) p7 3300000 failed: stopping"; exit 1; }
[ -f $P ] || { echo "== $(stamp) no $P: stopping"; exit 1; }
for run in "$O historical-3300000" "$P p7-3300000 --against historical-3300000"; do
  set -- $run
  [ -f $D/screen-whole-$2.npy ] && continue
  echo "== $(stamp) $2 whole"
  { echo "== $(stamp) $2 whole, 1,000 games"
    uv run python experiments/stream-j/screen.py $1 $2 whole --games 1000 "${@:3}" 2>&1 | grep --line-buffered -v "$F"
    echo "== $(stamp) done"; } >> $L/whole-3300000.log
done
echo "== $(stamp) uplift at 3.3M"
{ echo "== $(stamp) search uplift at 3.3M, 1,000 games, seeds 0 on"
  uv run python experiments/stream-j/uplift.py $O historical-3300000 1000 --against historical-2000000 reference
  uv run python experiments/stream-j/uplift.py $P p7-3300000 1000 --against historical-3300000 p7-2000000 reference
} 2>&1 | grep -v "$F" >> $L/uplift.log
echo "== $(stamp) maturity to 3.3M done"
