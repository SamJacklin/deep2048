#!/bin/bash
# Stream J: P7's maturity run (requested 21 December). The original Split512 run evaluated at 2M; P7 carried on from 1M
# to 1.5M and to 2M, each milestone evaluated and its learning measured; then 1,000 whole games at depth 3 for each at
# 2M and the search uplift on the same seeds. From the repository root:
#   caffeinate -i bash experiments/stream-j/maturity.sh >> experiments/stream-j/logs/queue.log 2>&1
L=experiments/stream-j/logs; D=experiments/stream-j/data
O=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/games_2000000.npz
P=checkpoints/ntuple/stream-j-p7-r5-two-eights-128-seed42/games_2000000.npz
F="Warning\|warn\|pedantic\|numba/issues\|^  $\|^$"
stamp() { date '+%d %b %H:%M:%S'; }
echo "== $(stamp) maturity: $(df -g . | tail -1 | awk '{print $4}') GiB of disk free"
if [ ! -f $D/screen-chain512-historical-2000000.npy ]; then
  echo "== $(stamp) historical 2000000"
  { echo "== $(stamp) historical-2000000"
    uv run python experiments/stream-j/monitor.py $O historical-2000000 4000 --against reference 2>&1 | grep -v "$F"
    uv run python experiments/stream-j/screen.py $O historical-2000000 chain chain512 2>&1 | grep -v "$F" | grep -v "^  [0-9,]* of"
    echo "== $(stamp) historical-2000000 done"; } >> $L/eval-historical.log
fi
for stop in 1500000 2000000; do
  echo "== $(stamp) p7 $stop"
  OTHERS="historical p1 f3" bash experiments/stream-j/phase1.sh p7 $stop || { echo "== $(stamp) p7 $stop failed: stopping"; exit 1; }
done
[ -f $P ] || { echo "== $(stamp) no $P: stopping"; exit 1; }
for run in "$O historical-2000000" "$P p7-2000000 --against historical-2000000"; do
  set -- $run
  [ -f $D/screen-whole-$2.npy ] && continue
  echo "== $(stamp) $2 whole"
  { echo "== $(stamp) $2 whole, 1,000 games"
    uv run python experiments/stream-j/screen.py $1 $2 whole --games 1000 "${@:3}" 2>&1 | grep --line-buffered -v "$F"
    echo "== $(stamp) done"; } >> $L/whole-2000000.log
done
echo "== $(stamp) uplift at 2M"
{ echo "== $(stamp) search uplift at 2M, 1,000 games, seeds 0 on"
  uv run python experiments/stream-j/uplift.py $O historical-2000000 1000 --against reference
  uv run python experiments/stream-j/uplift.py $P p7-2000000 1000 --against historical-2000000 p7-1000000 control-1000000 reference
} 2>&1 | grep -v "$F" >> $L/uplift.log
echo "== $(stamp) maturity done"
