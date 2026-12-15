#!/bin/bash
# Stream F: the prescribed evaluation of one milestone checkpoint. From the repository root:
#   bash experiments/stream-f/evaluate.sh ARM GAMES [KIND ...] >> experiments/stream-f/logs/eval-ARM.log 2>&1
# ARM is an arm of arms.sh or `historical` (the original Split512 run's own checkpoint of that age). Greedy play
# alone and in the reference player (4,000 games, monitor.py), paired with the fresh control and the historical
# checkpoint of the same age where they have been evaluated, and with the reference; then, from 300,000 games, the
# depth-3 screens (screen.py) named as KINDs, by default chain and chain512.
source experiments/stream-f/arms.sh
ARM=$1; G=$2; shift 2
KINDS=${*:-chain chain512}
H=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512
if [ "$ARM" = historical ]; then P=$H/games_$G.npz; else P=checkpoints/ntuple/$(arm_run $ARM)/games_$G.npz; fi
N=$ARM-$G; D=experiments/stream-f/data
F="Warning\|warn\|pedantic\|numba/issues\|^  $\|^$"
others=""; screened=""
for o in control historical; do
  [ "$o" != "$ARM" ] && [ -f $D/monitor-$o-$G.npz ] && others="$others $o-$G"
  [ "$o" != "$ARM" ] && [ -f $D/screen-chain-$o-$G.npy ] && screened="$screened $o-$G"
done
echo "== $(date '+%d %b %H:%M:%S') $N"
uv run python experiments/stream-f/monitor.py $P $N 4000 --against $others reference 2>&1 | grep -v "$F"
if [ "$G" -ge 300000 ]; then
  for kind in $KINDS; do
    against=""; for o in $screened; do [ -f $D/screen-$kind-$o.npy ] && against="$against $o"; done
    uv run python experiments/stream-f/screen.py $P $N $kind ${against:+--against $against} 2>&1 | grep -v "$F" | grep -v "^  [0-9,]* of"
  done
fi
echo "== $(date '+%d %b %H:%M:%S') $N done"
