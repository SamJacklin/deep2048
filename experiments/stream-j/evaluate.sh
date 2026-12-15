#!/bin/bash
# Stream J: the evaluation of one milestone checkpoint. From the repository root:
#   bash experiments/stream-j/evaluate.sh ARM GAMES [KIND ...] >> experiments/stream-j/logs/eval-ARM.log 2>&1
# Greedy play alone and in the reference player (4,000 games, monitor.py), paired with Stream F's control of the same
# age, with any OTHERS="arm arm" of the same age and with the reference; then, from 300,000 games, the depth-3 screens
# (screen.py) named as KINDs, by default chain and chain512.
source experiments/stream-j/arms.sh
ARM=$1; G=$2; shift 2
KINDS=${*:-chain chain512}
P=checkpoints/ntuple/$(arm_run $ARM)/games_$G.npz
N=$ARM-$G; D=experiments/stream-j/data; DF=experiments/stream-f/data
F="Warning\|warn\|pedantic\|numba/issues\|^  $\|^$"
others=""; screened=""
for o in control ${OTHERS:-}; do
  [ "$o" = "$ARM" ] && continue
  { [ -f $D/monitor-$o-$G.npz ] || [ -f $DF/monitor-$o-$G.npz ]; } && others="$others $o-$G"
  { [ -f $D/screen-chain-$o-$G.npy ] || [ -f $DF/screen-chain-$o-$G.npy ]; } && screened="$screened $o-$G"
done
echo "== $(date '+%d %b %H:%M:%S') $N"
uv run python experiments/stream-j/monitor.py $P $N 4000 --against $others reference 2>&1 | grep -v "$F"
if [ "$G" -ge 300000 ]; then
  for kind in $KINDS; do
    against=""; for o in $screened; do { [ -f $D/screen-$kind-$o.npy ] || [ -f $DF/screen-$kind-$o.npy ]; } && against="$against $o"; done
    uv run python experiments/stream-j/screen.py $P $N $kind ${against:+--against $against} 2>&1 | grep -v "$F" | grep -v "^  [0-9,]* of"
  done
fi
echo "== $(date '+%d %b %H:%M:%S') $N done"
