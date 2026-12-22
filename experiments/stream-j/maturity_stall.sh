#!/bin/bash
# Stream J: P7 through the original Split512 run's later phases by that run's own stall rule (stall.py), checked every
# 100,000 games: on a stall it keeps the network as games_G.npz, evaluates and measures it, and moves to the next phase
# (TC at 0.02 with the sums reset, 0.005, 0.00125); a stall in the last phase ends it. P7's phase starts so far are
# read from data/p7-phase-starts.txt. It also evaluates P7 at the original's phase ends (4.6M, 5.6M, 6.6M), the same
# games, and the original at its phase ends and at the points it would have moved on without the floors (5.2M,
# 6.1M). At the end, whole games at depth 3: P7's last phase end against the reference's own (2,000), and P7 at 6.6M
# (1,000) if that is not its end. From the repository root:
#   caffeinate -i bash experiments/stream-j/maturity_stall.sh >> experiments/stream-j/logs/queue.log 2>&1
L=experiments/stream-j/logs; D=experiments/stream-j/data; ST=$D/p7-phase-starts.txt
O=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512
P=checkpoints/ntuple/stream-j-p7-r5-two-eights-128-seed42; RUN=stream-j-p7-r5-two-eights-128-seed42
F="Warning\|warn\|pedantic\|numba/issues\|^  $\|^$"
RATES=(0.02 0.02 0.005 0.00125); RESETS=(0 1 0 0)
stamp() { date '+%d %b %H:%M:%S'; }
games() { uv run python -c "import json,numpy as np; print(json.loads(str(np.load('$P/latest.npz')['metadata']))['games_played'])" 2>/dev/null; }
keep() {  # the weights at G as games_G.npz, as train.sh keeps a milestone
  [ -f $P/games_$1.npz ] && return
  uv run python - <<Q 2>&1 | grep -v "Warning\|warn"
import hashlib, json, numpy as np
z = np.load("$P/latest.npz"); meta = json.loads(str(z["metadata"])); assert meta["games_played"] == $1
np.savez_compressed("$P/games_$1.npz", weights=z["weights"], tuples=z["tuples"], features=z["features"], metadata=z["metadata"])
print(f"kept $P/games_$1.npz, sha256 {hashlib.sha256(open('$P/games_$1.npz', 'rb').read()).hexdigest()}")
Q
}
evaluate() {  # P7 at G: greedy, chain and chain512 against the original of the same age, if evaluated; its learning
  [ -f $D/monitor-p7-$1.npz ] || OTHERS="historical" bash experiments/stream-j/evaluate.sh p7 $1 >> $L/eval-p7.log 2>&1
  [ -f $D/j1-learning-p7-$1.json ] || uv run python experiments/stream-j/j1_learning.py $P/latest.npz p7-$1 2>&1 | grep -v "Warning\|warn" > $L/learning-p7-$1.log
}
echo "== $(stamp) maturity by stalls: $(df -g . | tail -1 | awk '{print $4}') GiB of disk free; phase starts $(cat $ST)"
for g in 4600000 5200000 5600000 6100000 6600000; do
  [ -f $D/screen-chain512-historical-$g.npy ] && continue
  f=$O/stall_$g.npz; [ -f $f ] || f=$O/would_stall_$g.npz
  echo "== $(stamp) historical $g"
  { echo "== $(stamp) historical-$g ($f)"
    uv run python experiments/stream-j/monitor.py $f historical-$g 4000 --against reference 2>&1 | grep -v "$F"
    uv run python experiments/stream-j/screen.py $f historical-$g chain chain512 2>&1 | grep -v "$F" | grep -v "^  [0-9,]* of"
    echo "== $(stamp) historical-$g done"; } >> $L/eval-historical.log
done
while true; do
  read -a starts < $ST; phase=$(( ${#starts[@]} - 1 )); at=$(games)
  [ "$at" -ge 10000000 ] && { echo "== $(stamp) at the 10M budget"; break; }
  target=$(( (at / 100000 + 1) * 100000 )); reset=""
  [ "${RESETS[$phase]}" = 1 ] && [ "$at" = "${starts[$phase]}" ] && reset=1
  echo "== $(stamp) p7 $target"
  RESET=$reset RATE=${RATES[$phase]} bash experiments/stream-j/train.sh p7 $target >> $L/train-p7.log 2>&1 || { echo "== $(stamp) p7 $target failed: stopping"; exit 1; }
  case $target in 4600000|5600000|6600000) keep $target; evaluate $target ;; esac
  verdict=$(uv run python experiments/stream-j/stall.py $RUN --check $target --starts ${starts[*]} 2>&1 | grep -v "Warning\|warn")
  echo "== $(stamp) stall check at $target in phase $(( phase + 1 )), rate ${RATES[$phase]}: $verdict" | tee -a $L/stalls-p7.log
  case $verdict in
    stall*|end*) keep $target; evaluate $target
      echo "== $(stamp) p7 stalled at $target in phase $(( phase + 1 ))" >> $L/stalls-p7.log
      [[ $verdict == end* ]] && { echo "== $(stamp) p7 ended by a stall at $target in its last phase"; break; }
      echo "${starts[*]} $target" > $ST ;;
  esac
done
read -a starts < $ST; end=$(games)
for g in $end 6600000; do
  [ -f $D/screen-whole-p7-$g.npy ] || [ ! -f $P/games_$g.npz ] && continue
  n=2000; [ "$g" != "$end" ] && n=1000
  echo "== $(stamp) p7-$g whole"
  { echo "== $(stamp) p7-$g whole, $n games, against the reference's own"
    uv run python experiments/stream-j/screen.py $P/games_$g.npz p7-$g whole --games $n 2>&1 | grep --line-buffered -v "$F"
    echo "== $(stamp) done"; } >> $L/whole-6600000.log
done
echo "== $(stamp) uplift at the end"
{ echo "== $(stamp) search uplift, P7's last phase end and 6.6M, seeds 0 on"
  uv run python experiments/stream-j/uplift.py $O/stall_6600000.npz reference 2000
  for g in $end 6600000; do
    [ -f $D/screen-whole-p7-$g.npy ] && uv run python experiments/stream-j/uplift.py $P/games_$g.npz p7-$g $([ "$g" = "$end" ] && echo 2000 || echo 1000) --against reference p7-3300000
  done
} 2>&1 | grep -v "$F" >> $L/uplift.log
echo "== $(stamp) maturity by stalls done"
