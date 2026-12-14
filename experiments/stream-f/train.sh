#!/bin/bash
# Stream F: train one arm from zero, or carry its own run on, in sessions of 100,000 games each resumed from the last
# (the original Split512 run's convention: every session seeds the spawns with 42 + games played and starts its
# late-start pool empty). From the repository root:
#   bash experiments/stream-f/train.sh ARM STOP >> experiments/stream-f/logs/train-ARM.log 2>&1
# ARM is control, partial, full or global (arms.sh). Trains to STOP games in all at TC rate 0.02 and keeps the weights
# at each milestone passed as games_N.npz (compressed, no coherence sums: latest.npz holds them for resuming).
# RATE=0.005 in the environment gives a later phase's rate; RESET=1 resets the coherence sums at the first session.
source experiments/stream-f/arms.sh
ARM=$1; STOP=$2
R=$(arm_run $ARM) || exit 1
C=checkpoints/ntuple/$R/latest.npz
MILESTONES=" 100000 300000 500000 1000000 1500000 2000000 3300000 4600000 5600000 6600000 "
at=0
if [ -f "$C" ]; then
  at=$(uv run python -c "import json,numpy as np; print(json.loads(str(np.load('$C')['metadata']))['games_played'])" 2>/dev/null)
elif [ -e experiments/$R ] || [ -e checkpoints/ntuple/$R ]; then
  echo "== $R has files but no latest.npz: not starting over them"; exit 1
fi
reset=""; [ "${RESET:-0}" = 1 ] && reset="--reset-coherence"
for (( g = (at / 100000 + 1) * 100000; g <= STOP; g += 100000 )); do
  free=$(df -g . | tail -1 | awk '{print $4}')
  if [ "$free" -lt 24 ]; then echo "== $(date '+%d %b %H:%M') stopped before $R to $g: only $free GiB of disk free"; exit 1; fi
  from=""; [ -f "$C" ] && from="--resume $C $reset"
  echo "== $(date '+%d %b %H:%M:%S') $R to $g games at TC rate ${RATE:-0.02} ${from:-from zero} ($free GiB of disk free)"
  env $RECIPE $(arm_settings $ARM) NTUPLE_LEARNING_RATE=${RATE:-0.02} /usr/bin/time -l uv run python -u scripts/train_ntuple.py --run $R --games $g $from 2>&1 \
    | grep --line-buffered -v "Warning\|warn\|pedantic\|numba/issues\|^  $\|^$" | grep --line-buffered -v '^ *"\|^ *[][{}],*$\|page\|swaps\|signals\|context switches\|messages\|block .*put operations\|instructions retired\|cycles elapsed\|shared text\|unshared'
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "== $(date '+%d %b %H:%M') the trainer stopped short of $g"; exit 1; fi
  reset=""
  if [[ "$MILESTONES" == *" $g "* ]]; then
    uv run python - <<P 2>&1 | grep -v "Warning\|warn"
import hashlib, json, numpy as np
z = np.load("$C")
meta = json.loads(str(z["metadata"]))
assert meta["games_played"] == $g
w = z["weights"]
assert np.isfinite(w).all()
path = "checkpoints/ntuple/$R/games_$g.npz"
np.savez_compressed(path, weights=w, tuples=z["tuples"], features=z["features"], metadata=z["metadata"])
print(f"kept {path}: {meta['games_played']:,} games, {meta['moves_played']:,} moves, {int((w != 0).sum()):,} of {w.size:,} weights not zero, sha256 {hashlib.sha256(open(path, 'rb').read()).hexdigest()}")
P
  fi
done
echo "== $(date '+%d %b %H:%M:%S') $R at $STOP games"
