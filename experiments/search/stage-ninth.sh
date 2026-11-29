#!/bin/bash
# A second stage on the 9-cell network, for search: boards holding a 16384 or more read their own copy of every table
# (an exact copy at the start, TC sums included, the same halved read), then whole games on the base's final recipe
# (TC at 0.005, no late starts) to END games (default 6.4M, 1M more). At each milestone training pauses for greedy
# (5,000 seeds) and 3-ply (400 seeds) games with repeated halving. One 7.3 GB copy is kept. Rerunning resumes.
set -uo pipefail
cd "$(dirname "$0")/../.."
END=${1:-6400000}; MILESTONES=" 5600000 5900000 6400000 7400000 8400000 "
BASE=checkpoints/ntuple/small-ninth-nolate/latest.npz; N=small-ninth-stage; NC=checkpoints/ntuple/$N; G=experiments/paired-games/games
games() { uv run python -c "import json,numpy as np; print(json.loads(str(np.load('$1')['metadata']))['games_played'])" 2>/dev/null || echo 0; }
room() { [ "$(df -k . | tail -1 | awk '{print int($4 / 1048576)}')" -ge 8 ] || { echo "!!! under 8 GB of disk free: stopping before a save can fail !!!"; exit 1; }; }
play() { for d in "1 5000" "3 400"; do set -- $1 $d; [ -f $G/ninth-stage-$1-repeat-d$2-$3.npy ] || uv run python experiments/search/search_games.py $NC/latest.npz ninth-stage-$1-repeat $2 $3 2>&1 | tail -2; done; }

if [ ! -f $NC/latest.npz ]; then
  room; mkdir -p $NC
  uv run python scripts/add_stage.py $BASE $NC/latest.npz --keep-coherence || exit 1
  uv run python experiments/search/search_games.py $NC/latest.npz ninth-stage-check-repeat 1 400 2>&1 | tail -1
  uv run python -c "
import numpy as np
a, b = np.load('$G/ninth-stage-check-repeat-d1-400.npy'), np.load('$G/ninth-nolate-repeat.npy')[:400]
assert (a == b).all(), 'the staged copy does not play as its base'
print('the staged copy replays the base greedy games exactly')" || exit 1
  rm $G/ninth-stage-check-repeat-d1-400.npy
fi
export NTUPLE_NETWORK=8x6 NTUPLE_SMALL_TABLES=true NTUPLE_SMALL_NINTH=true NTUPLE_TEMPORAL_COHERENCE=true NTUPLE_OPTIMIZER=tc NTUPLE_DOWNGRADE_TILE=16384 NTUPLE_STAGE_TILE=16384
export NTUPLE_LATE_START_FRACTION=0 NTUPLE_LATE_START_TILE=8192 NTUPLE_LATE_START_POOL=10000 NTUPLE_THREADS=8 NTUPLE_THREADS_AFTER=10000 NTUPLE_SEED=42 NTUPLE_LEARNING_RATE=0.005
for ((g = 5500000; g <= END; g += 100000)); do
  if [ "$(games $NC/latest.npz)" -lt $g ]; then room; uv run python scripts/train_ntuple.py --run $N --games $g --resume $NC/latest.npz || exit 1; fi
  [[ $MILESTONES == *" $g "* ]] && [ "$(games $NC/latest.npz)" -eq $g ] && { echo "== $g games"; play $g; }
done
echo "STAGE CHAIN DONE at $END games"
