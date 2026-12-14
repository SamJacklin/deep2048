#!/bin/bash
# Stream B, the extra 8 hours (14 December, afternoon). From the repository root: bash experiments/streamb/extend.sh LANE
# Lane 1 (CPUs 0-7): B5, seed 43 switched in for stage 2 after the 32768 (switch.py), against seed 42's saved games on
#   the same boards; then B1, 6.1M after the 32768 (stopped unfinished at the first budget).
# Lane 2 (CPUs 8-15): B4 on the last quarter: roots from seeds 300-999 sampled in the last quarter only, valued by
#   seeds 42, 44 and 43, every disagreement played out at depth 3.
M=checkpoints/ntuple/small-three-nolate/latest.npz
S=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512
S43=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512-seed43/stall_6400000.npz
S44=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512-seed44/stall_6600000.npz
G=experiments/paired-games/games
D=experiments/streamb/b4
if [ "$1" = 1 ]; then
  echo "== $(date '+%F %T') B5 seed 43 in stage 2, seed 42 elsewhere, after the 32768"
  taskset -c 0-7 uv run python experiments/streamb/switch.py $S/stall_6600000.npz $S43 split512-switch43s2 || exit 3
  echo "== $(date '+%F %T') B1 6.1M after the 32768"
  FROM=$G/post32-q4-split512-beta0-boundary-to32-d3-4000.pkl BETA=0 BOUNDARY=1 \
    taskset -c 0-7 uv run python experiments/search/dual.py $M $S/would_stall_6100000.npz $S/would_stall_6100000.npz post32-split512-6.1M 3 4000 || exit 3
elif [ "$1" = 2 ]; then
  echo "== $(date '+%F %T') B4 last quarter: roots from seeds 300-999"
  START=300 GAMES=700 RATES=0,0.004,0,0 taskset -c 8-15 uv run python experiments/streamb/roots.py $D/roots-q4ref42.npz \
    $S/stall_6600000.npz $S/stall_6600000.npz $S44 $S43 || exit 3
  echo "== $(date '+%F %T') depth 3, every disagreement, 100 agreements, 4 reps"
  NDIS=100000 NCTL=100 REPS=4 DEPTH=3 SELECT_SEED=3 taskset -c 8-15 uv run python experiments/streamb/rollouts.py \
    $D/roots-q4ref42.npz $D/roll-q4ref42-d3.npz $S/stall_6600000.npz || exit 3
fi
echo "== $(date '+%F %T') lane $1 done"
# Lane 3 (CPUs 8-15), added after the last-quarter B4 extension: B5, the last-quarter majority vote (vote.py) on the
# independent quarter benchmark, against seed 42's saved games on the same arrivals.
if [ "$1" = 3 ]; then
  echo "== $(date '+%F %T') B5 last-quarter vote of seeds 42, 43 and 44 (seed 42 unless 43 and 44 agree), independent quarter benchmark"
  taskset -c 8-15 uv run python experiments/streamb/vote.py $G/arrivals-q4b-split512-d3-4000-from300000.pkl q4b-split512-vote3 \
    $S/stall_6600000.npz $S43 $S44 || exit 3
  echo "== $(date '+%F %T') lane 3 done"
fi
# Lane 4 (CPUs 8-15): B2 for seed 42 on seeds 1,000-1,999, to narrow the handover's value (−1,456 ± 8,902 on 0-999).
if [ "$1" = 4 ]; then
  echo "== $(date '+%F %T') B2 Main then seed 42, seeds 1,000-1,999"
  FROM=$G/prefix-main-d3-4000-from0.pkl START=1000 taskset -c 8-15 uv run python experiments/streamb/whole.py $M $S/stall_6600000.npz sb2-main-seed42 1000 || exit 3
  echo "== $(date '+%F %T') B2 seed 42 alone, seeds 1,000-1,999"
  START=1000 taskset -c 8-15 uv run python experiments/streamb/whole.py $S/stall_6600000.npz $S/stall_6600000.npz sb2-seed42-alone 1000 || exit 3
  echo "== $(date '+%F %T') lane 4 done"
fi
