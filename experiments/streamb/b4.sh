#!/bin/bash
# Stream B, B4: roots from the player's depth 3 games (REF after the first 16384), every network in NETS valuing them,
# then the competing moves played out greedily (screen) and at depth 3 (validation, roots before the 32768 to the
# 32768; after it to the end). From the repository root: TAG=... REF=... NETS="REF OTHER ..." CPUS=0-7 bash experiments/streamb/b4.sh
set -e
CPUS=${CPUS:-0-7}; D=experiments/streamb/b4
mkdir -p $D
echo "== $(date '+%F %T') B4 $TAG: roots from ${GAMES:-300} games (seeds 0-), REF $REF, NETS $NETS, CPUs $CPUS"
GAMES=${GAMES:-300} taskset -c $CPUS uv run python experiments/streamb/roots.py $D/roots-$TAG.npz $REF $NETS
echo "== $(date '+%F %T') greedy screen"
NDIS=${NDIS:-250} NCTL=${NCTL:-60} REPS=8 DEPTH=1 taskset -c $CPUS uv run python experiments/streamb/rollouts.py $D/roots-$TAG.npz $D/roll-$TAG-d1.npz $REF
echo "== $(date '+%F %T') depth 3 validation"
NDIS=${VDIS:-60} NCTL=${VCTL:-15} REPS=${VREPS:-4} DEPTH=3 SELECT_SEED=2 taskset -c $CPUS uv run python experiments/streamb/rollouts.py $D/roots-$TAG.npz $D/roll-$TAG-d3.npz $REF
echo "== $(date '+%F %T') B4 $TAG done"
