#!/bin/bash
# Stream B8.2 screen: from the repository root, bash experiments/stream-b8/run.sh > experiments/stream-b8/logs/screen.log
S=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512
G=experiments/paired-games/games
for B in chain chain512; do
  echo "== $(date '+%F %T') $B"
  CHECK=$G/$B-split512-beta0-boundary-to32-d3-4000-from300000.npy /usr/bin/time -v uv run python experiments/stream-b8/sparse.py \
    $G/arrivals-$B-split512-d3-4000-from300000.pkl $B $S/stall_6600000.npz $S-seed43/stall_6400000.npz $S-seed44/stall_6600000.npz \
    ref once sparse all 2>&1 | grep -vE "^\s+(Page|Volun|Invol|Swap|File|Socket|Signal|Exit|Average|Minor|Major|Percent|User|System)" || exit 3
done
echo "== $(date '+%F %T') B8 screen done"
