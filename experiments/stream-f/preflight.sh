#!/bin/bash
# Stream F, preflight: the reference checkpoints' hashes, then preflight.py for each arm with its training settings.
# From the repository root:   bash experiments/stream-f/preflight.sh > experiments/stream-f/logs/preflight.log 2>&1
source experiments/stream-f/arms.sh
echo "== $(date '+%d %b %H:%M') reference checkpoints"
shasum -a 256 checkpoints/ntuple/small-three-nolate/latest.npz checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/stall_6600000.npz
shasum -a 256 checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/games_500000.npz checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/games_1000000.npz \
  checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/games_2000000.npz checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/stall_3300000.npz
echo "== settings and starting networks"
for arm in control partial full global; do
  env $RECIPE $(arm_settings $arm) uv run python experiments/stream-f/preflight.py $arm 2>&1 | grep -v "Warning\|warn"
done
