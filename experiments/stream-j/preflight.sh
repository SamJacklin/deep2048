#!/bin/bash
# Stream J, preflight: preflight.py for each arm named, with that arm's settings.
#   bash experiments/stream-j/preflight.sh ARM [ARM ...] >> experiments/stream-j/logs/preflight.log 2>&1
source experiments/stream-j/arms.sh
for arm in "$@"; do
  env $RECIPE $(arm_settings $arm) uv run python experiments/stream-j/preflight.py $arm 2>&1 | grep -v "Warning\|warn\|pedantic\|numba/issues\|^  $\|^$"
done
