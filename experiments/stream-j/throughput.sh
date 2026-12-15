#!/bin/bash
# Stream J, J3: throughput.py for each arm named (default every arm), with that arm's settings, and for the original
# architecture with its two eight-cell strips declared as general shapes in place of the optimised strip tables.
#   bash experiments/stream-j/throughput.sh [ARM ...] > experiments/stream-j/logs/throughput.log 2>&1
source experiments/stream-j/arms.sh
F="Warning\|warn\|pedantic\|numba/issues\|^  $\|^$\|Created\|Temporal\|^Loaded"
echo "| Architecture | Weights | Tables | Afterstate values a second, one thread | Depth-3 decisions a second, one thread |"
echo "|---|---:|---:|---:|---:|"
for arm in ${*:-control general r1 r2 r3 r4 f1 f2 f3 f4 f6 f7 f8 control}; do
  if [ "$arm" = general ]; then
    env $RECIPE NTUPLE_SMALL_STRIPS=none NTUPLE_SMALL_SHAPES=0-1-2-3-4-5-6-7@128,4-5-6-7-8-9-10-11@128,$NINE_A,$NINE_B,$NINE_C uv run python experiments/stream-j/throughput.py "control, strips as general shapes" 2>&1 | grep -v "$F"
  else
    env $RECIPE $(arm_settings $arm) uv run python experiments/stream-j/throughput.py $arm 2>&1 | grep -v "$F"
  fi
done
