#!/bin/bash
# One-hour screens of small-tile table designs. Each arm trains the 8x6 from zero on scratch-stall's first phase (TC at
# 0.02, downgrading from 16384, late starts) to 500k games, where the small-tile tables' lead over the plain network
# was already plain in training games (16384 -> 32768 in 14.9% against 6.9% over games 400k to 500k). report.py reads
# the arms' histories. An arm's run can be carried on later by its methods.py command without --until.
#   usage: screen.sh [ARM ...]    (default: all, in order; an arm already at 500k is skipped by methods.py)
set -uo pipefail
cd "$(dirname "$0")/../.."
arm() {
  case $1 in
    seed43)     echo NTUPLE_SEED=43 ;;                                         # the small-tile tables again: how much the early numbers move by chance
    256)        echo NTUPLE_SMALL_LIMIT_TILE=256 ;;                            # strips read exactly up to 256
    512)        echo NTUPLE_SMALL_LIMIT_TILE=512 ;;                            # ... up to 512 (334M weights: about 6.7 GB while training)
    ctx3)       echo NTUPLE_SMALL_CONTEXTS=3 ;;                                # a copy of the strip tables for each chain's smallest tile: <=128, 256, >=512
    ctx4)       echo NTUPLE_SMALL_CONTEXTS=4 ;;                                # ... <=128, 256, 512, >=1024
    ninth)      echo NTUPLE_SMALL_NINTH=true ;;                                # a third table: the top two rows and the next cell in
    over2-slow) echo NTUPLE_SMALL_OVERFLOW=2 NTUPLE_SMALL_OVERFLOW_RATE=0.1 ;; # the stopped two-large-tile tables, their new entries at a tenth of the rate
    over2-r0.05) echo NTUPLE_SMALL_OVERFLOW=2 NTUPLE_SMALL_OVERFLOW_RATE=0.05 ;;  # the same at other rates
    over2-r0.3)  echo NTUPLE_SMALL_OVERFLOW=2 NTUPLE_SMALL_OVERFLOW_RATE=0.3 ;;
    # more small-tile shapes beside the two strips (cells are 4 * row + column)
    nine-mid)   echo NTUPLE_SMALL_SHAPES=0-1-2-3-4-5-6-7-9@128 ;;      # 9 cells, the extra one in the middle of the third row and not at its end
    nine-64)    echo NTUPLE_SMALL_SHAPES=0-1-2-3-4-5-6-7-8@64 ;;       # the ninth arm's 9 cells read only up to 64 (40M weights for its 134M)
    nine-32)    echo NTUPLE_SMALL_SHAPES=0-1-2-3-4-5-6-7-8@32 ;;       # ... and only up to 32 (10M): ten-32 without its tenth cell
    ten-32)     echo NTUPLE_SMALL_SHAPES=0-1-2-3-4-5-6-7-8-9@32 ;;     # 10 cells up to 32 (60M)
    shapes8)    echo NTUPLE_SMALL_SHAPES=0-1-2-4-5-6-8-9@128,0-1-2-3-4-5-8-12@128,0-1-2-3-5-6-9-10@128 ;;  # three more 8-cell shapes: a 3x3 less a corner, an L along two edges, a funnel
    square9)    echo NTUPLE_SMALL_SHAPES=0-1-2-4-5-6-8-9-10@128 ;;     # the 3x3 corner block
    # combinations on the 9 cells read up to 64 (nine-64), after the 9-cell design's full run
    nine-two-64)   echo NTUPLE_SMALL_SHAPES=0-1-2-3-4-5-6-7-8@64,0-1-2-3-4-5-6-7-9@64 ;;   # the end-cell and middle-cell 9-cell tables together
    nine-64-over2) echo NTUPLE_SMALL_SHAPES=0-1-2-3-4-5-6-7-8@64 NTUPLE_SMALL_OVERFLOW=2 NTUPLE_SMALL_OVERFLOW_RATE=0.05 ;;  # ... with the two-large-tile strips at the slow rate
    four-nine-64)  echo NTUPLE_SMALL_SHAPES=0-1-2-3-4-5-6-7-8@64 ;;                         # ... on the 4x6 in place of the 8x6 (--network 4x6 below)
    square-nine-64) echo NTUPLE_SMALL_SHAPES=0-1-2-4-5-6-8-9-10@64,0-1-2-3-4-5-6-7-8@64 ;;  # the 3x3 corner block beside it
    *)          echo "unknown arm $1" >&2; return 1 ;;
  esac
}
for name in "${@:-seed43 256 ctx4 over2-slow ninth}"; do for a in $name; do
  settings=$(arm $a) || exit 1
  echo "=== $a: $settings ($(date '+%H:%M'))"
  network=; [[ $a == four-* ]] && network="--network 4x6"
  env NTUPLE_SMALL_TABLES=true $settings uv run python scripts/methods.py scratch-stall $network --tag small-$a --until 500000 || echo "=== $a FAILED"
done; done
echo SCREEN DONE
