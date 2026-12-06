#!/bin/zsh
# Rare-entries-only teaching on the split64 network, every table, step 0.1: on from 1,200 attempts to 4,800 and 9,600,
# measuring the two-network greedy player on seeds 0-9,999 and the mistakes by cost after each.
cd /Users/samjacklin/Documents/deep2048-overflow || exit 1
M=checkpoints/ntuple/small-three-nolate/latest.npz
L=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split64/latest.npz
F=checkpoints/ntuple/finisher-stage
G=experiments/paired-games/games
cmp() { uv run python -c "
import numpy as np
a, b = np.load('$G/$1.npy'), np.load('$G/two-three-split64-scratch-6.4M-d1-10000.npy')
d, big = a[:, 0] - b[:, 0], (a[:, 1] >= 32768).astype(float) - (b[:, 1] >= 32768)
print(f'$1 minus the plain pair: {d.mean():+,.0f} ± {d.std(ddof=1) / len(d) ** .5:,.0f} ({a[:, 0].mean():,.0f} against {b[:, 0].mean():,.0f}); >=32768 {100 * big.mean():+.2f} ± {100 * big.std(ddof=1) / len(d) ** .5:.2f} points')" 2>/dev/null; }
date
for A in 4800 9600; do
  RATE=0.1 FULL=1 RARE=4000 uv run python experiments/search/stage_finisher.py $M $L rare-full-r0.1 $A 2>/dev/null || exit 3
  date
  FINISHER=$F/rare-full-r0.1-$A.npz uv run python experiments/search/two_nets.py $M $L rarefin-$A 1 10000 2>/dev/null || exit 3
  cmp rarefin-$A-d1-10000
  FINISHER=$F/rare-full-r0.1-$A.npz uv run python experiments/search/gaps.py $L $G/two-three-split64-scratch-6.4M-d1-10000-boards.npy 200 2>/dev/null | head -12
  date
done
echo "== done"
