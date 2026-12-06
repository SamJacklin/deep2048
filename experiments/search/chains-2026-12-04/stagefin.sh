#!/bin/zsh
# The whole-stage finisher on the split64 network: an untrained patch must play as the plain pair, then train and
# measure the two-network greedy player on seeds 0-9,999 after 2,400, 4,800 and 9,600 attempts.
cd /Users/samjacklin/Documents/deep2048-overflow || exit 1
M=checkpoints/ntuple/small-three-nolate/latest.npz
L=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split64/latest.npz
F=checkpoints/ntuple/finisher-stage
G=experiments/paired-games/games
cmp() { uv run python -c "
import sys, numpy as np
a, b = np.load('$G/$1.npy'), np.load('$G/two-three-split64-scratch-6.4M-d1-10000.npy')[:int('$2')]
d = a[:, 0] - b[:, 0]
print(f'$1 minus the plain pair: {d.mean():+,.0f} ± {d.std(ddof=1) / len(d) ** .5:,.0f} ({a[:, 0].mean():,.0f} against {b[:, 0].mean():,.0f}), identical games {(a == b).all(axis=1).mean():.1%}')
sys.exit(0 if '$3' != 'same' or (a == b).all() else 3)" 2>/dev/null; }
date
uv run python experiments/search/stage_finisher.py $M $L stage-d3 0 2>/dev/null || exit 3
FINISHER=$F/stage-d3-0.npz uv run python experiments/search/two_nets.py $M $L stagefin-0 1 2000 2>/dev/null || exit 3
cmp stagefin-0-d1-2000 2000 same || { echo "an untrained patch does not play as the plain pair"; exit 3; }
for A in 2400 4800 9600; do
  uv run python experiments/search/stage_finisher.py $M $L stage-d3 $A 2>/dev/null || exit 3
  date
  FINISHER=$F/stage-d3-$A.npz uv run python experiments/search/two_nets.py $M $L stagefin-$A 1 10000 2>/dev/null || exit 3
  cmp stagefin-$A-d1-10000 10000
  date
done
echo "== done"
