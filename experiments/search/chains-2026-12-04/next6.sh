#!/bin/zsh
# Held-out greedy check, seeds 100,000-109,999: the main network alone against main handing over to the new network.
cd /Users/samjacklin/Documents/deep2048-overflow || exit 1
G=experiments/paired-games/games
MAIN=checkpoints/ntuple/small-three-nolate/latest.npz
NEW=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split64/latest.npz
date
START=100000 uv run python experiments/search/search_games.py $MAIN main-three-4.8M-repeat 1 10000 2>/dev/null | tail -1
START=100000 uv run python experiments/search/two_nets.py $MAIN $NEW two-three-split64-scratch-6.4M 1 10000 2>/dev/null
uv run python -c "
import numpy as np
a, b = np.load('$G/two-three-split64-scratch-6.4M-d1-10000-from100000.npy'), np.load('$G/main-three-4.8M-repeat-d1-10000-from100000.npy'); d = a[:, 0] - b[:, 0]
for n, x in (('handover', a), ('main alone', b)): print(f'  {n}: {x[:, 0].mean():,.0f} ± {x[:, 0].std(ddof=1) / len(x) ** .5:,.0f}, >=16384 {(x[:, 1] >= 16384).mean():.1%}, >=32768 {(x[:, 1] >= 32768).mean():.1%}')
print(f'  handover minus main alone: {d.mean():+,.0f} ± {d.std(ddof=1) / len(d) ** .5:,.0f} (halves {d[:5000].mean():+,.0f}, {d[5000:].mean():+,.0f})')" 2>/dev/null
echo "== done"; date
