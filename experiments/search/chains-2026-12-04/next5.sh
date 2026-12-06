#!/bin/zsh
# The finished collision-free network (6.4M games): (1) greedy two-network player against the main network alone, 10,000
# seeds; (2) the network alone for the whole game at depth 3 (with the halving after a 32768), 4,000 development seeds.
cd /Users/samjacklin/Documents/deep2048-overflow || exit 1
G=experiments/paired-games/games
MAIN=checkpoints/ntuple/small-three-nolate/latest.npz
NEW=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split64/latest.npz
diff() { uv run python -c "
import numpy as np
a, b = np.load('$G/$1.npy'), np.load('$G/$2.npy'); d = a[:, 0] - b[:, 0]
for n, x in (('$1', a), ('$2', b)): print(f'  {n}: {x[:, 0].mean():,.0f} ± {x[:, 0].std(ddof=1) / len(x) ** .5:,.0f}, >=16384 {(x[:, 1] >= 16384).mean():.1%}, >=32768 {(x[:, 1] >= 32768).mean():.1%}')
h = len(d) // 2
print(f'  first minus second: {d.mean():+,.0f} ± {d.std(ddof=1) / len(d) ** .5:,.0f} (halves {d[:h].mean():+,.0f}, {d[h:].mean():+,.0f})')" 2>/dev/null; }
echo "== greedy: main alone, then main handing over to the new network, seeds 0-9,999"; date
uv run python experiments/search/search_games.py $MAIN main-three-4.8M-repeat 1 10000 2>/dev/null | tail -1
uv run python experiments/search/two_nets.py $MAIN $NEW two-three-split64-scratch-6.4M 1 10000 2>/dev/null
diff two-three-split64-scratch-6.4M-d1-10000 main-three-4.8M-repeat-d1-10000
echo "== depth 3: the new network alone for the whole game, seeds 0-3,999"; date
uv run python experiments/search/two_nets.py $NEW $NEW one-split64-scratch-6.4M 3 4000 2>/dev/null
diff one-split64-scratch-6.4M-d3-4000 two-three-split64-scratch-7.3M-d3-4000
echo "== done"; date
