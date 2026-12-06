#!/bin/zsh
# Item 2: a pool of the depth 3 player's own 16384-stage boards, mixed training from it, and the depth 3 test.
cd /Users/samjacklin/Documents/deep2048-overflow || exit 1
S=/private/tmp/claude-501/-Users-samjacklin-Documents-deep2048/ec789849-fbdd-4272-bcc7-a892e0ba0fcd/scratchpad
G=experiments/paired-games/games
MAIN=checkpoints/ntuple/small-three-nolate/latest.npz
LATE=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-from64/latest.npz
NEW=checkpoints/ntuple/pool-mix-0.5-search/latest.npz
echo "== check: the edited script replays saved games"; date
uv run python experiments/search/two_nets.py $MAIN $LATE zz-check 3 8 2>/dev/null || exit 1
uv run python -c "
import numpy as np
a=np.load('$G/zz-check-d3-8.npy'); b=np.load('$G/two-three-from64-7.3M-d3-1000.npy')[:8]
assert (a==b).all(), (a,b); print('replays exactly')" 2>/dev/null || exit 1
/bin/rm $G/zz-check-d3-8.npy $G/zz-check-d3-8-boards.npy
echo "== pool"; date
POOL=150 START=1020000 uv run python experiments/search/two_nets.py $MAIN $LATE pool-search-7.3M 3 1000 2>/dev/null || exit 1
echo "== mixed training"; date
POOL=$G/pool-search-7.3M-d3-1000-from1020000-pool.npy NAME=search uv run python experiments/search/pool_mix.py 0.5 100000 0.005 3 > $S/pool-mix-search.log 2>&1 || { tail -n 20 $S/pool-mix-search.log; exit 1; }
/usr/bin/grep -a MEASURE $S/pool-mix-search.log
echo "== depth 3, seeds 0-999"; date
uv run python experiments/search/two_nets.py $MAIN $NEW two-three-from64-7.3M-searchpool0.5-300k 3 1000 2>/dev/null || exit 1
uv run python -c "
import numpy as np, sys
g='$G/two-three-from64-'
a=np.load(g+'7.3M-searchpool0.5-300k-d3-1000.npy')[:,0]
for n in ('7.3M','7.3M-mix0.5-300k'):
    b=np.load(g+n+'-d3-1000.npy')[:,0]; d=a-b
    print('search pool vs', n, round(a.mean()), round(b.mean()), round(d.mean()), '±', round(d.std(ddof=1)/len(d)**.5))
b=np.load(g+'7.3M-d3-1000.npy')[:,0]; d=a-b
sys.exit(0 if d.mean() > d.std(ddof=1)/len(d)**.5 else 3)" 2>/dev/null
ahead=$?
echo "== fresh seeds 1000-1999 for the 7.3M player"; date
START=1000 uv run python experiments/search/two_nets.py $MAIN $LATE two-three-from64-7.3M 3 1000 2>/dev/null
if [ $ahead -eq 0 ]; then
  echo "== ahead by more than one standard error: fresh seeds for the new network"; date
  START=1000 uv run python experiments/search/two_nets.py $MAIN $NEW two-three-from64-7.3M-searchpool0.5-300k 3 1000 2>/dev/null
  uv run python -c "
import numpy as np
g='$G/two-three-from64-'
a=np.load(g+'7.3M-searchpool0.5-300k-d3-1000-from1000.npy')[:,0]; b=np.load(g+'7.3M-d3-1000-from1000.npy')[:,0]; d=a-b
print('fresh seeds: search pool vs 7.3M', round(a.mean()), round(b.mean()), round(d.mean()), '±', round(d.std(ddof=1)/len(d)**.5))" 2>/dev/null
fi
echo "== done"; date
