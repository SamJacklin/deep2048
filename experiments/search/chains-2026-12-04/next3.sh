#!/bin/zsh
# After next.sh: split64 on the held-out seeds, then the collision-free network from scratch (split64, the from-64 run's
# schedule) to 2M games, with the tests the from-64 run had at 2M (seeds 0-999, the network alone, greedy and depth 3).
S=/private/tmp/claude-501/-Users-samjacklin-Documents-deep2048/ec789849-fbdd-4272-bcc7-a892e0ba0fcd/scratchpad
cd /Users/samjacklin/Documents/deep2048-overflow || exit 1
G=experiments/paired-games/games
MAIN=checkpoints/ntuple/small-three-nolate/latest.npz
NEW=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split64/latest.npz
until ! /usr/bin/pgrep -f "next.sh|two_nets.py|split32.py" >/dev/null; do sleep 30; done
/usr/bin/grep -q "== done" $S/next.log || exit 3
echo "== split64 7.6M on the held-out seeds"; date
FROM=$G/prefix-holdout-d3-4000-from100000.pkl START=100000 uv run python experiments/search/two_nets.py $MAIN checkpoints/ntuple/split64/latest.npz two-three-split64-7.6M 3 4000 2>/dev/null
uv run python $S/cmp.py HELD split32-7.6M split64-7.6M 2>/dev/null
echo "== split64 from scratch to 2M"; date
NTUPLE_SMALL_TABLES=true NTUPLE_SMALL_SHAPES=0-1-2-3-4-5-6-7-8@64,0-1-2-3-4-5-6-7-9@64,0-1-2-4-5-6-8-9-10@64 NTUPLE_DOWNGRADE_RULE=split64 uv run python scripts/methods.py scratch-stall --tag small-three-split64 --until 2000000 >> $S/scratch64.log 2>&1 || exit 3
echo "== split64 from scratch at 2M: greedy and depth 3, seeds 0-999"; date
for d in 1 3; do
  uv run python experiments/search/search_games.py $NEW split64-three-2M $d 1000 2>/dev/null | tail -1
  uv run python -c "
import numpy as np
a, b = np.load('$G/split64-three-2M-d$d-1000.npy')[:, 0], np.load('$G/from64-three-2M-d$d-1000.npy')[:, 0]
d = a - b
print(f'  depth $d, split64 at 2M minus from64 at 2M: {a.mean():,.0f} vs {b.mean():,.0f}, {d.mean():+,.0f} ± {d.std(ddof=1) / len(d) ** .5:,.0f}')" 2>/dev/null
done
echo "== done"; date
