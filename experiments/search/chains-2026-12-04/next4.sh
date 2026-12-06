#!/bin/zsh
# The collision-free network from scratch carried on from 2M to 7.3M, then its tests: alone on seeds 0-999 (greedy and
# depth 3), and as the two-network player's second network on the development and held-out prefixes.
S=/private/tmp/claude-501/-Users-samjacklin-Documents-deep2048/ec789849-fbdd-4272-bcc7-a892e0ba0fcd/scratchpad
cd /Users/samjacklin/Documents/deep2048-overflow || exit 1
G=experiments/paired-games/games
MAIN=checkpoints/ntuple/small-three-nolate/latest.npz
D=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split64
echo "== split64 from scratch, on to 7.3M"; date
NTUPLE_SMALL_TABLES=true NTUPLE_SMALL_SHAPES=0-1-2-3-4-5-6-7-8@64,0-1-2-3-4-5-6-7-9@64,0-1-2-4-5-6-8-9-10@64 NTUPLE_DOWNGRADE_RULE=split64 uv run python scripts/methods.py scratch-stall --tag small-three-split64 --until 7300000 >> $S/scratch64.log 2>&1 || exit 3
cp $D/latest.npz $D/games_7300000.npz || exit 3
/usr/bin/grep -E "phase|stall at|ended" $S/scratch64.log | tail -8
echo "== alone, seeds 0-999"; date
for d in 1 3; do uv run python experiments/search/search_games.py $D/latest.npz split64-scratch-7.3M $d 1000 2>/dev/null | tail -1; done
echo "== second network of the two-network player, development seeds"; date
FROM=$G/prefix-main-d3-4000-from0.pkl uv run python experiments/search/two_nets.py $MAIN $D/latest.npz two-three-split64-scratch-7.3M 3 4000 2>/dev/null
uv run python $S/cmp.py split32-7.6M split64-7.6M split64-scratch-7.3M 2>/dev/null
echo "== held-out seeds"; date
FROM=$G/prefix-holdout-d3-4000-from100000.pkl START=100000 uv run python experiments/search/two_nets.py $MAIN $D/latest.npz two-three-split64-scratch-7.3M 3 4000 2>/dev/null
uv run python $S/cmp.py HELD split32-7.6M split64-7.6M split64-scratch-7.3M 2>/dev/null
echo "== done"; date
