#!/bin/zsh
# After the attribution arm: split64 (the 64 alone reads as 15) on the development seeds, then a held-out range (seeds
# 100,000-103,999): prefixes, the 7.3M player and split32 at 7.6M.
S=/private/tmp/claude-501/-Users-samjacklin-Documents-deep2048/ec789849-fbdd-4272-bcc7-a892e0ba0fcd/scratchpad
cd /Users/samjacklin/Documents/deep2048-overflow || exit 1
G=experiments/paired-games/games
MAIN=checkpoints/ntuple/small-three-nolate/latest.npz
LATE=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-from64/latest.npz
keep() { /usr/bin/grep -E "MEASURE|promoted|saved|games 7,[4-9]00,000"; }
echo "== split64: 3 rounds of 100,000 whole games"; date
uv run python experiments/search/split32.py split64 100000 3 split64 2>>$S/split32.err | keep || exit 3
/bin/rm -f checkpoints/ntuple/split64/start.npz
echo "== split64 at depth 3"; date
FROM=$G/prefix-main-d3-4000-from0.pkl uv run python experiments/search/two_nets.py $MAIN checkpoints/ntuple/split64/latest.npz two-three-split64-7.6M 3 4000 2>/dev/null
uv run python $S/cmp.py split32-control-7.6M split32-7.6M both15-7.6M split64-7.6M 2>/dev/null
echo "== held-out prefixes, seeds 100,000-103,999"; date
PREFIX=1 START=100000 uv run python experiments/search/two_nets.py $MAIN $LATE holdout 3 4000 2>/dev/null
H=$G/prefix-holdout-d3-4000-from100000.pkl
[[ -f $H ]] || exit 3
echo "== 7.3M on the held-out seeds"; date
FROM=$H START=100000 uv run python experiments/search/two_nets.py $MAIN $LATE two-three-from64-7.3M 3 4000 2>/dev/null
echo "== split32 7.6M on the held-out seeds"; date
FROM=$H START=100000 uv run python experiments/search/two_nets.py $MAIN checkpoints/ntuple/split32/games_7600000.npz two-three-split32-7.6M 3 4000 2>/dev/null
uv run python $S/cmp.py HELD split32-7.6M 2>/dev/null
echo "== done"; date
