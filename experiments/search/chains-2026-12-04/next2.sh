#!/bin/zsh
# After next.sh: split64 on the held-out seeds, then split64 carried on to 7.9M and depth 3 on the development seeds.
S=/private/tmp/claude-501/-Users-samjacklin-Documents-deep2048/ec789849-fbdd-4272-bcc7-a892e0ba0fcd/scratchpad
cd /Users/samjacklin/Documents/deep2048-overflow || exit 1
G=experiments/paired-games/games
MAIN=checkpoints/ntuple/small-three-nolate/latest.npz
until ! /usr/bin/pgrep -f "next.sh|two_nets.py|split32.py" >/dev/null; do sleep 30; done
/usr/bin/grep -q "== done" $S/next.log || exit 3
keep() { /usr/bin/grep --line-buffered -E "MEASURE|saved|games 7,[4-9]00,000"; }
echo "== split64 7.6M on the held-out seeds"; date
FROM=$G/prefix-holdout-d3-4000-from100000.pkl START=100000 uv run python experiments/search/two_nets.py $MAIN checkpoints/ntuple/split64/latest.npz two-three-split64-7.6M 3 4000 2>/dev/null
uv run python $S/cmp.py HELD split32-7.6M split64-7.6M 2>/dev/null
echo "== split64 carried on to 7.9M"; date
cp checkpoints/ntuple/split64/latest.npz checkpoints/ntuple/split64/games_7600000.npz || exit 3
uv run python experiments/search/split32.py split64 100000 3 split64 2>>$S/split32.err | keep || exit 3
echo "== split64 7.9M at depth 3"; date
FROM=$G/prefix-main-d3-4000-from0.pkl uv run python experiments/search/two_nets.py $MAIN checkpoints/ntuple/split64/latest.npz two-three-split64-7.9M 3 4000 2>/dev/null
uv run python $S/cmp.py split32-control-7.6M split32-7.6M split32-7.9M split64-7.6M split64-7.9M 2>/dev/null
echo "== done"; date
