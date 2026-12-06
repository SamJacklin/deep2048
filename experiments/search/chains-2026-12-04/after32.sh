#!/bin/zsh
# After split32's first result: the control at depth 3, the both15 arm (stage entries without telling 32 and 64 apart), split32 carried on to 7.9M.
cd /Users/samjacklin/Documents/deep2048-overflow || exit 1
G=experiments/paired-games/games
MAIN=checkpoints/ntuple/small-three-nolate/latest.npz
d3() { FROM=$G/prefix-main-d3-4000-from0.pkl uv run python experiments/search/two_nets.py $MAIN checkpoints/ntuple/$1/latest.npz two-three-$2 3 4000 2>/dev/null; }
keep() { /usr/bin/grep -E "MEASURE|promoted|saved|games 7,[4-9]00,000"; }
echo "== control at depth 3"; date
d3 split32-control split32-control-7.6M
uv run python /private/tmp/claude-501/-Users-samjacklin-Documents-deep2048/ec789849-fbdd-4272-bcc7-a892e0ba0fcd/scratchpad/cmp.py split32-control-7.6M split32-7.6M 2>/dev/null
echo "== both15: 3 rounds of 100,000 whole games"; date
uv run python experiments/search/split32.py both15 100000 3 both15 2>>/private/tmp/claude-501/-Users-samjacklin-Documents-deep2048/ec789849-fbdd-4272-bcc7-a892e0ba0fcd/scratchpad/split32.err | keep || exit 3
/bin/rm -f checkpoints/ntuple/both15/start.npz
echo "== both15 at depth 3"; date
d3 both15 both15-7.6M
uv run python /private/tmp/claude-501/-Users-samjacklin-Documents-deep2048/ec789849-fbdd-4272-bcc7-a892e0ba0fcd/scratchpad/cmp.py split32-control-7.6M split32-7.6M both15-7.6M 2>/dev/null
echo "== split32 carried on to 7.9M"; date
cp checkpoints/ntuple/split32/latest.npz checkpoints/ntuple/split32/games_7600000.npz || exit 3
uv run python experiments/search/split32.py split32 100000 3 2>>/private/tmp/claude-501/-Users-samjacklin-Documents-deep2048/ec789849-fbdd-4272-bcc7-a892e0ba0fcd/scratchpad/split32.err | keep || exit 3
echo "== split32 7.9M at depth 3"; date
d3 split32 split32-7.9M
uv run python /private/tmp/claude-501/-Users-samjacklin-Documents-deep2048/ec789849-fbdd-4272-bcc7-a892e0ba0fcd/scratchpad/cmp.py split32-control-7.6M split32-7.6M both15-7.6M split32-7.9M 2>/dev/null
echo "== done"; date
