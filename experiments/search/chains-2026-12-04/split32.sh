#!/bin/zsh
# split32: train 300k whole games from the promoted 7.3M network, depth 3 on the 4,000 cached prefixes, then the control.
cd /Users/samjacklin/Documents/deep2048-overflow || exit 1
G=experiments/paired-games/games
MAIN=checkpoints/ntuple/small-three-nolate/latest.npz
echo "== split32: 3 rounds of 100,000 whole games"; date
uv run python experiments/search/split32.py split32 100000 3 2>>/private/tmp/claude-501/-Users-samjacklin-Documents-deep2048/ec789849-fbdd-4272-bcc7-a892e0ba0fcd/scratchpad/split32.err | /usr/bin/grep -E "MEASURE|promoted|saved|games 7,[4-6]00,000" || exit 3
/bin/rm -f checkpoints/ntuple/split32/start.npz
shasum -a 256 checkpoints/ntuple/split32/latest.npz
echo "== depth 3 on the 4,000 prefixes"; date
FROM=$G/prefix-main-d3-4000-from0.pkl uv run python experiments/search/two_nets.py $MAIN checkpoints/ntuple/split32/latest.npz two-three-split32-7.6M 3 4000 2>/dev/null
date
uv run python -c "
import numpy as np
g='$G/two-three-'
a=np.load(g+'split32-7.6M-d3-4000.npy')
b=np.concatenate([np.load(g+'from64-7.3M-d3-'+n+'.npy') for n in ('1000','1000-from1000','2000-from2000')])
for lo, hi in ((0, 4000), (0, 2000), (2000, 4000)):
    x, y = a[lo:hi], b[lo:hi]; d = x[:, 0] - y[:, 0]; conv = lambda z: (z[:, 1] >= 32768).sum() / (z[:, 1] >= 16384).sum()
    print(f'seeds {lo}-{hi - 1}: split32 {x[:, 0].mean():,.0f} (16384->32768 {conv(x):.1%}), 7.3M {y[:, 0].mean():,.0f} ({conv(y):.1%}), difference {d.mean():+,.0f} ± {d.std(ddof=1) / len(d) ** .5:,.0f}')" 2>/dev/null
echo "== control: the same 300,000 games with the reading unchanged"; date
uv run python experiments/search/split32.py split32-control 100000 3 from64 2>>/private/tmp/claude-501/-Users-samjacklin-Documents-deep2048/ec789849-fbdd-4272-bcc7-a892e0ba0fcd/scratchpad/split32.err | /usr/bin/grep -E "MEASURE|saved|games 7,[4-6]00,000"
echo "== done"; date
