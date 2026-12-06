#!/bin/zsh
# Cached prefixes for the two-network player: replay check, 4,000 prefixes, the 7.3M player carried on over the new seeds.
cd /Users/samjacklin/Documents/deep2048-overflow || exit 1
G=experiments/paired-games/games
MAIN=checkpoints/ntuple/small-three-nolate/latest.npz
LATE=checkpoints/ntuple/methods-8x6-scratch-stall-small-three-from64/latest.npz
until ! /usr/bin/pgrep -f "item2.sh|two_nets.py|pool_mix.py" >/dev/null; do sleep 20; done
same() {  # same NAME FROM COUNT SAVED: the carried-on games against the first COUNT of a saved whole-game run
uv run python -c "
import numpy as np, sys
a, b = np.load('$G/zz-check-d3-$3-from$2.npy' if $2 else '$G/zz-check-d3-$3.npy'), np.load('$G/$4.npy')[:$3]
ab, bb_ = np.load('$G/zz-check-d3-$3-from$2-boards.npy' if $2 else '$G/zz-check-d3-$3-boards.npy'), np.load('$G/$4-boards.npy')[:$3]
ok = (a == b).all() and (ab == bb_).all()
print('$1:', 'replays exactly' if ok else 'DIFFERS', int((a[:, 0] != b[:, 0]).sum()), 'scores differ of', len(a)); sys.exit(0 if ok else 3)" 2>/dev/null
}
echo "== check: 16 games in two halves against the saved whole games"; date
PREFIX=1 uv run python experiments/search/two_nets.py $MAIN $LATE zz-check 3 16 2>/dev/null
FROM=$G/prefix-zz-check-d3-16-from0.pkl uv run python experiments/search/two_nets.py $MAIN $LATE zz-check 3 16 2>/dev/null
same "seeds 0-15" 0 16 two-three-from64-7.3M-d3-1000 || exit 3
echo "== 4,000 prefixes, seeds 0-3999"; date
PREFIX=1 uv run python experiments/search/two_nets.py $MAIN $LATE main 3 4000 2>/dev/null
echo "== check the saved prefixes on seeds 1000-1031"; date
FROM=$G/prefix-main-d3-4000-from0.pkl START=1000 uv run python experiments/search/two_nets.py $MAIN $LATE zz-check 3 32 2>/dev/null
same "seeds 1000-1031" 1000 32 two-three-from64-7.3M-d3-1000-from1000 || exit 3
echo "== the 7.3M player carried on, seeds 2000-3999"; date
shasum -a 256 $LATE
FROM=$G/prefix-main-d3-4000-from0.pkl START=2000 uv run python experiments/search/two_nets.py $MAIN $LATE two-three-from64-7.3M 3 2000 2>/dev/null
/bin/rm -f $G/zz-check-* $G/prefix-zz-check-*
echo "== done"; date
