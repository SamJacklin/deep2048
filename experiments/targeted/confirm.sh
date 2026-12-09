#!/bin/zsh
# The arms of experiments/targeted/run.sh on the other seeds: each named arm's network at TOTAL games as the two-network
# player's second network, greedy on seeds 100,000-109,999 and depth 3 carried on from the saved prefixes of seeds
# 100,000-103,999, against the finished split64 network's saved games there.
#     TOTAL=6500000 ARMS="large control" experiments/targeted/confirm.sh
cd "${0:A:h}/../.." || exit 1
G=experiments/paired-games/games
MAIN=checkpoints/ntuple/small-three-nolate/latest.npz
TOTAL=${TOTAL:-6500000}
M=$(uv run python -c "print(f'{$TOTAL / 1e6:g}M')")
for ARM in ${=ARMS}; do
  NEW=checkpoints/ntuple/targeted-$ARM/games_$TOTAL.npz
  echo "== $ARM at $M on the other seeds"; date
  shasum -a 256 $NEW
  START=100000 uv run python experiments/search/two_nets.py $MAIN $NEW two-three-targeted-$ARM-$M 1 10000 2>/dev/null || exit 3
  FROM=$G/prefix-holdout-d3-4000-from100000.pkl START=100000 uv run python experiments/search/two_nets.py $MAIN $NEW two-three-targeted-$ARM-$M 3 ${DEEP:-4000} 2>/dev/null || exit 3
  uv run python experiments/targeted/confirm.py $TOTAL ${=ARMS}
done
echo "== done"; date
