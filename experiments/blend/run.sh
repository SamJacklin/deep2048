#!/bin/zsh
# The 8 December roadmap's A2 (experiments/search/blend.py): each blend of the scratch and repaired split64 networks as
# the two-network player's second network, greedy on seeds 0-9,999 for every BETA, then depth 3 carried on from the
# saved prefixes of seeds 0-999 for the DEEP ones, in that order.
#     BETAS="0.05 0.1 0.25 0.5" DEEP="0.1 0.25 0.05 0.5" experiments/blend/run.sh
cd "${0:A:h}/../.." || exit 1
G=experiments/paired-games/games
MAIN=checkpoints/ntuple/small-three-nolate/latest.npz
for B in ${=BETAS:-0.05 0.1 0.25 0.5}; do
  echo "== greedy, beta $B"; date
  uv run python experiments/search/two_nets.py $MAIN checkpoints/ntuple/blend-split64/b$B.npz two-three-blend-b$B 1 10000 2>/dev/null || exit 3
done
uv run python experiments/blend/report.py
for B in ${=DEEP:-0.1 0.25 0.05 0.5}; do
  echo "== depth 3, beta $B"; date
  FROM=$G/prefix-main-d3-4000-from0.pkl uv run python experiments/search/two_nets.py $MAIN checkpoints/ntuple/blend-split64/b$B.npz two-three-blend-b$B 3 1000 2>/dev/null || exit 3
  uv run python experiments/blend/report.py
done
echo "== done"; date
