#!/bin/zsh
# The 8 December roadmap's A1 (experiments/search/targeted.py): each arm trains GAMES more games from where it stands
# (the finished split64 network at first), one arm at a time, and is then measured as the two-network player's second
# network: greedy on seeds 0-9,999 and depth 3 carried on from the saved prefixes of seeds 0-999.
#     GAMES=100000 ARMS="control ordinary large mixed" experiments/targeted/run.sh
cd "${0:A:h}/../.." || exit 1
G=experiments/paired-games/games
MAIN=checkpoints/ntuple/small-three-nolate/latest.npz
for ARM in ${=ARMS:-control ordinary large mixed}; do
  echo "== $ARM: ${GAMES:-100000} more games"; date
  mkdir -p experiments/targeted-$ARM
  uv run python experiments/search/targeted.py $ARM ${GAMES:-100000} >> experiments/targeted-$ARM/train.log 2>/dev/null || exit 3
  NEW=$(ls checkpoints/ntuple/targeted-$ARM/games_*.npz | sort -t_ -k2 -n | tail -1)
  TOTAL=${${NEW:t:r}#games_}
  M=$(uv run python -c "print(f'{$TOTAL / 1e6:g}M')")
  grep "games/s" experiments/targeted-$ARM/train.log | tail -1
  shasum -a 256 $NEW
  uv run python experiments/search/two_nets.py $MAIN $NEW two-three-targeted-$ARM-$M 1 10000 2>/dev/null || exit 3
  FROM=$G/prefix-main-d3-4000-from0.pkl uv run python experiments/search/two_nets.py $MAIN $NEW two-three-targeted-$ARM-$M 3 1000 2>/dev/null || exit 3
  uv run python experiments/search/targeted.py report $TOTAL
done
echo "== done"; date
