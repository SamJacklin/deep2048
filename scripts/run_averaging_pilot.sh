#!/usr/bin/env bash
# The constant-rate snapshot-averaging pilot (two rates), then stage 8's closing test: a 500k-game TC continuation of
# the θ 0.1 TIDBD network from 1.55M games. Waits for stage 8's arms to finish first, since they hold the memory and
# the cores. Each step is skipped if its results exist, so rerunning carries on.
#
#   caffeinate -i bash scripts/run_averaging_pilot.sh       # about 4 hours on the M4 once it starts
set -euo pipefail
cd "$(dirname "$0")/.."
MAIN=${MAIN:-/Users/samjacklin/Documents/deep2048}
PY="$MAIN/.venv/bin/python"
export PYTHONPATH=$PWD PILOT_CHECKPOINTS="$MAIN/checkpoints/ntuple"
mkdir -p experiments/averaging-pilot
trap 'echo "[$(date -u +%FT%TZ)] exited with code $?"' EXIT
exec > >(tee -a experiments/averaging-pilot/run.log) 2>&1
echo "[$(date -u +%FT%TZ)] waiting for stage 8's arms (commit $(git rev-parse --short HEAD))"
while pgrep -f run_stage8_tidbd > /dev/null; do sleep 60; done

enough_disk() { [ "$(df -g . | awk 'NR == 2 { print $4 }')" -ge "$1" ] || { echo "less than $1 GB of disk free" >&2; exit 1; }; }

for rate in ${RATES-0.0016 0.0064}; do  # RATES= skips the arms: their unplayed evaluations are then left out of the report
    enough_disk 6
    echo "[$(date -u +%FT%TZ)] rate $rate"
    "$PY" -u scripts/averaging_pilot.py arm --rate "$rate"
done

CLOSING=checkpoints/ntuple/stage8-tidbd-to-tc
if [ ! -f "$CLOSING/games_2050000.npz" ]; then
    enough_disk 6
    echo "[$(date -u +%FT%TZ)] TC from the θ 0.1 TIDBD network"
    begin="$MAIN/checkpoints/ntuple/stage8-tidbd-repair/theta0.1/games_1550000.npz"
    [ -f "$CLOSING/latest.npz" ] && begin="$CLOSING/latest.npz"
    NTUPLE_NETWORK=8x6 NTUPLE_OPTIMIZER=tc NTUPLE_LEARNING_RATE=0.02 NTUPLE_THREADS=8 NTUPLE_DOWNGRADE_TILE=16384 NTUPLE_LATE_START_FRACTION=0.2 \
    NTUPLE_LATE_START_TILE=8192 NTUPLE_SEED=42 "$PY" -u scripts/train_ntuple.py --run stage8-tidbd-to-tc --resume "$begin" --games 2050000 --snapshot-at 2050000
    rm -f "$CLOSING/latest.npz"
fi
"$PY" -u scripts/averaging_pilot.py tidbd-tc "$CLOSING/games_2050000.npz"
"$PY" scripts/averaging_pilot.py report
echo "[$(date -u +%FT%TZ)] finished"
