# Stream F's four arms: the run's name and the settings each adds to the original Split512 recipe. Sourced by
# train.sh and smoke.sh.
arm_run() {
  case $1 in
    control) echo stream-f-control-split512-seed42 ;;
    partial) echo stream-f-partial-lap-2x6-seed42 ;;
    full)    echo stream-f-full-lap-seed42 ;;
    global)  echo stream-f-global-geometry-seed42 ;;
    *) echo "unknown arm $1" >&2; return 1 ;;
  esac
}
arm_settings() {
  case $1 in
    control) echo "" ;;
    partial) echo "NTUPLE_LAP_TILE=16384 NTUPLE_LAP_TABLES=1,5" ;;
    full)    echo "NTUPLE_LAP_TILE=16384" ;;
    global)  echo "NTUPLE_GLOBAL_FEATURES=true" ;;
  esac
}
# The original run's settings, every one named (experiments/methods-8x6-scratch-stall-small-three-split512/manifest.json);
# preflight.py checks the trainer reads them as that manifest records them
RECIPE="NTUPLE_LEARNING_RATE=0.02 NTUPLE_BOARD_SIZE=4 NTUPLE_NUM_TILE_LEVELS=16 NTUPLE_SEED=42 NTUPLE_NETWORK=8x6 NTUPLE_OPTIMIZER=tc NTUPLE_TEMPORAL_COHERENCE=true
NTUPLE_TC_DECAY=1.0 NTUPLE_LAMBDA=0.0 NTUPLE_LATE_START_FRACTION=0.2 NTUPLE_LATE_START_TILE=8192 NTUPLE_LATE_START_POOL=10000
NTUPLE_AFTERSTATE_POOL_FRACTION=0.0 NTUPLE_DOWNGRADE_TILE=16384 NTUPLE_DOWNGRADE_REPEAT=false NTUPLE_DOWNGRADE_RULE=split512
NTUPLE_SMALL_TABLES=true NTUPLE_SMALL_OVERFLOW=0 NTUPLE_SMALL_OVERFLOW_RATE=1.0 NTUPLE_SMALL_LIMIT_TILE=128 NTUPLE_SMALL_CONTEXTS=1
NTUPLE_SMALL_NINTH=false NTUPLE_SMALL_SHAPES=0-1-2-3-4-5-6-7-8@64,0-1-2-3-4-5-6-7-9@64,0-1-2-4-5-6-8-9-10@64 NTUPLE_SCALE_FEATURE=false
NTUPLE_GOAL_VALUE=0.0 NTUPLE_GUIDE_DEPTH=0 NTUPLE_RANK_STEP=0.0 NTUPLE_EXPECTED_BACKUP_EMPTY=0 NTUPLE_THREADS=8 NTUPLE_THREADS_AFTER=10000
NTUPLE_LOG_EVERY=1000 NTUPLE_CHECKPOINT_EVERY=10000"
