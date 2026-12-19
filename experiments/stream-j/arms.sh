# Stream J's arms: the run's name and the settings each adds to the original Split512 recipe. Sourced by train.sh,
# evaluate.sh and smoke.sh. The control (R0, and F5 of the factorial) is Stream F's fresh control, not trained again.
# Cells are 4 * row + column; N9-A is 0-1-2-3-4-5-6-7-8, N9-B 0-1-2-3-4-5-6-7-9, N9-C 0-1-2-4-5-6-8-9-10.
NINE_A=0-1-2-3-4-5-6-7-8@64; NINE_B=0-1-2-3-4-5-6-7-9@64; NINE_C=0-1-2-4-5-6-8-9-10@64
[ -f experiments/stream-j/choices.sh ] && source experiments/stream-j/choices.sh
arm_run() {
  case $1 in
    control) echo stream-f-control-split512-seed42 ;;
    r1) echo stream-j-r1-two-nines-seed42 ;;
    r2) echo stream-j-r2-no-outer-eight-seed42 ;;
    r3) echo stream-j-r3-no-central-eight-seed42 ;;
    r4) echo stream-j-r4-no-eights-seed42 ;;
    r5) echo stream-j-r5-outer-eight-two-nines-seed42 ;;
    f1|f2|f3|f4|f6|f7|f8) echo stream-j-$1-$(slot_name $1)-seed42 ;;
    p1) echo stream-j-p1-two-eights-128-seed42 ;;
    p3) echo stream-j-p3-compact-a8-128-seed42 ;;
    p7) echo stream-j-p7-r5-two-eights-128-seed42 ;;
    p8) echo stream-j-p8-r5-three-eights-128-seed42 ;;
    smoke-*) echo stream-j-$1 ;;
    *) echo "unknown arm $1" >&2; return 1 ;;
  esac
}
# The factorial's slot: geometry A or B (choices.sh names their eight- and nine-cell shapes), 8 or 9 cells, to 64 or 128
slot_shape() {
  case $1 in
    f1) echo $A8@64 ;; f2) echo $B8@64 ;; f3) echo $A8@128 ;; f4) echo $B8@128 ;;
    f5) echo $A9@64 ;; f6) echo $B9@64 ;; f7) echo $A9@128 ;; f8) echo $B9@128 ;;
  esac
}
slot_name() {
  case $1 in
    f1) echo a8-64 ;; f2) echo b8-64 ;; f3) echo a8-128 ;; f4) echo b8-128 ;; f6) echo b9-64 ;; f7) echo a9-128 ;; f8) echo b9-128 ;;
  esac
}
arm_settings() {
  case ${1#smoke-} in
    control) echo "" ;;
    r1) echo "NTUPLE_SMALL_SHAPES=$BACKGROUND" ;;
    r2) echo "NTUPLE_SMALL_STRIPS=middle" ;;
    r3) echo "NTUPLE_SMALL_STRIPS=top" ;;
    r4) echo "NTUPLE_SMALL_STRIPS=none" ;;
    r5) echo "NTUPLE_SMALL_STRIPS=top NTUPLE_SMALL_SHAPES=$BACKGROUND" ;;
    f1|f2|f3|f4|f6|f7|f8) echo "NTUPLE_SMALL_SHAPES=$BACKGROUND,$(slot_shape ${1#smoke-})" ;;
    # J6: N9-C replaced by both factorial eights to 128; and the smaller one, N9-C removed and the central eight replaced by A8 to 128
    p1) echo "NTUPLE_SMALL_SHAPES=$BACKGROUND,$A8@128,$B8@128" ;;
    p3) echo "NTUPLE_SMALL_STRIPS=top NTUPLE_SMALL_SHAPES=$BACKGROUND,$A8@128" ;;
    # R5 plus both factorial eights to 128; and the same with a third eight to 128, chosen by p8_select.py before P8 trained
    p7) echo "NTUPLE_SMALL_STRIPS=top NTUPLE_SMALL_SHAPES=$BACKGROUND,$A8@128,$B8@128" ;;
    p8) echo "NTUPLE_SMALL_STRIPS=top NTUPLE_SMALL_SHAPES=$BACKGROUND,$A8@128,$B8@128,0-1-2-3-4-5-8-9@128" ;;
  esac
}
# The original run's settings, every one named (experiments/methods-8x6-scratch-stall-small-three-split512/manifest.json);
# preflight.py checks the trainer reads them as that manifest records them
RECIPE="NTUPLE_LEARNING_RATE=0.02 NTUPLE_BOARD_SIZE=4 NTUPLE_NUM_TILE_LEVELS=16 NTUPLE_SEED=42 NTUPLE_NETWORK=8x6 NTUPLE_OPTIMIZER=tc NTUPLE_TEMPORAL_COHERENCE=true
NTUPLE_TC_DECAY=1.0 NTUPLE_LAMBDA=0.0 NTUPLE_LATE_START_FRACTION=0.2 NTUPLE_LATE_START_TILE=8192 NTUPLE_LATE_START_POOL=10000
NTUPLE_AFTERSTATE_POOL_FRACTION=0.0 NTUPLE_DOWNGRADE_TILE=16384 NTUPLE_DOWNGRADE_REPEAT=false NTUPLE_DOWNGRADE_RULE=split512
NTUPLE_SMALL_TABLES=true NTUPLE_SMALL_OVERFLOW=0 NTUPLE_SMALL_OVERFLOW_RATE=1.0 NTUPLE_SMALL_LIMIT_TILE=128 NTUPLE_SMALL_CONTEXTS=1
NTUPLE_SMALL_NINTH=false NTUPLE_SMALL_SHAPES=$NINE_A,$NINE_B,$NINE_C NTUPLE_SCALE_FEATURE=false
NTUPLE_GOAL_VALUE=0.0 NTUPLE_GUIDE_DEPTH=0 NTUPLE_RANK_STEP=0.0 NTUPLE_EXPECTED_BACKUP_EMPTY=0 NTUPLE_THREADS=8 NTUPLE_THREADS_AFTER=10000
NTUPLE_LOG_EVERY=1000 NTUPLE_CHECKPOINT_EVERY=10000"
