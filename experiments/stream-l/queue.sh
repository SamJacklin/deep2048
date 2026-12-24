#!/bin/zsh
# Stream L's L3 steps in the order they were run, each resumable from its shards and skipped once done. From the repository root:
#     nohup experiments/stream-l/queue.sh > /dev/null 2>&1 &
K=experiments/stream-l
steps=(
  "natural.py development" "natural.py training" "natural.py held-out" "natural.py second"
  "evaluate.py parity"
  "evaluate.py screen P7 --finish split512 p7" "evaluate.py screen Split512 --finish split512"
  "train.py A --sizes 10000" "train.py B --sizes 10000" "train.py C --sizes 1024"
  "evaluate.py screen A-10000" "evaluate.py screen B-10000" "evaluate.py screen C-1024"
  "train.py B --sizes 50000 100000" "evaluate.py screen B-50000" "evaluate.py screen B-100000"
  "evaluate.py chain A-10000" "evaluate.py chain B-10000" "evaluate.py chain B-100000" "evaluate.py chain C-1024"
  "evaluate.py screen P7 --block second --finish split512 p7" "evaluate.py screen Split512 --block second --finish split512"
  "evaluate.py report"
)
for step in $steps; do
  name=${${step// /-}//.py/}
  [ -f $K/logs/done-$name ] && continue
  echo "$(date '+%H:%M') $step" >> $K/logs/queue.log
  caffeinate -is uv run python $K/${=step} 2>&1 | grep -v -i "warning\|pedantic\|bug_report" >> $K/logs/$name.log
  [ ${pipestatus[1]} -eq 0 ] || { echo "$(date '+%H:%M') FAILED $step" >> $K/logs/queue.log; exit 1; }
  tail -1 $K/logs/$name.log >> $K/logs/queue.log
  touch $K/logs/done-$name
done
echo "$(date '+%H:%M') queue done" >> $K/logs/queue.log
