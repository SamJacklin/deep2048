#!/bin/bash
# Stream J: run the training queue, one arm at a time. Each line of experiments/stream-j/queue.txt is `ARM STOP`
# (phase1.sh: train the arm to STOP games and evaluate its milestones) or `smoke ARM ...` (smoke.sh). The first line
# is taken when the one before has finished, so the file can be reordered or added to while the queue runs; an empty
# file ends it. From the repository root:    bash experiments/stream-j/queue.sh >> experiments/stream-j/logs/queue.log 2>&1
Q=experiments/stream-j/queue.txt
while pgrep -f "experiments/stream-j/phase1.sh" > /dev/null; do sleep 30; done
while [ -s $Q ]; do
  line=$(head -1 $Q); tail -n +2 $Q > $Q.tmp && mv $Q.tmp $Q
  set -- $line
  echo "== $(date '+%d %b %H:%M:%S') $line"
  if [ "$1" = smoke ]; then
    shift; bash experiments/stream-j/smoke.sh "$@" >> experiments/stream-j/logs/smoke.log 2>&1
  else
    OTHERS="r1 r5 f3 p1 p3" bash experiments/stream-j/phase1.sh $1 $2 || { echo "== $(date '+%d %b %H:%M:%S') $line failed: the queue stops"; exit 1; }
  fi
done
echo "== $(date '+%d %b %H:%M:%S') the queue is empty"
