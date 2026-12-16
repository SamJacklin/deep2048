#!/bin/bash
# Stream I: resume after the pause at 5.4M (16 Dec 14:38). Training picks up latest.npz (the rate follows the game
# count: 0.005 to 5.6M, then 0.00125 to 6.6M); the watcher handles the remaining ages (5.2M and earlier are done).
#   nohup bash experiments/stream-i-split1024/resume.sh > /dev/null 2>&1 &
set -u
cd "$(dirname "$0")/../.."
D=experiments/stream-i-split1024; L=$D/logs
bash $D/train.sh 6600000 >> $L/train.log 2>&1 &
TP=$!
bash $D/watch2.sh 5600000 6100000 6600000 > $L/watch3.log 2>&1 &
WP=$!
echo "$(date '+%F %T') resumed: train.sh pid $TP, watch2.sh pid $WP" | tee -a $L/resume.log
wait $TP; echo "$(date '+%F %T') train exit $?" >> $L/resume.log
wait $WP; echo "$(date '+%F %T') watch exit $?" >> $L/resume.log
