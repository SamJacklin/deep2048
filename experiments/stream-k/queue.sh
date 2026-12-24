#!/bin/zsh
# Stream K's runs in order, one at a time, each logged; a rerun picks up finished shards and finished runs.
#   experiments/stream-k/queue.sh history     the replays of history and the sham, then parity.py
#   experiments/stream-k/queue.sh primary     K1 against K0 on panels A and B, then the analysis (needs plan.json)
#   experiments/stream-k/queue.sh PANEL ARM STOP [run.py's options]     one run
set -e
cd "$(dirname "$0")/../.."
K=experiments/stream-k
mkdir -p $K/logs $K/data

run() {
    local name="$1-$2-$3"
    if [[ -f $K/data/$name.pkl ]]; then
        echo "$(date '+%H:%M') $name already done"
    else
        echo "$(date '+%H:%M') $name"
        caffeinate -is uv run python $K/run.py "$@" >> $K/logs/$name.log 2>&1
        tail -1 $K/logs/$name.log
    fi
}

case "$1" in
history)
    run A K0 to32
    run A K0 full
    run A K5 to32
    run A K0-sham to32
    run B K0 to32
    run B K0 full
    run B K0-sham to32
    caffeinate -is uv run python $K/parity.py 300 > $K/logs/parity.log 2>&1 || true
    grep -E "^(ok  |FAIL|     |\||all checks|[0-9]+ check)" $K/logs/parity.log
    grep -q "all checks pass" $K/logs/parity.log
    ;;
primary)
    [[ -f $K/plan.json ]] || { echo "freeze the plan first: uv run python $K/freeze.py"; exit 1; }
    run A K1 to32 --shadow
    run A K1 full --shadow
    run B K1 to32 --shadow
    run B K1 full --shadow
    for panel in A B; do
        uv run python $K/analyse.py $panel K1 2>&1 | grep -v -i "warning\|pedantic\|bug_report\|_dual(" | tee $K/logs/analysis-$panel-K1.log
    done
    ;;
*)
    run "$@"
    ;;
esac
echo "$(date '+%H:%M') $1 done"
