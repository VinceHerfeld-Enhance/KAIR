#!/bin/bash
# Hang watchdog around a KAIR run.
# Usage: watch_run.sh <train.log> <stall seconds> -- <command ...>
# Runs <command> in its own process group. Only lines appended to <train.log> after this script starts count.
# Progress lines: "Number of train images", "iter: " (training / step-time lines), "Average PSNR" (validation).
# The watchdog arms at the first "Number of train images" line of this run; from then on, if no new progress
# line appears for <stall seconds>, it kills the whole process group, prints "WATCHDOG HANG <host>" and exits 124.
# Otherwise it exits with the command's own exit code. Poll period: $WATCHDOG_POLL seconds (default 60).
set -u
LOG=$1
STALL=$2
shift 2
[ "${1:-}" = "--" ] && shift
POLL=${WATCHDOG_POLL:-60}
H=$(hostname)
n0=0
[ -f "$LOG" ] && n0=$(wc -l < "$LOG")
setsid "$@" &
pid=$!
armed=0
seen=0
last=$(date +%s)
while kill -0 "$pid" 2>/dev/null; do
  sleep "$POLL"
  if [ -f "$LOG" ]; then
    new=$(tail -n +"$((n0 + 1))" "$LOG" | grep -cE 'Number of train images|iter: |Average PSNR')
    if [ "$new" -gt "$seen" ]; then
      seen=$new
      last=$(date +%s)
    fi
    [ "$armed" = 0 ] && tail -n +"$((n0 + 1))" "$LOG" | grep -q 'Number of train images' && armed=1
  fi
  if [ "$armed" = 1 ] && [ "$(($(date +%s) - last))" -ge "$STALL" ]; then
    echo "WATCHDOG HANG $H: no progress line in $LOG for ${STALL}s; killing process group $pid"
    kill -TERM -- "-$pid" 2>/dev/null
    for _ in $(seq 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -KILL -- "-$pid" 2>/dev/null
    wait "$pid" 2>/dev/null
    exit 124
  fi
done
wait "$pid"
exit $?
