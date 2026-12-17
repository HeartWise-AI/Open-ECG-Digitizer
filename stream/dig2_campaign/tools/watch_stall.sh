#!/usr/bin/env bash
# Watch a job for exit or stall. A running process is not always a progressing one.
#   watch_stall.sh <PID> <LOG> [STALL_MINUTES=30]
# Exits 0 with "EXITED" when the process ends, 1 with "STALL" when the log has not been written for
# STALL_MINUTES while the process is still alive. It never kills anything: deciding what to do is yours.
set -u
[ $# -ge 2 ] || { echo "usage: watch_stall.sh <PID> <LOG> [STALL_MINUTES]" >&2; exit 2; }
pid=$1; log=$2; limit=$(( ${3:-30} * 60 ))
case "$pid" in ''|*[!0-9]*) echo "PID must be a number (never a process name)" >&2; exit 2;; esac
while kill -0 "$pid" 2>/dev/null; do
  if [ -e "$log" ]; then
    age=$(( $(date +%s) - $(stat -c %Y "$log" 2>/dev/null || stat -f %m "$log") ))
    if [ "$age" -gt "$limit" ]; then
      echo "STALL process $pid alive, $log unchanged for $(( age / 60 )) min $(date -u +%Y-%m-%dT%H:%M:%SZ)"
      tail -n 3 "$log" | cut -c1-300
      exit 1
    fi
  fi
  sleep 60
done
echo "EXITED process $pid $(date -u +%Y-%m-%dT%H:%M:%SZ)"
[ -e "$log" ] && tail -n 5 "$log" | cut -c1-300
exit 0
