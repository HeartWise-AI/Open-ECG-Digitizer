#!/usr/bin/env bash
# Wait for a process to exit, then run a command. Prints sentinel lines with UTC times so a completion
# notification says what happened without opening a log.
#   wait_then.sh <PID> <LABEL> [--require FILE] -- <command...>
# --require FILE: run the command only if FILE exists once the process has exited (e.g. the output the
# first job should have produced). Otherwise print "<LABEL> SKIPPED" and exit 3.
set -u
[ $# -ge 4 ] || { echo "usage: wait_then.sh <PID> <LABEL> [--require FILE] -- <command...>" >&2; exit 2; }
pid=$1; label=$2; shift 2
req=""
if [ "$1" = "--require" ]; then req=$2; shift 2; fi
[ "$1" = "--" ] || { echo "expected -- before the command" >&2; exit 2; }
shift
case "$pid" in ''|*[!0-9]*) echo "PID must be a number (never a process name)" >&2; exit 2;; esac
while kill -0 "$pid" 2>/dev/null; do sleep 30; done
sleep 10   # let the first job release the GPU and flush its files
if [ -n "$req" ] && [ ! -e "$req" ]; then
  echo "$label SKIPPED: $req missing after process $pid exited $(date -u +%Y-%m-%dT%H:%M:%SZ)"; exit 3
fi
echo "$label START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
"$@"
code=$?
echo "$label EXIT $code $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit $code
