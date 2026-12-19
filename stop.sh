#!/usr/bin/env bash
# Stop the server started by ./start.sh (SIGTERM, then SIGKILL after 60 s) and its memory guard.
set -uo pipefail
source "$(dirname "$0")/scripts/config.sh"
cd "$RECIPE"
scripts/memguard.sh stop "$RUN_DIR/memguard.pid"
PIDF="$RUN_DIR/loom-serve.pid"
[[ -f "$PIDF" ]] || { echo "not running"; exit 0; }
PID=$(cat "$PIDF")
if kill -0 "$PID" 2>/dev/null && grep -q loom-serve "/proc/$PID/cmdline" 2>/dev/null; then
  kill -TERM "$PID"
  for _ in $(seq 1 60); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
  kill -0 "$PID" 2>/dev/null && kill -KILL "$PID"
  echo "stopped pid $PID"
fi
rm -f "$PIDF"
