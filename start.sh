#!/usr/bin/env bash
# Start the DeepSeek-V4.1-Flash-1214 Loom server. PREPARE=1 (default) runs scripts/prepare.sh first (quick when nothing
# changed). FOREGROUND=1 stays attached until the server exits (systemd). ./start.sh vision is not supported yet.
set -euo pipefail
source "$(dirname "$0")/scripts/config.sh"
cd "$RECIPE"
mkdir -p "$LOG_DIR" "$RUN_DIR"
PIDF="$RUN_DIR/loom-serve.pid"
if [[ -f "$PIDF" ]] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
  echo "already running (pid $(cat "$PIDF")); ./stop.sh first" >&2
  exit 1
fi
[[ "${PREPARE:-1}" == 1 ]] && scripts/prepare.sh
[[ -f "$BUILD_DIR/pkg/model.json" ]] || { echo "no package in $BUILD_DIR/pkg: run scripts/prepare.sh" >&2; exit 1; }

free=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
if (( free < MIN_FREE_GIB )); then
  echo "only $free GiB of memory available, $MIN_FREE_GIB wanted: close other programs first ($(grep Shmem: /proc/meminfo | tr -s ' ') is RAM-backed files)" >&2
  exit 1
fi

LOG="$LOG_DIR/serve.log"
echo "$(date '+%F %T') starting loom-serve on $HOST:$PORT" >> "$LOG"
"$LOOM_BIN/loom-serve" --device=amdgpu --listen="$HOST:$PORT" --memory_bytes="$MEMORY_BYTES" --weight_slab_bytes=64mib --workers="$WORKERS" \
  --model="$BUILD_DIR/pkg/model.json" >> "$LOG" 2>&1 &
PID=$!
echo "$PID" > "$PIDF"
[[ "$MEMGUARD" == 1 ]] && scripts/memguard.sh start "$PID" "$MEMGUARD_FLOOR_GIB" "$LOG_DIR/memguard.log" "$RUN_DIR/memguard.pid" \
  "$MEMGUARD_HOLD_S" "$MEMGUARD_HARD_GIB"

probe="127.0.0.1"; [[ "$HOST" != 0.0.0.0 ]] && probe="$HOST"
for (( i = 0; i < READY_WAIT; i += 2 )); do
  kill -0 "$PID" 2>/dev/null || { echo "loom-serve exited during startup; see $LOG" >&2; tail -20 "$LOG" >&2; exit 1; }
  curl -sf -m 2 "http://$probe:$PORT/v1/models" > /dev/null 2>&1 && break
  sleep 2
done
curl -sf -m 2 "http://$probe:$PORT/v1/models" > /dev/null || { echo "not ready after ${READY_WAIT}s; see $LOG" >&2; exit 1; }
echo "ready: http://$probe:$PORT/v1  model $SERVED_NAME  (pid $PID, log $LOG)"
if [[ "${FOREGROUND:-0}" == 1 ]]; then
  wait "$PID"
fi
