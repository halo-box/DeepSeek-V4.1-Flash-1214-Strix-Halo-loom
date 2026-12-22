#!/usr/bin/env bash
# Start the DeepSeek-V4.1-Flash-1214 Loom server. PREPARE=1 (default) runs scripts/prepare.sh first (quick when nothing
# changed). FOREGROUND=1 stays attached until the server exits (systemd).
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

meminfo="${MEMGUARD_MEMINFO:-/proc/meminfo}"
read -r free cma_total cma_free < <(awk '/^MemAvailable:/ {a = $2} /^CmaTotal:/ {t = $2} /^CmaFree:/ {f = $2} END {print int((a - f) / 1048576), t + 0, f + 0}' "$meminfo")
if (( cma_total == 0 && cma_free > 0 )); then   # kexec handover: how much it holds is not readable without root, file cache hides a part
  echo "the kernel keeps several GiB for kexec handover, which the GPU cannot use: boot with kho=off (README, Requirements)" >&2
  exit 1
fi
if (( free < MIN_FREE_GIB )); then
  echo "only $free GiB of memory usable, $MIN_FREE_GIB wanted: close other programs first ($(grep Shmem: /proc/meminfo | tr -s ' ') is RAM-backed files)" >&2
  exit 1
fi

LOG="$LOG_DIR/serve.log"
echo "$(date '+%F %T') starting loom-serve on $HOST:$PORT" >> "$LOG"
scope=()   # its own scope: systemd stops every program of a terminal's scope when the kernel kills one of them for memory
[[ "${FOREGROUND:-0}" != 1 ]] && systemctl --user show-environment > /dev/null 2>&1 && scope=(systemd-run --user --scope --quiet --collect)
"${scope[@]}" "$LOOM_BIN/loom-serve" --device=amdgpu --listen="$HOST:$PORT" --memory_bytes="$MEMORY_BYTES" --weight_slab_bytes=64mib --workers="$WORKERS" \
  --model="$BUILD_DIR/pkg/model.json" >> "$LOG" 2>&1 &
PID=$!
echo "$PID" > "$PIDF"
echo 1000 > "/proc/$PID/oom_score_adj" || true
[[ "$MEMGUARD" == 1 ]] && scripts/memguard.sh start "$PID" "$MEMGUARD_FLOOR_GIB" "$LOG_DIR/memguard.log" "$RUN_DIR/memguard.pid" \
  "$MEMGUARD_HOLD_S" "$MEMGUARD_HARD_GIB"

probe="127.0.0.1"; [[ "$HOST" != 0.0.0.0 ]] && probe="$HOST"
for (( i = 0; i < READY_WAIT; i += 2 )); do
  kill -0 "$PID" 2>/dev/null || { echo "loom-serve exited during startup; see $LOG" >&2; tail -20 "$LOG" >&2; exit 1; }
  curl -sf -m 2 "http://$probe:$PORT/v1/models" > /dev/null 2>&1 && break
  sleep 2
done
curl -sf -m 2 "http://$probe:$PORT/v1/models" > /dev/null || { echo "not ready after ${READY_WAIT}s; see $LOG" >&2; exit 1; }
if grep -q '"vision"' "$BUILD_DIR/pkg/model.json"; then   # room for the image tower comes from idle memory, never from the language model's weights
  curl -sf -m 10 "http://$probe:$PORT/v1/models/pin" -H 'Content-Type: application/json' -d "{\"model\":\"$SERVED_NAME\",\"component\":\"primary\"}" > /dev/null ||
    echo "could not pin the language model: an image request under memory pressure may unload it" >&2
fi
echo "ready: http://$probe:$PORT/v1  model $SERVED_NAME  (pid $PID, log $LOG)"
if [[ "${FOREGROUND:-0}" == 1 ]]; then
  trap 'kill -TERM "$PID" 2>/dev/null' TERM INT   # podman stop / Ctrl-C: let loom-serve shut down itself
  wait "$PID" || wait "$PID"
fi
