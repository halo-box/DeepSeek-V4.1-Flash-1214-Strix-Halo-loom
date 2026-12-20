#!/usr/bin/env bash
# Memory watchdog for the server process. The Strix Halo GPU shares system memory with the host: a process that takes all
# of it does not get a clean out-of-memory error, the machine stops answering. The guard kills the server (SIGKILL) when
# the usable memory stays under FLOOR GiB for HOLD seconds, or under HARD GiB in two samples in a row (0.25 s apart).
# A dip that recovers is logged, not acted on. Usable = MemAvailable - CmaFree: kernel and GPU allocations cannot use free CMA
# pages (kexec handover holds 8.7 GiB of them on Ubuntu 26.04), but MemAvailable counts them.
# Usage: memguard.sh start <pid> <floor GiB> <log> <guard pid file> [hold s [hard GiB]]
#        memguard.sh stop <guard pid file>
set -u
export LC_ALL=C   # awk and EPOCHREALTIME write a decimal point in every locale
stamp() { date '+%Y-%m-%d %H:%M:%S'; }
avail_kb() { awk '/^MemAvailable:/ {a = $2} /^CmaFree:/ {c = $2} END {print a - c}' "${MEMGUARD_MEMINFO:-/proc/meminfo}"; }

stop_guard() {
  local pf=$1 pid
  [[ -f "$pf" ]] || return 0
  pid=$(cat "$pf" 2>/dev/null)
  [[ "$pid" =~ ^[0-9]+$ ]] && grep -q memguard "/proc/$pid/cmdline" 2>/dev/null && kill "$pid" 2>/dev/null
  rm -f "$pf"
}

run_guard() {
  local target=$1 floor_kb hard_kb log=$3 pf=$4 hold_us since=0 low=0 hard_n=0 a now
  floor_kb=$(awk -v g="$2" 'BEGIN {printf "%d", g * 1048576}')
  hard_kb=$(awk -v g="${6:-1}" 'BEGIN {printf "%d", g * 1048576}')
  hold_us=$(awk -v h="${5:-4}" 'BEGIN {printf "%d", h * 1000000}')
  echo "$BASHPID" > "$pf"
  trap 'rm -f "$pf"; exit 0' TERM INT
  echo "$(stamp) memguard: watching pid $target, floor $2 GiB for ${5:-4} s, hard ${6:-1} GiB (usable $(( $(avail_kb) / 1048576 )) GiB)" >> "$log"
  while [[ -d /proc/$target ]]; do
    sleep 0.25
    a=$(avail_kb); now=${EPOCHREALTIME/[.,]/}
    if (( a >= floor_kb )); then
      (( since )) && echo "$(stamp) memguard: under the floor for $(( (now - since) / 1000 )) ms (lowest $(( low / 1024 )) MiB), recovered" >> "$log"
      since=0; hard_n=0; continue
    fi
    (( since )) || { since=$now; low=$a; }
    (( a < low )) && low=$a
    if (( a < hard_kb )); then (( ++hard_n )); else hard_n=0; fi
    (( hard_n < 2 && now - since < hold_us )) && continue
    kill -9 "$target" 2>/dev/null
    echo "$(stamp) memguard: KILLED pid $target, usable $(( a / 1024 )) MiB (lowest $(( low / 1024 )) MiB)" >> "$log"
    ps -eo rss,pid,comm --sort=-rss | head -6 >> "$log"
    break
  done
  rm -f "$pf"
}

case "${1:-}" in
  start) shift; stop_guard "$4"; run_guard "$@" < /dev/null > /dev/null 2>&1 & disown ;;
  stop) stop_guard "$2" ;;
  *) echo "usage: memguard.sh start <pid> <floor GiB> <log> <pid file> [hold s [hard GiB]] | stop <pid file>" >&2; exit 2 ;;
esac
