#!/bin/bash
# Time agent turns against `thetaspool serve` on this machine, plus a raw SSD
# streaming check (`bench-io`) and a default vs. `--direct-io` read-mode check.
#
# Environment settings (with defaults):
#   ROOT=/nvme
#   TS=$ROOT/ts/target/release/thetaspool
#   MODEL=$ROOT/m/qwen4
#   OUT=$ROOT/agent-results
#   PORT=8080
#   TASKS="docs code"
#   QUICK=1  only the cold start, no bench-io and no read-mode check (about 15 min less)
#
# Works on a Linux instance store provisioned with setup.sh (drops page cache,
# records GNU time metrics and vmstat) and on macOS for a local check (no cache
# drop, no GNU time, and no Linux vmstat there).
set -uo pipefail

ROOT=${ROOT:-/nvme}
TS=${TS:-$ROOT/ts/target/release/thetaspool}
MODEL=${MODEL:-$ROOT/m/qwen4}
OUT=${OUT:-$ROOT/agent-results}
PORT=${PORT:-8080}
TASKS=${TASKS:-"docs code"}
QUICK=${QUICK:-}
STARTS="cold restart"; [ -n "$QUICK" ] && STARTS=cold
SERVE_ARGS=${SERVE_ARGS:-}  # extra `serve` options, e.g. --direct-io

mkdir -p "$OUT"

if command -v nproc >/dev/null 2>&1; then
  cpus=$(nproc)
else
  cpus=$(sysctl -n hw.ncpu 2>/dev/null || echo unknown)
fi
if [ -r /proc/meminfo ]; then
  ram_gb=$(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo)
else
  ram_gb=$(sysctl -n hw.memsize 2>/dev/null | awk '{print int($1/1073741824)}' || echo unknown)
fi
{
  echo "nproc $cpus ram_gb $ram_gb"
  if command -v lscpu >/dev/null 2>&1; then
    lscpu | grep -E 'Model name|Flags' | cut -c1-200 || true
  else
    sysctl -n machdep.cpu.brand_string 2>/dev/null || true
  fi
  uname -a
  df -h "$MODEL"
  [ -f "$ROOT/ts/COMMIT" ] && echo "ts_commit $(cat "$ROOT/ts/COMMIT")"
} > "$OUT/machine.txt"

# Disk speed check.
[ -z "$QUICK" ] && "$TS" bench-io "$MODEL" --tokens 30 > "$OUT/bench-io.txt" 2>&1

drop() {
  if [ -e /proc/sys/vm/drop_caches ]; then
    sync
    echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
  else
    echo "drop: not supported here, skipping"
  fi
}

TF='maxrss_kb %M cpu %P majflt %F fsin_512b %I wall_s %e'
HAVE_GNU_TIME=0
/usr/bin/time -f "" true >/dev/null 2>&1 && HAVE_GNU_TIME=1
timed() {
  local f=$1; shift
  if [ "$HAVE_GNU_TIME" = 1 ]; then
    /usr/bin/time -o "$f" -f "$TF" "$@"
  else
    "$@"
  fi
}

HAVE_VMSTAT=0
vmstat -n -t 1 1 >/dev/null 2>&1 && HAVE_VMSTAT=1
vm() {
  if [ "$HAVE_VMSTAT" = 1 ]; then
    vmstat -n -t 1 </dev/null > "$1" 2>&1 &
    echo $!
  fi
}

srv=""
vmpid=""
cleanup() {
  [ -n "$vmpid" ] && kill "$vmpid" 2>/dev/null || true
  [ -n "$srv" ] && { kill -INT -- -"$srv" 2>/dev/null || kill -INT "$srv" 2>/dev/null || true; }
}
trap cleanup EXIT

stop_server() {
  local pid=$1
  kill -INT -- -"$pid" 2>/dev/null || kill -INT "$pid" 2>/dev/null || true
  local i=0
  while [ "$i" -lt 5 ]; do
    case "$(ps -o stat= -p "$pid" 2>/dev/null || true)" in
      ""|*Z*) break ;;
    esac
    sleep 1
    i=$((i + 1))
  done
  case "$(ps -o stat= -p "$pid" 2>/dev/null || true)" in
    ""|*Z*) ;;
    *)
      pkill -TERM -g "$pid" -x thetaspool 2>/dev/null || true
      sleep 1
      kill -TERM -- -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
      ;;
  esac
  wait "$pid" 2>/dev/null || true
}

for task in $TASKS; do
  for start in $STARTS; do
    echo "=== agent $task ($start) ==="
    if [ "$start" = cold ]; then
      drop
    fi
    vmpid=$(vm "$OUT/vmstat-$task-$start.txt")
    set -m
    timed "$OUT/serve-$task-$start.time" \
      env THETASPOOL_PROFILE=1 "$TS" serve "$MODEL" --port "$PORT" $SERVE_ARGS \
      </dev/null > "$OUT/serve-$task-$start.log" 2>&1 &
    srv=$!
    set +m

    ready=0
    waited=0
    while [ "$waited" -lt 600 ]; do
      if curl -sf "localhost:$PORT/health" >/dev/null; then
        ready=1
        break
      fi
      case "$(ps -o stat= -p "$srv" 2>/dev/null || true)" in
        ""|*Z*)
          echo "error: server exited early for $task-$start (see $OUT/serve-$task-$start.log)" >&2
          break
          ;;
      esac
      sleep 2
      waited=$((waited + 2))
    done

    if [ "$ready" -eq 1 ]; then
      python3 "$ROOT/ts/scripts/agent_bench.py" \
        --url "http://127.0.0.1:$PORT/v1" --task "$task" \
        > "$OUT/agent-$task-$start.txt" 2>&1
    elif [ "$waited" -ge 600 ]; then
      echo "error: server did not become healthy within 600s for $task-$start (see $OUT/serve-$task-$start.log)" >&2
    fi

    stop_server "$srv"
    srv=""
    if [ -n "$vmpid" ]; then
      kill "$vmpid" 2>/dev/null || true
      vmpid=""
    fi
  done
done

# Read-mode check: default (mapped reads) vs. --direct-io.
P="Explain in three sentences why solid state drives are faster than hard disk drives."
for io in $([ -z "$QUICK" ] && echo default direct); do
  echo "=== run ($io) ==="
  drop
  if [ "$io" = direct ]; then
    timed "$OUT/run-$io.time" "$TS" run "$MODEL" -p "$P" -n 128 --direct-io >/dev/null 2> "$OUT/run-$io.log"
  else
    timed "$OUT/run-$io.time" "$TS" run "$MODEL" -p "$P" -n 128 >/dev/null 2> "$OUT/run-$io.log"
  fi
done

echo "=== summary ==="
grep -H 'turns in' "$OUT"/agent-*.txt 2>/dev/null || true
grep -H 'prefill' "$OUT"/run-*.log 2>/dev/null || true
