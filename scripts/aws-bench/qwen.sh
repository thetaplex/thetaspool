#!/bin/bash
# Qwen4-only benchmark of ThetaSpool on this machine (no memory caps, all cores).
# Covers cold start (page cache dropped), restart and warm runs.
# MODEL=m/<dir> picks the model (default m/qwen4).
# Resource use: vmstat every second per step (vmstat-*.txt), and per-process
# peak RSS, CPU %, major faults, file-system reads and wall time (*.time).
set -uo pipefail
cd /nvme; out=results; mkdir -p $out
P="Explain in three sentences why solid state drives are faster than hard disk drives."
TS=/nvme/ts/target/release/thetaspool; T=$(nproc)
ram_gb=$(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo)
{
  echo "nproc $T ram_gb $ram_gb"
  lscpu | grep -E 'Model name|Flags' | cut -c1-200
  uname -r
  df -h /nvme
  du -sh /nvme/${MODEL:-m/qwen4}
  free -g
  echo "ts_commit $(cat /nvme/ts/COMMIT 2>/dev/null)"
  command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
} > $out/machine.txt
TF='maxrss_kb %M cpu %P majflt %F fsin_512b %I wall_s %e'
mon() {
  pkill -x vmstat
  command -v nvidia-smi >/dev/null && pkill -x nvidia-smi
  [ -n "${1:-}" ] && {
    vmstat -n -t 1 > $out/vmstat-$1.txt &
    command -v nvidia-smi >/dev/null && { nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 1 > $out/gpu-$1.txt & }
  }
}
drop() { sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null; }

dir=${MODEL:-m/qwen4}

# ThetaSpool cold: page cache dropped, --repeat 2 (pass 1 cold, pass 2 warm in-process).
drop; mon ts-cold
/usr/bin/time -o $out/ts-cold.time -f "$TF" timeout 5400 \
  $TS run $dir -p "$P" -n 128 --threads $T --repeat 2 2>&1 \
  | grep -E 'backend|prefill|rror|panic' > $out/ts-cold.txt
# ThetaSpool restart: no drop, two more runs.
mon ts-restart
: > $out/ts-restart.txt
for r in 1 2; do
  /usr/bin/time -o $out/ts-restart$r.time -f "$TF" timeout 5400 \
    $TS run $dir -p "$P" -n 128 --threads $T --repeat 2 2>&1 \
    | grep -E 'backend|prefill|rror|panic' >> $out/ts-restart.txt
done
mon

touch /nvme/results/DONE
grep -H -E 'prefill|maxrss' $out/*
