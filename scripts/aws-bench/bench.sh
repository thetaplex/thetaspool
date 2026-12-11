#!/bin/bash
# Runs ThetaSpool on both models on this machine as it is: no memory caps, all cores.
# Page cache dropped before each model.
# Run 1 cold, runs 2-3 restarts; each `--repeat 2`.
# MODELS=oss runs gpt-oss only.
# For the Qwen4-only cold/restart/warm benchmark, use qwen.sh instead.
# Resource use: vmstat every second per model (vmstat-*.txt), and
# per process peak RSS, CPU %, major faults and file-system reads (time).
set -uo pipefail
cd /nvme; out=results; mkdir -p $out
P="Explain in three sentences why solid state drives are faster than hard disk drives."
TS=/nvme/ts/target/release/thetaspool; T=$(nproc)
ram_gb=$(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo)
{ echo "nproc $T ram_gb $ram_gb"; lscpu | grep -E 'Model name|Flags' | cut -c1-200; uname -r; } > $out/machine.txt
TF='maxrss_kb %M cpu %P majflt %F fsin_512b %I wall_s %e'
mon() { pkill -x vmstat; [ -n "${1:-}" ] && { vmstat -n -t 1 > $out/vmstat-$1.txt & }; }
drop() { sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null; }
for name in qwen4 oss; do
  case " ${MODELS:-qwen4 oss} " in *" $name "*) ;; *) continue;; esac
  dir=m/$name
  # ThetaSpool: default expert budget, all cores
  drop; mon ts-$name
  for r in 1 2 3; do /usr/bin/time -f "$TF" $TS run $dir -p "$P" -n 128 --threads $T --repeat 2 2>&1 | grep -E 'backend|prefill|maxrss|rror|panic'; done > $out/ts-$name.txt 2>&1
  mon
done
grep -H -E 'prefill|maxrss' $out/*
