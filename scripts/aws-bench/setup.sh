#!/bin/bash
# One-time setup on the benchmark instance (Ubuntu 24.04 arm64, local NVMe).
# MODELS=qwen4 or MODELS=oss downloads one model; CUDA=1 builds with CUDA.
# Expects this repo at /nvme/ts first: git archive HEAD | ssh <host> "tar x -C /nvme/ts"
set -euxo pipefail
dev=$(lsblk -dno NAME,MODEL | awk '/Instance Storage/{print "/dev/"$1; exit}')
mountpoint -q /nvme || {
  for m in $(lsblk -no MOUNTPOINT "$dev"); do sudo umount "$m"; done
  sudo mkfs.ext4 -q -F "$dev"; sudo mkdir -p /nvme && sudo mount "$dev" /nvme && sudo chown ubuntu /nvme
}
cargo_extra=
if [ "${CUDA:-0}" = 1 ]; then
  export PATH="/usr/local/cuda/bin:$PATH"
  cargo_extra="--features cuda"
fi
sudo apt-get update -q && sudo DEBIAN_FRONTEND=noninteractive apt-get install -yq build-essential cmake git curl libssl-dev pkg-config
curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
cd /nvme
mkdir -p m/qwen4 m/oss
hf=https://huggingface.co/ggml-org
models=" ${MODELS:-qwen4 oss} "
case "$models" in *" qwen4 "*)
  for i in 1 2 3; do
    curl -sSL -o m/qwen4/Qwen4-35B-A3B-Q4_K_M-0000$i-of-00003.gguf \
      $hf/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-Q4_K_M-0000$i-of-00003.gguf &
  done ;;
esac
case "$models" in *" oss "*)
  curl -sSL -o m/oss/gpt-oss-20b-MXFP4.gguf $hf/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-MXFP4.gguf & ;;
esac
(cd ts && ~/.cargo/bin/cargo build --release -q $cargo_extra)
wait
ls -l m/*
