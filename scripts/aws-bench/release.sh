#!/bin/bash
# Release benchmark on one AWS machine. release-run.sh sends this as user data,
# after the self-shutdown timer and these settings:
#   BACKEND RUN_ID VERSION PREVIOUS LLAMA_RELEASE LLAMA_TAG REPO SHA BUCKET
# The method: docs/reference/benchmarks/release-benchmark.md
log=/var/log/release-bench.log
work=/nvme

# A hung upload must not keep the machine up, so each one has a time limit.
upload() {
  timeout -k 10 300 aws s3 cp --only-show-errors "$log" "$dest/log.txt" || true
  if [ -d "$work/out" ]; then
    timeout -k 10 300 aws s3 cp --only-show-errors --recursive "$work/out" "$dest/" || true
  fi
}
finish() {
  code=$?
  set +eu
  upload
  echo "$code" | timeout -k 10 60 aws s3 cp --only-show-errors - "$dest/status"
  shutdown -h now
}
# First, so that any failure from here on ends the machine at once.
trap finish EXIT

set -euxo pipefail
export HOME=/root
export PATH="$PATH:/snap/bin"
exec > >(tee -a "$log") 2>&1
dest="s3://$BUCKET/results/$RUN_ID/$BACKEND"

export DEBIAN_FRONTEND=noninteractive
command -v aws >/dev/null || snap install aws-cli --classic
# A new machine may still hold the package lock.
apt=(apt-get -o DPkg::Lock::Timeout=600)
"${apt[@]}" update -q
"${apt[@]}" install -yq git libgomp1
[ "$BACKEND" = vulkan ] && "${apt[@]}" install -yq libvulkan1

# Models go on the instance store. Deep Learning AMIs mount it already.
if mountpoint -q /opt/dlami/nvme; then
  work=/opt/dlami/nvme/bench
  mkdir -p "$work"
else
  dev=$(lsblk -dno NAME,MODEL | awk '/Instance Storage/{print "/dev/"$1; exit}')
  mkfs.ext4 -q -F "$dev"
  mkdir -p "$work"
  mount "$dev" "$work"
fi

# Keeps partial results when the shutdown timer ends the run.
while sleep 120; do upload; done &

# The script from the workflow's commit, the prompts from the benchmarked tag or commit.
git clone -q "https://github.com/$REPO" "$work/bench"
git -C "$work/bench" checkout -q "$SHA"
case "$VERSION" in
  main-*) # no release files: release_bench.py builds this commit
    ln -s bench "$work/tag"
    "${apt[@]}" install -yq build-essential
    curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal
    export PATH="$HOME/.cargo/bin:$PATH" ;;
  *) git clone -q --depth 1 --branch "v$VERSION" "https://github.com/$REPO" "$work/tag" ;;
esac
bench="$work/bench/scripts/release_bench.py"

python3 "$bench" fetch --backend "$BACKEND" --version "$VERSION" --previous "$PREVIOUS" \
  --llama-tag "$LLAMA_TAG" --dir "$work/bin"

python3 "$bench" models | while read -r name prefix gguf draft; do
  aws s3 cp --only-show-errors --recursive "s3://$BUCKET/$prefix/" "$work/models/$name/" \
    --exclude '*' --include "$gguf" --include "$draft"
done

# NVRTC, which ThetaSpool's CUDA backend loads at run time.
export LD_LIBRARY_PATH=/usr/local/cuda/lib:/usr/local/cuda/lib64
python3 "$bench" run --backend "$BACKEND" --version "$VERSION" --repo "$work/tag" \
  --new "$work/bin/new/thetaspool" --previous "$work/bin/previous/thetaspool" \
  --previous-version "$PREVIOUS" --llama "$(cat "$work/bin/llama-path")" \
  --llama-version "$LLAMA_RELEASE ($LLAMA_TAG)" --models "$work/models" --out "$work/out"
