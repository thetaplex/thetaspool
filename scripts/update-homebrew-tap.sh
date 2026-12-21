#!/bin/sh
# Opens a PR on thetaplex/homebrew-tap with the formula for this release and
# turns on auto-merge. The tap's own checks decide whether it merges.
#
# Usage: update-homebrew-tap.sh VERSION SHA256SUMS
# Env:   TAP_TOKEN (GitHub App installation token), APP_SLUG (app slug)
set -eu

version="$1"
sums="$2"
tap_repo="thetaplex/homebrew-tap"
here="$(cd "$(dirname "$0")" && pwd)"

if [ -z "${TAP_TOKEN:-}" ]; then
  echo "No Homebrew tap token (RELEASE_APP_ID or RELEASE_APP_PRIVATE_KEY not set); skipping"
  exit 0
fi

sha_for() {
  s="$(awk -v f="$1" '$2 == f { print $1 }' "$sums")"
  if [ -z "$s" ]; then
    echo "missing sha256 for $1 in $sums" >&2
    exit 1
  fi
  echo "$s"
}
sha_mac="$(sha_for thetaspool-aarch64-apple-darwin.tar.gz)"
sha_linux_x64="$(sha_for thetaspool-x86_64-unknown-linux-gnu.tar.gz)"
sha_linux_arm="$(sha_for thetaspool-aarch64-unknown-linux-gnu.tar.gz)"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
git clone -q "https://x-access-token:${TAP_TOKEN}@github.com/${tap_repo}.git" "$work/tap"
mkdir -p "$work/tap/Formula"
sed \
  -e "s|@VERSION@|${version}|g" \
  -e "s|@SHA_aarch64-apple-darwin@|${sha_mac}|g" \
  -e "s|@SHA_x86_64-unknown-linux-gnu@|${sha_linux_x64}|g" \
  -e "s|@SHA_aarch64-unknown-linux-gnu@|${sha_linux_arm}|g" \
  "$here/../packaging/homebrew/thetaspool.rb" > "$work/tap/Formula/thetaspool.rb"

cd "$work/tap"
git add Formula/thetaspool.rb
if git diff --cached --quiet; then
  echo "Formula on main is already thetaspool ${version}; nothing to do"
  exit 0
fi

export GH_TOKEN="$TAP_TOKEN"
bot="${APP_SLUG}[bot]"
bot_id="$(gh api "users/${APP_SLUG}%5Bbot%5D" --jq .id)"
branch="thetaspool-${version}"
git switch -q -c "$branch"
git -c user.name="$bot" -c user.email="${bot_id}+${bot}@users.noreply.github.com" \
  commit -q -m "thetaspool ${version}"
git push -q --force origin "$branch"

if [ -z "$(gh pr list -R "$tap_repo" --head "$branch" --state open --json number --jq '.[].number')" ]; then
  gh pr create -R "$tap_repo" --base main --head "$branch" \
    --title "thetaspool ${version}" \
    --body "Formula for thetaplex/thetaspool v${version}. Merges when the checks pass."
fi
gh pr merge -R "$tap_repo" "$branch" --auto --squash
