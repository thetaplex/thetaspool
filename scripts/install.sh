#!/bin/sh
set -eu

if ! command -v curl >/dev/null 2>&1; then
  echo "error: curl is required" >&2
  exit 1
fi

os="$(uname -s)"
arch="$(uname -m)"

case "$os" in
  Darwin)
    case "$arch" in
      arm64|aarch64) target="aarch64-apple-darwin" ;;
      x86_64)
        echo "no build for Intel Macs; build from source" >&2
        exit 1
        ;;
      *)
        echo "unsupported macOS architecture: $arch" >&2
        exit 1
        ;;
    esac
    ;;
  Linux)
    case "$arch" in
      x86_64) target="x86_64-unknown-linux-gnu" ;;
      aarch64|arm64) target="aarch64-unknown-linux-gnu" ;;
      *)
        echo "unsupported Linux architecture: $arch" >&2
        exit 1
        ;;
    esac
    ;;
  *)
    echo "unsupported OS: $os" >&2
    exit 1
    ;;
esac

base_url="${THETASPOOL_DOWNLOAD_URL:-https://github.com/thetaplex/thetaspool/releases/latest/download}"
base_url="${base_url%/}"
archive="thetaspool-${target}.tar.gz"

tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT
trap 'rm -rf "$tmpdir"; exit 1' INT TERM

curl -fsSL "$base_url/$archive" -o "$tmpdir/$archive"
curl -fsSL "$base_url/SHA256SUMS" -o "$tmpdir/SHA256SUMS"

if command -v sha256sum >/dev/null 2>&1; then
  actual="$(sha256sum "$tmpdir/$archive" | awk '{ print $1 }')"
elif command -v shasum >/dev/null 2>&1; then
  actual="$(shasum -a 256 "$tmpdir/$archive" | awk '{ print $1 }')"
else
  echo "error: sha256sum or shasum is required" >&2
  exit 1
fi

expected="$(awk -v f="$archive" '{ sub(/\r$/, ""); if ($2 == f) { print $1; exit } }' "$tmpdir/SHA256SUMS")"
if [ -z "$expected" ] || [ "$actual" != "$expected" ]; then
  echo "checksum mismatch" >&2
  exit 1
fi

tar -xzf "$tmpdir/$archive" -C "$tmpdir"

install_dir="${THETASPOOL_INSTALL_DIR:-$HOME/.local/bin}"
install_dir="${install_dir%/}"
mkdir -p "$install_dir"
cp "$tmpdir/thetaspool" "$install_dir/thetaspool.tmp.$$"
chmod 755 "$install_dir/thetaspool.tmp.$$"
mv -f "$install_dir/thetaspool.tmp.$$" "$install_dir/thetaspool"

version="$("$install_dir/thetaspool" --version)"
echo "Installed $version to $install_dir/thetaspool"

case ":$PATH:" in
  *":$install_dir:"*) ;;
  *)
    echo "Add $install_dir to your PATH:"
    echo "  export PATH=\"$install_dir:\$PATH\""
    ;;
esac
