#!/bin/sh
# Build an UNSIGNED ABI package for the host Linux target.
#
#   tools/package/build_linux.sh OUT_DIR
#
# Builds abi, abi-mcp and abi-control-plane in release mode through
# ./tools/cargo.sh (locked), then writes into OUT_DIR:
#
#   abi-<version>-<rev>-<host-triple>/{bin/*,MANIFEST.json}
#   abi-<version>-<rev>-<host-triple>.tar.gz
#   abi-<version>-<rev>-<host-triple>.tar.gz.sha256
#
# Host only: refuses clearly on non-Linux. Any shipped libabi_*.so* beside the
# release binaries is copied into bin/ via tmp+rename (never rewritten in place).
# Signing stays external; this script does not claim a cross-compile or Q-level
# multi-distro matrix.
set -eu

die() {
  printf 'build_linux.sh: %s\n' "$*" >&2
  exit 1
}

if [ $# -ne 1 ] || [ -z "$1" ]; then
  printf 'usage: build_linux.sh OUT_DIR\n' >&2
  exit 2
fi
out_arg=$1

root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"

[ "$(uname -s)" = "Linux" ] || die "this package targets host Linux; refuse on $(uname -s)"

tracked_changes() {
  git status --porcelain --untracked-files=no
}
[ -z "$(tracked_changes)" ] || die "the tree has tracked changes; commit or stash them first"

TARGET=$("$(rustup which rustc)" -vV | sed -n 's/^host: //p')
[ -n "$TARGET" ] || die "could not read rustc host triple"
case $TARGET in
  *-unknown-linux-* | *-linux-gnu | *-linux-musl) ;;
  *) die "unexpected Linux rustc host '$TARGET'" ;;
esac

version=$(sed -n '/^\[workspace\.package\]/,/^\[/s/^version = "\([^"]*\)"$/\1/p' Cargo.toml | head -n 1)
[ -n "$version" ] || die "could not read [workspace.package] version from Cargo.toml"
revision=$(git rev-parse --short HEAD)
rustc_version=$("$(rustup which rustc)" --version)
id="abi-$version-$revision-$TARGET"

mkdir -p "$out_arg"
out=$(cd "$out_arg" && pwd)
stage="$out/$id"
for existing in "$stage" "$out/$id.tar.gz" "$out/$id.tar.gz.sha256"; do
  [ ! -e "$existing" ] || die "$existing already exists; choose another OUT_DIR"
done

./tools/cargo.sh build --locked --release -p abi-cli -p abi-mcp -p abi-control-plane

[ -z "$(tracked_changes)" ] || die "the build changed tracked files"
[ "$(git rev-parse --short HEAD)" = "$revision" ] || die "HEAD moved during the build"

case ${CARGO_TARGET_DIR:-} in
  '') release="$root/target/release" ;;
  /*) release="$CARGO_TARGET_DIR/release" ;;
  *) release="$root/$CARGO_TARGET_DIR/release" ;;
esac

copy() {
  cp "$1" "$2.tmp"
  mv -f "$2.tmp" "$2"
}

mkdir -p "$stage/bin"
for binary in abi abi-mcp abi-control-plane; do
  [ -x "$release/$binary" ] || die "missing release binary: $release/$binary"
  copy "$release/$binary" "$stage/bin/$binary"
done

# Ship any abi-owned shared objects that landed beside the release binaries.
# Default Linux builds usually have none (Metal/FM shims are macOS-only).
for so in "$release"/libabi_*.so "$release"/libabi_*.so.*; do
  [ -e "$so" ] || continue
  [ -f "$so" ] || die "not a regular shared library: $so"
  copy "$so" "$stage/bin/$(basename "$so")"
done

files=$(cd "$stage" && find . -type f ! -name MANIFEST.json | sed 's|^\./||' | LC_ALL=C sort)
count=$(printf '%s\n' "$files" | wc -l | tr -d ' ')
{
  printf '{\n'
  printf '  "name": "abi",\n'
  printf '  "version": "%s",\n' "$version"
  printf '  "revision": "%s",\n' "$revision"
  printf '  "target": "%s",\n' "$TARGET"
  printf '  "rustc": "%s",\n' "$rustc_version"
  printf '  "files": {\n'
  index=0
  for relpath in $files; do
    index=$((index + 1))
    digest=$(shasum -a 256 "$stage/$relpath" | cut -d ' ' -f 1)
    comma=","
    [ "$index" -lt "$count" ] || comma=""
    printf '    "%s": "%s"%s\n' "$relpath" "$digest" "$comma"
  done
  printf '  }\n'
  printf '}\n'
} >"$stage/MANIFEST.json.tmp"
mv -f "$stage/MANIFEST.json.tmp" "$stage/MANIFEST.json"

tar -czf "$out/$id.tar.gz.tmp" -C "$out" "$id"
mv -f "$out/$id.tar.gz.tmp" "$out/$id.tar.gz"
(cd "$out" && shasum -a 256 "$id.tar.gz" >"$id.tar.gz.sha256.tmp" && mv -f "$id.tar.gz.sha256.tmp" "$id.tar.gz.sha256")

printf 'built %s/%s.tar.gz (unsigned)\n' "$out" "$id"
