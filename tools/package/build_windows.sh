#!/bin/sh
# Build an UNSIGNED ABI package for Windows (cross or native).
#
#   tools/package/build_windows.sh OUT_DIR
#
# Default target: x86_64-pc-windows-gnu (override with ABI_WINDOWS_TARGET).
# Also documents x86_64-pc-windows-msvc for native MSVC hosts.
#
# This script does NOT install a Windows toolchain. When the selected target
# (or its linker) is missing it exits non-zero with a clear refuse message —
# that is not a qualification claim that Windows packaging already runs in CI.
#
# On success it writes into OUT_DIR:
#
#   abi-<version>-<rev>-<target>/{bin/*.exe,MANIFEST.json}
#   abi-<version>-<rev>-<target>.tar.gz
#   abi-<version>-<rev>-<target>.tar.gz.sha256
#
# Any shipped libabi_*.dll beside the release binaries is copied into bin/
# via tmp+rename. Signing stays external.
set -eu

# Preferred cross target from non-Windows hosts. Native MSVC Windows may set:
#   ABI_WINDOWS_TARGET=x86_64-pc-windows-msvc
TARGET=${ABI_WINDOWS_TARGET:-x86_64-pc-windows-gnu}

die() {
  printf 'build_windows.sh: %s\n' "$*" >&2
  exit 1
}

if [ $# -ne 1 ] || [ -z "$1" ]; then
  printf 'usage: build_windows.sh OUT_DIR\n' >&2
  printf '  default target: x86_64-pc-windows-gnu (set ABI_WINDOWS_TARGET for msvc)\n' >&2
  exit 2
fi
out_arg=$1

root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"

case $TARGET in
  x86_64-pc-windows-gnu | x86_64-pc-windows-msvc | aarch64-pc-windows-msvc) ;;
  *)
    die "unsupported Windows target '$TARGET' (use x86_64-pc-windows-gnu or x86_64-pc-windows-msvc)"
    ;;
esac

# Toolchain probes run before the dirty-tree gate so a missing cross target
# refuses honestly even when the working tree is mid-edit.
rustc_bin=$(rustup which rustc) || die "rustup rustc not found"
if ! rustup target list --installed | grep -qx "$TARGET"; then
  die "Rust target '$TARGET' is not installed (rustup target add $TARGET). Windows packaging refuses rather than claiming a cross build."
fi

case $TARGET in
  *-windows-gnu)
    if ! command -v x86_64-w64-mingw32-gcc >/dev/null 2>&1; then
      die "mingw-w64 linker x86_64-w64-mingw32-gcc not found; install it before cross-building $TARGET (refusing, not skipping quietly)"
    fi
    ;;
  *-windows-msvc)
    host=$("$rustc_bin" -vV | sed -n 's/^host: //p')
    case $host in
      *-windows-msvc) ;;
      *)
        die "target $TARGET needs a Windows MSVC host or an MSVC cross linker; host is '$host' (refusing)"
        ;;
    esac
    ;;
esac

tracked_changes() {
  git status --porcelain --untracked-files=no
}
[ -z "$(tracked_changes)" ] || die "the tree has tracked changes; commit or stash them first"

version=$(sed -n '/^\[workspace\.package\]/,/^\[/s/^version = "\([^"]*\)"$/\1/p' Cargo.toml | head -n 1)
[ -n "$version" ] || die "could not read [workspace.package] version from Cargo.toml"
revision=$(git rev-parse --short HEAD)
rustc_version=$("$rustc_bin" --version)
id="abi-$version-$revision-$TARGET"

mkdir -p "$out_arg"
out=$(cd "$out_arg" && pwd)
stage="$out/$id"
for existing in "$stage" "$out/$id.tar.gz" "$out/$id.tar.gz.sha256"; do
  [ ! -e "$existing" ] || die "$existing already exists; choose another OUT_DIR"
done

./tools/cargo.sh build --locked --release --target "$TARGET" -p abi-cli -p abi-mcp -p abi-control-plane

[ -z "$(tracked_changes)" ] || die "the build changed tracked files"
[ "$(git rev-parse --short HEAD)" = "$revision" ] || die "HEAD moved during the build"

case ${CARGO_TARGET_DIR:-} in
  '') release="$root/target/$TARGET/release" ;;
  /*) release="$CARGO_TARGET_DIR/$TARGET/release" ;;
  *) release="$root/$CARGO_TARGET_DIR/$TARGET/release" ;;
esac

copy() {
  cp "$1" "$2.tmp"
  mv -f "$2.tmp" "$2"
}

mkdir -p "$stage/bin"
for binary in abi abi-mcp abi-control-plane; do
  exe="$release/$binary.exe"
  [ -f "$exe" ] || die "missing release binary: $exe"
  copy "$exe" "$stage/bin/$binary.exe"
done

for dll in "$release"/libabi_*.dll "$release"/abi_*.dll; do
  [ -e "$dll" ] || continue
  [ -f "$dll" ] || die "not a regular DLL: $dll"
  copy "$dll" "$stage/bin/$(basename "$dll")"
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
