#!/usr/bin/env bash
# Builds the distributable C library: rgdb.dll (Windows x64, on the host) and librgdb.so for Linux
# x64 + arm64 (in Docker, zig-linked against glibc 2.34 = Amazon Linux 2023), then runs the C smoke
# test on Amazon Linux 2023 for both arches. Output: dist/<target>/, plus include/, Cargo.lock, BUILD.txt.
# Usage (Git Bash, Docker running): rgdb-capi/dist.sh [out-dir]
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:-rgdb-capi/dist}"; mkdir -p "$OUT"; OUT="$(cd "$OUT" && (pwd -W 2>/dev/null || pwd))"
RUST_IMAGE=rust:1.99
cargo build --release -p rgdb-capi
mkdir -p "$OUT/x86_64-pc-windows-msvc" "$OUT/include"
cp target/release/rgdb.dll "$OUT/x86_64-pc-windows-msvc/"
cp target/release/rgdb.dll.lib "$OUT/x86_64-pc-windows-msvc/rgdb.lib"
cp rgdb-capi/include/rgdb.h "$OUT/include/"
cp Cargo.lock "$OUT/"
MSYS_NO_PATHCONV=1 docker run --rm -v "$(pwd -W 2>/dev/null || pwd):/src:ro" -v "$OUT:/out" "$RUST_IMAGE" bash -c '
set -eu
apt-get update -qq && apt-get install -y -qq --no-install-recommends python3-pip >/dev/null
pip install -q --break-system-packages ziglang && cargo install -q --locked cargo-zigbuild
rustup target add x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu >/dev/null 2>&1
mkdir /b && cd /src && tar --exclude=./target --exclude=./.git --exclude=./rgdb-capi/dist -cf - . | tar -xf - -C /b && cd /b
cp /out/Cargo.lock Cargo.lock
for T in x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu; do
  cargo zigbuild -q --release --locked --target $T.2.34 -p rgdb-capi
  mkdir -p /out/$T && cp target/$T/release/librgdb.so /out/$T/
  python3 -m ziglang cc -target ${T%%-unknown-linux-gnu}-linux-gnu.2.34 -O2 -Irgdb-capi/include rgdb-capi/tests/smoke.c \
    -L/out/$T -lrgdb -Wl,-rpath,"\$ORIGIN" -o /tmp/smoke-$T && cp /tmp/smoke-$T /out/$T/smoke
done
rustc -V > /out/rustc-linux.txt'
for P in amd64:x86_64 arm64:aarch64; do
  MSYS_NO_PATHCONV=1 docker run --rm --platform "linux/${P%%:*}" -v "$OUT/${P##*:}-unknown-linux-gnu:/t:ro" \
    public.ecr.aws/amazonlinux/amazonlinux:2023 /t/smoke
  rm "$OUT/${P##*:}-unknown-linux-gnu/smoke"
done
{
  echo "rgdb C library, ABI $(grep -oE 'RGDB_ABI_VERSION [0-9]+' rgdb-capi/include/rgdb.h | cut -d' ' -f2)"
  echo "source: RGPdb $(git rev-parse HEAD)$(git diff --quiet HEAD -- rgdb rgdb-capi || echo ' (dirty)')"
  echo "rustc (windows): $(rustc -V)"
  echo "rustc (linux):   $(cat "$OUT/rustc-linux.txt")"
  echo "linux glibc floor: 2.34 (zig)"
  echo "sha256:"
  (cd "$OUT" && sha256sum include/rgdb.h */rgdb.dll */rgdb.lib */librgdb.so | sed 's/^/  /')
} > "$OUT/BUILD.txt"
rm "$OUT/rustc-linux.txt"
cat "$OUT/BUILD.txt"
