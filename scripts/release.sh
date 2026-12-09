#!/usr/bin/env bash
# Builds a release tarball for Linux: dist/picasso-VERSION-linux-ARCH-BACKEND.tar.xz
# holding the binary, the installer, the menu entry, the icon, the README, the LICENSE
# and the third-party notices.
#
#   scripts/release.sh            CUDA (the default backend)
#   scripts/release.sh vulkan     another GPU backend: cuda, rocm, vulkan, opencl
set -euo pipefail
cd "$(dirname "$0")/.."
backend=${1:-cuda}
version=$(cargo pkgid -p picasso | sed 's/.*@//')
arch=$(uname -m)
name=picasso-$version-linux-$arch-$backend

# Release builds run on every GeForce/RTX card since Turing (RTX 20 / GTX 16):
# real code for each generation, plus PTX so newer cards can compile it on first
# run. The datacenter-only A100 (sm_80) is left out: ~60 MB for no desktop.
# Their own target folder keeps day-to-day builds (Ada + Blackwell) fast.
if [ "$backend" = cuda ] && [ -z "${CUDAARCHS:-}" ]; then
    export CUDAARCHS="75-real;86-real;89-real;120-real;120-virtual"
fi
target=${CARGO_TARGET_DIR:-target/dist-$backend}
cargo build --release -p picasso --no-default-features --features "$backend" --target-dir "$target"

stage=dist/$name
rm -rf "$stage"
mkdir -p "$stage"
cp "$target/release/picasso" "$stage/"
strip "$stage/picasso" 2>/dev/null || true
cp packaging/linux/install.sh packaging/linux/picasso.desktop packaging/linux/picasso.svg "$stage/"
cp README.md LICENSE "$stage/"
python3 -I scripts/notices.py "$backend" "$stage/THIRD-PARTY-NOTICES.txt"
# xz: ~20% smaller than gzip for this binary, and every tar unpacks it.
XZ_OPT="-6 -T0" tar -C dist -cJf "dist/$name.tar.xz" "$name"
echo "dist/$name.tar.xz"
