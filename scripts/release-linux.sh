#!/usr/bin/env bash
# Builds the Linux release inside Ubuntu 22.04 (see packaging/linux/Dockerfile),
# so it runs on glibc 2.35 and newer. Same output as scripts/release.sh.
#
#   scripts/release-linux.sh          CUDA
set -euo pipefail
cd "$(dirname "$0")/.."
image=picasso-release-linux
docker build -t "$image" -f packaging/linux/Dockerfile .
# Cargo's caches and the build live under target/, owned by you.
docker run --rm -u "$(id -u):$(id -g)" -v "$PWD:/src" -e HOME=/tmp \
    -e CARGO_HOME=/src/target/container-cargo -e CARGO_TARGET_DIR=/src/target/container-cuda \
    "$image" scripts/release.sh "$@"
