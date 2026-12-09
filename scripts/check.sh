#!/usr/bin/env bash
# Format, lint and test the whole workspace. Fails on the first problem.
#
#   scripts/check.sh          with the default GPU backend (CUDA)
#   scripts/check.sh --cpu    without any GPU toolkit (CI): stable-diffusion.cpp
#                             is built CPU-only; nothing renders in the tests
set -euo pipefail
cd "$(dirname "$0")/.."
features=()
if [[ "${1:-}" == "--cpu" ]]; then
    features=(--no-default-features)
fi
cargo fmt --all -- --check
cargo clippy --workspace --all-targets "${features[@]}" -- -D warnings
cargo test --workspace "${features[@]}"
