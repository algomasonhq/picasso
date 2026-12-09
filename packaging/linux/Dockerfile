# Release builds for Linux: Ubuntu 22.04 (glibc 2.35), so the binary also runs
# on older distributions than the one it's developed on. Used by
# scripts/release-linux.sh.
# The oldest CUDA that knows RTX 50 cards (12.8): the build then runs on every
# driver from 570 on. A newer toolkit would need a newer driver (cuBLAS from
# CUDA 13.5 fails to start on a driver made for 13.3).
FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential curl ca-certificates git pkg-config ninja-build \
        libclang-dev clang python3-pip xz-utils \
    && pip3 install --no-cache-dir "cmake>=3.28,<4" \
    && rm -rf /var/lib/apt/lists/*

ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo PATH=/opt/cargo/bin:$PATH
COPY rust-toolchain.toml /tmp/rust-toolchain.toml
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none \
    && rustup toolchain install "$(sed -n 's/^channel = "\(.*\)"/\1/p' /tmp/rust-toolchain.toml)" \
        --profile minimal \
    && chmod -R a+rwX /opt/rustup /opt/cargo

ENV CUDACXX=/usr/local/cuda/bin/nvcc
WORKDIR /src
