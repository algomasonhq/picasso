#!/usr/bin/env bash
# Installs everything scripts/release-macos.sh needs (Xcode command line tools,
# Homebrew's cmake and ninja, Rust). Run once:  scripts/setup-macos.sh
set -euo pipefail
xcode-select -p >/dev/null 2>&1 || { xcode-select --install; echo "Finish the Xcode tools install, then run this again."; exit 0; }
command -v brew >/dev/null || /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
brew install cmake ninja python
command -v rustup >/dev/null || curl -sSf https://sh.rustup.rs | sh -s -- -y
echo "Done. Open a new terminal, then run scripts/release-macos.sh"
