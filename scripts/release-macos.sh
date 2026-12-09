#!/usr/bin/env bash
# Builds the macOS release (Apple Silicon, Metal): dist/Picasso-<version>-macos-arm64.dmg
# holding Picasso.app.
#
#   scripts/release-macos.sh                                   signed ad hoc (other Macs: System
#                                                              Settings → Privacy & Security →
#                                                              Open Anyway, the first time)
#   scripts/release-macos.sh --sign "Developer ID Application: NAME (TEAMID)" \
#                            --notarize PROFILE                for everyone: signed, notarized
#
# PROFILE is a notarytool keychain profile, made once with
#   xcrun notarytool store-credentials PROFILE --apple-id ... --team-id ...
# Needs: Xcode command line tools, Rust (rustup), CMake, Ninja, Python 3.
set -euo pipefail
cd "$(dirname "$0")/.."

identity=- profile=
while [ $# -gt 0 ]; do
    case $1 in
        --sign) identity=$2; shift 2 ;;
        --notarize) profile=$2; shift 2 ;;
        *) echo "unknown option $1" >&2; exit 1 ;;
    esac
done
[ "$(uname -m)" = arm64 ] || { echo "build on an Apple Silicon Mac" >&2; exit 1; }
for tool in cargo cmake ninja python3 xcrun; do
    command -v $tool >/dev/null || { echo "$tool not found" >&2; exit 1; }
done

# The oldest macOS the app supports (Info.plist), for Rust and the C++ code alike.
export MACOSX_DEPLOYMENT_TARGET=13.0
target=target/dist-metal
cargo build --release -p picasso --no-default-features --features metal --target-dir "$target"

version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
stage=dist/macos
app=$stage/Picasso.app
rm -rf "$stage"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
cp "$target/release/picasso" "$app/Contents/MacOS/"
cp packaging/macos/picasso.icns "$app/Contents/Resources/"
sed "s/VERSION/$version/" packaging/macos/Info.plist > "$app/Contents/Info.plist"
cp README.md LICENSE "$app/Contents/Resources/"
python3 -I scripts/notices.py metal "$app/Contents/Resources/THIRD-PARTY-NOTICES.txt"

sign=(codesign --force --timestamp --options runtime
      --entitlements packaging/macos/picasso.entitlements --sign "$identity")
[ "$identity" = - ] && sign=(codesign --force --sign -)
"${sign[@]}" "$app"
codesign --verify --strict "$app"

ln -s /Applications "$stage/Applications"
dmg=dist/Picasso-$version-macos-arm64.dmg
rm -f "$dmg"
hdiutil create -quiet -volname Picasso -srcfolder "$stage" -format UDZO "$dmg"
[ "$identity" = - ] || codesign --force --timestamp --sign "$identity" "$dmg"

if [ -n "$profile" ]; then
    xcrun notarytool submit "$dmg" --keychain-profile "$profile" --wait
    xcrun stapler staple "$dmg"
fi
echo "Built $dmg"
