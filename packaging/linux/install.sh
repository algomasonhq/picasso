#!/bin/sh
# Installs Picasso for the current user (no root needed):
#   ~/.local/bin/picasso, a menu entry and its icon.
#   ./install.sh            install or update
#   ./install.sh --remove   uninstall (your models, images and settings stay)
set -eu
here=$(cd "$(dirname "$0")" && pwd)
data=${XDG_DATA_HOME:-$HOME/.local/share}
bin=$HOME/.local/bin
apps=$data/applications
icons=$data/icons/hicolor/scalable/apps

if [ "${1:-}" = "--remove" ]; then
    rm -f "$bin/picasso" "$apps/picasso.desktop" "$icons/picasso.svg"
    echo "Picasso removed. Settings, models and images were left where they are."
    exit 0
fi

mkdir -p "$bin" "$apps" "$icons"
install -m 755 "$here/picasso" "$bin/picasso"
install -m 644 "$here/picasso.svg" "$icons/picasso.svg"
sed "s|^Exec=picasso|Exec=$bin/picasso|" "$here/picasso.desktop" > "$apps/picasso.desktop"
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database -q "$apps" || true

echo "Picasso installed: find it in your app menu, or run \`picasso\`."
case ":$PATH:" in
    *":$bin:"*) ;;
    *) echo "Note: $bin is not on your PATH; add it to run \`picasso\` from a terminal." ;;
esac
