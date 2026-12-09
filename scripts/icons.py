#!/usr/bin/env python3
"""Renders the app icon for every platform from packaging/linux/picasso.svg.

    scripts/icons.py          needs `resvg` (cargo install resvg)

Writes crates/gui/assets/icon.png (the window icon), packaging/windows/picasso.ico
and packaging/macos/picasso.icns. Run it again whenever the SVG changes.
"""

import struct
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SVG = ROOT / "packaging/linux/picasso.svg"


def render(size, out, body=None):
    """The SVG as a `size` PNG; with `body`, drawn that big and centred."""
    if body is None:
        subprocess.run(["resvg", "-w", str(size), "-h", str(size), SVG, out], check=True)
        return out.read_bytes()
    # macOS draws the icon body at 824 of 1024 and leaves the rest clear.
    subprocess.run(["resvg", "-w", str(body), "-h", str(body), SVG, out], check=True)
    subprocess.run(["magick", out, "-background", "none", "-gravity", "center",
                    "-extent", f"{size}x{size}", f"PNG32:{out}"], check=True)
    return out.read_bytes()


def ico(images):
    """A Windows .ico holding PNG images: [(size, png bytes)]."""
    header = struct.pack("<HHH", 0, 1, len(images))
    offset = 6 + 16 * len(images)
    entries, data = b"", b""
    for size, png in images:
        side = 0 if size >= 256 else size
        entries += struct.pack("<BBBBHHII", side, side, 0, 0, 1, 32, len(png), offset + len(data))
        data += png
    return header + entries + data


def icns(images):
    """A macOS .icns from [(type, png bytes)]."""
    body = b"".join(kind + struct.pack(">I", 8 + len(png)) + png for kind, png in images)
    return b"icns" + struct.pack(">I", 8 + len(body)) + body


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        png = lambda size, body=None: render(size, tmp / f"{size}-{body}.png", body)
        (ROOT / "crates/gui/assets/icon.png").write_bytes(png(256))
        (ROOT / "packaging/windows/picasso.ico").write_bytes(
            ico([(s, png(s)) for s in (16, 24, 32, 48, 64, 128, 256)]))
        mac = lambda size: png(size, round(size * 824 / 1024 * 1024 / 928))
        (ROOT / "packaging/macos/picasso.icns").write_bytes(icns([
            (b"ic11", mac(32)), (b"ic12", mac(64)), (b"ic07", mac(128)), (b"ic13", mac(256)),
            (b"ic08", mac(256)), (b"ic14", mac(512)), (b"ic09", mac(512)), (b"ic10", mac(1024)),
        ]))
    print("icon.png, picasso.ico, picasso.icns written")


if __name__ == "__main__":
    main()
