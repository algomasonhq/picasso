#!/usr/bin/env python3
"""Writes THIRD-PARTY-NOTICES.txt for a release build: the license of every
Rust crate the binary is built from, and of the C/C++ code built in with it
(stable-diffusion.cpp, ggml and their third-party sources).

    scripts/notices.py BACKEND OUT        e.g. scripts/notices.py cuda dist/x/NOTICES.txt
"""

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SDCPP = ROOT / "crates/sdcpp-sys/stable-diffusion.cpp"
LICENSE_FILE = re.compile(r"^(licen[cs]e|copying|notice|copyright)", re.I)

MIT = """Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE."""


def crates(backend):
    """Every crate in the release binary (not dev-only), sorted by name."""
    host = next(line.split()[1] for line in subprocess.check_output(
        ["rustc", "-vV"], text=True, cwd=ROOT).splitlines() if line.startswith("host:"))
    meta = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--format-version", "1", "--locked", "--filter-platform", host,
         "--no-default-features", "--features", f"picasso/{backend}"],
        cwd=ROOT))
    packages = {p["id"]: p for p in meta["packages"]}
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    root = next(p["id"] for p in meta["packages"] if p["name"] == "picasso")
    seen, todo = set(), [root]
    while todo:
        node = nodes[todo.pop()]
        for dep in node["deps"]:
            kinds = {k["kind"] for k in dep["dep_kinds"]}
            if kinds - {"dev"} and dep["pkg"] not in seen:
                seen.add(dep["pkg"])
                todo.append(dep["pkg"])
    workspace = set(meta["workspace_members"])
    return sorted((packages[i] for i in seen if i not in workspace),
                  key=lambda p: (p["name"], p["version"]))


def read(path):
    """A text file as UTF-8 whatever the platform's default encoding."""
    return path.read_text(encoding="utf-8", errors="replace")


def license_texts(folder):
    files = sorted(f for f in folder.iterdir() if f.is_file() and LICENSE_FILE.match(f.name))
    return [(f.name, read(f).strip()) for f in files]


def between(path, start, end=None):
    text = read(path)
    begin = text.index(start)
    stop = text.index(end, begin) if end else len(text)
    return text[begin:stop].strip()


def native():
    """The C/C++ code built into the binary."""
    third = SDCPP / "thirdparty"
    return [
        ("stable-diffusion.cpp", read(SDCPP / "LICENSE").strip()),
        ("ggml", read(SDCPP / "ggml/LICENSE").strip()),
        ("darts-clone", read(third / "LICENSE.darts_clone.txt").strip()),
        ("Oniguruma", read(third / "oniguruma/COPYING").strip()),
        ("utf8proc", read(third / "utf8proc/LICENSE.md").strip()),
        ("CUTLASS", read(third / "cutlass/LICENSE.txt").strip()),
        ("nlohmann/json", "MIT License\n\nCopyright (c) 2013-2022 Niels Lohmann\n\n" + MIT),
        ("kuba--/zip", between(third / "zip.c", "/*", "*/").strip("/* \n")),
        ("stb", between(third / "stb_image.h", "This software is available under 2 licenses",
                        "*/")),
        ("miniz", between(third / "miniz.h", "/* miniz.c", "*/")),
        ("OpenH264 (Cisco's build, downloaded the first time a video is saved as MP4)",
         read(ROOT / "crates/service/src/generate/openh264-binary-license.txt").strip()),
    ]


def standard(p):
    """A crate's license from its standard text, for crates that ship none."""
    spdx = p.get("license") or ""
    authors = ", ".join(a.split("<")[0].strip() for a in p.get("authors", [])) \
        or f'the {p["name"]} authors'
    if "MIT" in spdx:
        return f"MIT License\n\nCopyright (c) {authors}\n\n{MIT}"
    if "Apache-2.0" in spdx:
        return read(ROOT / "LICENSE").strip()
    return f"Licensed under {spdx}; the package ships no license text."


def main():
    backend, out = sys.argv[1], Path(sys.argv[2])
    packages = crates(backend)
    # One copy of each license text, with every crate that uses it.
    by_text = {}
    for p in packages:
        texts = license_texts(Path(p["manifest_path"]).parent) or [("license", standard(p))]
        for _, text in texts:
            by_text.setdefault(text, []).append(f'{p["name"]} {p["version"]} ({p.get("license")})')
    parts = ["Picasso is built from the following third-party software. Their licenses",
             "follow, as each requires.", ""]
    for name, text in native():
        parts += ["=" * 78, name, "=" * 78, text, ""]
    for text, users in by_text.items():
        parts += ["=" * 78, *users, "=" * 78, text, ""]
    out.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"{out}: {len(native())} native libraries, {len(packages)} crates")


if __name__ == "__main__":
    main()
