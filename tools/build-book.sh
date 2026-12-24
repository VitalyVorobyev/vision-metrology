#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mdbook build book

mkdir -p book/book/assets
cp docs/assets/*.png docs/assets/*.svg book/book/assets/

python3 - <<'PY'
from pathlib import Path
import re
import sys

root = Path(".")
src = root / "book" / "src"
out = root / "book" / "book"

asset_re = re.compile(r"assets/([A-Za-z0-9_.-]+\.(?:png|svg))")
fig_re = re.compile(r"figures/([A-Za-z0-9_.-]+\.svg)")

errors = []
for md in sorted(src.rglob("*.md")):
    text = md.read_text(encoding="utf-8")
    for name in asset_re.findall(text):
        if not (root / "docs" / "assets" / name).is_file():
            errors.append(f"{md}: missing asset docs/assets/{name}")
    for name in fig_re.findall(text):
        if not (src / "figures" / name).is_file():
            errors.append(f"{md}: missing figure book/src/figures/{name}")

pages = {html: html.read_text(encoding="utf-8") for html in sorted(out.rglob("*.html"))}
ids = {html.resolve(): set(re.findall(r'id="([^"]+)"', text)) for html, text in pages.items()}
for html, text in pages.items():
    if "katex-error" in text:
        errors.append(f"{html}: contains katex-error")
    if html.parent.name != "guides":
        continue
    # The guides come from docs/: what they link to inside the book must be there.
    for path, anchor in re.findall(r'href="([a-z-]+\.html)?#([^"]+)"', text):
        page = (html.parent / path if path else html).resolve()
        if anchor not in ids.get(page, set()):
            errors.append(f"{html}: no {path}#{anchor}")
    for name in asset_re.findall(text):
        if not (out / "assets" / name).is_file():
            errors.append(f"{html}: missing asset {name}")

if errors:
    for err in errors:
        print(f"ERROR: {err}", file=sys.stderr)
    sys.exit(1)

print("book build verified: zero missing figures/assets and zero katex-error")
PY
