#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mdbook build book

mkdir -p book/book/assets
if compgen -G "docs/assets/*.png" > /dev/null; then
  cp docs/assets/*.png book/book/assets/
fi

python3 - <<'PY'
from pathlib import Path
import re
import sys

root = Path(".")
src = root / "book" / "src"
out = root / "book" / "book"

asset_re = re.compile(r"assets/([A-Za-z0-9_.-]+\.png)")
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

for html in sorted(out.rglob("*.html")):
    if "katex-error" in html.read_text(encoding="utf-8"):
        errors.append(f"{html}: contains katex-error")

if errors:
    for err in errors:
        print(f"ERROR: {err}", file=sys.stderr)
    sys.exit(1)

print("book build verified: zero missing figures/assets and zero katex-error")
PY
