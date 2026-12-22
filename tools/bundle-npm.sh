#!/usr/bin/env bash
# Turn the wasm-pack output into the npm package `@vitavision/vision-metrology`:
# set the name and the keywords, and add the README and the committed JSON Schemas.
#
# Run after `wasm-pack build crates/vm-wasm --target web --release`. Idempotent.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pkg="$root/crates/vm-wasm/pkg"

[ -f "$pkg/package.json" ] || { echo "error: $pkg/package.json missing; run wasm-pack first" >&2; exit 1; }
ls "$root"/schemas/*.json >/dev/null

mkdir -p "$pkg/schemas"
cp "$root"/schemas/*.json "$pkg/schemas/"
cp "$root/crates/vm-wasm/README.md" "$pkg/README.md"
cp "$root/LICENSE-MIT" "$root/LICENSE-APACHE" "$pkg/"

node -e '
const fs = require("fs");
const file = process.argv[1];
const pkg = JSON.parse(fs.readFileSync(file, "utf8"));
pkg.name = "@vitavision/vision-metrology";
pkg.keywords = [
  "computer-vision", "machine-vision", "metrology", "image-processing",
  "shape-matching", "edge-detection", "subpixel", "wasm",
];
// The form npm normalises to; trusted publishing compares it with the repository.
pkg.repository.url = `git+${pkg.repository.url.replace(/^git\+|\.git$/g, "")}.git`;
pkg.files = [...new Set([...(pkg.files ?? []), "schemas", "LICENSE-MIT", "LICENSE-APACHE"])];
fs.writeFileSync(file, JSON.stringify(pkg, null, 2) + "\n");
' "$pkg/package.json"
