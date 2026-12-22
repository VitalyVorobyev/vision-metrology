#!/usr/bin/env bash
# Assert that the npm tarball built from the wasm-pack output holds the module,
# the JSON Schemas and the licences. Run after tools/bundle-npm.sh.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root/crates/vm-wasm/pkg"

listing="$(npm pack --dry-run --json | node -e '
const out = JSON.parse(require("fs").readFileSync(0, "utf8"));
for (const f of out[0].files) console.log(f.path);
')"
echo "$listing"

for required in \
  vm_wasm_bg.wasm vm_wasm.js vm_wasm.d.ts package.json README.md LICENSE-MIT LICENSE-APACHE \
  schemas/shape_match_config.json schemas/caliper_config.json \
  schemas/laser_stripe_config.json schemas/contour_primitives_config.json; do
  if ! grep -qx "$required" <<<"$listing"; then
    echo "error: npm tarball is missing $required" >&2
    exit 1
  fi
done
echo "npm tarball contains the expected files"
