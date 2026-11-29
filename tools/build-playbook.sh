#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

wasm-pack build playbook/wasm --target web --out-dir ../web/src/wasm-pkg --release

cd playbook/web
bun install --frozen-lockfile
bun run typecheck
bun run build
