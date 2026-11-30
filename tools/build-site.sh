#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

ARGS=(--out "${OUT_DIR:-target/site-check}")
if [[ -n "${BOOK_DIR:-}" ]]; then
  ARGS+=(--book-dir "$BOOK_DIR")
fi
if [[ -n "${API_DIR:-}" ]]; then
  ARGS+=(--api-dir "$API_DIR")
fi
if [[ -n "${PLAYBOOK_DIR:-}" ]]; then
  ARGS+=(--playbook-dir "$PLAYBOOK_DIR")
fi

python3 tools/build-site.py "${ARGS[@]}"
