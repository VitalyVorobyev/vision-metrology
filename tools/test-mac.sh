#!/usr/bin/env bash
# The workspace tests on a Mac, in the test and the release profile. CI has no macOS job.
#
#     tools/test-mac.sh [cargo test arguments]     # for example -j 4
set -euo pipefail
cd "$(dirname "$0")/.."
[ "$(uname -s)" = Darwin ] || { echo "run this on a Mac" >&2; exit 1; }
git log -1 --format='testing %h %s'
[ -z "$(git status --porcelain)" ] || echo "warning: the working tree has uncommitted changes"
for profile in "" --release; do
  echo "== cargo test ${profile:-(test profile)}"
  cargo test --workspace --all-features ${profile:+"$profile"} "$@"
done
echo "macOS tests passed: $(git rev-parse HEAD)"
