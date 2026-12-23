#!/usr/bin/env bash
# Compare the public API of the published Rust crates with their last release on crates.io.
#
# `cargo semver-checks` reads which changes are allowed from the two versions: while
# Cargo.toml holds the released version, or a patch above it, a breaking change fails.
# A release with breaking changes is built up over many commits before its version number
# exists. Until then `CHANGELOG.md` says so, with a "### Migration" section under
# [Unreleased]: breaks are then listed and pass. The release moves that section under its
# version, and the check is strict again against the new release.
#
# `corr-experimental` is outside the compatibility promise and is not compared.
set -uo pipefail

cd "$(dirname "$0")/.."

cargo semver-checks check-release -p vm-primitives -p vision-metrology \
    --default-features --features serde
status=$?

# 100 is "the checks failed"; anything else non-zero means they did not run.
if [ "$status" -ne 100 ]; then
    exit "$status"
fi
if awk '/^## /{unreleased = ($2 == "[Unreleased]")}
        unreleased && /^### Migration/{found = 1}
        END{exit !found}' CHANGELOG.md; then
    echo "::warning::Breaking changes since the last release. CHANGELOG [Unreleased] has a" \
        "Migration section, so they pass: each one above needs a row there."
    exit 0
fi
exit "$status"
