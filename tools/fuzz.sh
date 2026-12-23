#!/usr/bin/env bash
# Run every fuzz target for a short, fixed time, starting from the test fixtures.
#
#     tools/fuzz.sh [seconds per target]
#
# Needs a nightly toolchain and cargo-fuzz. A failing input is left in fuzz/artifacts/, and
# the other targets still run.
set -euo pipefail

cd "$(dirname "$0")/.."
seconds=${1:-60}
fixtures=crates/vision-metrology/tests/fixtures

# Named, because a prebuilt cargo-fuzz otherwise builds for the target it was built for,
# which on Linux is statically linked and has no sanitizer.
host=$(rustc +nightly -vV | sed -n 's/^host: //p')

status=0
# target:seed
for pair in shape_model:shape_model_v5.json reference_model:reference_model_v1.bin \
    rig_extrinsics:rig_extrinsics.json table_calibration:table_calibration.json; do
    target=${pair%:*}
    mkdir -p "fuzz/corpus/$target"
    cp "$fixtures/${pair#*:}" "fuzz/corpus/$target/seed"
    cargo +nightly fuzz run --fuzz-dir fuzz --target "$host" "$target" "fuzz/corpus/$target" -- \
        -max_total_time="$seconds" -rss_limit_mb=2048 -timeout=10 || status=1
done
exit "$status"
