# Offline instance benchmark

Run from the repository root with Git LFS fixtures available.

```bash
git lfs pull --include="docs/assets/sources/*.png"
shasum -a 256 -c docs/assets/sources.sha256
cargo run --release -p vision-metrology --example inspection
python3 tools/inspection/check.py target/inspection/report.json
cargo run --release -p vision-metrology --example inspection -- --score 0.70 --out target/strict
cargo run --release -p vision-metrology --example inspection -- --proposal 0.65 --score 0.70 --out target/split
```

Open the output directory's `report.json` and `scene-*.png`. Green marks a
matched detection, pink a missed label, orange an extra detection and blue
the taught target. Detection rows retain the target index, position, angle,
scale and score. Exclude the taught index from pose statistics. Errors use
Euclidean distance and signed angle differences wrapped to [−180°, 180°).
An unmatched detection on a negative frame is a false positive. A truncated
search discarded candidates and may miss instances. `search_ms` times one
search, including scratch growth, excluding teaching, decoding and scoring.
Use `cargo bench -p vision-metrology --bench real_pcb` for repeated timings.

## Development fixtures

The [source photographs](../../docs/assets/sources/) are pinned by checksum
in CI. The Pico labels approximate the hole centres read from the unmarked
photo, with linear drift along each row and nominal pad angles. The template
comes from the same board. The other photos contain no target pads. These
scenes test regressions on familiar data. They cannot establish production
recall or calibrated pose accuracy.

See [PCB results](../../docs/performance.md#pcb-examples) for the threshold comparison.
The gate checks counts and pose bounds at 0.65. Compare `strict` and `split` to isolate the effect of
proposal generation at a fixed final cutoff.

## Add a suite

Copy [scenes.json](scenes.json) and use `--manifest PATH --images DIR --out DIR`.
Use a separate manifest per taught model and split. Follow the
[dataset intake rules](../datasets/README.md#intake-checklist). Keep the
teaching part and its derivatives out of held-out scenes. Do not alias or
rename the teaching image within the suite.

- Image paths are relative to the images directory. Use PNG or BMP.
  `size` is [width, height]. The teaching ROI is [x, y, width, height].
- Label paths are relative to the manifest. Each file contains an array of
  [x, y, degrees] triples in pixel-centre coordinates, clockwise on screen.
  Label the model reference point. Use an explicit empty array for negatives.
- Set `taught` to the zero-based target index only on the teaching frame.
  One detection may match that target. Duplicates still count as extras.
- Freeze `radius_px` before scoring. Assignment maximizes the number of
  distinct pairs within this radius, visiting closer detections first.
  Angles measure pose error after pairing. For ambiguous overlaps the
  assignment need not minimize total distance.

The [recipe](../../crates/vision-metrology/examples/inspection/recipe.rs)
shares the gallery's three-level shape model, search settings and scoring.
The [gate](check.py) is specific to the three development fixtures. Define
separate expectations for other suites.
