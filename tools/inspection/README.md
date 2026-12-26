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

See [PCB results](../../docs/evidence/pcb.md#pcb-examples) for the threshold comparison.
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

## Outlines and widths

[traces.json](traces.json) holds outlines and widths of traces in a part of `pcb_traces.png`, with how they were read and how far two
readings differ. The contour figure and its [table](../../docs/evidence/pcb.md#outlines-and-widths-of-traces) are scored against it.

- `outlines`: lines as lists of [x, y] points, and circles as centre, radius, and the start and sweep in degrees from image +x, clockwise on screen.
- `widths`: the left and right edge of a trace in one row, and the trace's angle in degrees. The width is square to the trace.

Read new labels before you draw a result of the library on that part, read them twice, and record the difference.

## Ordered boundary probes

```bash
cargo run --release -p vision-metrology --example contour_inspection
cargo test --release -p vision-metrology --test real_images
```

The runner accepts the same `--manifest`, `--images` and `--out` flags.
It writes `target/contours/report.json` and four overlays per image, named
by zero-based scene index and stage. Each overlay marks the **reference**
positions. Green means supported, pink means missing or an unexpected
edge in a labelled gap, and blue means a clear gap. In the graph and chains overlays,
amber marks support only from outside the best single edge or chain.

The [probe file](contours.json) defines approximate lines and circles read
from the unmarked photos. Each line includes both endpoints. Each circle
starts at image +x and runs clockwise once, without repeating its start.
Choose the sample count before looking at detector output. A probe marked
`empty` tests a space that should stay clear.

- `hits` records nearby evidence at each ordered position. The fitted stage
  samples the finite extent of every line and arc at most 0.5 px apart.
- `covered` counts positions with evidence. `longest_error` counts consecutive
  misses, or consecutive unexpected hits on an empty probe. A run can wrap
  across the start of a circle. Compare runs at the same sample spacing.
- `best_chain`, when present, lists the probe indices supported by the graph
  edge with the most distinct hits, or in `chains` by the one of `ContourGraph::chains`,
  whose joins are sampled too. A chain can leave and rejoin the probe.
  Inspect junctions and loop closure separately.
- `pipeline_ms` covers edge detection, graph construction, chains and segmentation.
  Decoding, scoring and rendering are excluded.

The [results](../../docs/evidence/pcb.md#pcb-examples) describe local support.
A nearby shadow can satisfy a probe. Neither proximity nor fragmentation
by itself determines whether the intended physical boundary was recovered.
