# Inspection reliability review

**Release recommendation.** Validate feature selection against independent
images before using the gallery settings for unattended inspection. Preserve the
current synthetic accuracy gates. The weakest evidence is for **choosing the
right feature** when several plausible edges or poses exist. A small residual
only measures agreement with the observations selected.

This is a risk-based review of the public measurement chain, examples, tests,
bindings and selected consumers. The [PCB measurements](../performance.md#pcb-examples)
are direct observations. The matrix distinguishes these checks from existing
evidence. The public dataset archives and splits were verified without rerunning
held-out experiments. No new private-data results are claimed.

Use the [inspection roadmap](roadmap.md#inspection-reliability) for work order,
dependencies and acceptance criteria. The [reproduction commands](#reproduction)
exercise these contracts without access to private images.

## Measurement contracts

- Paired and single-edge calipers share profile bounds checks. Strict rejection
  clears previous results. The reuse tests exercise clipped and valid strips,
  including continuous derivative support outside the image.
- Every emitted contour primitive must meet its support and deviation limits.
  Repeated closing points count once. Unsupported gaps remain visible in the
  source graph. The trace photo yields 919 lines and 826 arcs. Check coverage
  separately from counts. The corner detector uses a stride set by
  `smooth_sigma`. Fits use raw samples.
- Python shape search returns at most one match by default. Explicit `None`
  removes the limit. Lab defaults to unlimited for find, batch and rectify,
  and one for scale search. Explicit null removes the limit everywhere.
  Both Lab transports exercise the [multi-instance fixture](../../lab/contract/fixtures/match_limits.json).
  A finite limit must be positive.
- Model and search intervals intersect before pyramid construction. A gap
  means no matches and no truncation. One shared endpoint remains searchable.
  The bracket regression covers angle and scale gaps on either side, followed
  by a valid search with the same matcher. The PCB check requires zero
  allocations for an empty grid.

## Search score and pose limits

`matching/matcher.rs` tests the level-zero grid score before interpolation,
then tests the refined pose again before suppression. The four missing holes
have different causes. These are best detections per labelled location with
the 0.65 search, rounded to three decimals.

| Hole near (x,y) | Grid | Interpolation | Least squares |
|---|---:|---:|---:|
| (183,474) | .709 | .686 | .677 |
| (249,473) | .689 | .735 | .753 |
| (736,466) | .740 | .763 | .678 |
| (797,350) | .716 | .721 | .695 |

At 0.70 the second hole is absent even without refinement. The other three
fall below the final threshold. Turning off greedy pruning and raising the cap
from 128 to 4096 removes truncation but recovers none. Refinement optimizes
edge alignment, so a lower orientation score alone does not establish a worse
pose. The second hole's fitted scale reaches 1.0805 despite a (1,1) search grid.
Check pose limits before using the transform as a metric fixture.

A controlled example separates pose accuracy from constraint enforcement.
In `test_fixed_angle_grid_seeds_local_pose_refinement`, the bracket is rotated
by −4°, −2°, 0°, 2° and 4° with a grid fixed at 0° and unit scale. Grid-only
matches score above 0.9 even at ±4°. Least squares recovers all five angles
within 0.1° and maps the bracket centre within 0.1 px per axis. The result
can be accurate and outside the requested interval at the same time. A hard
clamp would change the pose, score and support that callers rely on.

The [fixed-cutoff comparison](../performance.md#pcb-examples) recovers the
second hole by searching at 0.65 and accepting at 0.70. This also lowers
the coarse thresholds, so it cannot isolate the effect of one pyramid level.
The release sweep checks that the two-threshold search agrees with filtering
the lower-threshold output for every refinement mode. Suppression visits
scores in descending order. The candidate cap still applies
before refinement. Keep defaults unchanged pending independent validation.

The [pose sweep](../performance.md#pose-limits) measures position, angle and
relative scale error alongside misses and out-of-range poses. Even grid-only
search can leave a nondegenerate interval during local descent. Keep the
best-fit pose available for measurement. Falling back to an earlier result
can make an out-of-tolerance part appear acceptable.

The pad evaluator maximizes the number of unique pairs within 5 px by
reassigning contested detections. It tries nearer candidates first, with
detector order breaking ties. It does not minimize total position error.
Duplicate detections count as extras. The labelled positions are approximate and the teaching
pad counts in the gallery. The offline inspection report excludes it. Rotation, brightness and masking checks exercise the
same underlying observations. The solder rim probes measure proximity only.
A line joining two disconnected edges can pass that check.

The straight run has no branch between x = 355 and 445. Its upper side
continues to (505, 213). Both via bores must contain a closed isolated
chain through all four quadrant probes. The solder rim around (295, 347)
is ambiguous and has no junction labels. In the synthetic control, cutting
one sample from a loop adds two ends. Joining parallel chains creates two
junctions. Both corruptions preserve every 2.5 px proximity probe.

## Evidence by family

Validated means covered within the named test conditions. Limited means a
specific missing check matters to real use. Experimental means unsuitable
for a default recommendation.

| Family | Assessment and basis | Missing acceptance case |
|---|---|---|
| Raster, sampling, pyramids | Validated for tested pixel centres, strides, borders and level mapping | Combine odd-size ROIs, extreme coordinates and mixed dtypes through the full chain |
| Filters and morphology | Validated against integer and floating references. Large-sigma Gaussian is approximate | Compare cascade error on measured edge positions near the crossover |
| 1-D and 2-D edges | Validated for synthetic phase, blur and noise sweeps. Precision depends on estimator | Measure repeated translated real edges with a calibrated stage |
| Calipers and models | Limited by placement-dependent spacing. Strip and phase suites provide analytic truth | Verify repeatability under clipping and obliquity |
| Shape matching and scale | Limited. Synthetic pose sweeps and the pad checks separate localization from recall | Independent labelled poses, occlusion and score inflation at reduced scale |
| Contour graph and primitives | Limited. Connectivity fixtures and synthetic fillets cannot certify topology on reflections | Label true junctions, breaks and loops separately from raw intensity edges |
| LSD | Insufficient real accuracy evidence. Synthetic steps and NFA checks plus a gallery smoke check | Label endpoints and orientation, measure split/merge rates and false alarms on texture |
| Threshold, CCL, watershed, boundaries | Validated for tested synthetic shapes and boundary geometry. Gallery regions include connectors | Instance masks for touching parts, holes and uneven illumination |
| Line, circle, ellipse and pose fits | Validated on synthetic noise, contamination and pose trials. Ellipse residuals use the Sampson approximation | Compare partial arcs and eccentric ellipses with geometric distance and calibrated targets |
| Curves and offsets | Validated for tested analytic geometry and invalid spans. Folds remain in the output | Verify downstream rejection at self-crossings and ambiguous nearest points |
| Bead and single-edge tracking | Limited. Phase and rival tests, public crack results and prior-dependent capture range | Score wrong locks at fixed coverage with independently paired walls. Support alone cannot certify a lock |
| Correlation and registration | Translation limited by texture, mask support and band-pass covariance. Local similarity remains experimental | Calibrate false acceptance on new motion and illumination sequences |
| Warp, calibration, mosaic and rig pose | Validated for tested mapping, validity masks and synthetic geometry. Real stitching is illustrative | Measure independent physical distances across the seam with known plane height |
| Laser extraction and profile | Limited. Synthetic stripe, gap, axis and ray-plane checks. Gallery stripe is simulated | Real saturated and reflective scans with verified heights across pixel types |

## API and maintenance decisions

- Keep reusable detectors and one-shot wrappers where the latter delegate.
  Distinguish borrowed scratch results from owned outputs. Keep manual Rust
  configuration available. One concrete simplification is a strip constructor
  taking endpoints and width with automatic sampling, matching Python.
- Keep polarity for physical contrast separate from edge ordering. Unify names
  only where semantics match. Document the distinct score domains before
  reconciling optional and mandatory correlation thresholds. Renames and
  changed defaults need migration examples and binding parity.
- Keep the matching width examples and Python API map checked against the
  installed packages. Edit the two summary tables in the performance guide
  and run `./tools/build-site.sh`. The site reads the same estimator labels,
  units, measured values and limits.
- The example runner shares photo loading and PCB operations with tests and
  benches. Move the other scenes to the same arrangement when adding labels.
  Keep rendering and timing outside the library. Replace the contour scene's
  positional tuple with named fields when adding more diagnostics.
- The 3 × 3 solve in `fit/circle.rs`, geometry in `contour/graph.rs`
  and repeated median helpers deserve equivalence checks before consolidation.
  Preserve precision, endpoint rules, tie order and allocation guarantees.
  Avoid merging distinct estimators solely because they contain similar loops.

## Performance decisions

See the [stage measurements](../performance.md#pcb-stage-timings). Primitive segmentation borrows
contiguous samples and caches adjacent fits. Keep the comparison with exhaustive
recomputation for tie order, wrapping spans and noisy runs.

The [allocation checks](../performance.md#reusing-search-and-stripe-buffers)
cover repeated calls, changes in pyramid depth and mixed pixel types.
`ShapeMatcher::run` swaps references to its candidate buffers so the top-level
capacity survives an odd number of descent steps. Each tiled borrow lasts
one step, except the last one used for refinement. Suppression compacts
sorted scratch before copying the accepted prefix. Its mask uses the base
image dimensions even when descent stops early.

The laser gather loop keeps native pixel widths. Select the buffer once per
image. Adding a sealed pixel type requires a corresponding entry in
`laser/extractor.rs` and a mixed-type reuse check. Retaining scratch trades
resident memory for fewer allocations. Measure both for large batches.

The gallery excludes
file decoding, drawing and Python conversion. Measure those separately for a
specific application. Do not promise whole-frame throughput from a kernel time.

## Reproduction

Run from the root. The [contribution guide](../../CONTRIBUTING.md#python-bindings)
covers wheel installation and the full gates. Use the standard debug and
release profiles for `caliper_bits`. Its macOS hashes depend on optimization.

```sh
git lfs pull --include="docs/assets/sources/*.png"
shasum -a 256 -c docs/assets/sources.sha256
cargo test --release -p vision-metrology --all-features --test real_images -- --include-ignored --nocapture
cargo test --release -p vision-metrology --test shape_matching
cargo test --release -p vision-metrology --all-features --test accuracy -- refinement_near_grid_limits oblique_bar_width --nocapture
cargo bench -p vision-metrology --bench real_pcb -- --warm-up-time 1 --measurement-time 4 --sample-size 20 --noplot
python -m pytest crates/vm-python/tests/test_{review_contracts,contour_support,pair_bounds,bindings}.py
```

- [The PCB module](../../crates/vision-metrology/examples/gen_showcase/pcb.rs)
  supplies the teaching region, settings and labels. Keep these shared by
  the gallery, [tests](../../crates/vision-metrology/tests/real_images.rs)
  and [benchmarks](../../crates/vision-metrology/benches/real_pcb.rs).
- `castellations` checks repeated output, recall, extras and negative images.
  `search_sweep` prints the four marginal scores, truncation and controlled
  perturbations. `trace_boundaries` prints coverage by stage and allocations.
  Diagnose the first stage that loses coverage before changing the next one.
- [Lab fixtures](../../lab/contract/README.md) cover browser and desktop
  requests. Run `bun install --frozen-lockfile` in `lab/frontend` before UI
  tests so the canvas uses the locked shared packages.
