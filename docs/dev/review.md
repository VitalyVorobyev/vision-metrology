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

Compare a lower proposal threshold with a fixed final acceptance threshold.
Measure recall, false alarms, pose and scale error, truncation and time together.
Use independent boards, blank scenes, glare, occlusions and lookalikes. Keep
the default unchanged until that comparison exists. A rotated, darkened copy
of the gallery image checks coordinate handling only.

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
  installed packages. The site generator and performance guide still maintain
  separate accuracy tables. Source both from one record to prevent drift.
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

Next measure `ShapeMatcher::run`'s per-call tiled-view collection and
`laser/scan.rs`'s column buffer against reusable scratch. The gallery excludes
file decoding, drawing and Python conversion. Measure those separately for a
specific application. Do not promise whole-frame throughput from a kernel time.

## Reproduction

Run from the root with LFS sources present and the current wheel installed.

```sh
cargo test --release -p vision-metrology --test real_images -- --nocapture
cargo test --release -p vision-metrology --test real_images search_sweep -- --ignored --nocapture
cargo bench -p vision-metrology --bench real_pcb -- --warm-up-time 1 --measurement-time 4 --sample-size 20 --noplot
python -m pytest crates/vm-python/tests/test_{review_contracts,contour_support,pair_bounds}.py
```
