# Inspection reliability review

**Release recommendation.** Fix strict bounds, contour acceptance and match-limit
parity before recommending these paths for unattended inspection. Preserve the
current synthetic accuracy gates. The weakest evidence is for **choosing the
right feature** when several plausible edges or poses exist. A small residual
only measures agreement with the observations selected.

This is a risk-based review of the public measurement chain, examples, tests,
bindings and selected consumers. The [PCB measurements](../performance.md#pcb-examples)
are direct observations. The matrix distinguishes these checks from existing
evidence. The public dataset archives and splits were verified without rerunning
held-out experiments. No new private-data results are claimed.

## Corrections in priority order

### High — strict bounds are bypassed by paired measurements

In `measure/caliper.rs`, `measure` tests the return from `build_profile`.
`measure_pairs` discards it and passes `false` to `extract`. With a strip from
(−5, 24) to (58, 24) and reject mode, the same image gives an off-image
rejection and a plausible 21 px pair respectively. This can admit a measurement
that the caller explicitly disallowed.

Share the bounds check. Clear previous edges and pairs on rejection. Preserve the
slice API with an empty result and expose the reason through diagnostics. Exercise
valid → clipped → valid reuse, cross-strip clipping, both derivative modes and
fill mode. Remove the Python expected-failure marker when fixed.

### High — emitted lines violate segment configuration

In `contour/primitive.rs`, `try_whole_contour` fits a line to a short input
without checking deviation. Three points (0,0), (5,5), (10,0) give a line with
3.33 px maximum deviation for a 0.1 px limit and eight-point minimum.
`finalize_span` also falls back to a line without checking these limits.
The photo skips short **graph edges** before fitting, yet 459 of 1,378 lines
have non-wrapping ranges shorter than eight points. No line in that photograph
exceeded 0.75 px. The synthetic and photographic failures are distinct.

Enforce both constraints at emission, including wrapping ranges, and preserve
unfitted observations on the source graph. Check raw support, gaps, sharp corners,
reversed order and cyclic shifts of closed loops before changing merge policy.
Promote the ignored regression and replace the short-line ceiling with zero.
`smooth_sigma` currently selects an integer stride for turns. Either implement
the documented Gaussian on the corner path or deprecate the misleading field.
Keep raw samples for fitting.

### High — browser and desktop match limits diverge

In `vm-python/src/config/matching.rs`, the constructor's
`max_matches.or(d.max_matches)` collapses explicit `None` to one. Property
assignment preserves unlimited search. Lab's FastAPI find route forwards
`None` to the constructor. The Tauri command maps a missing value directly
to unlimited. This difference is established by code inspection and the
binding test. End-to-end Lab parity still needs a multi-instance fixture.

Distinguish omitted (one) from explicit null (unlimited) in the Python
constructor. Keep the Lab schema's nullable meaning on both paths. Test omitted,
null, one, several and zero in bindings, stubs, Lab contract fixtures and both
transports, including batch and scale search. Document the behavior change
for callers passing explicit `None`.

### Medium — search score and pose limits need separate treatment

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
| Calipers and models | Limited by paired bounds and placement-dependent spacing. Strip and phase suites provide analytic truth | Verify rejection parity and repeatability under clipping and obliquity |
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

See the [stage measurements](../performance.md#pcb-stage-timings). Prioritize
primitive segmentation. `merge_smooth_run` allocates gathered points and
re-fits every neighboring pair after one merge. Benchmark reusable point
storage and cached adjacent fits with deterministic tie order. Include long
noisy runs and short closed loops. Compare geometry, support and allocations
before accepting speedups.

Next measure `ShapeMatcher::run`'s per-call tiled-view collection and
`laser/scan.rs`'s column buffer against reusable scratch. The gallery excludes
file decoding, drawing and Python conversion. Measure those separately for a
specific application. Do not promise whole-frame throughput from a kernel time.

## Reproduction

Run from the root with LFS sources present and the current wheel installed.
The last two commands deliberately expose known failures.

```sh
cargo test --release -p vision-metrology --test real_images -- --nocapture
cargo test --release -p vision-metrology --test real_images search_sweep -- --ignored --nocapture
cargo bench -p vision-metrology --bench real_pcb -- --warm-up-time 1 --measurement-time 4 --sample-size 20 --noplot
cargo test --release -p vision-metrology --test real_images short_v -- --ignored
python -m pytest --runxfail crates/vm-python/tests/test_review_contracts.py
```
