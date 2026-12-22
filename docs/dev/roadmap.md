# Roadmap

The goal is a library that covers classical 2-D industrial inspection and laser 3-D
profiles, with the error of every operator measured. The scope is
[ADR-0016](adr/0016-scope-what-we-do-not-build.md). The work is grouped by
[release](#releases); what waits for a trigger is under [Conditional](#conditional). Who
does the work, and how it is merged, is in [the team](team.md). Debt that no release has
taken is in the [backlog](backlog.md), and the measurement chain is in
[system design](system-design.md).

## How the work is grounded

**Three tiers of evidence.** Every operator reports the tiers that apply to it.

| Tier | Data | Where it is reported | Rules |
|---|---|---|---|
| Synthetic | Generators with exact truth: the ribbon scenes, phase sweeps, the sequence benchmark ([#86]) | `tests/accuracy/*`, envelopes at about 1.5× the measured value; [`performance.md`](../performance.md) | In CI; deterministic (invariant 12) |
| Public real | DamSegment; planar-tracking and viewpoint benchmarks; real photographs reduced at known subpixel offsets | [`performance.md`](../performance.md), with the dataset, split and bootstrap intervals | Licence checked and recorded in the [dataset registry](../../tools/datasets/README.md); data never committed; settings frozen on dev before the test split runs |
| Private | Application sequences under opaque labels: development A–D and the early part of H; held out E, F and the late part of H; raw multi-strip G; calibrated scans P1–P4 | Aggregates only, under those labels | Adapters in the git-ignored `tools/private/` write the neutral `sequence.json`; held-out data runs once with frozen settings; `check-invariants.py` guards against leaks |

Public reports never depend on private data. A claim that only private data supports is
labelled as such. A quality gate counts only if a deliberately bad prediction fails it.

**An operator's lifecycle.**
1. An issue with the use case and a synthetic acceptance case.
2. A Python prototype in `tools/` when the algorithm is uncertain, with a decision gate.
3. An ADR.
4. Rust, Python parity (invariant 15), accuracy rows, a bench and a public report.
5. Evidence on real images, or adoption by a consumer whose own gate gets no worse. Until
   then, a new operator is marked experimental.

**What stays downstream:** acquisition, recipes, tolerances and defect decisions, tool and
dispenser models, view selection for a laid curve ([#75]), pairing with blank runs by
external stamps, reviewer interfaces and label stores. The lab may hold recipes and tolerances; the library
reports measured values and their residuals. Calibration solvers and target
detection belong in the calibration crates ([ADR-0003](adr/0003-metric-calibration-bridge.md)).

The motion models are not expanded further. Registration must not depend on the tracked
object: callers mask it out, and a test checks that an object moving relative to its
substrate is flagged, not absorbed as motion.

**What the evidence supports today.** *Validated* means covered within the named test
conditions. *Limited* means that a specific missing check matters to real use.

| Family | Assessment and basis | Missing acceptance case |
|---|---|---|
| Raster, sampling, pyramids | Validated for tested pixel centres, strides, borders and level mapping | Combine odd-size ROIs, extreme coordinates and mixed dtypes through the full chain |
| Filters and morphology | Validated against integer and floating references. Large-sigma Gaussian is approximate | Compare cascade error on measured edge positions near the crossover |
| 1-D and 2-D edges | Validated for synthetic phase, blur and noise sweeps. Precision depends on estimator | Measure repeated translated real edges with a calibrated stage |
| Calipers and models | Limited by placement-dependent spacing. Strip and phase suites provide analytic truth | Verify repeatability under clipping and obliquity |
| Shape matching and scale | Limited. Synthetic pose sweeps and the pad checks separate localization from recall | Independent labelled poses, occlusion and score inflation at reduced scale |
| Contour graph and primitives | Limited. Connectivity fixtures and synthetic fillets cannot certify topology on reflections | Label true junctions, breaks and loops separately from raw intensity edges |
| LSD | Limited. Synthetic edges across angle, blur and noise, plus hand-placed probes on one board photo | Endpoints and orientation on independent images, split and merge rates, false alarms on texture |
| Threshold, CCL, watershed, boundaries | Validated for tested synthetic shapes and boundary geometry. Gallery regions include connectors | Instance masks for touching parts, holes and uneven illumination |
| Line, circle, ellipse and pose fits | Validated on synthetic noise, contamination, partial arcs, eccentric ellipses and pose trials, at 5–3000 px and up to 8000 px from the origin | Compare with calibrated targets |
| Curves and offsets | Validated for tested analytic geometry and invalid spans. Folds remain in the output | Verify downstream rejection at self-crossings and ambiguous nearest points |
| Bead and single-edge tracking | Limited. Phase and rival tests, public crack results and prior-dependent capture range | Score wrong locks at fixed coverage with independently paired walls. Support alone cannot certify a lock |
| Correlation and registration | Translation limited by texture, mask support and band-pass covariance. Local similarity remains experimental | Calibrate false acceptance on new motion and illumination sequences |
| Warp, calibration, mosaic and rig pose | Validated for tested mapping, validity masks and synthetic geometry. Real stitching is illustrative | Measure independent physical distances across the seam with known plane height |
| Laser extraction and profile | Limited. Synthetic stripe, gap, axis and ray-plane checks. Gallery stripe is simulated | Real saturated and reflective scans with verified heights across pixel types |

---

## Coverage

*Missing* means absent from the library today, not planned elsewhere.

| Area | Have | Missing |
|---|---|---|
| Edges and contours | 1-D and 2-D edges, contour graph, line and arc segments, LSD | Topology measured on reflective parts |
| Location | Shape matching, scale, cross-correlation, registration | Parallel search |
| Dimensions | Calipers; line and circle objects; ellipse fit; bead and edge trackers | Ellipse, rectangle and slot objects; distance, angle, gap, parallelism and concentricity between features; propagated uncertainty |
| Regions | Otsu and adaptive thresholds, binary morphology, chamfer distance, labelling, shape features, boundaries, watershed | Hole filling, region set operations and selection, grey-value features, hysteresis and local-contrast thresholds, exact distance transform |
| Surface | Top-hat, black-hat, median, box mean (`u8`) | Local deviation, local mean beyond `u8`, shading correction, comparison with a reference, detection of thin lines such as scratches at a chosen scale |
| Preparation | Filters, warp, undistortion | Image arithmetic, lookup tables and histograms, colour input to planes, bicubic sampling, exposure and sharpness checks |
| Laser 3-D | Stripe centres, profile in millimetres | Step, gap, flush and angle on a profile; height map, plane fit, volume |

---

## Releases

Each release is proposed to the maintainer, who tags it.

### 0.4.4: correct at any input

The accuracy suites test friendly positions and sizes. An audit of the source found operators
that fail under a plain change of input. Each fix starts from a failing test.

- **Displacement.** A change of brightness moves the default Lucas–Kanade stage; a shift past
  the search range is returned as a measurement.
- **Matching.** A partly hidden part is located pixels off with a good score; the scale of a
  round part is wrong; one infinite pixel loses a part.
- **Curves and arcs.** The side of a curve is wrong near a corner; `MeasureArc` with a
  negative extent gives negative widths; curvature is halved at open ends; stiff smoothing
  pulls towards the prior; a short arc alone becomes a line; `smooth_polyline` shifts densely
  sampled curves; the covariance of `fit_similarity` is wrong far from the origin.
- **Laser and 1-D edges.** The column scan follows noise after a step; the median shifts the
  ends of a run; `SubpixRefine::Centroid` counts the opposite edge; a laser `sigma` of 0
  panics.
- **Distortion and rigs.** The inverse distortion does not converge for some wide lenses;
  points past the fold of the distortion land in the image; the rig importer accepts values it
  cannot represent; the rig smoother rejects good steps.
- **An invariance suite.** Every operator under shift, scale, transpose, intensity gain,
  strides, tiny images and non-finite input. It becomes a gate for new operators.

**Accept:** every fix has a test that fails without it; accuracy envelopes hold or tighten;
the invariance suite runs in CI.

### 0.5: one breaking release

All breaking changes land together, with a migration table and binding parity.

- **Decisions already made**, listed as such in the [backlog](backlog.md#measurement): the
  bead tracker's stopping rule and reported lock quality, σ from the real spacing, the tie
  rule of `EdgeSelect::Strongest`, the noise floor of `Edge1DDetector`, the laser's distance
  penalty as a fraction, and the visible side of `Map::projective`.
- **`Contrast::FractionOfRange` on real data** ([backlog](backlog.md#shape-matching)):
  recommend one value, or document the unit as uncalibrated.
- **API alignment** ([backlog](backlog.md#code-health)): one way to report each kind of
  failure, one label-map type, names that say what they hold, results that can gain a
  field, configs validated when they are set.
- **Bindings.** Release the GIL during a call; generate the config conversions ([#171]).
- **corrmatch 0.3**, which brings `u16`, `f32` and scale search to `corr`.
- **Gates.** `cargo-semver-checks`, a type check of the stubs, a weekly miri job over every
  `unsafe` block, and fuzzing of model loading and the calibration importers.

**Accept:** the migration table covers every compile error of a 0.4 caller; the new gates
are green; can-end reference numbers are re-baselined once, with the shift explained.

### 0.6: dimensional measurement, complete

- **Relations between features:** intersection, distance, angle, gap, slot width,
  parallelism, perpendicularity and concentricity, with the covariance of the fits
  propagated into each result.
- **Metrology objects** for ellipses, rectangles and slots, and a rectangle fit.
- **One guide and one example per language** that go from an image to a pass or fail in
  millimetres.
- **A real-image benchmark that needs no annotator.** High-resolution public photographs are
  reduced by area averaging at known subpixel offsets, so real texture comes with exact
  relative truth. It measures phase bias and repeatability, not absolute edge position.
- **Repeatability on can ends.** The same parts under three lights separate measurement
  error from the variation between parts. Private, aggregates only.
- **Scale diagnostics** ([#90]). A synthetic plane-height error is caught by the ratio of a
  path's length to an external path's, and not by agreement between views.
- **Contour topology.** Fragmentation falls on the
  [ordered probes](../../tools/inspection/README.md#ordered-boundary-probes) without
  bridging a labelled gap ([fragmented rims](../evidence/pcb.md#contour-continuity)).

**Accept:** accuracy rows for every relation and object, with the stated covariance checked
against the observed spread; both benchmarks reported in `docs/evidence/`.

### 0.7: regions and surface inspection

- **Preparation:** image arithmetic, lookup tables, histograms, shading correction, colour
  input to planes, bicubic sampling, exposure and sharpness checks.
- **Regions:** the missing operations of the [coverage table](#coverage), and binary
  morphology whose cost does not grow with the radius.
- **Surface:** local statistics, comparison with a reference learned from several good
  parts, and a line detector with a real scale space for scratches.

**Accept:** reference comparison is scored on can ends labelled normal and defective, split
by part before any setting is chosen, reporting misses and false alarms per part; a public
surface-defect dataset is registered and evaluated the same way.

### 0.8: laser 3-D profiles

- **Profile features:** step, gap, flush and angle on a profile in millimetres.
- **Height maps** assembled from profiles with given poses: plane fit, height relative to a
  plane, volume, with missing samples kept as missing.

**Accept:** accuracy rows on synthetic scenes with occlusion and saturation. The operators
stay experimental until scans with independently known heights confirm them.

### 0.9 to 1.0: hardening

- A `rayon` feature with results identical to the sequential ones. The matcher's top-level
  angle sweep is the natural fan-out, with a stable reduction order.
- A faster score loop, if profiling still points there.
- The lab as an inspection tool: saved recipes, tolerances, verdicts and CSV export, and a
  contract fixture for `mosaic` ([#170]).

**Accept:** 1.0 follows a full minor release cycle without a breaking change.

---

## Conditional

Each waits for its trigger. What stays outside the library is in
[ADR-0016](adr/0016-scope-what-we-do-not-build.md).

### Waiting for a consumer

- **Fusion of several observations of one curve** ([#73]). Accumulated evidence chooses the
  edges and each observation's own native edges place them. The contracts and the synthetic
  acceptance case are in the issue. The design adds three points: an edge weighs more when
  its support lies on the material side; the alignment of each observation is a nuisance
  parameter, reported for review; and a straightened view, stations by offset, is an output.
  The scenes come from
  [`tools/sequence_bench`](../../tools/sequence_bench/README.md) ([#86]), and the baseline is
  [masked continuous tracking](../bead.md#excluding-an-occluder) at matched coverage.
- **Measurement plan** ([#89]): a curve model compiled into native caliper poses.
- **Appearance-assisted localization** ([#92]), only if fusion leaves a measurable share of
  wrong locks.
- **Similarity registration** stays behind `corr-experimental`. Promotion needs closure no
  worse than translation's and a held-out run. The motion models are not extended.
- **Planar pose graph** ([#91]), only if chained poses drift and a consumer reports it.
- **Sparse point tracking** ([#158]), if masked translation on patches cannot serve a case.
- **Local 3-D curve and surface geometry** ([#159]), if a consumer needs local frames.

### Waiting for something outside the code

- **Instance selection on independent boards.** Needs labelled images of several boards,
  split by board. Until then no default of the search changes on the evidence of
  [one board](../evidence/pcb.md#pose-limits).
- **Physical accuracy.** Needs calibrated captures of a gauge at known offsets.
- **Two walls against human annotation** ([#85]). Optional: the stations are frozen and
  the [tools](../../tools/bead_eval/README.md#hand-annotated-cross-sections) are ready.
- **Laser-plane import** ([#157]), when calibration-rs publishes a laser-plane export.
- **A direct `calibration-rs` dependency**, when its solver chain reaches nalgebra 0.35. It
  replaces the `metric` mirror types ([ADR-0003](adr/0003-metric-calibration-bridge.md)).
- **A shared raster crate**, when a second crate of the family copies `ImageView`
  ([ADR-0004](adr/0004-core-raster-and-geometry.md)).

[#73]: https://github.com/VitalyVorobyev/vision-metrology/issues/73
[#75]: https://github.com/VitalyVorobyev/vision-metrology/issues/75
[#85]: https://github.com/VitalyVorobyev/vision-metrology/issues/85
[#86]: https://github.com/VitalyVorobyev/vision-metrology/issues/86
[#89]: https://github.com/VitalyVorobyev/vision-metrology/issues/89
[#90]: https://github.com/VitalyVorobyev/vision-metrology/issues/90
[#91]: https://github.com/VitalyVorobyev/vision-metrology/issues/91
[#92]: https://github.com/VitalyVorobyev/vision-metrology/issues/92
[#157]: https://github.com/VitalyVorobyev/vision-metrology/issues/157
[#158]: https://github.com/VitalyVorobyev/vision-metrology/issues/158
[#159]: https://github.com/VitalyVorobyev/vision-metrology/issues/159
[#170]: https://github.com/VitalyVorobyev/vision-metrology/issues/170
[#171]: https://github.com/VitalyVorobyev/vision-metrology/issues/171
