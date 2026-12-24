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
4. Rust, Python parity (invariant 15), accuracy and invariance rows, a bench and a public
   report.
5. Evidence on real images, or adoption by a consumer whose own gate gets no worse. Until
   then, a new operator is marked experimental.

**What stays downstream:** acquisition, recipes, the limits of a part and what a verdict means
for it, tool and dispenser models, view selection for a laid curve ([#75]), pairing with blank
runs by external stamps, reviewer interfaces and label stores. The lab may hold recipes and
tolerances; the library reports measured values, their residuals and their σ, and compares one
value with given limits. Calibration solvers and target detection belong in the calibration crates ([ADR-0003](adr/0003-metric-calibration-bridge.md)).

The motion models are not expanded further. Registration must not depend on the tracked
object: callers mask it out, and a test checks that an object moving relative to its
substrate is flagged, not absorbed as motion.

**What the evidence supports today.** *Validated* means covered within the named test
conditions. *Limited* means that a specific missing check matters to real use.

| Family | Assessment and basis | Missing acceptance case |
|---|---|---|
| Raster, sampling, pyramids, preparation | Validated for tested pixel centres, strides, borders and level mapping. Shading correction and sharpness on synthetic images only | Combine odd-size ROIs, extreme coordinates and mixed dtypes through the full chain |
| Filters and morphology | Validated against integer and floating references. Large-sigma Gaussian is approximate | Compare cascade error on measured edge positions near the crossover |
| 1-D and 2-D edges | Validated for synthetic phase, blur and noise sweeps, and calipers for the phase on reduced photographs. Precision depends on estimator | Absolute position on real edges, with a calibrated stage |
| Calipers and models | Limited by placement-dependent spacing. Strip and phase suites provide analytic truth | Verify repeatability under clipping and obliquity |
| Shape matching and scale | Limited. Synthetic pose sweeps and the pad checks separate localization from recall. Models of few points match wrongly on reduced photographs | Independent labelled poses, occlusion and score inflation at reduced scale |
| Contour graph and primitives | Limited. Connectivity fixtures and synthetic fillets cannot certify topology on reflections | Label true junctions, breaks and loops separately from raw intensity edges |
| LSD | Limited. Synthetic edges across angle, blur and noise, plus hand-placed probes on one board photo | Endpoints and orientation on independent images, split and merge rates, false alarms on texture |
| Thresholds, masks, CCL, watershed, boundaries, grey features | Validated against their definitions on synthetic masks and images, and for boundary geometry. Gallery regions include connectors | Instance masks for touching parts, holes and uneven illumination |
| Comparison with a learned reference | Limited. Known defects on drawn parts, and held-out good and defective parts of two private products | Defects marked by place, and good and defective parts recorded in one session |
| Line, circle, ellipse and pose fits | Validated on synthetic noise, contamination, partial arcs, eccentric ellipses and pose trials, at 5–3000 px and up to 8000 px from the origin | Compare with calibrated targets |
| Dimensions and their σ | Validated on synthetic points and images: propagation against 3000 repeated fits. Limited to independent random errors: on [real parts](../evidence/repeatability.md) σ is 0.35 to 1.7 times the error | A part of certified size, to compare the stated σ with the real error |
| Curves and offsets | Validated for tested analytic geometry and invalid spans. Folds remain in the output | Verify downstream rejection at self-crossings and ambiguous nearest points |
| Bead and single-edge tracking | Limited. Phase and rival tests, public crack results and prior-dependent capture range | Score wrong locks at fixed coverage with independently paired walls. Support alone cannot certify a lock |
| Correlation and registration | Template search validated on synthetic texture, and for its precision on reduced photographs. It loses copies where the scene repeats the template. Translation limited by texture, mask support and band-pass covariance. Local similarity remains experimental | Calibrate false acceptance on new motion and illumination sequences |
| Warp, calibration, mosaic and rig pose | Validated for tested mapping, validity masks and synthetic geometry. Real stitching is illustrative | Measure independent physical distances across the seam with known plane height |
| Laser extraction and profile | Limited. Synthetic stripe, gap, axis and ray-plane checks. Gallery stripe is simulated | Real saturated and reflective scans with verified heights across pixel types |
| Profile features and height maps | Limited, experimental. Rendered scans with noise, speckle, saturation, shadows and reflections: the stated σ holds, and points that are wrong together do not show | Scans of parts with known heights |

---

## Coverage

*Missing* means absent from the library today, not planned elsewhere.

| Area | Have | Missing |
|---|---|---|
| Edges and contours | 1-D and 2-D edges, contour graph, line and arc segments, LSD | Topology measured on reflective parts |
| Location | Shape matching, scale, cross-correlation, registration | Parallel search |
| Dimensions | Calipers; line, circle, ellipse, rectangle and slot objects; fits with a covariance; distance, angle, gap, orientation and concentricity between them, and a tolerance check; bead and edge trackers | Errors that dimensions from one edge have in common; bias in the stated uncertainty |
| Regions | Otsu, adaptive (`u8`), band, hysteresis and local-contrast thresholds, binary morphology, distance transforms, mask operations and hole filling, labelling and selection, shape and grey-value features, inscribed circles, boundaries, watershed | — |
| Surface | Comparison with a reference learned from good parts; local mean and deviation; top-hat, black-hat, median, box mean (`u8`) | Detection of thin lines such as scratches at a chosen scale |
| Preparation | Filters, warp, undistortion, bicubic sampling, arithmetic, lookup tables, histograms, shading correction, colour planes and luma, exposure and sharpness checks | — |
| Laser 3-D | Stripe centres, profile in millimetres; step, gap, flush, corner, bend radius, crown and area on it; height map with plane, flatness, volume and step | Splitting a profile into its pieces; registration of a map to a reference |

---

## Releases

All the work below goes into **one release**, which the maintainer tags when it is done. The
names 0.7 to 0.10 are work packages. It is the last release that may change names, results
and defaults: 1.0 follows it without a breaking change.

**The list is closed.** Nothing is added before the release, and a part that is not ready at
the cut-off, 24 December 2026, 20:00 CET, goes back to the [backlog](backlog.md) instead of delaying it.

### 0.7: detection of thin lines

A detector of scratches at a chosen width, if it clearly beats what the library has. A plain
ridge detector [did not](../evidence/surface.md#thin-lines-not-in-the-library).

**Accept:** the rule is written down first and is binding. One candidate is chosen on
development images, and scored once on the untouched test images of the registered
surface-defect dataset. If it fails, the subject is closed and the guide says what to use.

### 0.8: scans of parts with known heights

The features of `profile` and the height maps were tested on rendered images only, and no
public set of laser scans has heights that were measured in another way. They need a gauge
block step, a gap and a volume on a real head, over several exposures and surfaces. **This
waits for captures and does not hold up the release**: until then the operators are marked
experimental.

**Accept:** bias and stated over observed standard deviation on those parts, in `docs/evidence/`.

### 0.9: speed, and the lab as an inspection tool

- **Speed.** A `rayon` feature with results identical to the sequential ones; the matcher's
  top-level angle sweep is the natural fan-out. A faster score loop, if profiling still
  points there.
- **The lab.** Saved recipes with tolerances, a run over many images, a verdict for each
  dimension and part, and CSV export. A contract fixture for `mosaic` ([#170]).
- **Calibrations.** Import of a laser plane from calibration-rs ([#157]).

**Accept:** equal results to the last bit with and without `rayon`; an inspection from
teaching to a CSV file on both transports of the lab, under contract fixtures.

### 0.10: no wrong result without a sign

The [backlog](backlog.md) items in which a result is wrong and nothing shows it:
- **Shape matching:** how well the points of a model fix the pose; a wrong pose that hides a
  part; the same part reported twice.
- **Fits:** a fit that still creeps and is called converged; an outlier among few points; the
  covariance of the pose fits; a similarity that collapses onto one point.
- **Correlation:** a template that fixes its position in one direction only; when
  Lucas–Kanade stops; `displacement` for `u16` and `f32`.

**Accept:** each item is fixed with a test, or decided with numbers. Then one review of the public API
and of the guides, as the last step before the release.

### 1.0

A promise of stability and no new work: it follows a full minor release cycle without a
breaking change.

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
- **A direct `calibration-rs` dependency**, when its solver chain reaches nalgebra 0.35. It
  replaces the `metric` mirror types ([ADR-0003](adr/0003-metric-calibration-bridge.md)).
- **A shared raster crate**, when a second crate of the family copies `ImageView`
  ([ADR-0004](adr/0004-core-raster-and-geometry.md)).

[#73]: https://github.com/VitalyVorobyev/vision-metrology/issues/73
[#75]: https://github.com/VitalyVorobyev/vision-metrology/issues/75
[#85]: https://github.com/VitalyVorobyev/vision-metrology/issues/85
[#86]: https://github.com/VitalyVorobyev/vision-metrology/issues/86
[#89]: https://github.com/VitalyVorobyev/vision-metrology/issues/89
[#91]: https://github.com/VitalyVorobyev/vision-metrology/issues/91
[#92]: https://github.com/VitalyVorobyev/vision-metrology/issues/92
[#157]: https://github.com/VitalyVorobyev/vision-metrology/issues/157
[#158]: https://github.com/VitalyVorobyev/vision-metrology/issues/158
[#159]: https://github.com/VitalyVorobyev/vision-metrology/issues/159
[#170]: https://github.com/VitalyVorobyev/vision-metrology/issues/170
