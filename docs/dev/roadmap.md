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
3. An ADR. For a new algorithm it cites the row in the [literature page](literature.md#by-topic),
   updated with what was found.
4. Rust, Python parity (invariant 15), accuracy and invariance rows, a bench and a public
   report.
5. Evidence on real images, or adoption by a consumer whose own gate gets no worse. Until
   then, a new operator is marked experimental.

**What stays downstream:** acquisition, recipes, the limits of a part and what a verdict means
for it, tool and dispenser models, view selection for a laid curve ([#75], closed as not planned), pairing with blank
runs by external stamps, and labels of production parts. The lab may hold recipes and
tolerances, and [`tools/review`](../../tools/review/README.md) holds a person's remarks on this
library's own results; the library reports measured values, their residuals and their σ, and compares one
value with given limits. Calibration solvers and target detection belong in the calibration crates ([ADR-0003](adr/0003-metric-calibration-bridge.md)).

The motion models are not expanded further. Registration must not depend on the tracked
object: callers mask it out, and a test checks that an object moving relative to its
substrate is flagged, not absorbed as motion.

**What the evidence supports today**, by family of operators. The performance guide has the same
[by task](../performance.md#what-is-proven), for users. *Validated* means covered within the named test
conditions. *Limited* means that a specific missing check matters to real use.

| Family | Assessment and basis | Missing acceptance case |
|---|---|---|
| Raster, sampling, pyramids, preparation | Validated for tested pixel centres, strides, borders and level mapping. Shading correction and sharpness on synthetic images only | Combine odd-size ROIs, extreme coordinates and mixed dtypes through the full chain |
| Filters and morphology | Validated against integer and floating references. Large-sigma Gaussian is approximate | Compare cascade error on measured edge positions near the crossover |
| 1-D and 2-D edges | Validated for synthetic phase, blur and noise sweeps, and calipers for the phase on reduced photographs. Precision depends on estimator | Absolute position on real edges, with a calibrated stage |
| Calipers and models | Limited by placement-dependent spacing. Strip and phase suites provide analytic truth | Verify repeatability under clipping and obliquity |
| Shape matching and scale | Limited. Synthetic pose sweeps and the pad checks separate localization from recall. Models of few points match wrongly on photographs, and `constraint` shows it | Independent labelled poses, occlusion and score inflation at reduced scale |
| Contour graph and primitives | Limited. Outlines and widths of traces on [a part of one photo](../evidence/pcb.md#outlines-and-widths-of-traces). Connectivity fixtures and synthetic fillets cannot certify topology on reflections | Label true junctions, breaks and loops separately from raw intensity edges |
| LSD | Limited. Synthetic edges across angle, blur and noise, plus [seven edges of one photo](../evidence/pcb.md#straight-edges), 81% covered | Endpoints and orientation on independent images, split and merge rates, false alarms on texture |
| Thresholds, masks, CCL, watershed, boundaries, grey features | Validated against their definitions on synthetic masks and images, and for boundary geometry. By area alone, [41 of 43 pad holes and 6 other regions](../evidence/pcb.md#pad-holes-as-blobs) | Instance masks for touching parts, holes and uneven illumination |
| Comparison with a learned reference | Limited. Known defects on drawn parts, and held-out good and defective parts of two private products | Defects marked by place, and good and defective parts recorded in one session |
| Line, circle, ellipse and pose fits | Validated on synthetic noise, contamination, partial arcs, eccentric ellipses and pose trials, at 5–3000 px and up to 8000 px from the origin | Compare with calibrated targets |
| Dimensions and their σ | Limited. Propagation is validated against 3000 repeated fits on synthetic points and images, for independent random errors. On [real parts](../evidence/repeatability.md#is-the-stated-sigma-right) σ is too small for 6 of 12 dimensions, 0.36 to 1.38 times the error, and on a [printed board](../evidence/physical.md#table-set-lengths) 0.19 times | A part of certified size, to compare the stated σ with the real error |
| Curves and offsets | Validated for tested analytic geometry and invalid spans. Folds remain in the output | Verify downstream rejection at self-crossings and ambiguous nearest points |
| Ribbon and single-edge tracking | Limited. Phase and rival tests, public crack results and prior-dependent capture range | Score wrong locks at fixed coverage with independently paired walls. Support alone cannot certify a lock |
| Correlation and registration | Template search validated on synthetic texture, and for its precision on reduced photographs. It loses copies where the scene repeats the template. Translation limited by texture, mask support and band-pass covariance. Local similarity remains experimental | Calibrate false acceptance on new motion and illumination sequences |
| Warp, calibration, mosaic and rig pose | Limited. Validated for tested mapping, validity masks and synthetic geometry. On one real pair of cameras a length across the seam is [2 µm short](../evidence/physical.md#table-set-heights-and-mosaic) over 2.7 mm, on the plane that the same images gave | A seam over a plane whose height is known from elsewhere |
| Laser extraction and profile | Limited. Synthetic stripe, gap, axis and ray-plane checks. [Real stripes on a flat plate](../evidence/physical.md#laser-set): 0.24 px of scatter, 1.4% false points, nearly all where there is no light | Real saturated and reflective scans with verified heights across pixel types |
| Profile features and height maps | Limited, experimental. Rendered scans with noise, speckle, saturation, shadows and reflections: the stated σ holds, and points that are wrong together do not show | Scans of parts with known heights |

---

## Coverage

*Missing* means absent from the library today, not planned elsewhere.

| Area | Have | Missing |
|---|---|---|
| Edges and contours | 1-D and 2-D edges, contour graph, line and arc segments, LSD | Topology measured on reflective parts |
| Location | Shape matching, on several threads if wanted, scale, cross-correlation, registration | — |
| Dimensions | Calipers; line, circle, ellipse, rectangle and slot objects; fits with a covariance; distance, angle, gap, orientation and concentricity between them, and a tolerance check; ribbon and edge trackers | Errors that dimensions from one edge have in common; bias in the stated uncertainty |
| Regions | Otsu, adaptive (`u8`), band, hysteresis and local-contrast thresholds, binary morphology, distance transforms, mask operations and hole filling, labelling and selection, shape and grey-value features, inscribed circles, boundaries, watershed | — |
| Surface | Comparison with a reference learned from good parts; local mean and deviation; top-hat, black-hat, median, box mean (`u8`) | A detector of thin lines such as scratches, which [waits for data](#waiting-for-something-outside-the-code) |
| Preparation | Filters, warp, undistortion, bicubic sampling, arithmetic, lookup tables, histograms, shading correction, colour planes and luma, exposure and sharpness checks | — |
| Laser 3-D | Stripe centres, profile in millimetres; step, gap, flush, corner, bend radius, crown and area on it; height map with plane, flatness, volume and step | Splitting a profile into its pieces; registration of a map to a reference |

---

## Releases

No work package is open. Work starts with a use case or with data that this page waits for, and
takes the [lifecycle](#how-the-work-is-grounded) from there.

### 1.0

A promise of stability and no new work: it follows a full minor release cycle without a
breaking change. The names, results and defaults of 0.5 are the ones to keep.

---

## Conditional

Each waits for its trigger. What stays outside the library is in
[ADR-0016](adr/0016-scope-what-we-do-not-build.md). [#91], [#92], [#158] and [#159] are closed as not
planned, and the trigger listed here reopens them.

### Waiting for a consumer

- **Fusion of several observations of one curve** ([#73]). Accumulated evidence chooses the
  edges and each observation's own native edges place them. The contracts and the synthetic
  acceptance case are in the issue. The design adds three points: an edge weighs more when
  its support lies on the material side; the alignment of each observation is a nuisance
  parameter, reported for review; and a straightened view, stations by offset, is an output.
  The scenes come from
  [`tools/sequence_bench`](../../tools/sequence_bench/README.md) ([#86]), and the baseline is
  [masked continuous tracking](../ribbon.md#excluding-an-occluder) at matched coverage.
- **Measurement plan** ([#89]): a curve model compiled into native caliper poses.
- **Appearance-assisted localization** ([#92]), only if fusion leaves a measurable share of
  wrong locks.
- **Similarity registration** stays behind `corr-experimental`. Promotion needs closure no
  worse than translation's and a held-out run. The motion models are not extended.
- **Planar pose graph** ([#91]), only if chained poses drift and a consumer reports it.
- **Sparse point tracking** ([#158]), if masked translation on patches cannot serve a case.
- **Local 3-D curve and surface geometry** ([#159]), if a consumer needs local frames.

### Waiting for something outside the code

- **Scans of parts with known heights.** The features of `profile` and the height maps were tested on
  rendered images only, except straight pieces on [a flat plate](../evidence/physical.md#laser-set). There
  the stated σ is 0.72 of the error, but the robot's 20 mm steps miss by up to 1.5 mm, so no height is
  known well enough. No public set of laser scans has heights that were measured in another way. They
  need a gauge block step, a gap and a volume on a real head, over several exposures and surfaces.
  Until then the operators are marked experimental. **Accept:** bias and stated over observed
  standard deviation on those parts, in `docs/evidence/`.
- **A detector of thin lines.** Needs photographs of scratches on real parts next to good parts, and
  a rule written before they are scored. The [last candidate](../evidence/surface.md#thin-lines-not-in-the-library)
  led clearly in nine of ten comparisons where the rule asked for ten, at about 100 times the time of a local mean.
- **Instance selection on independent boards.** Needs labelled images of several boards,
  split by board. Until then no default of the search changes on the evidence of
  [one board](../evidence/pcb.md#pose-limits).
- **Physical accuracy.** [Lengths on a printed board](../evidence/physical.md) agree with the board that calibrated the cameras.
  Still missing: a target or gauge with a certificate that did not calibrate, a stage whose steps are known to a few µm
  (the one used was 0.2 mm off), and edges of real parts above the plane.
- **Two walls against human annotation** ([#85]). Optional: the stations are frozen and
  the [tools](../../tools/ribbon_eval/README.md#hand-annotated-cross-sections) are ready.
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
[#158]: https://github.com/VitalyVorobyev/vision-metrology/issues/158
[#159]: https://github.com/VitalyVorobyev/vision-metrology/issues/159
