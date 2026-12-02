# Roadmap

Open work, in priority order, with acceptance criteria. Status values: `planned`,
`in progress`. When an item lands it leaves this file: user-visible changes go to
[`CHANGELOG.md`](../../CHANGELOG.md), and decisions to an ADR. Known debt that is not
scheduled lives in [`backlog.md`](backlog.md). Each item links its GitHub issue. The
milestones on GitHub mirror the sections below.

## Where the library stands

The measurement chain runs end to end on real data: rectify → locate → fixture → calipers
→ robust fit → millimetres → pass/fail ([system design](system-design.md)). Beads and
stripes are tracked along a prior curve and measured station by station
([ADR-0018](adr/0018-tracked-curves.md)). Masked translation registration is a
general-purpose `corr` operator.

The program below turns this into what tracked-curve metrology needs next: one curve model
from many registered observations, measured on native pixels. A downstream application
prototype has validated each step on private data and reimplemented it locally. Its
generic findings are issues [#73], [#75] and [#78] (still open; [#74] and [#77] have
shipped). The goal is that such applications stand on
these operators instead of copies of them.

A second consumer is visual robot guidance. It needs the geometry around a measurement:
ordered part boundaries, single tracked edges, curve queries and offset paths, a part's
pose from correspondences, and laser profiles in millimetres. That is the
[guidance geometry](#guidance-geometry) track ([#160]).

## How the work is grounded

**Three tiers of evidence.** Every operator reports the tiers that apply to it.

| Tier | Data | Where it is reported | Rules |
|---|---|---|---|
| Synthetic | Generators with exact truth: the ribbon scenes, phase sweeps, the sequence benchmark ([#86]) | `tests/accuracy/*`, envelopes at about 1.5× the measured value; [`performance.md`](../performance.md) | In CI; deterministic (invariant 12) |
| Public real | DamSegment; planar-tracking and viewpoint benchmarks; human-annotated paired edges ([#85]) | [`performance.md`](../performance.md), with the dataset, split and bootstrap intervals | Licence checked and recorded in the [dataset registry](../../tools/datasets/README.md); data never committed; settings frozen on dev before the test split runs |
| Private | Application sequences under opaque labels: development A–D and the early part of H; held out E, F and the late part of H; raw multi-strip G; calibrated scans P1–P4 | Aggregates only, under those labels | Adapters in the git-ignored `tools/private/` write the neutral `sequence.json`; held-out data runs once with frozen settings; `check-invariants.py` guards against leaks |

Public reports never depend on private data. A claim that only private data supports is
labelled as such.

**An operator's lifecycle.**
1. An issue with the use case and a synthetic acceptance case.
2. A Python prototype in `tools/` when the algorithm is uncertain, with a decision gate.
3. An ADR.
4. Rust, Python parity (invariant 15), accuracy rows, a bench and a public report.
5. The downstream consumer adopts it in place of its copy, and its own private gate is no
   worse. Until then, a new operator is marked experimental.

**What stays downstream:** acquisition, recipes, tolerances and defect decisions, tool and
dispenser models, view selection for a laid curve ([#75]), pairing with blank runs by
external stamps, reviewer interfaces and label stores. Calibration solvers and target
detection belong in the calibration crates ([ADR-0003](adr/0003-metric-calibration-bridge.md)).

The motion models are not expanded further. Registration must not depend on the tracked
object: callers mask it out, and a test checks that an object moving relative to its
substrate is flagged, not absorbed as motion.

---

## v0.2.0: consumable

### R: first release, `in progress` ([#79])

- Done: CI packages and installs both library crates and the wheel on every PR, and the
  publish workflows are in place ([CONTRIBUTING](../../CONTRIBUTING.md#releasing)).
- Done: API phases 1 (scaffolding, dead surface), 2 (honest structure, preludes, facade
  root), 3 (`#[non_exhaustive]` on extensible enums, `Debug`/`PartialEq` traits, `DoGKernel1D`
  getters, `serde`/`matching` decoupling, generic contour/matching diagnostics, and removal
  of inert `Edge2DConfig::border`, `CorrSearchTuning::parallel`, `as_contiguous_slice_mut`,
  and public `layout_object`), and 4 (`metric::plane_to_pixel`, Python `fit_circle`,
  optional default configs on declarative functions, `ShapeMatch.matrix()` example, and
  deduplicated binding helpers, plus Python bindings for `Edge1DDetector`, `LevelCrossing1D`,
  `LaserExtractor`, `adaptive_threshold`, `watershed`, `grow_regions`, and `build_graph_from_edgels`).
- Done: cut `[Unreleased]` in `CHANGELOG.md` as `0.2.0` and bumped the workspace version to `0.2.0`.
- Left: the maintainer release steps (manual first crates.io publish in dependency order `vm-primitives` then `vision-metrology`, configuring crates.io/PyPI trusted publishers, setting `CRATES_IO_TRUSTED_PUBLISHING=true`, and pushing tag `v0.2.0`).
- Decided: keep `Derivative::DerivativeOfGaussian` as the default caliper derivative.
  Evidence in [docs/performance.md](../performance.md) shows `Derivative::Continuous` is
  13.8× slower at default σ = 1 px (5.4 µs vs 0.39 µs) with worse unblurred step bias
  (0.080 px vs 0.065 px) and locking index (2.66 vs 1.79), removing grid locking only at
  larger blurs (σ = 1.5–2.5 px) at 14×–60× cost; keep it opt-in.
- Decided: drop `_u8`/`_f32` suffixes per invariant 19 (`sample_bilinear`,
  `filter::{box_mean, binomial, gaussian}`, `morph::*`, `segment::*`) and delete the
  `*_3x3_binary_u8` aliases. Polarity vocabulary unification remains open.

**Accept:** `vm-primitives` and `vision-metrology` 0.2.0 on crates.io with docs.rs builds;
the `vision-metrology` 0.2.0 wheel on PyPI imports and runs the README quick start on all
four targets.
---

## v0.3: native boundary evidence

### Bead ends, `planned` ([#78])

With a prior that runs onto a bead's end, the end station can pair noise: in 1 trial of
270 the curve's end swung by about 7 px. Tangential extension is not observable with
normal searches, so the end is measured as a polar rim from the walls' last points: rays
from the chord's centre, evidence along each ray from the continuous profiles, and a path
on the shared core pinned to the half chord at both ends. Weak evidence keeps the chord
and reports the end as unmeasured.

**Accept:** half-disc, flat, skewed, image-clipped and distractor-adjacent ends with rim
bias and σ; the 1-in-270 swing does not occur with measured ends; Python parity and a
bench.

### Public two-boundary benchmark, `in progress`: awaiting annotation ([#85])

The existing paired-edge datasets are research-only or carry no licence. We therefore
annotate cross-sections ourselves on CC BY 4.0 images, HRF vessels and DamSegment cracks,
and publish the annotations under CC BY 4.0. The stations are frozen: 120 per dataset,
36 dev and 84 test, by image. The manifests, the evaluation driver and its synthetic
end-to-end test are in place
([`tools/bead_eval`](../../tools/bead_eval/README.md#hand-annotated-cross-sections)).
Remaining work:
- a person annotates both datasets in two blind passes, about 4 hours;
- the settings are frozen on dev, including HRF's provisional thresholds;
- test runs once;
- the wall and width error go into `performance.md`, for the tracker and the coupled mode,
  against the annotation mean and beside the annotator's σ.

**Accept:** licence recorded; dev/test split with the settings frozen on dev; numbers with
bootstrap intervals in `performance.md`.

---

## v0.4: many observations, one model

### Synthetic sequence benchmark, `in progress` ([#86])

A deterministic generator writing `sequence.json` with truth: a curved ribbon with
asymmetric, variable-width walls on a moving textured substrate, one to three affine
views with a handover, camera-fixed highlights, occlusions, a parallel line, a
distractor also present in the blank, missing observations, an actual gap, injected
registration error, and a bead that moves relative to its substrate. No public dataset
has many registered observations of one curve, so this is the public stand-in.

The generator is available in [`tools/sequence_bench/`](../../tools/sequence_bench/README.md),
deterministic and in CI, with presets for #73, #74 and #78. The rig poses (#74) report on
it; what remains is the fusion's and the bead ends' numbers, which they report as they land.

**Accept:** deterministic and in CI; truth per station, per frame and per view; the
consuming operators' numbers in `performance.md`.

### Multi-observation fusion, `planned` ([#73])

- Prerequisite: the coupled extraction needs a mask argument before it can read occluded
  observations ([backlog, Measurement](backlog.md#measurement)).
- Stations in the model's own coordinates. Each observation is sampled in its native
  frame through the caller's map, as soft-saturated continuous profiles, weighted by
  visibility, registration uncertainty and whether the edge's support lies on the
  material side.
- **Accumulated evidence chooses, native edges place.** The coupled extraction runs on
  the accumulated evidence to choose the edges; each observation's own native edges then
  set positions through a robust consensus. A per-observation alignment is a nuisance
  parameter, reported for QA.
- Provenance: every model station traces to its observations, accepted and rejected.
- Each wall point rests on a native edge, on other observations, or on neither (bridged),
  and the result reports that.
- Soft pins, a straightened view (stations × offset) as an output for review, typed
  disconnected support across camera breaks, and rejection of fusion the registration
  does not support.
- Extension past the seed's end is the same extraction on new stations.

**Accept:** walls recovered where a single frame fails; the bead-moved case stays a
mismatch; degradation under injected registration error reported; the parallel line
flagged; on private sequences, the single-frame tracker, the single-frame extraction and
the fused extraction compared as aggregates.

---

## v0.5: online and metric

### Measurement plan, `planned` ([#89])

Compile a curve model into native caliper poses and search regions, with density set by
curvature and uncertainty, and execute it per frame given a pose. No panoramas.

**Accept:** runs on original incoming images, keeps irregular reference geometry, and
meets the latency budget its ADR states, in a bench; accuracy rows on the sequence
benchmark.

### Metric composition and scale diagnostics, `planned` ([#90])

Compose tracked-curve and fused results with `metric` while localization stays in native
coordinates. A common plane-height error cancels in frame-to-frame motion, so cross-view
agreement does not check scale; the path-length ratio against an external path does.

**Accept:** calibrated synthetic fixtures give consistent image and metric results; a
synthetic plane-height error is caught by the path ratio and not by cross-view agreement.
One reference supplies nominal geometry, never statistical tolerances.

### Appearance-assisted localization, `planned`, conditional ([#92])

Only if fusion leaves a measurable wrong-lock residue. Fit `a·A_s(u − δ) + b` per station
against the fused profiles, and compare with the gradient calipers.

**Accept:** fewer wrong locks on held-out sequences and adversarial synthetic gradients,
at a reported coverage and cost; mismatch stays explicit; the reference is fixed.

### Planar pose graph, conditional ([#91])

Not scheduled. It starts only if chained poses drift beyond a threshold on synthetic loop
sequences and a consumer still reports layout drift after adopting rig poses and fusion.
Then a backlog item and an update to
[ADR-0016](adr/0016-scope-what-we-do-not-build.md) come first.

---

## Guidance geometry

Tracked in [#160]. In build order; each item is one pull request. What stays outside is in
[ADR-0016](adr/0016-scope-what-we-do-not-build.md). The lab is not extended for these
operators until a workspace needs one.

### Planar curve geometry, `planned` ([#150])

A feature-gated `curve` module with one curve type: ordered points and an explicit closed
flag. It takes over the arc-length resampling, tangent and curvature helpers that are
private to `measure::bead`, and adds queries at arc length and nearest-point projection
with a side, an arc length and an ambiguity flag. With `metric`, a pixel curve is mapped
onto a calibrated plane and differentiated there. [#90] keeps scale diagnostics.

**Accept:** position, arc length, normal angle and curvature rows on lines, circles,
concave polygons and an analytic smooth curve, at several densities; seam continuity on
closed curves; the bead rows and bench do not move; Python parity and a bench.

### Offset curves, `planned` ([#151])

A signed offset with a documented join policy. Local folds (`|d·κ| ≥ 1`), cusps and global
self-intersections are detected and tagged; nothing is repaired silently.

**Accept:** offset-distance error and detected-versus-true invalid extent on a circle
offset past its radius, a concave polygon and a globally self-intersecting case; Python
parity and a bench.

### Ordered boundaries from masks, `planned` ([#152])

`segment::boundaries` traces each component's outer loop and holes on cell boundaries,
with parent links and exact half-pixel vertices; `segment::iso_contours` is marching
squares on a scalar mask. Shapes cut by the image border are reported as clipped. The mask
is a prior: placement on native pixels is the single-boundary tracker's.

**Accept:** topology, contour distance and exact area on circles, concave polygons, nested
holes, diagonal contacts and clipped shapes over a phase sweep; Python parity and a bench.

### Single-boundary tracking, `planned` ([#153])

`measure::EdgeTracker` follows one edge along a caller's open prior: continuous profiles,
one boundary plane and an absent state on the shared min-path core, robust smoothing, an
optional mask and expected-offset scoring. It returns the refined curve and the native
observations separately. A new ADR extends ADR-0018 and ADR-0019.

**Accept:** per-station strongest-edge calipers against the coupled selection on the
one-wall ribbon: position and angle RMS, wrong-lock rate, coverage, under blur, occlusion
and a parallel distractor; bridged stations never reported as observed; Python parity and
a latency bench.

### Closed curves, `planned` ([#154])

A periodic layered min-path and a cyclic smoother in `measure::numeric`, then closed
priors in `EdgeTracker`. ADR-0020 is amended.

**Accept:** no step at the seam on a circle and a concave closed shape; the result does
not depend on the prior's start vertex within a stated tolerance; the open-curve rows
unchanged; the example chain mask → boundary → tracked edge runs.

### Pose from point correspondences, `planned` ([#155])

`fit::fit_rigid` and `fit::fit_similarity` over supplied point pairs: a weighted closed
form, the module's robust loss and seeded RANSAC, a covariance, typed degeneracy.

**Accept:** rotation, translation and scale error, inlier recall and false acceptance
under noise and outliers; covariance consistent with the Monte Carlo spread; Python parity
and a bench.

### Laser 3-D profiles, `planned` ([#156])

`metric::LaserPlane` and `metric::laser_line_to_profile`: each stripe sample is cast and
intersected with the laser plane, keeping its scan index, with typed rejections and a
millimetres-per-pixel conditioning figure.

**Accept:** metric position rows on a synthetic camera with distortion over a plane, a
step and a cylinder; the conditioning figure matches a finite difference; grazing and
missing samples are typed rejections; Python parity and a bench.

### Conditional

- **Laser-plane import** ([#157]). Trigger: calibration-rs publishes a laser-plane export.
- **Sparse point tracking** ([#158]). Trigger: a consumer shows a case the masked
  translation estimator on local patches cannot serve. It starts as a benchmark in `tools/`
  with a recorded decision.
- **Local 3-D curve and surface geometry** ([#159]). Trigger: laser 3-D profiles have
  shipped and a consumer needs local frames from them.

---

## Interleaved tracks

These run between the milestones.

### C1: accuracy coverage, `done`

The suite (`tests/accuracy.rs`) covers edges, the strip, rect, arc and radial calipers,
circle fitting, ellipse fitting (`fit_ellipse`), laser stripe extraction (`LaserExtractor`),
blob features (`blob_features`), contour primitive segmentation (`segment_polyline`), shape
matching (translation, rotation, scale), rectified crops, displacement, and masked
translation. All rows have pinned ~1.5× envelopes and appear in
[`docs/performance.md`](../performance.md).

### C2: blob features, `done`

- Done: `segment::blob_features`, `BlobFeatures`, and `MinAreaRect` (second-order central
  moments, orientation, semi-axes, elongation, 4-direction Cauchy–Crofton perimeter,
  circularity, convex hull, convex area, solidity, rotating-calipers minimum-area rectangle,
  rectangularity), plus Python bindings (`blob_features`, `Segmenter.blob_features`,
  `BlobFeatures`, `MinAreaRect`).

**Accept:** analytic shapes (ellipse, rotated rectangle) recover their parameters within a
pinned tolerance; Python parity.

### B3: `filter`, `done` ([ADR-0023](adr/0023-linear-filter-module.md))

- Done: `box_mean`, `binomial`, `gaussian`, `median` (`O(1)` per radius), van Herk–Gil-Werman
  grayscale morphology (`erode_gray`, `dilate_gray`, `open_gray`, `close_gray`,
  `morph_gradient`, `top_hat`, `black_hat`), `FilterWorkspace` with reusable scratch and
  zero-allocation `*_into` methods (invariant 6), and full Python bindings.
- Remaining large-σ cascade vectorisation is tracked in the [backlog](backlog.md).
- The rank-filter scope stops at median ([ADR-0016](adr/0016-scope-what-we-do-not-build.md)).
- Shipped and measured: [performance](../performance.md#linear-filters); design in ADR-0023.

**Accept:** integer paths (box, binomial, median, and grayscale morphology on `u8`) match the
naive integer reference bit for bit on seeded fixtures. Float paths match an f64 naive
reference within a stated bound: a few ulp for the FIR, and 5 grey levels on the test fixture
for the cascade against the untruncated Gaussian. Median and grayscale morphology costs are
measured constant in radius.

### Lab catch-up, `planned`

- Move to `@vitavision/stage2d` 0.10 and `@vitavision/ui` 0.11. stage2d's `PointSet`,
  `ShapeEditor`, `HeatmapLayer` and cross-layer hit-test replace what the lab draws or
  hit-tests itself.
- Close our side of lab-ui issues [lab-ui#76], [lab-ui#77], [lab-ui#78] and [lab-ui#84].
- A Tauri `mosaic` command with a contract fixture. The desktop build has none and reports
  Mosaic as unavailable. Port `lab/backend/src/vm_lab/routers/mosaic.py`: grid auto-fit,
  nearest-centre priority, the `source_id` map, PNG encoding.

**Accept:** the lab on the latest packages with no local copy of a component they provide;
Mosaic works on the desktop.

[lab-ui#76]: https://github.com/VitalyVorobyev/lab-ui/issues/76
[lab-ui#77]: https://github.com/VitalyVorobyev/lab-ui/issues/77
[lab-ui#78]: https://github.com/VitalyVorobyev/lab-ui/issues/78
[lab-ui#84]: https://github.com/VitalyVorobyev/lab-ui/issues/84

### C3: bindings and CI, `planned`

- Generate the vm-python config conversions instead of mirroring them by hand
  (`src/config/*.rs`, about 3,000 lines).
- A weekly miri job over every `unsafe` block.

**Accept:** the Python config conversions are generated from the Rust types and the
conversion tests pass unchanged; miri runs clean on every `unsafe` block and the job is
green for a week.

---

## Later

- **Direct `calibration-rs` dependency.** Trigger: calibration-rs's solver chain reaches 0.35. It replaces the `metric` mirror types
  ([ADR-0003](adr/0003-metric-calibration-bridge.md)). The nalgebra range already lets
  the two share one nalgebra ([ADR-0002](adr/0002-dependency-and-toolchain-policy.md)),
  but until calibration-rs's solver chain moves to 0.35 our own lock would sit on 0.34.
- **A shared raster substrate.** Trigger: a second crate in the family copies `ImageView`
  or `map_index` and the first release has settled the API. Several sibling crates carry their own `ImageView`.
  Publishing `raster` as a common crate would end that, and is worth doing after the
  first release settles the API ([ADR-0004](adr/0004-core-raster-and-geometry.md)).

[#73]: https://github.com/VitalyVorobyev/vision-metrology/issues/73
[#75]: https://github.com/VitalyVorobyev/vision-metrology/issues/75
[#78]: https://github.com/VitalyVorobyev/vision-metrology/issues/78
[#79]: https://github.com/VitalyVorobyev/vision-metrology/issues/79
[#85]: https://github.com/VitalyVorobyev/vision-metrology/issues/85
[#86]: https://github.com/VitalyVorobyev/vision-metrology/issues/86
[#89]: https://github.com/VitalyVorobyev/vision-metrology/issues/89
[#90]: https://github.com/VitalyVorobyev/vision-metrology/issues/90
[#91]: https://github.com/VitalyVorobyev/vision-metrology/issues/91
[#92]: https://github.com/VitalyVorobyev/vision-metrology/issues/92
[#150]: https://github.com/VitalyVorobyev/vision-metrology/issues/150
[#151]: https://github.com/VitalyVorobyev/vision-metrology/issues/151
[#152]: https://github.com/VitalyVorobyev/vision-metrology/issues/152
[#153]: https://github.com/VitalyVorobyev/vision-metrology/issues/153
[#154]: https://github.com/VitalyVorobyev/vision-metrology/issues/154
[#155]: https://github.com/VitalyVorobyev/vision-metrology/issues/155
[#156]: https://github.com/VitalyVorobyev/vision-metrology/issues/156
[#157]: https://github.com/VitalyVorobyev/vision-metrology/issues/157
[#158]: https://github.com/VitalyVorobyev/vision-metrology/issues/158
[#159]: https://github.com/VitalyVorobyev/vision-metrology/issues/159
[#160]: https://github.com/VitalyVorobyev/vision-metrology/issues/160
