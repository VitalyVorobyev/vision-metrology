# Backlog

Known debt and unscheduled features. Each item has enough context to be picked up cold.
When an item is scheduled it moves to [`roadmap.md`](roadmap.md); when it lands it is
deleted here. Measured numbers live in [`performance.md`](../performance.md), not here.

## Shape matching

- **Calibrate `Contrast::FractionOfRange` on real data.** Its conversion assumes Scharr's
  gain of 16 on an ideal, unblurred step. Under `PreSmooth::Binomial121` or camera blur,
  real edges reach only part of that gain. Sweep it against `Contrast::Raw` on more than
  one dataset before the docs recommend it.
- **Anisotropic scale.** A 5-DOF search with a different refinement Jacobian. Design it
  from scratch when a use case exists; do not bolt it onto the 4-DOF pose structs.
- **Quantized directions and a SIMD score loop.** On the cluttered fixture most of the
  search is the candidate descent ([performance](../performance.md)). i8 directions with
  i16 dot products would cut it 3–4×, but the scores stop being bit-comparable to f32. Do it
  as its own change with a documented tolerance policy.
- **`PreparedScene` for several models on one scene.** The shareable per-scene work is a
  small fraction of one search. Revisit only if a multi-model station measures the
  per-model overhead as material.
- **A `rayon` feature.** The top-level angle sweep is the natural fan-out. Results must
  stay deterministic (stable reduction order).
- **Scale search in clutter with no prior.** `find_scale_invariant` needs a segmentable
  ROI or an approximate centre. With neither, the options are a coarse scan at the top
  pyramid level, or a small bank of models pre-resampled at K scales.
- **Point-collapse score inflation at `scale < 1`.** Pinned by a test; the rejected fixes
  and what a fix must satisfy are in [ADR-0013](adr/0013-scale-invariance.md).

## Measurement

- **Translation's default bias floor is a tolerance, not a calibration.** On the private
  strips most regional disagreement is real model error: it far exceeds the local
  covariance, part of it is a rotation that the similarity fit absorbs, and part is
  neither. The calibrated minimum floor (at most 1% false rejects of true translations)
  halved coverage; the default, chosen by the user, tolerates more, close to the old fixed
  limit, and coverage is still below the old check's on some sequences
  (`docs/performance.md`). Pairs that used to fail refinement and now converge are
  accepted with wider closure. The remedy for rotation is similarity, once promoted; for
  the rest, a model of the departure, not a looser gate.
- **The regional covariance ignores a caller's band-pass.** Residuals of DoG-filtered
  images are spatially correlated, so the local covariance is optimistic by a roughly
  constant factor; the bias floor covers it at the stated noise, but false rejects grow
  with heavier noise (`docs/performance.md`). An effective-sample-size correction of
  the covariance would make the test noise-independent.
- **Similarity is not yet promoted.** Its recalibrated check raises coverage on the
  development sequences, but its reciprocal-closure p95 there is worse than before (more,
  and harder, pairs accepted), and the held-out evidence is thin. It stays behind
  `corr-experimental`; promotion needs closure no worse than translation's on accepted
  pairs and a held-out run.
- **Pixel-unit settings convert with the nominal `step`** for rect, arc and radial
  calipers: σ, the `SmoothThenCentral` radius and the half-contrast flank distances and
  tolerance go to samples through `Placement::sigma_spacing`, not the real spacing that
  `Caliper::spacing` reports. Switching them moves the can-end reference numbers, so it
  needs a deliberate re-baseline.
- **`EdgeSelect::Strongest` breaks ties towards the later edge.** Choosing the earlier one
  would match `StrongestInOrder`'s tie rule (earlier wins); changing it alters existing
  results on exact ties.
- **σ in samples is not constant along a bead stage.** A strip's endpoints are stored in
  `f32`, so its sample spacing, and σ in samples with it, differs between a bead tracker's
  stations by a few ulps. The radius can flip between neighbours (3↔4), and edge positions
  move by about 1e-4 px. A nominal-spacing option on strips, which converts σ with `step`
  as rect calipers do, would remove both.
- **A distractor within about 2 px of a bead's edge merges with it.** The edge detector
  sees one edge, so `clearance` never sees the distractor, and the width reads about
  0.4 px short ([`docs/bead.md`](../bead.md)). A fix needs a profile-shape check, such as
  edge symmetry, or a two-edge model. Coupled pairing reads the same biased wall: the merge
  happens in the derivative, before any choice between edges.
- **Silent wrong locks on a textured surface.** On DamSegment cracks, 91% of the calls that
  fail to lock still report a support of at least 0.5, and no per-call signal separates
  them (support's AUC is 0.71). A wrong lock is typically another dark line, a pit, a shadow
  or a parallel crack, measured as well as the crack itself, so no signal of the pair or of
  the fit can see it. A fix needs evidence from outside the station: the profile's contrast
  and width against the previous frame's, an ambiguity flag from a second line in the window,
  or an appearance check along the curve. It needs a design and a dataset whose truth is the
  dark line, not a mask. Numbers: [performance](../performance.md#real-data-bead-tracking-on-damsegment-cracks).
- **Coupled pairing has no mask, and wants one pass.** The tracker reads the whole image,
  so an occluder inside a wall is evidence like any other. The path handles invalid samples,
  but `track` needs a mask argument and `ProfileSampler` evidence to use it. A second
  tracking pass re-centres the window on the chosen line and locked less often on
  DamSegment's development split, so the docs recommend `passes = 1` while `BeadTuning`'s
  default stays 3 for per-station pairing. A pairing-dependent default would be a breaking
  change to decide before the release. Prerequisite of [#73](https://github.com/VitalyVorobyev/vision-metrology/issues/73).
- **`Converged` almost never fires on real data.** 99.9% of DamSegment calls stop on
  `PassLimit`, because `max|d| < tol` (0.05 px) is far below a rough crack's station noise.
  Options: an rms test, a test relative to the pass's residual, or keeping `max|d|` and
  documenting `PassLimit` as the normal outcome on rough edges. Changing what `Converged`
  means is an API-semantics decision for the user. Numbers and the candidate tests are in
  [performance](../performance.md#bead-tracking-convergence).
- **Acquisition without a prior** is not built ([ADR-0018](adr/0018-tracked-curves.md)).
  A detected path seeds the tracker as well as the truth does, so a ridge detector adds
  nothing; the open problem is choosing the bead among other lines
  ([performance](../performance.md#finding-a-bead-without-a-prior-and-choosing-both-walls)). Revisit when:
  - an inspection case has no prior source at all (no reference part, CAD or robot path, or
    taught frame), in a deployment that cannot run a Python or OpenCV detector for the first
    frame;
  - a selection rule works on real images (width, polarity and contrast gates, or a region
    that leaves one candidate per bead);
  - `filter` gains recursive Gaussian derivatives, which would make a full-image Hessian at a
    wide bead's scale cheap. Any such module is its own module, never on the prior-driven
    path, with sub-pixel centre and width from the Hessian (Steger), real scale selection
    (ADR-0016), accuracy rows and a bench.
- **`MeasureArc` obliquity** is checked against the arc tangent, which is right for
  features crossing the arc. A mode that measures the arc's own edge would check the radial
  direction.
- **Variation model (golden template).** Teach a per-pixel mean and σ band from N good parts
  warped to a common pose with `warp::Map`, then flag pixels outside it (HALCON
  `create_variation_model`). No design work started. Trigger: a consumer asks for it.
- **`Curve::nearest` is a linear scan** of every segment, twice. Trigger: a consumer that
  queries a dense curve many times; it needs a spatial index or a start from the previous
  answer.
- **`Curve::frames` has one curvature estimator:** the turn between the neighbouring
  vertices' tangents, which is the bead tracker's. It needs fine sampling, and its noise
  grows as the spacing falls unless the window grows with it
  ([performance](../performance.md#planar-curve-geometry)). A fit-based estimate over the
  window is the alternative.
- **`Curve::offset` checks every span against each source segment within `|d|`** of it,
  found on a uniform grid: the cost is the span count times `2|d|/h` at spacing `h`, about
  9 ms for a 20 px offset of 10 000 vertices 0.2 px apart
  ([performance](../performance.md#planar-curve-geometry)).
  Consecutive segments on a gently curving stretch cannot invalidate each other, so a
  pass that skips them, or a coarser test against chains of segments, would make it
  near linear. Trigger: a consumer offsetting dense curves by many spacings in a frame
  budget.
- **`Curve::offset` has no end caps and no repair.** An open curve's offset ends square
  across, and invalid stretches are reported, not trimmed or bridged; `valid_pieces` is the
  only post-processing. Trigger: a consumer that needs a closed stroke outline or a
  trimmed tool path.

## Edges

- **The default caliper derivative locks to the pixel grid.** A bilinear profile's
  derivative has knots at the pixel boundaries, so the default strip locks in the phase
  sweep at every blur. `Derivative::Continuous` does not at σ ≥ 1.5 px (ADR-0021), at 14×–60×
  the cost; at default σ = 1 px it is 13.8× slower (`5.4 µs` vs `0.39 µs`) with worse
  unblurred step bias (`0.080 px` vs `0.065 px`) and locking (`2.66` vs `1.79`), so
  `Derivative::DerivativeOfGaussian` remains the default and `Continuous` stays opt-in.
- **`SubpixRefine::Centroid` locks** when the derivative peak is wider than its window: the
  truncated window pulls the centroid to the peak sample. A radius of at least 3× the
  response's σ keeps the locking index near that of the parabola (bounds in
  `docs/performance.md`). A window that follows the response width, or a baseline subtracted
  before the centroid, would remove the need to choose it.

## Mosaic

- **Exposure and gain compensation across cameras.** Estimate per-camera gain and offset
  from the overlap and apply them before compositing. Needs an accuracy fixture with a known
  exposure ratio.
- **The lab's `/api/mosaic` composites on `z = 0` of the calibration's reference frame.**
  For a rig whose reference frame is a camera, that plane passes through the camera centre
  and the homography is singular. `examples/birdseye_mosaic.rs` estimates the target plane
  from the images instead. Let `MosaicRequest` carry an explicit plane and return the overlap
  ZNCC.

## Testing

- **Laser extractor over u16/f32.** The generic scan loop makes the full matrix cheap. The
  u16 and f32 agreement checks are one combined test (`laser/tests.rs`); split them when the
  matrix is extended.

## Code health

Findings from the 2026-10 review. Each names the copies to unify; the fixes are breaking
where the API is named, so they belong before the release or after it, by decision.

- **1-D kernels and convolution:** `filter::Kernel1D::gaussian`, the DoG in
  `edge/kernels1d.rs`, and an inline unnormalised exp loop in `edge/edge1d.rs`.
- **Median and masked downsample helpers:** `median` is in
  `metric/rig/solve.rs` and `median_of` in `edge/level1d.rs`. `corr/plane.rs` `downsample`
  repeats `pyr`'s 2×2 mean with a mask, and defines a private `Plane` parallel to
  `Image<f32>`.
- **Polyline geometry outside `curve`.** `contour/graph.rs` `compute_geometry` (an `f32`
  symmetric difference per edge) and `contour/primitive.rs` `point_to_segment_dist` repeat
  what `curve::Curve::frames` and `nearest` do. `Polyline2f` and `Curve` are two polyline
  types; a `ContourGraph` edge has no conversion to a `Curve`.
- **Hand-rolled linear solves.** `solve3` in `fit/circle.rs`, `solve_weighted` in
  `fit/line.rs` and `gauss_newton_step` in `fit/circle.rs` do work that nalgebra provides
  (ADR-0002).
- **Invariant 19 is partially open.** The `_u8`/`_f32` suffixes and `*3x3_binary_u8` aliases
  are gone, `sample_bilinear` uses `BorderMode<T>`, and `contour`/`matching`/`gaussian` accept
  generic `Pixel`, while integer-specific operations in `morph`, `segment`, and `filter` remain
  `u8`-specific until multi-depth callers arrive.
- **Polarity has five vocabularies:** `EdgePolarity`, `PolaritySelect`, `BeadPolarity`,
  `BlobPolarity` and `matching::Polarity`. One vocabulary with a documented mapping is a
  breaking decision.
- **`corr` names one concept two ways.** `min_score` is `f32` in `TranslationConfig`,
  `Option<f32>` in `CorrConfig` and `f32` in `DisplacementConfig`. Levels are `max_levels` and
  `max_image_levels`. Invariant 10 says Option for no floor.
- **Error handling is mixed.** `sample_bilinear` panics on an empty image with a
  non-constant border, `edge::conv1d` asserts, and `filter` returns `Error::InvalidConfig`.
  Invariant 8 asks for `Result`.
- **`filter` large-σ cascade vectorisation.** Box width at radius ≥ 8 on NEON and ≥ 4 on AVX2
  plus a vectorised three-box cascade (`gaussian` above σ = 8).

## Waiting on upstream

- **corrmatch scale search.** corrmatch has rotation but no scale, so the ZNCC cross-check
  in `pose_audit` is valid at scale ≈ 1 only.
- **corrmatch `u16`/`f32`.** `corr` is `u8`-only because corrmatch is
  ([ADR-0011](adr/0011-corr-delegates-to-corrmatch.md)).

## Lab

- **The contour inventory renders every row.** Hundreds of rows are fine. Thousands, at a
  low `min_contrast`, need windowing or a visible cap. The canvas does not share the limit:
  stage2d's `PolylineSet` draws batched paths and picks through a spatial index.
- **`ContourOut` drops free data:** per-point strengths and the junction node ids. Add them
  if a question needs them.
- **Desktop distribution is unsigned.** A real distribution needs a signing identity and
  macOS notarization.

[#73]: https://github.com/VitalyVorobyev/vision-metrology/issues/73
