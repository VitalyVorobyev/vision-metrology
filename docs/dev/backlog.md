# Backlog

Known debt and unscheduled features. Each item has enough context to be picked up cold.
When an item is scheduled it moves to [`roadmap.md`](roadmap.md); when it lands it is
deleted here. An item marked **Decided** keeps its reasoning here until it lands. Measured
numbers live in [`performance.md`](../performance.md) and [`evidence/`](../evidence), not here.

## Shape matching

- **One huge pixel hides every part with `Contrast::FractionOfRange`.** The threshold is a share
  of `max − min` over the finite pixels, so a single value of 1e4 in an 8-bit range loses the
  part. A percentile range holds, at about 10 times the cost of the min/max pass, but it moves
  every threshold. As it does not make a value transfer either, robustness is its only gain.
- **For 0.5: `Interpolate` could always return the edge-fitted pose.** It does so only when its
  peak is more than 0.5 px off the edges. Always doing it lowers the median error on visible
  parts from 0.045 to 0.007 px at blur σ 0.8 px, but every result of the default mode moves.
- **Anisotropic scale.** A 5-DOF search with a different refinement Jacobian. Design it
  from scratch when a use case exists; do not bolt it onto the 4-DOF pose structs.
- **Quantized directions and a SIMD score loop.** On the cluttered fixture most of the
  search is the candidate descent ([performance](../performance.md)). i8 directions with
  i16 dot products would cut it, but the scores stop being bit-comparable to f32. Do it
  as its own change with a documented tolerance policy.
- **`PreparedScene` for several models on one scene.** The shareable per-scene work is a
  small fraction of one search. Revisit only if a multi-model station measures the
  per-model overhead as material.
- **Scale search in clutter with no prior.** `find_scale_invariant` needs a segmentable
  ROI or an approximate centre. With neither, the options are a coarse scan at the top
  pyramid level, or a small bank of models pre-resampled at K scales.
- **The log-polar estimate computes its column weights for every row.** Once per point is
  enough from a radius of 8 px, with the same accuracy: a prototype fell from 1.15–1.7 times
  the 0.4.2 time to 1.03–1.25 in clutter.
- **`find_scale_invariant` can verify at the wrong scale.** A 10 px disc at scale 0.7, with
  an estimate of 0.706, comes back at 0.794 with a score of 0.999: the rebuilt model fits a
  smooth edge at several scales.
- **The same part can be reported twice** with `max_matches: None` when it is partly hidden:
  7 of 40 synthetic scenes. The overlap mask in `matching/nms.rs` reaches only 1 px.
- **A model with an infinite number saves but does not load.** An infinite `angle_range` or
  `scale_range` does this, and so does a document with a number beyond `f32` range:
  `ShapeModel::from_bytes` reads it as infinite and `to_bytes` writes `null`. The loader
  checks no value. The fuzz target asserts the round trip once it does.
- **Point-collapse score inflation at `scale < 1`.** Pinned by a test; the rejected fixes
  and what a fix must satisfy are in [ADR-0013](adr/0013-scale-invariance.md).
- **`ShapeMatcher::find` and `LsdDetector::detect` return an empty list for a NaN setting,**
  because they return no `Result`. An error belongs to the API alignment for 0.5 below.

## Measurement

- **Translation's default bias floor is a tolerance, not a calibration.** On the private
  strips most regional disagreement is real model error: it far exceeds the local
  covariance, part of it is a rotation that the similarity fit absorbs, and part is
  neither. The calibrated minimum floor (at most 1% false rejects of true translations)
  halved coverage; the default tolerates more, and coverage is still below a fixed
  limit's on some sequences ([performance](../evidence/registration.md#registration-calibration-the-regional-check)). Pairs that
  converge only under the floor are accepted with wider closure. The remedy for rotation is similarity, once promoted; for
  the rest, a model of the departure, not a looser gate.
- **The regional covariance ignores a caller's band-pass.** Residuals of DoG-filtered
  images are spatially correlated, so the local covariance is optimistic by a roughly
  constant factor; the bias floor covers it at the stated noise, but false rejects grow
  with heavier noise ([registration](../evidence/registration.md#registration-calibration-the-regional-check)). An effective-sample-size correction of
  the covariance would make the test noise-independent.
- **`TranslationEstimator` has a phase bias under noise.** With 3 grey levels of noise in a
  96 px window, the worst bias over the subpixel phase is 0.019 px on texture blurred by
  sigma 1 px, 0.039 at 1.5 and 0.149 at 3. `displacement`, in a 64 px window on the same
  images, has 0.008 px at sigma 1 and 0.003 at 3. Without noise it is at most 0.005 px. Find
  the cause before choosing a remedy.
- **`displacement` can be wrong when all contrast lies in the outer 2 px of the window.** On a
  photo of a circuit board, reduced 4 times, a 32 px window read (−1.14, −0.46) for a true shift
  of (−0.50, −0.25), with a score of 0.94. Taking the border gradients from the image, or
  refusing a step that lowers the correlation, did not help overall.
- **Similarity is not yet promoted.** Its recalibrated check raises coverage on the
  development sequences, but its reciprocal-closure p95 there is worse than translation's (more,
  and harder, pairs accepted), and the held-out evidence is thin. It stays behind
  `corr-experimental`; promotion needs closure no worse than translation's on accepted
  pairs and a held-out run.
- **Decided for 0.5: σ converts with the real sample spacing, computed in `f64`.** Today
  rect, arc and radial calipers convert σ, the `SmoothThenCentral` radius and the
  half-contrast distances with the nominal `step`, not the spacing that
  `Caliper::spacing` reports. Strips use the real spacing, but from endpoints stored in
  `f32`, so it differs between a bead tracker's stations by a few ulps, the kernel radius
  flips between neighbours (3↔4) and edges move by about 1e-4 px. One rule for all
  placements, computed before anything is stored in `f32`, removes both. It moves the
  can-end reference numbers, which are re-baselined once.
- **Decided for 0.5: `EdgeSelect::Strongest` breaks ties towards the earlier edge,** as
  `StrongestInOrder` does. Only exact ties move.
- **A NaN `min_score`, `min_width`, `max_width` or `max_jump_px` lets every laser pair pass, and
  a negative `prior_weight` rewards distance.** `extract_line` returns a `Result`, so each
  should be `Error::InvalidConfig`. `lines::a_nan_gate` in the invariance suite shows them.
- **Decided for 0.5: the laser's distance penalty is a fraction, with an explicit noise
  gate.** Today `prior_weight` is subtracted in intensity units, so scaling an `f32` image
  changes which pairs are kept. The score becomes `strength / (1 + k·|Δ|)`, with `Δ` the
  distance from the predicted centre and `k` 0.02 per px by default, the form that
  `best_edge_pair` uses for its width. Today's penalty also hides a noise floor, since it
  rejects weak pairs at `min_score = 0`, so the gate must be stated separately. In a trial
  without the gate, none of 26,920 samples of the existing fixtures moved. On synthetic 8-bit
  scenes with noise and a rival reflection about 10% of samples moved at contrast 10–20, under
  1% from 40 up, and 24% on lines with no stripe.
- **Use the laser's noise estimate for that gate.** `laser/rival.rs` estimates the noise of a
  scan line, but only to judge a followed pair against a stronger one elsewhere. A step is
  found again from a contrast of about 6 times the noise. What remains wrong is a very dim
  stretch beside a reflection more than 32 times as strong, and lines without any stripe,
  where noise still passes at `min_score = 0`. A wide bright area beside a faint stripe makes
  every line be searched whole: 512 columns of 1280 px take 3.8 ms instead of 0.4.
- **For 0.5: measure the laser's `max_jump_px` from the last centre.** It is measured from the
  bright spot of the current line, unlike its documentation, so a brighter reflection inside
  the window takes the stripe (55 wrong lines of 200 with one 15 to 28 px away). Measuring
  from the last centre cures that, but at the default of 8 px it loses steep slopes: at 12 px
  per line the right lines fall from 160 to 29 of 200. It needs a prediction of the slope.
- **Decided for 0.5: `Map::projective` takes `w > 0` as the visible side.** Today it maps both
  sides of the horizon, because a homography's sign is arbitrary, so a destination that
  crosses it shows mirrored content. `homography_plane_to_image` already keeps the depth's
  sign. A caller with an estimated homography, usually normalised to `h33 = 1`, must orient
  it, which goes into the migration table.
- **A distractor within about 2 px of a bead's edge merges with it.** The edge detector
  sees one edge, so `clearance` never sees the distractor, and the width reads about
  0.4 px short ([`docs/bead.md`](../bead.md)). A fix needs a profile-shape check, such as
  edge symmetry, or a two-edge model. Coupled pairing reads the same biased wall: the merge
  happens in the derivative, before any choice between edges.
- **Decided for 0.5: report the quality of a lock, never claim one.** On DamSegment cracks,
  most calls that fail to lock still report a high support. The structure followed instead is
  measured as well as the crack itself, so no signal found so far certifies a call. The best
  one is the coupled path's mean evidence; the path's margin flags a parallel line but does
  not separate wrong locks on cracks. Report support and path evidence side by side, and
  document a gate on both with its false-accept rate. Coupled wrong locks are mostly partial,
  with the departures concentrated at the ends, so evidence per station is worth a study
  first. A check against the previous frame's contrast and width waits for a consumer with
  sequences. Numbers:
  [bead evidence](../evidence/bead.md#real-data-bead-tracking-on-damsegment-cracks),
  [coupled pairing](../../tools/bead_eval/README.md#choosing-both-walls-along-the-curve).
- **Decided: per-station pairing and three passes stay the bead tracker's defaults.** The
  evidence is split. On DamSegment's test split, coupled pairing with one pass locks more
  often and accepts fewer wrong locks
  ([numbers](../../tools/bead_eval/README.md#the-librarys-operator)). On the fixtures of
  `tests/bead/basins.rs` it gives up capture range: more than 10% in 5 of 16 basins with
  three passes, and in 14 of 16 with one, where a bump of σ 15 px converges from 2.3 px instead of 15.5 px. A default must survive a
  poor prior, so the choice stays with the caller. **To do:** add a coupled variant of the
  basin test, record its numbers in the bead evidence, and state the trade in the
  [guide](../bead.md), which recommends one coupled pass without naming the lost capture
  range. **Open:** a second and third coupled pass lock slightly less often on dev. The cause
  is untested; one candidate is that each pass re-centres the window on the chosen line.
  Keeping the first pass's window centre may help, and needs a prototype scored on the basins
  and on the dev split.
- **The bead tracker's stopping rule stays: every correction below 0.05 px.** On real cracks it
  almost never holds at the default three passes, and `PassLimit` is the honest answer there:
  the curve keeps moving by a fraction of the stations' scatter and reaches no fixed point in
  10 passes. A looser rule, an rms correction below `max(tol_px, tol_rel · residual rms)`,
  either reports `Converged` for curves that still move, or (`tol_px` 0.01, `tol_rel` 0.1)
  stops about 3% of the per-station calls and no coupled one within three passes. At
  `tol_px` 0.05 it also hides a local error. Numbers:
  [when the loop stops](../evidence/bead.md#when-the-tracking-loop-stops). **Open:** in 40% of
  the coupled calls the curve moves back and forth between passes. The cause is untested.
- **`MeasureArc` obliquity** is checked against the arc tangent, which is right for
  features crossing the arc. A mode that measures the arc's own edge would check the radial
  direction.
- **`Curve::nearest` is a linear scan** of every segment, twice. Trigger: a consumer that
  queries a dense curve many times; it needs a spatial index or a start from the previous
  answer.
- **`Curve::frames` has one curvature estimator:** the turn between the neighbouring
  vertices' tangents, which is the bead tracker's. It needs fine sampling, and its noise
  grows as the spacing falls unless the window grows with it
  ([performance](../evidence/curve.md#planar-curve-geometry)). A fit-based estimate over the
  window is the alternative.
- **`Curve::offset` checks every span against each source segment within `|d|`** of it,
  found on a uniform grid: the cost is the span count times `2|d|/h` at spacing `h`
  ([performance](../evidence/speed.md#speed)).
  Consecutive segments on a gently curving stretch cannot invalidate each other, so a
  pass that skips them, or a coarser test against chains of segments, would make it
  near linear. Trigger: a consumer offsetting dense curves by many spacings in a frame
  budget.
- **`Curve::offset` has no end caps and no repair.** An open curve's offset ends square
  across, and invalid stretches are reported, not trimmed or bridged; `valid_pieces` is the
  only post-processing. Trigger: a consumer that needs a closed stroke outline or a
  trimmed tool path.

- **`fit_similarity` with RANSAC can collapse onto one scene point.** When 18 of 30 matches
  end on one scene point and 12 are exact at scale 1, it returns scale 0.0003 with 18 inliers:
  a model that shrinks every point to one place fits them all. A bound on the scale, or a
  consensus counted by distinct scene points, would exclude it.
- **For 0.5: near-coincident views invent a rotation** (`metric/rig/solve.rs`). The rotation is
  held only when the lift points lie within 1e-6 mm of their mean. Two views with 0.05 px of
  noise give a rotation rms of 49° at 0.1 px between the points and 3.5° at 1 px. Hold it when
  its σ from the solve exceeds the prior's, or solve with the prior as an observation.
- **For 0.5: read the rig export of calibration-rs 0.10.** Its cameras are typed parameter
  blocks: projection, distortion, sensor and intrinsics. A tilted (Scheimpflug) sensor, which
  both layouts can carry and the importer refuses, needs a sensor model in `CameraModel`.

## Edges

- **`Edge1DDetector` gives several equal edges on a linear ramp longer than its kernel.** A
  ramp of 16 px gives three, none at its centre.
- **One huge finite pixel changes the segments of `LsdDetector`.** The bins that order the
  seeds span up to the largest gradient, so with a value of 1e30 in an 8-bit range all others
  share one bin. A high percentile as the top of the range would hold, but it moves results.
- **`gaussian` from σ = 8 spreads one bad pixel over the image.** The box cascade keeps
  running sums, so a NaN makes every pixel to the right of and below its neighbourhood NaN,
  and one `f32::MAX` pixel ruins distant ones there.
- **`ProfileSampler` panics on a station from about 1e17 px** away from the image. It documents
  that only a non-finite station is an error, so the samples should be `None`.
- **`LabelGrid::at`** in `segment/boundary.rs` indexes in `i32`, which overflows above 2³¹
  pixels.
- **The default caliper derivative locks to the pixel grid.** A bilinear profile's
  derivative has knots at the pixel boundaries, so the default strip locks in the phase
  sweep at every blur. `Derivative::Continuous` does not at larger σ (ADR-0021), but costs
  more, and at the default σ = 1 px it has a worse unblurred step bias and locking
  ([performance](../evidence/edges-and-calipers.md#continuous-profiles)). So
  `Derivative::DerivativeOfGaussian` is the default and `Continuous` is opt-in.
- **`SubpixRefine::Centroid` locks** when the derivative peak is wider than its window: the
  truncated window pulls the centroid to the peak sample. A radius of at least 3× the
  response's σ keeps the locking index near that of the parabola
  ([edges and calipers](../evidence/edges-and-calipers.md)). A window that follows the response width, or a baseline subtracted
  before the centroid, would remove the need to choose it.
- **Decided for 0.5: `Edge1DDetector` drops responses below the signal's rounding floor.**
  At its default thresholds of 0, a clean step also yields edges of strength 1e-7. The floor
  follows from the signal's magnitude and `f32` precision, so no real edge is lost.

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

Similar-looking code that is deliberately separate: the 1-D kernels and the medians differ
in precision and tie order, and the polarity enums name different things. Merging them
moves results or meaning.

- **Two conversions from a 4x4 matrix to a `Pose3`.** `pose_from_numpy` in the Python
  bindings and `import_table_calibration` each check the matrix and take the nearest
  rotation. For 0.5, make one public conversion and use it in both.
- **Breaking API alignment, for 0.5.** Do these together, with migration notes and binding
  parity:
  - "Nothing found" and "bad config" have several forms. `Caliper::measure` returns a typed
    rejection, but `measure_pairs` drops it, also for a caliper that can measure nothing
    (`RejectReason::InvalidConfig`). `ShapeMatcher::find` and `LsdDetector::detect` return an
    empty list for an invalid config. `corr::find` returns `Err(Degenerate)` when nothing matches.
    `LaserSample` uses `valid: bool` with a sentinel centre. `watershed` panics on a seed
    outside the image. ADR-0006 gives the rule: absence is a result, a bad config an error.
  - Configs are validated when set by the trackers, and per call by the detectors and by
    `Caliper`, whose constructor returns no `Result`.
  - `CcLabel` is `u32` with background 0; `watershed` and `grow_regions` return `i32` with −1
    and count from 0, so their output does not feed `blob_features` or `boundaries`.
  - `ShapeMatch`, `Fit`, `MetrologyResult`, `MeasureEdge`, `BlobFeatures`, `CorrMatch`,
    `LaserLine` and `Edgel` are not `#[non_exhaustive]`.
  - `ComponentStats::bbox` and `BlobFeatures::bbox` span pixel centres, so the box is one
    pixel short when used as an ROI, and `MinAreaRect` disagrees with it.
  - `MetrologyObject::caliper_len` and `caliper_width` are half-lengths.
    `Ellipse2f::contains(p, tol)` tests nearness to the boundary.
  - `EdgeTracker::track` takes a `Curve` and an optional mask; `BeadTracker` takes points and
    has a second method for the mask.
  - `best_edge_pair`, `DoGKernel1D` and the tiled `DirectionField` look internal.
  - `Connectivity` lives in `contour`, so `segment` depends on it. It belongs in
    `vm-primitives`.
  - `corr` names one concept two ways. `min_score` is `f32` in `TranslationConfig` and
    `DisplacementConfig` but `Option<f32>` in `CorrConfig`, and levels are `max_levels` and
    `max_image_levels`. Invariant 10 says `Option` for no floor.
  - Python reports failure three ways: `fit_circle`, `fit_line` and `fit_ellipse` return
    `None`, `fit_rigid` raises `ValueError`, and calipers raise `MeasureRejected`.
  - Python takes connectivity as an `int` in `label_components` and `boundaries`, and as a
    `str` in `build_contour_graph`.
  - Derivative names differ: `"dog"` and `"smooth_central"` in Python,
    `"derivative_of_gaussian"` and `"smooth_then_central"` in the npm package.
  - Some Python arguments do nothing or differ from Rust. `Edge1DDetector(sigma)`,
    `LaserExtractor(sigma)` and their `set_sigma` are replaced by `config.sigma` on every
    call. `adaptive_threshold` defaults `offset` to 5, and Rust defaults to 0. `Segmenter`
    requires arguments that the free functions default.
  - `watershed` names its input `gradient`, but any relief works.
  - `Fit` has no status. It should tell apart a fit that converged, one that ran out of
    `max_iters` and an ellipse whose major axis stopped at its limit of 100 point spreads.
    It matters for ellipse arcs under about 60° and for robust losses with a small budget.
    The field breaks struct literals.
- **A short strip constructor in Rust,** taking endpoints and width with automatic
  sampling, as Python has. Additive.
- **A `ContourGraph` edge has no conversion to a `curve::Curve`,** so a caller copies points
  to get arc length, frames or offsets.
- **`solve3` in `fit/circle.rs`** is a 3×3 solve that nalgebra provides (ADR-0002). nalgebra
  may change the last bits, so replacing it needs an equivalence test.
- **Allocation per call.** `segment`, binary `morph`, `chamfer_distance` and
  `build_graph_from_edgels` allocate their scratch on each call and offer no workspace, which
  invariant 6 asks for.
- **Long functions.** `build_graph_from_edgels`, the edge tracker's `run`, the similarity
  `estimate` and the matcher's `run` are 200 lines or more. Split each when it is next changed.
- **Invariant 19 is partially open.** Integer-specific operations in `morph`, `segment` and
  `filter` take `u8` only, until multi-depth callers arrive.
- **`sample_bilinear` panics** on an empty image with a non-constant border, and
  `edge::conv1d` asserts. Invariant 8 asks for `Result`; both are inner-loop functions, so the
  panic is at least to be documented.
- **`filter` large-σ cascade vectorisation.** Box width at radius ≥ 8 on NEON and ≥ 4 on AVX2
  plus a vectorised three-box cascade (`gaussian` above σ = 8).
- **Rows are missing from the [speed page](../evidence/speed.md#speed),** because their
  operators changed and an idle machine is needed to time them: `fit_ellipse`, `corr::find`,
  `corr::displacement`, `laser_line_to_profile`, `RigPoseEstimator::smooth` and
  `Curve::frames`, and the smoother of the bead and edge trackers. The benches exist.
- **The weekly audit reads only the root lock file.** The lab shell, the playbook and the two
  tools with their own `Cargo.lock` are not checked for advisories or licences.

## Cross-correlation

- **`corr::find` with rotation can return an angle 3.8° off** at a score of 0.96: 3 of 192
  poses on a smooth synthetic texture, with 64 px and 65 px square templates. The position is
  then 0.4 px off; the other poses are within 1.2°.
- **`displacement` needs a status for a window cut off by the image edge, for 0.5.** A
  placement at the configured search radius is checked one pixel further out, but one at the
  image edge cannot be. When the content has left `curr`, the best remaining placement comes
  back as `Ok`, often with a high score. Rejecting every placement at the edge would also
  reject true ones, so the result needs a status, as `Translation` has. It breaks
  struct literals of `Displacement`. Until then the rustdoc, the stub and the
  [guide](../bead.md#from-frame-to-frame) state the limit.
- **`corr::find` loses copies where the scene resembles the template.** In scenes that repeat
  the template's own pattern, with another texture on it, it finds 36 of 120 exact copies, at
  all of 32, 64, 96 and 128 px. `max_image_levels: 1` finds all 120, at 0.1 to 2 s per call. On
  unrelated texture it finds 95% of the copies above the floor; the rest are mostly windows of
  16 to 32 px on texture blurred by 4 px or more. The coarse level decides: many places
  correlate there almost as well, and only `beam_width` of them go on.
- **With `rotation`, `corr::find` loses copies on unrelated texture.** With four turned copies in a
  900×700 scene at a texture blur σ of 0.7 or 1 px, it finds 21 to 25 of 32 for 64 px templates,
  18 to 22 for 128 px and all for 96 px. The coarsest level is 8 px for the first two and 12 px
  for the third. One level less finds all, at 10 to 20 times the time for 64 px and 2 to 3 times
  for 128 px. So a coarsest level of 12 px or more with rotation is the candidate for the
  default. Decide it with the speed of small templates below.
- **Small templates with rotation are slow, for corrmatch 0.3 in 0.5.** The coarsest level keeps
  8 px, so a 31 px template is swept over all angles at half resolution: about 7 s in a
  2048×1536 image. Measure also an engine floor of 0 for ZNCC: it kept the recall at 10 to 20%
  less time.
- **`TranslationEstimator` compares `min_margin` with the smallest margin of all pyramid
  levels.** A coarse level can reject a match that is unique at full resolution. Measure how
  often before changing it: the check also catches repeated texture.
- **The pose audit at scale.** corrmatch 0.3 has scale search,
  `u16` and `f32`; the migration is scheduled for 0.5. Afterwards `pose_audit`'s ZNCC
  cross-check can cover scaled poses.

## Lab

- **Colour becomes grey with different weights.** The browser server (Pillow's `convert("L")`,
  `store.py`) maps pure red, green and blue to 76, 150 and 29; the desktop (`to_luma8`,
  `state.rs`) to 54, 182 and 18. A colour file therefore measures on different pixels in the
  two apps.
- **The contour inventory renders every row.** Hundreds of rows are fine. Thousands, at a
  low `min_contrast`, need windowing or a visible cap. The canvas does not share the limit:
  stage2d's `PolylineSet` draws batched paths and picks through a spatial index.
- **`ContourOut` drops free data:** per-point strengths and the junction node ids. Add them
  if a question needs them.
- **Desktop distribution is unsigned.** A real distribution needs a signing identity and
  macOS notarization.
