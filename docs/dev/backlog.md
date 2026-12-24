# Backlog

Known debt and unscheduled features. Each item has enough context to be picked up cold.
When an item is scheduled it moves to [`roadmap.md`](roadmap.md); when it lands it is
deleted here. An item marked **Decided** keeps its reasoning here until it lands. Measured
numbers live in [`performance.md`](../performance.md) and [`evidence/`](../evidence), not here.

## Shape matching

- **A model of few points matches at a wrong place with a high score.** Seen on the fundus in the
  [reduced photographs](../evidence/reduced-photographs.md), below 160 model points. Edges in one
  direction leave the pose free along them, which is the likely cause and not yet shown. Report how
  well the points fix the pose, or refuse such a model.

- **The coarse search loses a part whose score map is a ridge.** With under 24 points on the top
  level, or a partly hidden part, the ridge can have its 3-D maximum more than a descent window away
  from the part ([evidence](../evidence/matching.md#real-data-how-often-a-search-loses-the-part)).
  A bead taught on a panel, with 11 points there, was lost on [9 of 92 parts](../evidence/repeatability.md#what-fails).
  Remedies measured on every second frame, for models with under 24 top points:
  - When nothing is found, descend from the maxima over `(x, y)` of each single angle, which the
    top sweep can collect on its way. On the other frames, in 18 of the 23 folders, the losses fell
    from 25 to 11 of 2180 searches, and the empty results among them from 18 to 4. With the part
    present the search took 0.4% more instructions. It is not in, because it added one false match
    in 1120 searches of unrelated photographs, with a model that already matched 31 of the 40.
    Wrong poses above `min_score` stay.
  - The same maxima always: 19 losses instead of 59 of 1412 searches, and 1 to 55% more
    instructions with the part present.
  - A second search from a finer level when nothing is found: 42 losses instead of 59, but up to
    60 times the instructions without a part, and 59 false matches instead of 42 in 184 searches.
  - No level under 24 points: about 14 times the instructions.
- **One huge pixel hides every part with `Contrast::FractionOfRange`.** The threshold is a share
  of `max − min` over the finite pixels, so a single value of 1e4 in an 8-bit range loses the
  part. A percentile range holds, at about 10 times the cost of the min/max pass, but it moves
  every threshold. As it does not make a value transfer either, robustness is its only gain.
- **`Refinement::SingleFit` beside a step 2 to 6 px outside the outline** has a median error of
  0.035 px, and 0.033 at a blur of σ 3 px. Its last passes reach 2 px along the normal, where
  `LeastSquares` reaches 1: try a last pass at 1 px.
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
- **Point-collapse score inflation at `scale < 1`.** Pinned by a test; the rejected fixes
  and what a fix must satisfy are in [ADR-0013](adr/0013-scale-invariance.md).

## Measurement

- **The covariance of `fit_rigid` and `fit_similarity` is not corrected for a robust loss.** It
  is the weighted residual sum over `n − p`, which for a line or a circle states a fifth too little
  at a Tukey radius of 3.5 σ ([ADR-0026](adr/0026-dimensions-and-their-uncertainty.md)). Take the
  variance from `fit/uncertainty.rs`; the pose rows of the accuracy suite move.
- **A robust fit through few points can keep an outlier** and lands far off, with and without
  RANSAC ([evidence](../evidence/dimensions.md#outliers-among-few-points)). An exhaustive start
  over all minimal subsets is cheap for 10 to 15 points: 120 triples for a circle through 10.
- **A caliper reads a small round edge too far inside**, by about σ²/2r of the smoothing: 0.02 px at a
  radius of 30 px. It is known, so it could be corrected or stated.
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
  the cause before choosing a remedy. The
  [reduced photographs](../evidence/reduced-photographs.md) show it too, a smaller one without
  noise, and wrong answers on the fundus at 3 grey levels.
- **`displacement` can be wrong when all contrast lies in the outer 2 px of the window.** On a
  photo of a circuit board, reduced 4 times, a 32 px window read (−1.14, −0.46) for a true shift
  of (−0.50, −0.25), with a score of 0.94. Taking the border gradients from the image, or
  refusing a step that lowers the correlation, did not help overall.
- **Similarity is not yet promoted.** Its recalibrated check raises coverage on the
  development sequences, but its reciprocal-closure p95 there is worse than translation's (more,
  and harder, pairs accepted), and the held-out evidence is thin. It stays behind
  `corr-experimental`; promotion needs closure no worse than translation's on accepted
  pairs and a held-out run.
- **The laser takes the edge of a stronger parallel step for the stripe's**, 5 to 7 px from its
  centre, and reports a wrong centre instead of a gap ([laser guide](../laser.md#what-it-gets-wrong)).
  The edge is as strong as the stripe's, so no comparison of strengths can tell. The width of the
  pair jumps, which a check against the last lines' width could see.
- **With its default settings the laser reports a stripe on most lines without one**, and on more of
  them than 0.4.4 beside brightness steps. `min_lead` 3 prevents most of that. **Decided:** it stays off
  by default, because it loses a strong stripe among a few reflections or on grooves, on every line. A
  default needs a check that neither a reflection nor a groove can trip.
- **The laser gives up a stripe at a step beyond `max_jump_px`** and searches again after 6 lines, where it
  can find a reflection. A search on the same line, held to the strength and the width of the
  stripe before the step, could avoid both.
- **With a sparse or uneven noise the laser's `min_lead` lets up to half of the empty lines report a
  stripe**, because a few noisy pairs have no rivals. Any estimate of the noise tried so far lost
  strong stripes where something else than noise spoiled it.
- **A caliper strip without `samples` can lose its last sample.** The end points of a strip 24 px
  long are rounded to `f32`, and where that makes it a hair shorter it gets 24 samples, 1.04 px
  apart, instead of 25. Edges are then up to 0.036 px from those of the rect that covers the same
  pixels, and a strip that turns can change between the two. Allowing for the rounding in
  `Placement::profile_len` corrects it, but samples exactly 1 px apart lock more to the pixel
  grid: the worst bias of `strip_default_sigma2.5` rises from 0.039 to 0.060 px, over its envelope
  of 0.059. Decide it together with the locking.
- **The end points of a strip change its amplitude by up to 0.6%.** The smoothing kernel is
  `ceil(3σ)` samples long, and rounded end points can put the spacing a hair under 1 px, which
  adds a sample. Positions move by 4·10⁻⁶ px. Taking a spacing within 10⁻⁴ of `step` for `step`
  corrects it and changes the pinned caliper output (`tests/caliper_bits.rs`).
- **A distractor within about 2 px of a bead's edge merges with it.** The edge detector
  sees one edge, so `clearance` never sees the distractor, and the width reads about
  0.4 px short ([`docs/bead.md`](../bead.md)). A fix needs a profile-shape check, such as
  edge symmetry, or a two-edge model. Coupled pairing reads the same biased wall: the merge
  happens in the derivative, before any choice between edges.
- **A tracked bead cannot be told from another line.** The best gate, on support and path
  evidence, accepts 32% of the calls that left the crack on DamSegment
  ([numbers](../../tools/bead_eval/README.md#the-librarys-operator)). A check against the
  previous frame's contrast and width waits for a consumer with sequences.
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
- **The error of a level stripe between two pixel rows is not in the stated deviation of a profile.**
  All samples of a level face share it, about 0.04 px, so a fine stripe without speckle states half of
  its real scatter ([evidence](../evidence/profiles.md#steps)). The guide asks for an allowance. The
  extractor would have to state it for each sample.
- **`Profile::end_of_face` cannot tell a rounded edge or a dark stain from a sharp edge.** The gap is
  then wrong and sure of it ([evidence](../evidence/profiles.md#wrong-and-sure-of-it)). A test of the
  last samples for a bend, or of the fall of the brightness against the blur, could refuse them.
- **`Profile::extremum` fits a parabola afresh at every sample**, so its time grows with the width.
  Running sums would make it linear.
- **For 0.5: read the rig export of calibration-rs 0.10.** Its cameras are typed parameter
  blocks: projection, distortion, sensor and intrinsics. A tilted (Scheimpflug) sensor, which
  both layouts can carry and the importer refuses, needs a sensor model in `CameraModel`.

## Edges

- **The strongest edge is sometimes the wrong one** where a rival is near and
  the contrast low: [crowded edges of the fundus](../evidence/reduced-photographs.md). The likely cause, not tested, is that the choice between two
  near-equal edges changes with the phase and the noise. A flag for a rival of similar strength
  would show it.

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
  - `LaserLine` is not `#[non_exhaustive]`, and its `points` can disagree with its `samples`.
  - `Edge1DDetector` panics on a config that `Edge1DConfig::validate` refuses, and its
    `set_sigma` is overridden by every call. Return a `Result` and drop `set_sigma`; the callers
    in `laser` change with it.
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

- **`corr::find` still loses some copies where the scene resembles the template**: up to 9%
  of the turned ones for templates of 24 to 48 px ([table](../evidence/correlation.md)), with
  the wide beam too. Try one level less for the second search.
- **A search in doubt scans the coarsest level twice**, because corrmatch cannot widen a search
  that it has done. With rotation that scan is most of the time for small templates. It needs a way in corrmatch to
  go on with more candidates.
- **corrmatch's scale search is not exposed.** `corr` would need a range in
  `CorrTemplateConfig`, a switch in `CorrConfig` as for rotation, a `scale` in `CorrMatch`, and
  default steps with a measured recall, error and time. Decide first when it is better than
  `matching`, whose scale search tolerates occlusion, and than resampling the template at an
  estimated scale ([ADR-0013](adr/0013-scale-invariance.md)).
- **Templates whose shorter side is just under 24, 48, 96 px stay the slow ones.** corrmatch
  keeps 12 px on the coarsest level, so 47 px is searched at half resolution and 48 px at a
  quarter. Most of the time goes to its correlation loop, so more speed has to come from there.
- **Three Lucas-Kanade steps are too few on texture of little contrast in one direction.** On one
  [photographed patch](../evidence/reduced-photographs.md) half of the `displacement` results are
  more than 0.5 px off, and a quarter with 30 steps. Stop on the size of the step, with a limit.
- **`corr` does not say when a template fixes its position in one direction only**, as on a straight
  edge. The match along it is arbitrary, at a high score. The refiner's normal matrix knows; it
  needs a status or a covariance in `CorrMatch`.
- **`displacement` takes `u8` only.** `corr::find` takes `u16` and `f32`, and both share a refiner
  that is generic. The signature, the bindings and the lab are what is left.
- **`TranslationEstimator` compares `min_margin` with the smallest margin of all pyramid
  levels.** A coarse level can reject a match that is unique at full resolution. Measure how
  often before changing it: the check also catches repeated texture. On
  [reduced photographs](../evidence/reduced-photographs.md) 34% (parts) and 50% (fundus) of the
  patches give no result, on the development split mostly as `Ambiguous`.
- **The pose audit at scale.** corrmatch now has scale search, so `pose_audit`'s ZNCC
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
