# Backlog

Known debt and unscheduled features. Each item has enough context to be picked up cold.
When an item is scheduled it moves to [`roadmap.md`](roadmap.md); when it lands it is
deleted here. An item marked **Decided** keeps its reasoning here until it lands. Measured
numbers live in [`performance.md`](../performance.md) and [`evidence/`](../evidence), not here.

## Shape matching

- **A wrong pose of 0.95 or more can still hide a part**, and a model whose position is held by few points
  still matches in wrong places: `constraint` reports it and `find` returns the match
  ([evidence](../evidence/matching.md#few-points-on-the-coarsest-level)).
- **One huge pixel hides every part with `Contrast::FractionOfRange`.** The threshold is a share
  of `max − min` over the finite pixels, so a single value of 1e4 in an 8-bit range loses the
  part. A percentile range holds, at about 10 times the cost of the min/max pass, but it moves
  every threshold. As it does not make a value transfer either, robustness is its only gain.
- **`Refinement::SingleFit` beside a step 2 to 6 px outside the outline** has a median error of
  0.035 px, and 0.033 at a blur of σ 3 px. Its last passes reach 2 px along the normal, where
  `LeastSquares` reaches 1: try a last pass at 1 px.
- **Anisotropic scale.** A 5-DOF search with a different refinement Jacobian. Design it
  from scratch when a use case exists; do not bolt it onto the 4-DOF pose structs.
- **Quantized directions in the score loop.** Scoring takes 57% of a cluttered search, three
  fifths of it in the sweep, and 90% on the circuit board. Blocks of constant width have taken 27% and 40% of the
  instructions of these searches away, with identical scores. i8 directions with i16 dot
  products would cut more, but the scores stop being bit-comparable to f32. Do it as its own change with a
  documented tolerance policy.
- **Gradient tiles are built on one thread.** With four threads they are the largest part left of a search
  in clutter. `TiledField` would have to hand out its tiles as separate slices.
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
  an estimate of 0.706, comes back at 0.794 with a score of 0.999. The refinement turns the disc,
  whose normals pass for a small rotation, and a good fit counts as diverged. In a trial that took such
  a fit again without the rotation, the errors on discs of 4 to 7 px fell from 15 of 432 to 0.
- **Point-collapse score inflation at `scale < 1`.** Pinned by a test; the rejected fixes
  and what a fix must satisfy are in [ADR-0013](adr/0013-scale-invariance.md).
- **`resample_at(1.0)` often loses the part on its own image.** At the default `min_score` the resampled model finds
  it for 43 of 144 patches of 50 to 180 px on six photographs, where the taught model finds nearly all. A search at 0.2 found the right
  place for 10 of 13 misses, at scores of 0.57 to 1.00, so the coarse levels, which are made by moving the
  level-0 points, probably lose it. `find_scale_invariant` builds on it.

## Measurement

- **A Tukey line through 5 or more points on an arc can rest on 2 of them**, `Converged` and with residuals of
  0. Four points are an error. The fit should need more points than determine the line.
- **A caliper that lies wholly outside the image also names `full_scale`** in its hint. It read only border fill, so
  the reason is its place, not the threshold.
- **`RibbonCapper` gives `weak` without a hint on an image of 0 to 1.** Calipers and trackers name `full_scale` there.
- **`contour_deviation` searches the whole nominal contour for every station**, by `Curve::nearest`, so its time grows with the
  square of their number: 2.7 s for 20,000 points. Stations come in order, so each search could start at the last one.
- **A caliper reads a small round edge too far inside**, by about σ²/2r of the smoothing: 0.02 px at a
  radius of 30 px. It is known, so it could be corrected or stated.
- **Translation's default bias floor is a tolerance, not a calibration.** On the private
  strips most regional disagreement is real model error: it far exceeds the local
  covariance, part of it is a rotation, and part is
  not. The calibrated minimum floor (at most 1% false rejects of true translations)
  halved coverage; the default tolerates more, and coverage is still below a fixed
  limit's on some sequences ([performance](../evidence/registration.md#registration-calibration-the-regional-check)). Pairs that
  converge only under the floor are accepted with wider closure. The remedy is a model
  of the departure, not a looser gate.
- **The regional covariance ignores a caller's band-pass.** Residuals of DoG-filtered
  images are spatially correlated, so the local covariance is optimistic by a roughly
  constant factor; the bias floor covers it at the stated noise, but false rejects grow
  with heavier noise ([registration](../evidence/registration.md#registration-calibration-the-regional-check)). An effective-sample-size correction of
  the covariance would make the test noise-independent.
- **`TranslationEstimator` keeps a phase bias of 0.01 px on fine texture** (blur of σ 1 px), with noise and
  without. It is the error of the four-point weights. A kernel of six points or a B-spline would lower it, and cost
  time and pixels beside masks ([kernels](literature.md#registration-without-phase-bias)).
- **`displacement` can be wrong when all contrast lies in the outer 2 px of the window.** On a
  photo of a circuit board, reduced 4 times, a 32 px window read (−1.14, −0.46) for a true shift
  of (−0.50, −0.25), with a score of 0.94. Taking the border gradients from the image, or
  refusing a step that lowers the correlation, did not help overall.
- **The laser takes the edge of a stronger parallel step for the stripe's**, 5 to 7 px from its
  centre, and reports a wrong centre instead of a gap ([laser guide](../laser.md#what-it-gets-wrong)).
  The edge is as strong as the stripe's, so no comparison of strengths can tell. The width of the
  pair jumps, which a check against the last lines' width could see.
- **Grooves across the laser's lines count as a stripe** where there is none: up to 98% of the lines on ripples of 15 px.
- **Dashes on one course do not support each other** over gaps longer than `max_gap_lines`, so a stripe of dashes shorter than `min_lines` is lost.
- **A reflection brighter than the stripe takes its place**, and so does a fainter one where the stripe is dimmer than it for 12 lines or more
  ([laser guide](../laser.md#how-the-stripe-is-chosen)). One image cannot tell them apart. A region of interest per line, from a nominal position, could.
- **A faint stripe is lost beside a noisier part of the line** when it is no stronger than the strongest noise there: at 10 times its own noise, with 8 times that noise beside it, 73% of the lines were found while noise did not
  count as light, and 6% now.
- **A fainter reflection takes the place of a stripe with high ribs or tight bends** ([limits](../laser.md#how-the-stripe-is-chosen)), since each jump and kink costs.
- **A stripe that begins late and is dark on every third line goes to a reflection of 15%**, since it is never on three lines in a row.
- **Many hot pixels or strong noise lose a faint stripe.** Hot pixels of 255 at random places, from 1% of a line of 300 px and 0.35% of one of 2000 px beside a
  stripe of 15 to 25. Noise, at a stripe of 3 times its σ: on 2000 px 33% of the lines are right, where 0.5.0 had 63% right and up to 26% wrong. From 3.5 times on it is no worse than 0.5.0.
  A single fixed column brighter than the stripe takes its place, as in 0.5.0.
- **No test pins the exact values of `SAME_LIGHT` and `LIT_LINES`** in the laser's path: 1.2 to 3, and 4 lines, pass too.
- **The laser's path is slow with extreme settings**: `min_lines` of 1000 with `max_gap_lines` of a million takes 12 s on 2048 lines, since each line looks back over
  up to 2000 lines.
- **Python cannot set the edge thresholds of the laser.** With thresholds above the noise a clean stripe costs an eighth
  ([evidence](../evidence/edges-and-calipers.md#choosing-the-stripe)).
- **The laser's path keeps one slope per candidate**, that of its own best path, so its best path is not exact in the slope.
  No scene was found where it matters.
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
  corrects it.
- **A distractor within about 2 px of a ribbon's edge merges with it.** The edge detector
  sees one edge, so `clearance` never sees the distractor, and the width reads about
  0.4 px short ([`docs/ribbon.md`](../ribbon.md)). A fix needs a profile-shape check, such as
  edge symmetry, or a two-edge model. Coupled pairing reads the same biased wall: the merge
  happens in the derivative, before any choice between edges.
- **A tracked ribbon cannot be told from another line.** The best gate, on support and path
  evidence, accepts 32% of the calls that left the crack on DamSegment
  ([numbers](../../tools/ribbon_eval/README.md#the-librarys-operator)). A check against the
  previous frame's contrast and width waits for a consumer with sequences.
- **`Image::resize_zeros` clears only the pixels that it adds.** Its documentation promises an
  image of zeros: an 8×6 image of sevens resized to 4×5 stays all sevens. The library's own
  callers overwrite every pixel.
- **`RibbonCapTuning::rays` has no upper limit that keeps an end fast.** 10,000 rays take 0.8 s
  and 100,000 take 52 s, where the default is 61. Refuse a count that means nothing on any end.
- **Decided: per-station pairing and three passes stay the ribbon tracker's defaults.** The
  evidence is split. On DamSegment's test split, coupled pairing with one pass locks more
  often and accepts fewer wrong locks
  ([numbers](../../tools/ribbon_eval/README.md#the-librarys-operator)). On the fixtures of
  `tests/ribbon/basins.rs` it gives up capture range: more than 10% in 5 of 16 basins with
  three passes, and in 14 of 16 with one, where a bump of σ 15 px converges from 2.3 px instead of 15.5 px. A default must survive a
  poor prior, so the choice stays with the caller. **To do:** add a coupled variant of the
  basin test, record its numbers in the ribbon evidence, and state the trade in the
  [guide](../ribbon.md), which recommends one coupled pass without naming the lost capture
  range. **Open:** a second and third coupled pass lock slightly less often on dev. The cause
  is untested; one candidate is that each pass re-centres the window on the chosen line.
  Keeping the first pass's window centre may help, and needs a prototype scored on the basins
  and on the dev split.
- **The ribbon tracker's stopping rule stays: every correction below 0.05 px.** On real cracks it
  almost never holds at the default three passes, and `PassLimit` is the honest answer there:
  the curve keeps moving by a fraction of the stations' scatter and reaches no fixed point in
  10 passes. A looser rule, an rms correction below `max(tol_px, tol_rel · residual rms)`,
  either reports `Converged` for curves that still move, or (`tol_px` 0.01, `tol_rel` 0.1)
  stops about 3% of the per-station calls and no coupled one within three passes. At
  `tol_px` 0.05 it also hides a local error. Numbers:
  [when the loop stops](../evidence/ribbon.md#when-the-tracking-loop-stops). **Open:** in 40% of
  the coupled calls the curve moves back and forth between passes. The cause is untested.
- **`MeasureArc` obliquity** is checked against the arc tangent, which is right for
  features crossing the arc. A mode that measures the arc's own edge would check the radial
  direction.
- **`ImageToPlane::calibrated` gives wrongly scaled lengths, without an error, for a plane whose normal has not
  the length 1.** Refuse such a plane, or normalise it.
- **`Curve::nearest` is a linear scan** of every segment, twice. Trigger: a consumer that
  queries a dense curve many times; it needs a spatial index or a start from the previous
  answer.
- **`Curve::frames` has one curvature estimator:** the turn between the neighbouring
  vertices' tangents, which is the ribbon tracker's. It needs fine sampling, and its noise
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

- **The error of a level stripe between two pixel rows is not in the stated deviation of a profile.**
  All samples of a level face share it, about 0.04 px, so a fine stripe without speckle states 0.6 of
  its real scatter ([evidence](../evidence/profiles.md#steps)). The guide asks for an allowance. The
  extractor would have to state it for each sample.
- **`Profile::end_of_face` cannot tell a rounded edge or a dark stain from a sharp edge.** The gap is
  then wrong and sure of it ([evidence](../evidence/profiles.md#wrong-and-sure-of-it)). A test of the
  last samples for a bend, or of the fall of the brightness against the blur, could refuse them.
- **`Profile::extremum` takes a low rib or ridge for a crown now and then**, when it stands less than
  about 10 times the scatter over its surroundings ([evidence](../evidence/profiles.md#what-has-no-crown)).
  A second fit, of two levels or two flanks to the same points, could tell them apart.
- **`Profile::extremum` fits a parabola afresh at every sample**, so its time grows with the width.
  Running sums would make it linear.
- **A calibrated tilted (Scheimpflug) sensor cannot be used.** The rig export of
  calibration-rs carries it, and the importer refuses it: it needs a sensor model in
  `CameraModel`.
- **A laser column without a stripe can give a point from noise.** Such points stand in the gap of the
  [profile figure](../profiles.md). A test of the strength against the column's own noise could drop them.
- **`InsufficientData` says "points"** also where images are missing, as in `SurfaceInspector`.
- **Millimetres for tracked curves** ([#90](https://github.com/VitalyVorobyev/vision-metrology/issues/90)): put the tracked curves
  through `metric`, and report the ratio of the path length to an external path, since views of one plane agree at a wrong height too.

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
- **Fitted contour pieces have no polarity, no covariance and no shared corners.** A width between two pieces needs all three: which side is
  bright, how certain each edge is, and where two pieces meet. On the trace photo 321 of 393 consecutive pairs of lines meet within 10 px
  (audit of 2026-12-26, not repeated), so corners could be their crossings.

## Mosaic

- **Exposure and gain compensation across cameras.** Estimate per-camera gain and offset
  from the overlap and apply them before compositing. Needs an accuracy fixture with a known
  exposure ratio.

## Testing

- **`the_stated_sigma_is_the_spread` depends on its seed**: with `PROFILE_SEED=920001` one ratio is 1.46, above the limit of 1.4. It did so before the laser's path too.
- **No measurement has been compared with a part of certified size**, and no laser scan with known
  heights exists. The next evidence should come from there, not from more drawn scenes.
- **`import_laser_plane` is not fuzzed**, unlike the other importers.

## Code health

Similar-looking code that is deliberately separate: the 1-D kernels and the medians differ
in precision and tie order, and the polarity enums name different things. Merging them
moves results or meaning.

- **A short strip constructor in Rust,** taking endpoints and width with automatic
  sampling, as Python has. Additive.
- **Allocation per call.** `segment`, binary `morph`, `chamfer_distance` and
  `build_graph_from_edgels` allocate their scratch on each call and offer no workspace, which
  invariant 6 asks for.
- **Long functions.** `build_graph_from_edgels`, the edge tracker's `run` and the matcher's `run` are 200 lines or more. Split each when it is next changed.
- **Invariant 19 is partially open.** Integer-specific operations in `morph`, `segment` and
  `filter` take `u8` only, until multi-depth callers arrive.
- **`filter` large-σ cascade vectorisation.** Box width at radius ≥ 8 on NEON and ≥ 4 on AVX2
  plus a vectorised three-box cascade (`gaussian` above σ = 8).
- **Times marked "before its last change" are to be measured again before 0.6**, on a quiet machine, all in one session: the masked translation takes
  about 1.4 times as long since (a rough comparison of two local builds on a busy machine).
- **Two scenes of the [speed page](../evidence/speed.md#a-5-mp-frame) have no benchmark**: the watershed of continuous noise and the
  translation with 1% of the pixels masked at random. Both are over 250 ms at 5 MP. Add them to `five_megapixels`.
- **`PlaneStep::angle` and `Volume::above`, `below` are `f64` without a standard deviation**, where
  `Step::angle` and `Area::above`, `below` are `Measured`. The rustdoc gives no reason.
- **Python: a rectangle has `hx` and `hy`**, but `half_size` in `MetrologyShape`, as in Rust.
- **Python: an array of the wrong type or shape does not say which argument it was**, nor does
  "size mismatch: expected 6, got 5".
- **Python: a missing file is `ConfigError` from `ReferenceModel.load`** and `OSError` from
  `load_laser_plane`.
- **`cargo deny` checks only the root workspace.** The licences of the lab shell, the playbook
  and `fuzz` are not checked.
- **CI tests on main what a pull request has just tested** ([#242](https://github.com/VitalyVorobyev/vision-metrology/issues/242)): 519 of 3,781
  runner minutes in one day. The issue has a rule that skips it, and what to watch.

## Cross-correlation

- **A search with rotation is slow for small templates on 5 MP images**: 175 to 1804 ms for templates under 96 px
  (audit of 2026-12-26, not repeated).
- **No page says which operator registers what.** `corr::find`, `corr::displacement`, `TranslationEstimator`,
  `matching` and `fit_rigid` overlap. A table by task would do.
- **`TranslationEstimator`: the shift is ill-conditioned on a clipped background.** Where much of the image is exactly 0
  or 255 the robust scale is near its floor. A relative change of 5e-6 in 1% of the pixels then moves the shift by up to
  0.09 px, and the RMS error is 0.03 px, or 0.1 px where the background is far below 0.
- **`TranslationEstimator` accepts variances above 1 px²**, in 545 of 32 175 accepted cases on small random
  images, up to 84 px². They are honest: most of these shifts are more than 0.5 px off. A status like the `NotFixed` of
  `displacement` would spare the caller the comparison.
- **`corr::find` still loses some copies where the scene resembles the template**: up to 9%
  of the turned ones for templates of 24 to 48 px ([table](../evidence/correlation.md)), with
  the wide beam too. Try one level less for the second search.
- **A search in doubt scans the coarsest level twice**, because corrmatch cannot widen a search
  that it has done. With rotation that scan is most of the time for small templates. It needs a way in corrmatch to
  go on with more candidates.
- **corrmatch 0.4.1 has a subpixel fit as accurate as ours.** On the development photographs, reduced
  4 times with `lens` and a noise of 1 grey level, its median error is 0.005 px on parts and
  0.012 px on the fundus, and that of `corr::find` 0.008 and 0.011 px (upright copies only,
  [pull request 245](https://github.com/VitalyVorobyev/vision-metrology/pull/245)). The evidence page lists the
  amplitude over the phase, which is another number.
  `find` could use it and drop its own refinement. Measure turned copies, `u16` and `f32`, and the
  time first ([ADR-0011](adr/0011-corr-delegates-to-corrmatch.md)).
- **corrmatch's scale search is not exposed.** `corr` would need a range in
  `CorrTemplateConfig`, a switch in `CorrConfig` as for rotation, a `scale` in `CorrMatch`, and
  default steps with a measured recall, error and time. Decide first when it is better than
  `matching`, whose scale search tolerates occlusion, and than resampling the template at an
  estimated scale ([ADR-0013](adr/0013-scale-invariance.md)).
- **Templates whose shorter side is just under 24, 48, 96 px stay the slow ones.** corrmatch
  keeps 12 px on the coarsest level, so 47 px is searched at half resolution and 48 px at a
  quarter. Most of the time goes to its correlation loop, so more speed has to come from there.
- **More Lucas-Kanade steps.** **Decided: no.** Steps until one is shorter than 0.001 px, at most
  30, help one photographed patch and make weak texture worse. On the development photographs the
  results of `displacement` more than 0.5 px off rose from 98 to 200 of 18,810, and of those that it
  accepts from 12 to 40. The status `NotFixed` marks these patches now.
- **`NotFixed` misses edges that no lens blurred.** Of 200 straight edges that the pixels integrate,
  up to 53 pass and are more than 0.5 px off without a blur, at most 1 with a Gaussian of 0.3 px,
  and none from 0.5 px on. So do 14 of 240 drawn 8-bit stripes without noise, and 1 with noise of
  0.1 grey levels: their rounding repeats. An `f32` image that was rounded and then scaled does not
  show its rounding, so stripes of 2 grey levels without noise pass there. No photograph showed any
  of these.
- **`TranslationEstimator` compares `min_margin` with the smallest margin of all pyramid
  levels.** A coarse level can reject a match that is unique at full resolution. Measure how
  often before changing it: the check also catches repeated texture. On
  [reduced photographs](../evidence/reduced-photographs.md) 34% (parts) and 50% (fundus) of the
  patches give no result, on the development split mostly as `Ambiguous`.
- **The pose audit at scale.** corrmatch now has scale search, so `pose_audit`'s ZNCC
  cross-check can cover scaled poses.
- **`corr::find_topk` can return one place twice with `min_distance: Some(0)`**, more often since corrmatch 0.4.1.
  corrmatch refines two neighbours to the same place. Drop duplicates there.
- **`CorrMatch::new` says that the pose is fixed** without a covariance to show for it.


## Lab

- **Some values that the lab shows are compared with nothing in its tests.** In the browser server: the gap's
  `reference`, `lk_iters`, `density_th`, the unit of a blob's angle, the sign of a line's
  residual, and the row of a laser line along `rows`. In the frontend, saving a filtered image may drop the request. In the Python tests: `RibbonPass.support`,
  `Volume.above`, `PlaneFit.rms`, and `RigTrajectory.residual_scale`. Extend the table that is
  there when one of them is touched.
- **The contour inventory renders every row.** Hundreds of rows are fine. Thousands, at a
  low `min_contrast`, need windowing or a visible cap. The canvas does not share the limit:
  stage2d's `PolylineSet` draws batched paths and picks through a spatial index.
- **`ContourOut` drops free data:** per-point strengths and the junction node ids. Add them
  if a question needs them.
- **A recipe accepts a nominal outside its own limits.**
- **Grey of some files differs by one level between the two apps:** 16-bit colour, and JPEG with
  subsampled colour.
- **Desktop distribution is unsigned.** A real distribution needs a signing identity and
  macOS notarization.
- **The two apps can disagree on the warning about clipped pixels** at the limit itself: one compares the share as
  `f32`, the other as `f64`.
- **The browser version accepts `"0.1"` and `true` as numbers of a recipe** when it is saved. The import and the
  desktop app refuse them.
