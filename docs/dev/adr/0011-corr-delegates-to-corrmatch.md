# ADR-0011: Cross-correlation delegates to corrmatch

- Status: Accepted
- Date: 2026-12-31

## Context

Some tasks are photometric rather than geometric: tracking a textured window between frames,
or locating a patch with no reliable edges. `corrmatch` (same maintainer, on crates.io)
already implements SIMD ZNCC/SSD with pyramids, rotation and top-k search, for `u8`, `u16`
and `f32`.
Registering substrate motion with foreground and stationary structures excluded needs
independent validity masks in both frames, including during refinement and reduction.
That contract is not represented by corrmatch's current high-level matching interface.

## Decision

- `corrmatch` is a regular, optional dependency behind the default-on `corr` feature, and
  the standard cross-correlation engine of this crate.
- **The search is corrmatch's.** This crate translates coordinates and errors, adapts `ImageView` (copying
  only when the view is strided), and defines its own `CorrConfig`/`CorrTemplateConfig`
  (invariant 10) instead of re-exporting corrmatch's `#[non_exhaustive]` types. `CorrMatch`
  is its own type: its score is a correlation coefficient, not `1 − occluded_fraction`, and
  it has no scale.
- **`CorrTemplate<P>` carries the pixel type**, so a template and a scene of different types do
  not compile, and nothing is converted to 8 bits. `CorrPixel` names the three types and hides
  corrmatch's own trait. `displacement` takes the same three.
- **The defaults are ours where ours measured better.** corrmatch chooses the coarsest level
  (12 px or more on the shorter side). This crate sets the angle step there from the
  template's radius, because a fixed step in degrees is too fine for a small template and
  too coarse for a large one, and the beam. They come from sweeps with rules fixed before
  them ([evidence](../../evidence/correlation.md)).
- **The search is repeated with a wide beam when its result does not stand out.** Among
  look-alikes a narrow beam returns a wrong place with a high score, which a caller cannot tell
  from a match. A wide beam for every search would cost up to 30 times as much where
  the coarsest level is quick. The trigger compares the last match with the next place, so the
  engine is asked for one match more. An explicit `beam_width` is exactly that beam. corrmatch
  has no way to widen a search that it has done, so the coarse scan runs twice.
- **The number of levels is a property of the template** (`CorrTemplateConfig::max_levels`),
  as in corrmatch. A search has no limit of its own.
- **The subpixel pose is measured in this crate**, by one refiner for `find`, `find_topk` and
  `displacement`, from the best whole pixel. One parabola per axis, corrmatch's plain peak, misplaces a peak that
  is elongated obliquely: on photographs by 0.05 to 0.10 px, and by more than 0.5 px in 1 to 5% of
  the matches ([evidence](../../evidence/reduced-photographs.md)). corrmatch's own fit to the grey
  values is off (`MatchConfig::least_squares`), so that the pose is not measured twice.
  - First the peak of a quadratic surface through the 3×3 scores, with its cross term. A step
    is at most 1 px along each axis of that surface, because texture in one direction leaves the
    peak along it undetermined.
  - Then three steps of inverse-compositional Lucas–Kanade on the template's own gradient, with
    the angle if it was searched. They remove the pull of the surface to the pixel grid. The
    result is the first peak if they lead more than 1 px away. The fit has
    a gain and an offset, so the search and the refinement ignore the same photometric
    change. It resamples with four-point Lagrange weights, because the odd third-order error
    of bilinear interpolation would lock the result to the pixel grid again. The Scharr
    gradient weights the equations, and a 7-point derivative predicts their response to a
    shift. With Scharr for both, the steps overshoot on sharp texture and never settle.
  - The steps stay at three. Run to the end, they follow the noise along a direction with
    little texture: on the development photographs results more than 0.5 px off rose from 98 to
    200 of 18,810.
  - The covariance is that of the fit, but with the slope of the scene and not of the template.
    The template's own noise looks like texture to its own slope, and a straight edge would seem
    fixed along itself. A direction counts only if its gradient has 1/1000 of the energy of the
    strongest one and 4 times what rounding gives. The error of interpolating the template is
    added to the noise, from its fourth differences: on a sharp edge it repeats along the edge and
    looks like texture. `CorrMatch::fixed` and
    `DisplacementStatus::NotFixed` compare the largest standard deviation with 0.15 px. That limit
    was chosen on the development photographs and is no setting: the covariance is there for a
    stricter one.
  - `Refine::None` fits the surface a second time around its peak instead. It stays because
    Lucas–Kanade does not settle on texture with a period under 3 px.
  - The reported score is corrmatch's, of the whole pixel. A score at the refined pose would
    need an interpolated scene, change every `min_score`, and could reorder the matches.
- **Masked local registration is a narrow native exception.** `TranslationEstimator` accepts
  two image views, independently framed validity masks and an optional displacement
  prediction. Its bounded box-mean pyramid search uses jointly valid ZNCC, followed by
  robust Gauss–Newton refinement of translation, gain and offset. It is generic over
  `Pixel`, without quantization. It does not duplicate corrmatch's general matcher,
  rotated bank, beam search or SIMD engine, and uses no FFT.
- **Its equations hold the slopes of the previous image, and its samples have four points.** The fit
  solves `Σ w · (sx, sy, v, 1) · (gain · v + offset − u) = 0`, with Scharr slopes `(sx, sy)` of the
  previous image `u` and `v` the current one, resampled with four-point Lagrange weights. A least-squares fit
  has the slopes of `v` instead. They share the noise of `v`, which interpolation smooths by an amount that
  depends on the subpixel phase, so the fit moves towards half pixels: by 0.15 px on smooth texture with 3
  grey levels of noise. Slopes of `u` remove that, and four points remove most of the error of
  interpolation. Only both together stay below 0.02 px on every texture tried
  ([evidence](../../evidence/registration.md#bias-over-the-subpixel-phase)). The fit is no minimum of a sum of
  squares, so its covariance is `N⁻¹ M N⁻ᵀ s²`: `N` is the slopes of `u` times those of `v`, `M` the
  slopes of `u` squared, and `s²` the variance of the residuals.
  - `N` also gives the steps, but half a pixel off a hard edge of `u` can fall on flat ground in `v`, and `N` is then
    nearly singular. Such a step uses `M`. The solution is the same, and only the last test, on `N`, decides on it.
  - The weights and the slopes are those of `displacement`. The two fits stay apart, because only this one has
    masks, robust weights and slopes of `v` in its response.
- **Translation is the only masked motion model.** A local similarity on the same fit closed forwards and backwards within
  0.27 px in 95% of the accepted pairs of the development sequences, against 0.10 px for translation, so it was
  removed. That ran on an earlier state of the fit, before the steps with `M`: translation accepted 483 pairs, and accepts 470 now. A second check on
  the 289 pairs that both accept gave 0.276 against 0.095 px. A motion model with more parameters has to close as well as translation does.
- **Excluded pixels contribute no evidence.** Every pyramid cell and interpolation
  footprint requires all source mask pixels to be valid. A pixel whose four points along an axis are not all valid is
  read with two, and dropped if those are not valid either. Dropping it at once was tried: with 10% of dead pixels
  nothing was left to register. The slope of `u` needs a valid 3×3 block, so with 20% of dead pixels small images are
  refused as `InsufficientSupport`. That loss is accepted, because the status is honest and the caller can fill single pixels
  ([evidence](../../evidence/registration.md#many-dead-pixels)). No border fill is registration evidence.
- **Acceptance is explicit.** Search ambiguity, support, conditioning, search limits,
  refinement convergence and spatially separated regional shifts qualify a result.
  Regions that lack texture cannot certify the motion model. Photometric residuals
  are reported in previous-image units; covariance is a local linearized approximation,
  not a tolerance or a guarantee of registration accuracy.
- **No sequence framework.** Scratch belongs to the reusable estimator; images, masks,
  filtering, camera choice, motion prediction, annotations and transport belong to the
  caller. Scratch grows during preparation and is reused without allocation at stable
  dimensions and configuration. Failed estimates never silently become accepted priors.

## Alternatives

- **A native ZNCC port**, to keep the shape matcher's validator independent of what it
  validates. Rejected: it would duplicate mature SIMD code with a worse copy. The cross-check
  (`tests/corrmatch_bridge.rs`) is about two different algorithms agreeing, not about
  build-graph independence.
- **Dev-dependency only.** That denies users the tool.
- **Whole-frame correlation with zero-filled exclusions.** Zero fill creates artificial
  stationary edges and allows excluded values into derivatives. Two-mask validity is
  part of the likelihood, not an image intensity convention.
- **Porting an application pipeline.** Foreground inference, frame pairing, ribbon
  labeling and inspection orchestration do not belong in the general-purpose library.

## Consequences

- A corrmatch release can raise this crate's MSRV (ADR-0002).
- corrmatch's scale search is not exposed. What that needs is in the
  [backlog](../backlog.md#cross-correlation).
- Masked translation has its own accuracy rows, allocation gate, benchmarks and Python
  parity. Private sequence evaluation is development tooling and never writes source
  annotations.
