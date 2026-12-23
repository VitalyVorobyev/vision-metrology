# ADR-0011: Cross-correlation delegates to corrmatch

- Status: Accepted
- Date: 2026-12-23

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
- **Ordinary matching is a thin wrapper.** It translates coordinates and errors, adapts `ImageView` (copying
  only when the view is strided), and defines its own `CorrConfig`/`CorrTemplateConfig`
  (invariant 10) instead of re-exporting corrmatch's `#[non_exhaustive]` types. `CorrMatch`
  is its own type: its score is a correlation coefficient, not `1 − occluded_fraction`, and
  it has no scale.
- **`CorrTemplate<P>` carries the pixel type**, so a template and a scene of different types do
  not compile, and nothing is converted to 8 bits. `CorrPixel` names the three types and hides
  corrmatch's own trait. `displacement` stays `u8`.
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
- **`displacement` refines in this crate.**
  - Stage 1 is a bounded corrmatch search around the previous position.
  - Stage 2 is translation-only inverse-compositional Lucas–Kanade on the template's own
    gradient. A parabola fitted to a discrete correlation surface is biased towards integer
    positions, and only a second, differently biased estimator removes that bias. It fits a
    gain and an offset along with the shift, so both stages ignore the same photometric
    change. It resamples with four-point Lagrange weights, because the odd third-order error
    of bilinear interpolation would lock the result to the pixel grid again. The Scharr
    gradient weights the equations, and a 7-point derivative predicts their response to a
    shift. With Scharr for both, the steps overshoot on sharp texture and never settle.
- **Masked local registration is a narrow native exception.** `TranslationEstimator` accepts
  two image views, independently framed validity masks and an optional displacement
  prediction. Its bounded box-mean pyramid search uses jointly valid ZNCC, followed by
  robust Gauss–Newton refinement of translation, gain and offset. It is generic over
  `Pixel`, without quantization. It does not duplicate corrmatch's general matcher,
  rotated bank, beam search or SIMD engine, and uses no FFT.
- **Local similarity shares that exception.** `SimilarityEstimator` prediction-warps
  valid native samples to initialize the bounded translation search, then jointly
  refines uniform scale, rotation, translation and photometry. It uses the existing
  `Similarity2f` map and translation tuning/status types. It has no global angle or
  scale bank, no general matching engine and no FFT. Its independent regional fits
  compare maps over full-image corners; unobservable regions remain unavailable.
- **Excluded pixels contribute no evidence.** Every pyramid cell and interpolation
  footprint requires all source mask pixels to be valid. Exact bilinear derivatives
  use those same valid footprints. No border fill is registration evidence.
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
- Masked translation and local similarity have their own accuracy rows, allocation gate, benchmarks and Python
  parity. Private sequence evaluation is development tooling and never writes source
  annotations.
