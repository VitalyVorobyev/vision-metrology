# ADR-0009: Robust fitting: algebraic start, geometric refinement, reported residuals

- Status: Accepted
- Date: 2026-12-02

## Context

Fitted primitives are the measured dimensions. They are fitted to caliper hits that contain
outliers (print marks, highlights, a neighbouring edge), often on short arcs, and the caller
needs to know whether a fit can be trusted.

## Decision

- **Every fitter starts algebraically and then refines geometrically.** It returns
  `Fit<M>` with `rms`, `max_dev` and `n_used` (invariant 21).
- **`fit_circle` starts from Taubin**, which is nearly unbiased on short arcs, then runs
  Gauss–Newton on the true residual `‖p − c‖ − r`. On short arcs this is the difference
  between visible bias and a subpixel fit ([`docs/performance.md`](../../performance.md)).
- **Robust losses (Huber, Tukey) use graduated non-convexity.** `RobustLoss::annealed`
  starts wide and shrinks geometrically. A fixed Tukey radius applied to a contaminated
  start rejects the inliers and keeps whatever the bad start passed through.
- **RANSAC (`FitConfig::ransac`) handles gross outliers that flip the initial model.** For
  example, an outlier can make total least squares return a line orthogonal to the true
  one, and no reweighting recovers from an orthogonal start. Every fitter honours it.
- **Transforms from point pairs live in `fit` and stop at the similarity.** `fit_rigid`
  and `fit_similarity` take pairs the caller supplies, with optional weights, and return
  `dst ≈ T · src`. The start is the weighted closed form (Procrustes, Umeyama), which is
  already the least-squares optimum, so "geometric refinement" is only the robust
  reweighting; RANSAC draws two pairs. The residual is the distance between a destination
  and its mapped source, in the caller's units.
  - *Rotation only.* The closed form in 2-D is a rotation by construction. Mirrored pairs
    give an error or a rotation with a large residual, never a reflection.
  - *Covariance.* Each fit reports the inverse normal equations at the final weights,
    scaled by the residual variance, over `(θ, tx, ty)` and, for the similarity,
    `(θ, tx, ty, ln s)`. The translation is the transform's own, so that the matrix
    belongs to the returned model; `point_covariance` propagates it to a mapped point.
    The log of the scale makes its entry a relative error.
  - *Weights are relative.* The variance comes from the residuals, not from the weights'
    absolute size, so a caller without calibrated uncertainties still gets a covariance.
  - *Not a new result type family.* `RigidFit` and `SimilarityFit` wrap `Fit<M>` and add
    the covariance; they share `FitConfig` with the primitives.

## Alternatives

- **Kåsa circle fit.** It collapses towards the chord on short arcs.
- **Reweighting only (IRLS without annealing or RANSAC).** It fails exactly in the two cases
  above.
- **An affine or projective fit from points.** A homography from correspondences is
  camera calibration, which stays in the calibration crates (ADR-0003, ADR-0016). An
  affine fit has no inspection case yet.
- **Detecting a mirrored or symmetric mismatch inside the fit.** A consistently wrong
  matching of a symmetric or repeated part is a valid set of pairs; no residual test
  separates it. An explicit mirror test (fit the reflection too and compare) cannot decide
  on a near-collinear support, where a reflection and a rotation fit equally well. The
  limit is documented instead.
- **A covariance about the support centroid.** Better conditioned to read, but it would
  not be the covariance of the model's own parameters.

## Consequences

- Detection, description and matching stay outside `fit`: the pose fits start from pairs.
- A caller can gate on form tolerance (`max_dev`) directly.
- Robust fitting costs a few microseconds per fit (see `docs/performance.md`), negligible
  next to the image work.
