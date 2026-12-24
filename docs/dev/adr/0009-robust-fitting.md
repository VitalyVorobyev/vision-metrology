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
  one, and no reweighting recovers from an orthogonal start. Every fitter honours it. The consensus
  is the one with the smallest sum of squared distances, each cut off at the tolerance. The number of
  inliers alone prefers a model that all points are just within reach of.
- **With a Tukey loss, a line, circle or ellipse through 32 points or fewer has a second start.** Two
  outliers among 10 points pull the fit to all of them so far that annealing ends beside the sound
  points. The second start is the best curve through 2, 3 or 5 of the points, over all choices up to 250 and
  250 random ones beyond. Both are refined, and the second wins only where its sum of the loss is lower
  by more than a quarter of what one rejected point adds, and where it uses at least as many points.
  Without these rules, a fit without outliers drops sound points and follows the noise, or the form error, of
  the rest: the axis of a slightly three-lobed ellipse came out six times as far off.
  [What it gains](../../evidence/dimensions.md#outliers-among-few-points).
- **Lines and circles iterate in `f64` about their own centroid**, as ellipses, rectangles and slots do, so
  that `tol` ends every fit and not the rounding of a coordinate far from the origin.
- **Transforms from point pairs live in `fit` and stop at the similarity.** `fit_rigid`
  and `fit_similarity` take pairs the caller supplies, with optional weights, and return
  `dst ≈ T · src`. The start is the weighted closed form (Procrustes, Umeyama), which is
  already the least-squares optimum, so "geometric refinement" is only the robust
  reweighting; RANSAC draws two pairs. The residual is the distance between a destination
  and its mapped source, in the caller's units.
  - *A consensus on one point is none.* A similarity can shrink every source onto one scene point, and
    then all pairs that end there agree. A hypothesis is dropped when the destinations it explains spread
    by no more than the tolerance.
  - *Rotation only.* The closed form in 2-D is a rotation by construction. Mirrored pairs
    give an error or a rotation with a large residual, never a reflection.
  - *Covariance.* Each fit reports the inverse normal equations at the final weights,
    scaled by the residual variance of an M-estimator
    ([ADR-0026](0026-dimensions-and-their-uncertainty.md)), over `(θ, tx, ty)` and, for the similarity,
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
- Robust fitting costs less than the calipers that give it its points: a line through 10 points with a Tukey
  loss 0.04 as many instructions as those 10 calipers, a circle through 32 0.19, an ellipse 0.41.
