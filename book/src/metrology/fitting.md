# Geometric Fitting & Robust Estimators

Fitting turns noisy or partially occluded subpixel point clouds into calibrated lines, circles, and
ellipses together with explicit goodness-of-fit residuals (`rms`, `max_dev`, `n_used`).
`vision_metrology::fit` provides orthogonal-distance geometric fitters, IRLS robust losses, and
seeded deterministic RANSAC consensus.

<figure>
  <img src="../assets/showcase-outliers.png" alt="Radial calipers and the circle fitted to the far rim of a bearing's bore" width="640" />
  <figcaption>Illustration of outlier rejection. 48 radial calipers (cyan) start from a nominal circle a few pixels off, on the far rim of a bearing's bore. The circle (green) uses 44 of the 48 edge points (amber). The Tukey loss rejects the four that landed on another edge (rose). The rim lies behind the front face, so its size in the photo is not that of the bore.</figcaption>
</figure>

## Lines, Circles & Ellipses

- **`fit_line(pts, &cfg) -> Result<Fit<Line2f>, Error>`**: orthogonal (Total Least Squares) line fit
  minimizing perpendicular distance $d_i = |a x_i + b y_i + c|$ ($\sqrt{a^2 + b^2} = 1$). Unlike
  ordinary $y(x)$ regression, TLS treats both axes symmetrically and has zero singularity on vertical
  lines.
- **`fit_circle(pts, &cfg) -> Result<Fit<Circle2f>, Error>`**: two-stage geometric fitter:
  1. **Taubin algebraic initialization** — solves a generalized eigenproblem that stays nearly unbiased
     even on short partial arcs (where naive Kåsa algebraic fits bias severely inward toward the chord).
  2. **Gauss–Newton refinement** — minimizes true orthogonal geometric residuals

     $$r_i = \sqrt{(x_i - c_x)^2 + (y_i - c_y)^2} - R$$

- **`fit_ellipse(pts, &cfg) -> Result<Fit<Ellipse2f>, Error>`**: two-stage geometric fitter:
  1. **Fitzgibbon direct least-squares initialization** under the conic quadratic constraint $4AC - B^2 = 1$,
     guaranteeing every solution is strictly an ellipse (never a hyperbola or parabola).
  2. **Damped Gauss–Newton refinement** with IRLS weights on the orthogonal distance to the curve. It
     removes the start's bias on partial arcs, and never returns a larger weighted residual than the
     start's. Below about a quarter of the ellipse, the points do not determine the axes well,
     whatever `rms` says. On the shortest or noisiest arcs an open curve fits better than any
     ellipse, and the result is a very long ellipse that depends on `max_iters`.

All three accept `&FitConfig` and return `Fit<M>` (`model`, `rms`, `max_dev`, `n_used`, `inliers`, `status`).
A NaN or infinite coordinate is an `Error::Degenerate`, with or without RANSAC. In Python every fit
that fails raises `ValueError`, and a setting without a meaning its subclass `ConfigError`.

A returned fit can still have stopped early. `Fit::status` says how it ended:

| `FitStatus` | Meaning | What to do |
| --- | --- | --- |
| `Converged` | The last step was smaller than `FitConfig::tol` | Use it |
| `NotConverged` | `max_iters` ran out first | Raise `max_iters`, or check `rms` and `max_dev` against your tolerance. If more iterations do not help, the arc is too short for the noise: use a known radius, or measure more of the circle |
| `Incomplete` | A side or an end of a rectangle or slot object was not found | Read the parts that were, in `RectFit` or `SlotFit` |
| `LowCoverage` | The fit of a `MetrologyModel` object used less than `min_share` of its calipers | Look at what covers the object. Lower `min_share` if only a part of it can be seen |
| `AxisLimit` | The major axis of an ellipse grew to its limit | Do not use the axes: the arc is too short or too flat. Fit a circle or a line, or measure more of the outline |

`fit_rect` and `fit_slot` take the points by side, fit one shape with right angles or parallel sides, and
fit each side alone beside it.

## Uncertainty of a Fit

`Fit::covariance()` is the parameter covariance of a line `(angle, offset)`, a circle `(cx, cy, r)`, an
ellipse, a rectangle or a slot. It takes the scatter of one point from the residuals and corrects it for a
robust loss, and the module `relate` carries it on into distances, gaps and angles:

$$\sigma_{\text{point}}^2 = \frac{n}{n - p}\,K\,\frac{\sum w \sum \psi^2}{\left(\sum \psi'\right)^2}, \qquad \psi = w\,r$$

with $K$ Huber's correction for few points. Without a loss it is $\sum r^2/(n-p)$. **It describes independent
random errors only.** A biased edge is not in it, and calipers that overlap make it too small. See
[dimensions and tolerances](../guides/dimensions.md).

## Robust Loss Functions (`RobustLoss`)

Metrology residuals live in calibrated pixel coordinates, so tuning constants are specified in
**pixels** directly rather than relative sample standard deviations:

| Variant | Weight $w(r)$ at Residual $|r|$ (px) | Behavior & Convergence |
| --- | --- | --- |
| `RobustLoss::None` | $w(r) = 1$ | Plain least squares; fast when outliers are absent |
| `RobustLoss::Huber { k }` | $1$ for $|r| \le k$, else $\dfrac{k}{|r|}$ | Convex IRLS; damps moderate outliers without discarding them |
| `RobustLoss::Tukey { c }` | $\left(1 - (r/c)^2\right)^2$ for $|r| < c$, else $0$ | Hard redescending rejection; initialized with **graduated non-convexity annealing** (`0.6^iter` schedule shrinking down to `c`) so gross early outliers cannot collapse an algebraic start |

```rust
# fn main() -> Result<(), vision_metrology::Error> {
use vision_metrology::prelude::*;

let truth = Circle2f { center: Point2f::new(100.0, 80.0), radius: 50.0 };
let mut pts: Vec<Point2f> = (0..40)
    .map(|i| truth.point_at(i as f32 * 0.05))
    .collect();
pts.push(Point2f::new(100.0, 180.0)); // gross 50-px outlier

let cfg = FitConfig {
    loss: RobustLoss::Tukey { c: 1.5 },
    ..Default::default()
};
let fit = fit_circle(&pts, &cfg)?;
assert!((fit.model.radius - 50.0).abs() < 0.05);
# Ok(())
# }
```

## Deterministic RANSAC (`RansacConfig`)

With a Tukey loss, a line, circle or ellipse through up to 32 points is also refined from the best curve through
2, 3 or 5 of them, so it finds its way past outliers without RANSAC, as long as a few more points are sound
than the curve has parameters.

When more than 15–20% of more points come from clutter, neighboring parts, or reflections, IRLS
alone can still start from a corrupted initial guess. Setting `FitConfig::ransac = Some(RansacConfig { iters, inlier_tol, min_inliers, seed })`
runs a deterministic LCG-seeded minimal-sample consensus loop (`2` points for lines, `3` for circles,
`5` for ellipses; every choice of them where there are at most 250 or `iters`) first, keeps the inliers of
the best one within `inlier_tol`, and then runs full geometric
IRLS refinement strictly over those inliers.

In Python, call `vm.fit_line`, `vm.fit_circle`, and `vm.fit_ellipse` with `vm.FitConfig`. Set `ransac_iters`, `inlier_tol`, `min_inliers` and `seed` on that config.

## Pose from Point Correspondences

When a part is located by matched points (fiducials, measured features, the output of a
matcher) rather than by its edges, `fit_rigid` and `fit_similarity` turn the pairs into a pose:

- **`fit_rigid(src, dst, weights, &cfg) -> Result<RigidFit, Error>`**: rotation and translation.
- **`fit_similarity(src, dst, weights, &cfg) -> Result<SimilarityFit, Error>`**: rotation, uniform
  scale and translation, for when the scale between the two point sets is not known.

`src[i]` and `dst[i]` are one pair, and the fitted transform maps source to destination:
$\mathbf{q}_i \approx s\,R(\theta)\,\mathbf{p}_i + \mathbf{t}$, with $s = 1$ for the rigid fit.
Detection and matching are the caller's; the fit only sees the pairs.

**Units.** The points are in the caller's units, and so are the translation, the residuals and
every length in `FitConfig` (the loss constants, `inlier_tol`, `tol`). Metric-plane coordinates
(millimetres on the part's plane) are the intended use. Pixels are valid when the camera looks
straight at the plane.

**Method.** A weighted closed form (Procrustes; Umeyama with scale) gives the least-squares
transform. `weights` holds one non-negative weight per pair, proportional to the inverse variance
of its position error; only ratios matter, and weight zero removes a pair. `RobustLoss` reweights
the residual $\lVert \mathbf{q}_i - T\,\mathbf{p}_i \rVert$ with the same annealing as the other
fitters, and `RansacConfig` first finds a consensus from two-pair hypotheses. Two pairs are enough,
and collinear points are a valid support.

**Result.** `fit` is a `Fit<Isometry2f>` or `Fit<Similarity2f>`: the model, `rms`, `max_dev`,
`n_used` and the indices of the pairs used. `covariance` is the parameter covariance:

| Fit | Parameters, in order | Notes |
| --- | --- | --- |
| `RigidFit::covariance` | $(\theta, t_x, t_y)$ | 3 × 3; radians and the points' unit. `None` when the fit did not converge or a Tukey radius lies inside the noise |
| `SimilarityFit::covariance` | $(\theta, t_x, t_y, \ln s)$ | 4 × 4; the standard deviation of $\ln s$ is the relative error of the scale. `None` also for a fit on two pairs, which leave no residual |

The covariance is the inverse of the normal equations at the final weights, scaled by the residual
variance, which is corrected for a robust loss as above. $\mathbf{t}$ is where the origin of `src` lands, so its variance includes the rotation
error times the distance from the points to that origin. `point_covariance(p)` gives the 2 × 2
covariance of a mapped point instead, which is the number to read at a pick or a tool position.

```rust
# fn main() -> Result<(), vision_metrology::Error> {
use vision_metrology::prelude::*;

// Reference positions of six features on the part, in millimetres...
let src = [
    Point2f::new(0.0, 0.0), Point2f::new(40.0, 0.0), Point2f::new(80.0, 0.0),
    Point2f::new(0.0, 25.0), Point2f::new(40.0, 25.0), Point2f::new(80.0, 25.0),
];
// ...and where they were measured in this frame. The last pair is a wrong match.
let truth = Isometry2f::new(Vec2f::new(120.0, 45.0), 0.35);
let mut dst: Vec<Point2f> = src.iter().map(|p| truth * p).collect();
dst[5] = Point2f::new(10.0, 300.0);

let cfg = FitConfig {
    loss: RobustLoss::Tukey { c: 0.5 },
    ransac: Some(RansacConfig { iters: 100, inlier_tol: 0.2, min_inliers: 4, seed: 1 }),
    ..Default::default()
};
let pose = fit_rigid(&src, &dst, None, &cfg)?;
assert!((pose.fit.model.rotation.angle() - 0.35).abs() < 1e-4);
assert_eq!(pose.fit.inliers, [0, 1, 2, 3, 4]);
# Ok(())
# }
```

**Errors.** Mismatched lengths (`SizeMismatch`), fewer than two pairs of positive weight
(`InsufficientData`), a negative or non-finite weight (`InvalidConfig`), and `Degenerate` for
non-finite coordinates, coincident points on either side, an undetermined rotation, or no RANSAC
consensus of `min_inliers` pairs. `fit_similarity` does not count pairs that all end within `inlier_tol` of
one point as a consensus: shrinking the whole part onto that point would explain them.

**Limits.**

- A part with a symmetry or a repeated pattern, matched consistently wrong (every feature paired
  with its neighbour one period along, or the part taken half a turn round), gives consistent pairs
  and a small residual. The pose is wrong and the correspondences cannot show it. Break the
  ambiguity before the fit: an asymmetric feature, a prior on the pose, or a check against the image.
- A reflection is never returned. Mirrored pairs give an error when the rotation is undetermined
  or RANSAC finds no consensus, and otherwise a rotation whose residual is as large as the part.
- Set `min_inliers` well above what chance gathers. Accuracy, chance consensus sizes and the
  covariance check are in the
  [accuracy envelopes](../reference/accuracy-and-performance.md).
- Affine and projective maps are not fitted. A homography from points belongs with camera
  calibration.

In Python: `vm.fit_rigid(src, dst, weights=None, config=None)` and `vm.fit_similarity(...)` return
a `PoseFit` (`angle`, `scale`, `tx`, `ty`, `rms`, `max_dev`, `n_used`, `inliers`, `covariance`,
`point_covariance(x, y)`, `matrix()`) and raise `ValueError` for the errors above.
