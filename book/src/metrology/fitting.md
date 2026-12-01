# Geometric Fitting & Robust Estimators

Fitting turns noisy or partially occluded subpixel point clouds into calibrated lines, circles, and
ellipses together with explicit goodness-of-fit residuals (`rms`, `max_dev`, `n_used`).
`vision_metrology::fit` provides orthogonal-distance geometric fitters, IRLS robust losses, and
seeded deterministic RANSAC consensus.

<figure>
  <img src="../assets/showcase-calipers.png" alt="Radial calipers and Tukey robust circle fits on inner bore and outer raceway of a steel ball bearing" width="600" />
  <figcaption>Subpixel radial calipers and Tukey IRLS `fit_circle` measuring a ball bearing bore and outer raceway while rejecting sky glare and stamp markings (rose).</figcaption>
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
  2. **Sampson-distance IRLS refinement** minimizing first-order orthogonal distance $\frac{|F(\mathbf{p}_i)|}{\|\nabla F(\mathbf{p}_i)\|}$.

All three accept `&FitConfig` and return `Fit<M>` (`model`, `rms`, `max_dev`, `n_used`, `inliers`).

## Robust Loss Functions (`RobustLoss`)

Metrology residuals live in calibrated pixel coordinates, so tuning constants are specified in
**pixels** directly rather than relative sample standard deviations:

| Variant | Weight $w(r)$ at Residual $|r|$ (px) | Behavior & Convergence |
| --- | --- | --- |
| `RobustLoss::None` | $w(r) = 1$ | Plain least squares; fast when outliers are absent |
| `RobustLoss::Huber { k }` | $1$ for $|r| \le k$, else $\dfrac{k}{|r|}$ | Convex IRLS; damps moderate outliers without discarding them |
| `RobustLoss::Tukey { c }` | $\left(1 - (r/c)^2\right)^2$ for $|r| < c$, else $0$ | Hard redescending rejection; initialized with **graduated non-convexity annealing** (`0.6^iter` schedule shrinking down to `c`) so gross early outliers cannot collapse an algebraic start |

```rust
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
```

## Deterministic RANSAC (`RansacConfig`)

When more than 15–20% of candidate points come from clutter, neighboring parts, or reflections, IRLS
alone can still start from a corrupted initial guess. Setting `FitConfig::ransac = Some(RansacConfig { iters, inlier_tol, min_inliers, seed })`
runs a deterministic LCG-seeded minimal-sample consensus loop (`2` points for lines, `3` for circles,
`5` for ellipses) first, keeps the consensus inliers within `inlier_tol`, and then runs full geometric
IRLS refinement strictly over those inliers.

In Python, call `vm.fit_line`, `vm.fit_circle`, and `vm.fit_ellipse` with `vm.FitConfig` and `vm.RansacConfig`.
