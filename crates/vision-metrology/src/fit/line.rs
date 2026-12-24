//! Total-least-squares line fitting with optional robust reweighting.

use std::borrow::Cow;

use nalgebra::{Matrix2, Vector2};
use vm_primitives::{Error, Line2f, Point2f, Vec2f};

use super::ransac::{Refined, agreement, best_start, better, consensus};
use super::uncertainty::{PACKED, Used, extent};
use super::{Fit, FitConfig, FitStatus, NOT_FINITE, RobustLoss, ensure_finite};

/// A line between two solves. In `f32` the rounding of a point far from the origin is longer
/// than the last steps of a fit.
#[derive(Debug, Clone, Copy)]
struct LineF64 {
    p: Vector2<f64>,
    /// Unit length.
    dir: Vector2<f64>,
}

impl LineF64 {
    /// Orthogonal distance from `q` to the line, signed by which side it falls on.
    #[inline]
    fn distance(&self, q: Point2f) -> f64 {
        let (dx, dy) = (f64::from(q.x) - self.p.x, f64::from(q.y) - self.p.y);
        self.dir.x * dy - self.dir.y * dx
    }

    fn to_f32(self) -> Line2f {
        Line2f {
            p: Point2f::new(self.p.x as f32, self.p.y as f32),
            dir: Vec2f::new(self.dir.x as f32, self.dir.y as f32),
        }
    }
}

/// Fit a line by total least squares, optionally reweighted.
///
/// Minimises the sum of squared **orthogonal** distances, not vertical ones, so
/// the result does not depend on how the point set is oriented — a near-vertical
/// edge fits as well as a near-horizontal one. This is the eigenvector of the
/// scatter matrix belonging to its smaller eigenvalue, which for 2×2 has a
/// closed form.
///
/// With a [`RobustLoss`](super::RobustLoss) the solve is repeated with IRLS
/// weights until the direction stops moving.
///
/// The returned `dir` is unit length, and `p` is the (weighted) centroid, so
/// `Fit::rms` is directly the RMS orthogonal deviation.
///
/// # Errors
/// - [`Error::InsufficientData`] with fewer than 2 points.
/// - [`Error::Degenerate`] when a point is not finite, when the points are
///   coincident, or when a robust loss has down-weighted all but one of them.
///
/// # Example
/// ```
/// use vision_metrology::fit::{FitConfig, fit_line};
/// use vision_metrology::Point2f;
///
/// // y = 2 with a little scatter.
/// let pts: Vec<Point2f> = (0..10)
///     .map(|i| Point2f::new(i as f32, 2.0 + if i % 2 == 0 { 0.01 } else { -0.01 }))
///     .collect();
///
/// let fit = fit_line(&pts, &FitConfig::default()).unwrap();
/// assert!(fit.model.dir.y.abs() < 1e-3, "should be horizontal");
/// assert!((fit.rms - 0.01).abs() < 1e-3);
/// ```
pub fn fit_line(pts: &[Point2f], cfg: &FitConfig) -> Result<Fit<Line2f>, Error> {
    cfg.validate()?;
    if pts.len() < 2 {
        return Err(Error::InsufficientData {
            need: 2,
            got: pts.len(),
        });
    }
    // RANSAC and a loss that rejects would drop a point that is not finite. The first solve
    // notices it by itself.
    if cfg.ransac.is_some() || cfg.loss != RobustLoss::None {
        ensure_finite(pts)?;
    }

    let agreed = match cfg.ransac {
        Some(rc) => {
            let found = consensus(pts, &rc, line_through, LineF64::distance);
            let none = Error::Degenerate("line fit: RANSAC found no consensus");
            Some(found.ok_or(none)?)
        }
        None => None,
    };
    let subset: Cow<'_, [Point2f]> = match &agreed {
        Some(idx) => idx.iter().map(|&i| pts[i as usize]).collect(),
        None => Cow::Borrowed(pts),
    };

    let (line, normal) = solve_weighted(subset.iter().map(|&p| (p, 1.0)))?;
    // Contour segmentation fits every candidate span this way, so the plain fit
    // allocates only the index list it returns.
    if cfg.loss == RobustLoss::None {
        let used = agreed.unwrap_or_default();
        // The closed form is the best fit.
        let status = FitStatus::Converged;
        let model = line.to_f32();
        let dist = |p| line.distance(p);
        let fit = Fit::summarize(model, status, pts, used, (packed(normal), 2), dist)?;
        return Ok(fit.with_extent(extent(&model, &subset)));
    }

    let reach = (subset.iter()).fold(0.0f64, |m, &p| m.max(line.distance(p).abs()));
    let mut found = reweighted(&subset, cfg, (line, normal), reach as f32);
    if cfg.max_iters > 0
        && let Some(start) = best_start(&subset, cfg.loss, line_through, LineF64::distance)
    {
        found = better::<2, _>(
            found,
            reweighted(&subset, cfg, (start, [0.0; 4]), 0.0),
            cfg.loss,
        );
    }
    let Refined {
        model: line,
        status,
        normal,
        ..
    } = found?;

    // At the configured radius. A zero-weight point took no part in the fit.
    let residuals = subset.iter().map(|&p| line.distance(p) as f32);
    let used = Used::collect(cfg.loss, agreed.as_deref(), residuals, 2)?;
    let model = line.to_f32();
    let span = if used.inliers.len() == subset.len() {
        extent(&model, &subset)
    } else {
        let kept: Vec<Point2f> = used.inliers.iter().map(|&i| pts[i as usize]).collect();
        extent(&model, &kept)
    };
    let fit = Fit::robust(model, status, used, (normal, 2), normal[3])?;
    Ok(fit.with_extent(span))
}

/// Iteratively reweighted solves from `start`, a line and its normal equations, with a Tukey
/// radius that shrinks from `reach` to the configured one.
fn reweighted(
    pts: &[Point2f],
    cfg: &FitConfig,
    start: (LineF64, [f64; 4]),
    reach: f32,
) -> Result<Refined<LineF64>, Error> {
    let (mut line, mut normal) = start;
    let mut weights = vec![1.0f64; pts.len()];
    let mut status = FitStatus::NotConverged;
    for iter in 0..cfg.max_iters {
        // Annealed — see `RobustLoss::annealed`: a fixed small Tukey radius
        // applied to a contaminated initial fit rejects the inliers.
        let loss = cfg.loss.annealed(iter, reach);
        for (w, &p) in weights.iter_mut().zip(pts) {
            *w = loss.weight(line.distance(p) as f32);
        }
        let next;
        (next, normal) = solve_weighted(pts.iter().copied().zip(weights.iter().copied()))?;
        // How far the line moved over its points: a turn counts by their RMS distance from
        // the centroid.
        let lever = ((normal[0] + normal[2]) / normal[3]).sqrt();
        let moved = (next.p - line.p).norm() + (next.dir - line.dir).norm() * lever;
        line = next;
        // Converged only once annealing has reached the configured radius.
        if loss == cfg.loss {
            status = FitStatus::after(moved, cfg.tol, lever);
            if moved < f64::from(cfg.tol) {
                break;
            }
        }
    }
    let (loss, used) = agreement(cfg.loss, pts.iter().map(|&p| line.distance(p)));
    Ok(Refined {
        model: line,
        status,
        normal: packed(normal),
        loss,
        used,
    })
}

fn packed([xx, xy, yy, weight]: [f64; 4]) -> [f64; PACKED] {
    let mut out = [0.0; PACKED];
    (out[0], out[1], out[2], out[3]) = (xx, xy, yy, weight);
    out
}

/// The covariance of `(angle, offset)` for a point variance of 1, from what
/// [`packed`] holds.
pub(super) fn inverse(_: &Line2f, normal: &[f64; PACKED]) -> Option<Matrix2<f64>> {
    let [xx, xy, yy, weight, ..] = *normal;
    // The scatter along the line is the larger eigenvalue. At the centroid the two parameters
    // are independent.
    let along = 0.5 * (xx + yy + (xx - yy).hypot(2.0 * xy));
    Some(Matrix2::new(1.0 / along, 0.0, 0.0, 1.0 / weight))
}

/// One weighted total-least-squares solve.
///
/// The scatter matrix is accumulated in `f64`: for a 2000 px image the raw
/// second moments reach 4·10⁶ per point, and `f32` loses the variation that
/// carries the direction. It is returned beside the line, as `[xx, xy, yy, Σw]`.
fn solve_weighted(
    pts: impl Iterator<Item = (Point2f, f64)> + Clone,
) -> Result<(LineF64, [f64; 4]), Error> {
    let (mut sw, mut sx, mut sy) = (0.0f64, 0.0f64, 0.0f64);
    for (p, wi) in pts.clone() {
        sw += wi;
        sx += wi * p.x as f64;
        sy += wi * p.y as f64;
    }
    if sw <= 0.0 {
        return Err(Error::Degenerate("line fit: all points were down-weighted"));
    }
    // A sum of finite `f32` cannot overflow, and one NaN or infinity spreads to it.
    if !(sx.is_finite() && sy.is_finite()) {
        return Err(NOT_FINITE);
    }
    let (cx, cy) = (sx / sw, sy / sw);

    let (mut sxx, mut sxy, mut syy) = (0.0f64, 0.0f64, 0.0f64);
    for (p, wi) in pts {
        let dx = p.x as f64 - cx;
        let dy = p.y as f64 - cy;
        sxx += wi * dx * dx;
        sxy += wi * dx * dy;
        syy += wi * dy * dy;
    }

    if sxx + syy <= f64::EPSILON {
        return Err(Error::Degenerate("line fit: points are coincident"));
    }

    // Principal direction: eigenvector of [[sxx, sxy], [sxy, syy]] for the
    // larger eigenvalue. The line runs along it; the residual is along the other.
    let theta = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    let line = LineF64 {
        p: Vector2::new(cx, cy),
        dir: Vector2::new(theta.cos(), theta.sin()),
    };
    Ok((line, [sxx, sxy, syy, sw]))
}

/// The line through two points, or `None` when they coincide.
fn line_through([a, b]: [Point2f; 2]) -> Option<LineF64> {
    let wide = |p: Point2f| Vector2::new(f64::from(p.x), f64::from(p.y));
    let (p, d) = (wide(a), wide(b) - wide(a));
    let norm = d.norm();
    (norm > 0.0).then(|| LineF64 { p, dir: d / norm })
}

#[cfg(test)]
mod tests {
    use super::{fit_line, line_through};
    use crate::fit::{FitConfig, RansacConfig, RobustLoss};
    use vm_primitives::{Point2f, Vec2f};

    fn on_line(a: Point2f, dir: Vec2f, n: usize, step: f32) -> Vec<Point2f> {
        (0..n).map(|i| a + dir * (i as f32 * step)).collect()
    }

    #[test]
    fn recovers_an_exact_line_at_any_orientation() {
        for deg in [0.0f32, 17.0, 45.0, 89.0, 90.0, 134.0, 179.0] {
            let th = deg.to_radians();
            let dir = Vec2f::new(th.cos(), th.sin());
            let anchor = Point2f::new(37.0, -12.0);
            let pts = on_line(anchor, dir, 25, 3.0);

            let fit = fit_line(&pts, &FitConfig::default()).expect("fit");
            // Direction is defined up to sign.
            let dot = fit.model.dir.dot(&dir).abs();
            assert!((dot - 1.0).abs() < 1e-4, "deg={deg}: dir dot = {dot}");
            assert!(fit.rms < 1e-3, "deg={deg}: rms = {}", fit.rms);
            assert!(fit.max_dev < 1e-3);
            assert_eq!(fit.n_used, 25);
        }
    }

    /// A near-vertical line is the classic failure of an `y = mx + c` fit.
    /// Total least squares has no preferred axis.
    #[test]
    fn vertical_lines_are_not_special() {
        let pts: Vec<Point2f> = (0..20).map(|i| Point2f::new(5.0, i as f32)).collect();
        let fit = fit_line(&pts, &FitConfig::default()).expect("fit");
        assert!(fit.model.dir.x.abs() < 1e-5, "dir = {:?}", fit.model.dir);
        assert!(fit.rms < 1e-5);
        assert!((fit.model.p.x - 5.0).abs() < 1e-5);
    }

    #[test]
    fn rms_tracks_the_injected_deviation() {
        // Two points at every x, one 0.25 px above y = 0 and one below. Pairing
        // them at the same x makes the cross-moment exactly zero, so the fitted
        // line is exactly y = 0 and every residual is exactly 0.25. Alternating
        // the sign by index instead leaves a small correlation that tilts the
        // line by ~0.001 rad — a real effect, not a fitter bug, and the reason
        // this fixture is paired.
        let pts: Vec<Point2f> = (0..20)
            .flat_map(|i| [Point2f::new(i as f32, 0.25), Point2f::new(i as f32, -0.25)])
            .collect();
        let fit = fit_line(&pts, &FitConfig::default()).expect("fit");
        assert!(fit.model.dir.y.abs() < 1e-6, "dir = {:?}", fit.model.dir);
        assert!((fit.rms - 0.25).abs() < 1e-4, "rms = {}", fit.rms);
        assert!(
            (fit.max_dev - 0.25).abs() < 1e-4,
            "max_dev = {}",
            fit.max_dev
        );
    }

    /// Mild contamination: several points scattered a few pixels off. IRLS
    /// alone handles this, because the starting fit is still roughly right.
    #[test]
    fn tukey_suppresses_mild_contamination() {
        let mut pts: Vec<Point2f> = (0..40).map(|i| Point2f::new(i as f32, 10.0)).collect();
        for (k, i) in [3usize, 11, 27].into_iter().enumerate() {
            pts[i] = Point2f::new(i as f32, 10.0 + 4.0 + k as f32);
        }

        let plain = fit_line(&pts, &FitConfig::default()).expect("fit");
        assert!(plain.rms > 0.5, "plain fit should feel them: {}", plain.rms);

        let robust = fit_line(
            &pts,
            &FitConfig {
                loss: RobustLoss::Tukey { c: 2.0 },
                ..FitConfig::default()
            },
        )
        .expect("robust fit");
        assert!(robust.model.dir.y.abs() < 1e-3, "should be horizontal");
        assert!(robust.rms < 1e-3, "rms = {}", robust.rms);
        assert_eq!(robust.n_used, 37, "the three strays must be excluded");
    }

    /// Gross contamination flips the principal axis, and IRLS cannot recover:
    /// 30 points on y = 10 plus one at (15, 60) gives the outlier enough
    /// y-variance that total least squares returns a near-*vertical* line. The
    /// starting guess is not inaccurate, it is orthogonal. That is what RANSAC
    /// is for, and it is why `FitConfig::ransac` is honoured by `fit_line`.
    #[test]
    fn a_single_gross_outlier_needs_ransac_not_reweighting() {
        let mut pts: Vec<Point2f> = (0..30).map(|i| Point2f::new(i as f32, 10.0)).collect();
        pts.push(Point2f::new(15.0, 60.0));

        // The unweighted fit really does flip to vertical.
        let plain = fit_line(&pts, &FitConfig::default()).expect("fit");
        assert!(
            plain.model.dir.x.abs() < 0.2,
            "expected a near-vertical fit, got dir {:?}",
            plain.model.dir
        );

        let ransac = fit_line(
            &pts,
            &FitConfig {
                ransac: Some(RansacConfig {
                    iters: 200,
                    inlier_tol: 1.0,
                    min_inliers: 10,
                    seed: 3,
                }),
                loss: RobustLoss::Tukey { c: 2.0 },
                ..FitConfig::default()
            },
        )
        .expect("ransac fit");
        assert!(
            ransac.model.dir.y.abs() < 1e-3,
            "should be horizontal, got {:?}",
            ransac.model.dir
        );
        assert!(ransac.rms < 1e-3, "rms = {}", ransac.rms);
        assert_eq!(ransac.n_used, 30, "the outlier must be excluded");
    }

    #[test]
    fn distance_is_orthogonal_and_signed() {
        let l = line_through([Point2f::new(0.0, 0.0), Point2f::new(2.0, 0.0)]).expect("a line");
        assert_eq!(l.distance(Point2f::new(5.0, 3.0)), 3.0);
        assert_eq!(l.distance(Point2f::new(5.0, -3.0)), -3.0);
        assert_eq!(l.distance(Point2f::new(100.0, 0.0)), 0.0);
        assert!(line_through([Point2f::new(1.0, 2.0); 2]).is_none());
    }

    #[test]
    fn too_few_points_is_an_error() {
        assert!(fit_line(&[], &FitConfig::default()).is_err());
        assert!(fit_line(&[Point2f::new(0.0, 0.0)], &FitConfig::default()).is_err());
    }

    #[test]
    fn coincident_points_are_degenerate() {
        let pts = vec![Point2f::new(3.0, 3.0); 8];
        assert!(fit_line(&pts, &FitConfig::default()).is_err());
    }
}
