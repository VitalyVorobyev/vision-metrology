//! Circle fitting: Taubin initialisation followed by geometric refinement.
//!
//! Hole diameters, boss positions and rim fits are the most common measurements
//! in industrial metrology, and this is the fit that produces them.

use std::borrow::Cow;

use nalgebra::{Matrix3, Vector3};
use vm_primitives::{Circle2f, Error, Point2f};

use super::ransac::{Refined, agreement, best_start, better, consensus};
use super::uncertainty::{PACKED, Used, unpack};
use super::{
    Fit, FitConfig, FitStatus, NOT_FINITE, RobustLoss, ensure_finite, is_line_to_rounding,
};

/// A circle between two solves. In `f32` the rounding of a centre far from the origin is longer
/// than the last steps of a fit.
#[derive(Debug, Clone, Copy)]
struct CircleF64 {
    x: f64,
    y: f64,
    r: f64,
}

impl CircleF64 {
    /// Distance from `p` to the outline, positive outside.
    #[inline]
    fn distance(&self, p: Point2f) -> f64 {
        let (dx, dy) = (f64::from(p.x) - self.x, f64::from(p.y) - self.y);
        (dx * dx + dy * dy).sqrt() - self.r
    }

    fn to_f32(self) -> Circle2f {
        Circle2f {
            center: Point2f::new(self.x as f32, self.y as f32),
            radius: self.r as f32,
        }
    }

    /// Whether [`to_f32`](Self::to_f32) can hold it.
    fn is_finite(&self) -> bool {
        [self.x, self.y, self.r]
            .iter()
            .all(|&v| (v as f32).is_finite())
    }
}

/// Fit a circle, minimising orthogonal distance.
///
/// Two stages:
///
/// 1. **Taubin** — a closed-form algebraic fit that is very nearly unbiased even
///    on short arcs, unlike the simpler Kåsa/Delogne fit which collapses towards
///    the chord. No iteration, no starting guess.
/// 2. **Geometric refinement** — Gauss–Newton on the true residual
///    `‖p − c‖ − r`, with IRLS weights from `cfg.loss`. This is what makes the
///    result a *measurement*: the algebraic stage minimises the wrong quantity,
///    and on a partial arc the difference is tens of times the noise.
///
/// With `cfg.ransac` set, a consensus stage runs first and the refinement then
/// polishes only the inliers.
///
/// # Errors
/// - [`Error::InsufficientData`] with fewer than 3 points.
/// - [`Error::Degenerate`] when a point is not finite, when the points are
///   collinear or coincident, when RANSAC never reaches `min_inliers`, or when a
///   robust loss leaves fewer than 3 points.
///
/// # Example
/// ```
/// use vision_metrology::fit::{FitConfig, fit_circle};
/// use vision_metrology::{Circle2f, Point2f};
///
/// // A 60 degree arc — the case that exposes a biased fitter.
/// let truth = Circle2f { center: Point2f::new(120.0, 90.0), radius: 60.0 };
/// let pts: Vec<Point2f> = (0..25)
///     .map(|i| truth.point_at(i as f32 * 60.0f32.to_radians() / 24.0))
///     .collect();
///
/// let fit = fit_circle(&pts, &FitConfig::default()).unwrap();
/// assert!((fit.model.radius - 60.0).abs() < 0.01, "r = {}", fit.model.radius);
/// ```
pub fn fit_circle(pts: &[Point2f], cfg: &FitConfig) -> Result<Fit<Circle2f>, Error> {
    cfg.validate()?;
    if pts.len() < 3 {
        return Err(Error::InsufficientData {
            need: 3,
            got: pts.len(),
        });
    }
    // RANSAC and a loss that rejects would drop a point that is not finite. The algebraic fit
    // notices it by itself.
    if cfg.ransac.is_some() || cfg.loss != RobustLoss::None {
        ensure_finite(pts)?;
    }

    let agreed = match cfg.ransac {
        Some(rc) => {
            let found = consensus(pts, &rc, circle_through, CircleF64::distance);
            let none = Error::Degenerate("circle fit: RANSAC found no consensus");
            Some(found.ok_or(none)?)
        }
        None => None,
    };
    let subset: Cow<'_, [Point2f]> = match &agreed {
        Some(idx) => idx.iter().map(|&i| pts[i as usize]).collect(),
        None => Cow::Borrowed(pts),
    };

    // Contour segmentation fits every candidate span this way, so the plain fit
    // allocates only the index list it returns.
    if cfg.loss == RobustLoss::None {
        let mut circle = taubin(&subset)?;
        let mut status = FitStatus::NotConverged;
        let mut normal = [0.0f64; PACKED];
        for _ in 0..cfg.max_iters {
            let ones = subset.iter().map(|&p| (p, 1.0));
            let step = gauss_newton_step(ones, circle, &mut normal)?;
            let moved;
            (circle, moved, status) = step.apply(circle, cfg.tol);
            if moved < f64::from(cfg.tol) {
                break;
            }
        }
        let used = agreed.unwrap_or_default();
        let dist = |p| circle.distance(p);
        return Fit::summarize(circle.to_f32(), status, pts, used, (normal, 3), dist);
    }

    // Largest residual of the algebraic fit — the starting radius for Tukey's
    // annealing, so the first iteration cannot reject the inliers.
    let start = taubin(&subset)?;
    let reach = (subset.iter()).fold(0.0f64, |m, &p| m.max(start.distance(p).abs()));
    let mut found = reweighted(&subset, cfg, start, reach as f32);
    if cfg.max_iters > 0
        && let Some(start) = best_start(&subset, cfg.loss, circle_through, CircleF64::distance)
    {
        found = better::<3, _>(found, reweighted(&subset, cfg, start, 0.0), cfg.loss);
    }
    let found = found?;

    // At the configured radius, so `n_used` reflects the loss the caller asked for rather than
    // whatever the last annealing step used. Points it zeroed out did not shape the fit and
    // must not shape its reported residuals either.
    let circle = found.model;
    let residuals = subset.iter().map(|&p| circle.distance(p) as f32);
    let used = Used::collect(cfg.loss, agreed.as_deref(), residuals, 3)?;
    // The radius moves every residual alike: its diagonal entry is the sum of the weights.
    let normal = found.normal;
    Fit::robust(circle.to_f32(), found.status, used, (normal, 3), normal[5])
}

/// Iteratively reweighted Gauss-Newton from `start`, with a Tukey radius that shrinks from
/// `reach` to the configured one.
fn reweighted(
    pts: &[Point2f],
    cfg: &FitConfig,
    start: CircleF64,
    reach: f32,
) -> Result<Refined<CircleF64>, Error> {
    let mut circle = start;
    let mut status = FitStatus::NotConverged;
    let mut normal = [0.0f64; PACKED];
    let mut weights = vec![1.0f64; pts.len()];
    for iter in 0..cfg.max_iters {
        let loss = cfg.loss.annealed(iter, reach);
        for (w, &p) in weights.iter_mut().zip(pts) {
            *w = loss.weight(circle.distance(p) as f32);
        }
        let weighted = pts.iter().copied().zip(weights.iter().copied());
        let step = gauss_newton_step(weighted, circle, &mut normal)?;
        let moved;
        (circle, moved, status) = step.apply(circle, cfg.tol);
        if loss != cfg.loss {
            status = FitStatus::NotConverged;
        }
        // Only stop once the annealing has reached the configured radius,
        // otherwise a converged *intermediate* problem ends the loop early.
        if moved < f64::from(cfg.tol) && loss == cfg.loss {
            break;
        }
    }
    let (loss, used) = agreement(cfg.loss, pts.iter().map(|&p| circle.distance(p)));
    Ok(Refined {
        model: circle,
        status,
        normal,
        loss,
        used,
    })
}

/// The covariance of `(cx, cy, r)` for a point variance of 1.
pub(super) fn inverse(_: &Circle2f, normal: &[f64; PACKED]) -> Option<Matrix3<f64>> {
    unpack::<3>(normal).cholesky().map(|c| c.inverse())
}

/// The outcome of one refinement step.
enum Step {
    To(CircleF64),
    /// The normal equations have no solution, or it is no circle.
    Stuck,
}

impl Step {
    /// The circle after the step, how far that is from `from` (centre shift plus radius change,
    /// in px), and the status if it was the last one.
    fn apply(self, from: CircleF64, tol: f32) -> (CircleF64, f64, FitStatus) {
        let Self::To(to) = self else {
            return (from, 0.0, FitStatus::NotConverged);
        };
        let moved = (to.x - from.x).hypot(to.y - from.y) + (to.r - from.r).abs();
        (to, moved, FitStatus::after(moved, tol, to.r))
    }
}

/// Taubin's algebraic circle fit.
///
/// Solves `Σ (z − z̄ + …)` in the normalised form that makes the constraint
/// scale-invariant; the practical effect is a fit that stays centred on short
/// arcs where the Kåsa fit is badly biased. Everything accumulates in `f64`,
/// and coordinates are centred first so the fourth moments stay conditioned.
fn taubin(pts: &[Point2f]) -> Result<CircleF64, Error> {
    let n = pts.len() as f64;
    let (mut mx, mut my) = (0.0f64, 0.0f64);
    let (mut max_x, mut max_y) = (0.0f32, 0.0f32);
    for p in pts {
        mx += p.x as f64;
        my += p.y as f64;
        max_x = max_x.max(p.x.abs());
        max_y = max_y.max(p.y.abs());
    }
    // A sum of finite `f32` cannot overflow, and one NaN or infinity spreads to it.
    if !(mx.is_finite() && my.is_finite()) {
        return Err(NOT_FINITE);
    }
    mx /= n;
    my /= n;

    let (mut mzz, mut mxx, mut myy, mut mxy, mut mxz, mut myz) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for p in pts {
        let x = p.x as f64 - mx;
        let y = p.y as f64 - my;
        let z = x * x + y * y;
        mxx += x * x;
        myy += y * y;
        mxy += x * y;
        mxz += x * z;
        myz += y * z;
        mzz += z * z;
    }
    mxx /= n;
    myy /= n;
    mxy /= n;
    mxz /= n;
    myz /= n;
    mzz /= n;

    if is_line_to_rounding(mxx, mxy, myy, max_x as f64, max_y as f64) {
        return Err(Error::Degenerate(
            "circle fit: points are collinear or coincident",
        ));
    }

    // Characteristic polynomial of the Taubin constraint, solved by Newton
    // from 0 — the root of interest is the smallest positive one.
    let cov_xy = mxx + myy;
    let a0 = mxz * (mxz * myy - myz * mxy) + myz * (myz * mxx - mxz * mxy)
        - (mzz - cov_xy * cov_xy) * (mxx * myy - mxy * mxy);
    let a1 = (mzz - cov_xy * cov_xy) * cov_xy + 4.0 * cov_xy * (mxx * myy - mxy * mxy)
        - mxz * mxz
        - myz * myz;
    let a2 = -3.0 * cov_xy * cov_xy - (mzz - cov_xy * cov_xy) - cov_xy * cov_xy;
    let a22 = a2 + a2;

    let mut x = 0.0f64;
    let mut y = a0;
    for _ in 0..64 {
        let dy = a1 + x * (a22 + 16.0 * x * x);
        if dy.abs() < 1e-300 {
            break;
        }
        let x_new = x - y / dy;
        if x_new == x || !x_new.is_finite() {
            break;
        }
        let y_new = a0 + x_new * (a1 + x_new * (a2 + 4.0 * x_new * x_new));
        if y_new.abs() >= y.abs() {
            break;
        }
        x = x_new;
        y = y_new;
    }

    let det = 2.0 * (mxx * myy - mxy * mxy) - 2.0 * x * (mxx + myy) + 4.0 * x * x;
    let cx = (mxz * (myy - x) - myz * mxy) / det;
    let cy = (myz * (mxx - x) - mxz * mxy) / det;
    let r = (cx * cx + cy * cy + cov_xy - x - x).max(0.0).sqrt();

    let circle = CircleF64 {
        x: cx + mx,
        y: cy + my,
        r,
    };
    if !circle.is_finite() {
        return Err(Error::Degenerate(
            "circle fit: non-finite algebraic solution",
        ));
    }
    Ok(circle)
}

/// One Gauss–Newton step on `Σ wᵢ (‖pᵢ − c‖ − r)²`.
///
/// The Jacobian of the residual w.r.t. `(cx, cy, r)` is `(−ux, −uy, −1)` where
/// `u` is the unit vector from the centre to the point, which makes the normal
/// equations a well-conditioned 3×3. They are left in `normal`.
fn gauss_newton_step(
    pts: impl Iterator<Item = (Point2f, f64)>,
    c: CircleF64,
    normal: &mut [f64; PACKED],
) -> Result<Step, Error> {
    let CircleF64 { x: cx, y: cy, r } = c;
    // The upper triangle of the normal matrix, row by row, and the right-hand side.
    let mut a = [0.0f64; 6];
    let mut b = Vector3::zeros();

    for (p, wi) in pts {
        if wi <= 0.0 {
            continue;
        }
        let dx = p.x as f64 - cx;
        let dy = p.y as f64 - cy;
        let d = (dx * dx + dy * dy).sqrt();
        if d < 1e-12 {
            // A point at the centre has no defined direction; skip it rather
            // than emit a NaN row.
            continue;
        }
        let (ux, uy) = (dx / d, dy / d);
        let res = d - r;
        for (sum, v) in a.iter_mut().zip([ux * ux, ux * uy, ux, uy * uy, uy, 1.0]) {
            *sum += wi * v;
        }
        b += Vector3::new(ux, uy, 1.0) * (wi * res);
    }
    // The sum of the weights.
    if a[5] <= 0.0 {
        return Err(Error::Degenerate(
            "circle fit: all points were down-weighted",
        ));
    }
    normal[..6].copy_from_slice(&a);

    let Some(delta) = unpack::<3>(normal).cholesky().map(|c| c.solve(&b)) else {
        // Singular normal equations mean the step is unobservable; keeping the
        // current estimate is the right answer, not an error.
        return Ok(Step::Stuck);
    };

    let next = CircleF64 {
        x: cx + delta[0],
        y: cy + delta[1],
        r: r + delta[2],
    };
    if !next.is_finite() || next.r <= 0.0 {
        return Ok(Step::Stuck);
    }
    Ok(Step::To(next))
}

/// The unique circle through three points, or `None` when they are collinear.
fn circle_through([a, b, c]: [Point2f; 3]) -> Option<CircleF64> {
    // From `a`, so that distant points lose no digits.
    let from_a = |p: Point2f| {
        let (dx, dy) = (
            f64::from(p.x) - f64::from(a.x),
            f64::from(p.y) - f64::from(a.y),
        );
        (dx, dy, dx * dx + dy * dy)
    };
    let ((bx, by, b2), (cx, cy, c2)) = (from_a(b), from_a(c));
    let terms = [bx * cy, by * cx];
    let d = 2.0 * (terms[0] - terms[1]);
    // Zero to the rounding of the difference. Whether `f32` points are a line is decided on the
    // consensus, in `taubin`: three neighbours on a real arc often look like one.
    if d.abs() <= 4.0 * f64::EPSILON * (terms[0].abs() + terms[1].abs()) {
        return None;
    }
    let ux = (b2 * cy - c2 * by) / d;
    let uy = (c2 * bx - b2 * cx) / d;
    let circle = CircleF64 {
        x: f64::from(a.x) + ux,
        y: f64::from(a.y) + uy,
        r: ux.hypot(uy),
    };
    circle.is_finite().then_some(circle)
}

#[cfg(test)]
mod tests {
    use super::{circle_through, fit_circle, taubin};
    use crate::fit::{FitConfig, RansacConfig, RobustLoss};
    use vm_primitives::{Circle2f, Point2f};

    fn arc(c: &Circle2f, n: usize, span_deg: f32, start_deg: f32) -> Vec<Point2f> {
        (0..n)
            .map(|i| {
                let t = (start_deg + span_deg * i as f32 / (n - 1).max(1) as f32).to_radians();
                c.point_at(t)
            })
            .collect()
    }

    #[test]
    fn recovers_an_exact_full_circle() {
        let truth = Circle2f {
            center: Point2f::new(100.0, 80.0),
            radius: 45.0,
        };
        let pts = arc(&truth, 64, 359.0, 0.0);
        let fit = fit_circle(&pts, &FitConfig::default()).expect("fit");

        assert!(
            (fit.model.radius - 45.0).abs() < 1e-3,
            "r={}",
            fit.model.radius
        );
        assert!((fit.model.center - truth.center).norm() < 1e-3);
        assert!(fit.rms < 1e-3);
        assert_eq!(fit.n_used, 64);
    }

    /// The case that separates a geometric fit from an algebraic one. An
    /// algebraic-only fit pulls the centre towards the chord on a short arc.
    #[test]
    fn short_arcs_stay_unbiased() {
        let truth = Circle2f {
            center: Point2f::new(300.0, 200.0),
            radius: 150.0,
        };
        for span in [30.0f32, 45.0, 90.0, 180.0] {
            let pts = arc(&truth, 40, span, 20.0);
            let fit = fit_circle(&pts, &FitConfig::default()).expect("fit");
            let dr = (fit.model.radius - truth.radius).abs();
            let dc = (fit.model.center - truth.center).norm();
            assert!(dr < 0.05, "span={span}: radius off by {dr}");
            assert!(dc < 0.05, "span={span}: centre off by {dc}");
        }
    }

    #[test]
    fn rms_tracks_injected_radial_noise() {
        let truth = Circle2f {
            center: Point2f::new(50.0, 50.0),
            radius: 30.0,
        };
        // Alternate the radius by exactly +-0.2 px: RMS radial deviation is 0.2.
        let pts: Vec<Point2f> = (0..60)
            .map(|i| {
                let t = i as f32 * core::f32::consts::TAU / 60.0;
                let r = truth.radius + if i % 2 == 0 { 0.2 } else { -0.2 };
                Circle2f {
                    center: truth.center,
                    radius: r,
                }
                .point_at(t)
            })
            .collect();
        let fit = fit_circle(&pts, &FitConfig::default()).expect("fit");
        assert!((fit.rms - 0.2).abs() < 0.01, "rms = {}", fit.rms);
        assert!(
            (fit.max_dev - 0.2).abs() < 0.01,
            "max_dev = {}",
            fit.max_dev
        );
        // The circle itself is unmoved by symmetric deviation.
        assert!((fit.model.radius - 30.0).abs() < 0.01);
    }

    #[test]
    fn ransac_survives_gross_contamination() {
        let truth = Circle2f {
            center: Point2f::new(200.0, 150.0),
            radius: 70.0,
        };
        let mut pts = arc(&truth, 40, 359.0, 0.0);
        // 30% outliers on a second, wrong circle.
        let decoy = Circle2f {
            center: Point2f::new(260.0, 150.0),
            radius: 70.0,
        };
        pts.extend(arc(&decoy, 17, 120.0, 200.0));

        let fit = fit_circle(
            &pts,
            &FitConfig {
                ransac: Some(RansacConfig {
                    iters: 400,
                    inlier_tol: 1.0,
                    min_inliers: 20,
                    seed: 7,
                }),
                loss: RobustLoss::Tukey { c: 2.0 },
                ..FitConfig::default()
            },
        )
        .expect("fit");

        assert!(
            (fit.model.radius - 70.0).abs() < 0.2,
            "r = {}",
            fit.model.radius
        );
        assert!(
            (fit.model.center - truth.center).norm() < 0.2,
            "c = {:?}",
            fit.model.center
        );
        assert!(fit.n_used >= 38, "should keep the true arc: {}", fit.n_used);
        assert!(fit.n_used <= 45, "should drop the decoy: {}", fit.n_used);
    }

    // Determinism is a contract (invariant 12), not an accident.
    #[test]
    fn ransac_is_reproducible() {
        let truth = Circle2f {
            center: Point2f::new(80.0, 60.0),
            radius: 25.0,
        };
        let mut pts = arc(&truth, 30, 359.0, 0.0);
        pts.push(Point2f::new(200.0, 200.0));
        let cfg = FitConfig {
            ransac: Some(RansacConfig::default()),
            ..FitConfig::default()
        };
        let a = fit_circle(&pts, &cfg).expect("a");
        let b = fit_circle(&pts, &cfg).expect("b");
        assert_eq!(a.model, b.model);
        assert_eq!(a.inliers, b.inliers);
    }

    #[test]
    fn collinear_points_are_degenerate() {
        let pts: Vec<Point2f> = (0..10).map(|i| Point2f::new(i as f32, 3.0)).collect();
        assert!(taubin(&pts).is_err() || fit_circle(&pts, &FitConfig::default()).is_err());
    }

    #[test]
    fn too_few_points_is_an_error() {
        let pts = vec![Point2f::new(0.0, 0.0), Point2f::new(1.0, 1.0)];
        assert!(fit_circle(&pts, &FitConfig::default()).is_err());
    }

    #[test]
    fn three_point_circle_is_exact_and_rejects_collinear() {
        let at = |x, y| Point2f::new(x, y);
        // Far from the origin as near it.
        for d in [0.0f32, 65536.0] {
            let c = circle_through([at(d, -d), at(d + 10.0, -d), at(d + 5.0, 5.0 - d)]);
            let c = c.expect("a circle");
            let far = f64::from(d);
            assert!((c.x - far - 5.0).abs() < 1e-9 && (c.y + far).abs() < 1e-9);
            assert!((c.r - 5.0).abs() < 1e-12);
            assert!(circle_through([at(d, 0.0), at(d + 1.0, 0.0), at(d + 2.0, 0.0)]).is_none());
        }
    }
}
