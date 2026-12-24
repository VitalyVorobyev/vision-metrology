//! Ellipse fitting: algebraic initialisation followed by geometric refinement.

use std::borrow::Cow;

use nalgebra::{Matrix2, SMatrix, SVector, Vector2};
use vm_primitives::{Ellipse2f, Error, Point2f};

use super::conic::{ellipse_of, ellipse_through, fit_fitzgibbon, normalise_params};
use super::ellipse_geom::EllipseF64;
use super::ransac::{Refined, agreement, best_start, better, consensus};
use super::uncertainty::{Evidence, PACKED, Used, pack, unpack};
use super::{Fit, FitConfig, FitStatus, RobustLoss, ensure_finite};

/// Fit an ellipse, minimising orthogonal distance.
///
/// Two stages, as in [`fit_circle`](super::fit_circle):
///
/// 1. **Fitzgibbon** — a closed-form algebraic fit whose constraint
///    `4AC − B² = 1` admits ellipses only, so it is always a usable start. On a
///    partial arc it is biased towards small, flat ellipses.
/// 2. **Geometric refinement** — damped Gauss–Newton on the orthogonal distance
///    to the curve, with IRLS weights from `cfg.loss`. A step that raises the
///    weighted sum of squares is not taken, so without a robust loss the
///    refined `rms` is never above the algebraic one. When the refinement cannot
///    improve on the start, the start is returned.
///
/// `Fit::rms` and `Fit::max_dev` are orthogonal distances too, so they are
/// directly comparable to a circle fit's.
///
/// An arc much shorter than half the ellipse leaves the axes poorly determined,
/// whatever the fit: the curve stays within the noise of the points while centre
/// and axes trade against each other. A small `rms` does not show this. On the
/// shortest or noisiest arcs an open curve can fit better than any ellipse. The
/// result is then a very long ellipse whose major axis grows with `max_iters`,
/// with the status [`NotConverged`](super::FitStatus::NotConverged), and stops at
/// 100 times the RMS spread of the points, with
/// [`AxisLimit`](super::FitStatus::AxisLimit).
///
/// # Errors
/// - [`Error::InsufficientData`] with fewer than 5 points.
/// - [`Error::Degenerate`] when a point is not finite, when the points determine
///   no ellipse, when RANSAC finds no consensus, or when a robust loss leaves
///   fewer than 5 points.
///
/// # Example
/// ```
/// use vision_metrology::fit::{FitConfig, fit_ellipse};
/// use vision_metrology::{Ellipse2f, Point2f, Vec2f};
///
/// let truth = Ellipse2f {
///     center: Point2f::new(60.0, 45.0),
///     semi_axes: Vec2f::new(30.0, 18.0),
///     angle: 0.4,
/// };
/// let pts: Vec<Point2f> = (0..40)
///     .map(|i| truth.point_at(i as f32 * core::f32::consts::TAU / 40.0))
///     .collect();
///
/// let fit = fit_ellipse(&pts, &FitConfig::default()).unwrap();
/// assert!((fit.model.semi_major() - 30.0).abs() < 0.05);
/// assert!(fit.rms < 0.05);
/// ```
pub fn fit_ellipse(pts: &[Point2f], cfg: &FitConfig) -> Result<Fit<Ellipse2f>, Error> {
    cfg.validate()?;
    if pts.len() < 5 {
        return Err(Error::InsufficientData {
            need: 5,
            got: pts.len(),
        });
    }
    ensure_finite(pts)?;

    let agreed = match cfg.ransac {
        Some(rc) => {
            let none = Error::Degenerate("ellipse fit: RANSAC found no consensus");
            let near = consensus(pts, &rc, ellipse_through, EllipseF64::first_order).ok_or(none)?;
            let near: Vec<Point2f> = near.iter().map(|&i| pts[i as usize]).collect();
            // By the distance itself, from the ellipse through all of them.
            let e = fit_fitzgibbon(&near)?;
            let idx: Vec<u32> = pts
                .iter()
                .enumerate()
                .filter(|&(_, &p)| e.distance(p).abs() <= rc.inlier_tol as f64)
                .map(|(i, _)| i as u32)
                .collect();
            if idx.len() < 5 {
                return Err(Error::Degenerate("ellipse fit: RANSAC consensus too small"));
            }
            Some(idx)
        }
        None => None,
    };
    let subset: Cow<'_, [Point2f]> = match &agreed {
        Some(idx) => idx.iter().map(|&i| pts[i as usize]).collect(),
        None => Cow::Borrowed(pts),
    };

    let mut found = refine(&subset, cfg, fit_fitzgibbon(&subset)?, true);
    if cfg.max_iters > 0
        && let Some(start) = best_start(&subset, cfg.loss, ellipse_through, EllipseF64::first_order)
    {
        found = better::<5, _>(Ok(found), Ok(refine(&subset, cfg, start, false)), cfg.loss)?;
    }
    let Refined {
        model: ellipse,
        status,
        normal,
        ..
    } = found;
    let (used, mean_sq) = if cfg.loss == RobustLoss::None {
        (agreed.unwrap_or_default(), None)
    } else {
        // At the configured radius, whatever the last annealing step used.
        let dist: Vec<f32> = subset.iter().map(|&p| ellipse.distance(p) as f32).collect();
        let used = Used::collect(cfg.loss, agreed.as_deref(), dist.iter().copied(), 5)?;
        let weight = dist.iter().map(|&d| cfg.loss.weight(d)).sum();
        let mean_sq = used.mean_sq(weight, 5);
        (used.inliers, Some(mean_sq))
    };

    let model = ellipse.to_f32();
    let dist = |p| ellipse.distance(p);
    let mut fit = Fit::summarize(model, status, pts, used, (normal, 5), dist)?;
    if let Some(mean_sq) = mean_sq {
        fit.evidence = Evidence::new(status, normal, (fit.n_used, 5), mean_sq);
    }
    Ok(fit)
}

/// The covariance of `(cx, cy, a, b, angle)` for a point variance of 1.
///
/// The normal equations are over `(a − b)·angle`, which stays regular as the axes become equal.
pub(super) fn inverse(model: &Ellipse2f, normal: &[f64; PACKED]) -> Option<SMatrix<f64, 5, 5>> {
    let mut unit = unpack::<5>(normal).cholesky()?.inverse();
    let gap = f64::from(model.semi_axes.x) - f64::from(model.semi_axes.y);
    for i in 0..4 {
        let v = if gap > 0.0 { unit[(i, 4)] / gap } else { 0.0 };
        (unit[(i, 4)], unit[(4, i)]) = (v, v);
    }
    unit[(4, 4)] /= gap * gap;
    Some(unit)
}

/// The longest semi-major axis a refinement step may reach, in RMS spreads of the points.
///
/// When an open curve fits the points better than any ellipse, the sum of squares falls all the
/// way to an infinite one, which an `f32` model cannot hold. At this ratio the points span
/// about two degrees of a circle, too little to determine an axis.
const MAX_AXIS_SPREADS: f64 = 100.0;

/// From this share of the limit on, an axis whose growth was refused has reached it.
const AT_LIMIT: f64 = 0.99;

/// Above this damping a short step is a cautious one, and no sign of a minimum.
const FREE_DAMPING: f64 = 1e-2;

/// A point's signed distance to the curve, and its gradient over [`Frame::conic`].
struct Row {
    dist: f64,
    grad: SVector<f64, 6>,
}

/// The refinement's coordinates, centred on the points and scaled by their spread.
///
/// The parameters are the six conic coefficients in this frame. On a short arc the centre and
/// the axes trade against each other along a curved valley, which Gauss-Newton over them
/// follows in many small steps. Near the points the curve is close to linear in the
/// coefficients, which makes the same valley straight.
struct Frame {
    origin: Vector2<f64>,
    scale: f64,
}

impl Frame {
    /// The coefficients `[A, B, C, D, E, F]` of `e` as a unit vector, positive outside.
    fn conic(&self, e: &EllipseF64) -> SVector<f64, 6> {
        self.unscaled_conic(e).normalize()
    }

    /// The coefficients of `(x − c)ᵀ q (x − c) − 1`.
    fn unscaled_conic(&self, e: &EllipseF64) -> SVector<f64, 6> {
        let c = (e.center - self.origin) / self.scale;
        let inv_sq = (e.axes / self.scale).map(|v| (v * v).recip());
        // R diag(1/a², 1/b²) Rᵀ.
        let major = e.major * e.major.transpose();
        let q = major * (inv_sq.x - inv_sq.y) + Matrix2::identity() * inv_sq.y;
        let g = q * c;
        SVector::<f64, 6>::new(
            q[(0, 0)],
            2.0 * q[(0, 1)],
            q[(1, 1)],
            -2.0 * g.x,
            -2.0 * g.y,
            c.dot(&g) - 1.0,
        )
    }

    /// The normal equations `conic`, over the coefficients of [`conic`](Self::conic) at `e`, in
    /// terms of `(cx, cy, a, b, (a − b)·angle)`.
    fn over_axes(&self, e: &EllipseF64, conic: &SMatrix<f64, 6, 6>) -> SMatrix<f64, 5, 5> {
        let c = (e.center - self.origin) / self.scale;
        let (a, b) = (e.axes.x / self.scale, e.axes.y / self.scale);
        let (u, v) = (e.major, Vector2::new(-e.major.y, e.major.x));
        let (uu, vv) = (u * u.transpose(), v * v.transpose());
        let uv = u * v.transpose();
        let q = uu / (a * a) + vv / (b * b);
        let g = q * c;
        // How the coefficients change with the matrix `q` and with the centre.
        let column = |dq: Matrix2<f64>, dc: Vector2<f64>| {
            let dg = dq * c + q * dc;
            let constant = c.dot(&(dq * c)) + 2.0 * g.dot(&dc);
            let (gx, gy) = (-2.0 * dg.x, -2.0 * dg.y);
            SVector::<f64, 6>::new(dq[(0, 0)], 2.0 * dq[(0, 1)], dq[(1, 1)], gx, gy, constant)
        };
        let still = Vector2::zeros();
        let turn = (a + b) / (a * a * b * b);
        let j = SMatrix::<f64, 6, 5>::from_columns(&[
            column(Matrix2::zeros(), Vector2::x()),
            column(Matrix2::zeros(), Vector2::y()),
            column(uu * (-2.0 / (a * a * a)), still),
            column(vv * (-2.0 / (b * b * b)), still),
            column((uv + uv.transpose()) * -turn, still),
        ]);
        // The rows are over the unit vector of coefficients. A change of their common factor
        // moves no foot, so only its length matters.
        let norm_sq = self.unscaled_conic(e).norm_squared();
        j.transpose() * conic * j / (norm_sq * self.scale * self.scale)
    }

    fn linearize(&self, e: &EllipseF64, pts: &[Point2f], rows: &mut Vec<Row>) {
        let k = self.conic(e);
        let center = e.center - self.origin;
        rows.clear();
        rows.extend(pts.iter().map(|&p| {
            let foot = e.foot(p);
            let q = (center + foot.at) / self.scale;
            // Raising the conic at the foot moves the curve inwards by the rise over the
            // slope. Moving the foot along the curve is first-order free.
            let slope =
                (2.0 * k[0] * q.x + k[1] * q.y + k[3]).hypot(k[1] * q.x + 2.0 * k[2] * q.y + k[4]);
            let monomials = SVector::<f64, 6>::new(q.x * q.x, q.x * q.y, q.y * q.y, q.x, q.y, 1.0);
            Row {
                dist: foot.dist,
                grad: monomials * (self.scale / slope),
            }
        }));
    }
}

/// Levenberg–Marquardt on `Σ wᵢ dᵢ²`. The normal equations are those over the axes.
///
/// With `anneal`, a Tukey radius shrinks from the largest residual to the configured one.
///
/// Each of the `cfg.max_iters` iterations tries one step. With its weights fixed, the sum
/// majorises the robust loss, so a step that lowers the one lowers the other.
fn refine(
    pts: &[Point2f],
    cfg: &FitConfig,
    start: EllipseF64,
    anneal: bool,
) -> Refined<EllipseF64> {
    let (origin, scale) = normalise_params(pts);
    let frame = Frame { origin, scale };
    let max_axis = start.axes.x.max(MAX_AXIS_SPREADS * scale);
    let mut rows = Vec::with_capacity(pts.len());
    frame.linearize(&start, pts, &mut rows);
    let max_resid = if anneal {
        rows.iter().fold(0.0f64, |m, r| m.max(r.dist.abs())) as f32
    } else {
        0.0
    };
    let agreed = |rows: &[Row]| agreement(cfg.loss, rows.iter().map(|r| r.dist));
    let start_loss = agreed(&rows);

    let mut e = start;
    let mut trial = Vec::with_capacity(pts.len());
    let mut damping = 0.0f64;
    let mut status = FitStatus::NotConverged;
    let mut held_back = false;
    let mut undamped = SMatrix::<f64, 6, 6>::zeros();
    for iter in 0..cfg.max_iters {
        // Annealed as in the other fitters: a small Tukey radius on a contaminated start
        // would reject the inliers.
        let loss = cfg.loss.annealed(iter, max_resid);
        let mut a = SMatrix::<f64, 6, 6>::zeros();
        let mut b = SVector::<f64, 6>::zeros();
        let mut cost = 0.0f64;
        for r in &rows {
            let w = loss.weight(r.dist as f32);
            for j in 0..6 {
                let wj = w * r.grad[j];
                for i in j..6 {
                    a[(i, j)] += wj * r.grad[i];
                }
                b[j] -= wj * r.dist;
            }
            cost += w * r.dist * r.dist;
        }
        undamped = a;
        // The common factor of the coefficients changes no distance, so the matrix is
        // singular along `k`. The term in `k kᵀ` holds the factor and affects nothing else.
        let k = frame.conic(&e);
        let mean = a.trace() / 6.0;
        a += k * k.transpose() * mean + SMatrix::identity() * (damping * mean);

        // Cholesky reads the lower triangle only.
        let next = a
            .cholesky()
            .and_then(|c| ellipse_of(&(k + c.solve(&b)).into(), origin, scale));
        let too_long = next.is_some_and(|next| next.axes.x > max_axis);
        held_back |= too_long;
        if loss != cfg.loss || (damping <= FREE_DAMPING && (too_long || next.is_none())) {
            status = FitStatus::NotConverged;
        }
        if let Some(next) = next.filter(|_| !too_long) {
            let moved = (next.center - e.center).norm() + (next.shape() - e.shape()).norm();
            let settled = moved < cfg.tol as f64 && loss == cfg.loss;
            let after = FitStatus::after(moved, cfg.tol, next.axes.x);
            // A step that damping has shortened does not show a minimum by itself.
            if loss == cfg.loss && damping <= FREE_DAMPING || after == FitStatus::NotConverged {
                status = after;
            }
            frame.linearize(&next, pts, &mut trial);
            let next_cost: f64 = rows
                .iter()
                .zip(&trial)
                .map(|(r, t)| loss.weight(r.dist as f32) * t.dist * t.dist)
                .sum();
            if next_cost <= cost {
                e = next;
                std::mem::swap(&mut rows, &mut trial);
                damping *= 0.1;
                if settled {
                    break;
                }
                continue;
            }
            // Rounding is all that is left.
            if settled {
                break;
            }
        }
        damping = (damping * 10.0).max(1e-4);
    }

    undamped.fill_upper_triangle_with_lower_triangle();
    let end = |model: EllipseF64, status, (loss, used)| Refined {
        normal: pack(&frame.over_axes(&model, &undamped)),
        model,
        status,
        loss,
        used,
    };

    // Annealing can leave the basin of a good start; the configured loss decides.
    let end_loss = agreed(&rows);
    if end_loss.0 > start_loss.0 {
        let apart = (start.center - e.center).norm() + (start.shape() - e.shape()).norm();
        if apart >= f64::from(cfg.tol) {
            status = FitStatus::NotConverged;
        }
        return end(start, status, start_loss);
    }
    if held_back && e.axes.x >= AT_LIMIT * max_axis {
        status = FitStatus::AxisLimit;
    }
    end(e, status, end_loss)
}

#[cfg(test)]
mod tests {
    use super::fit_ellipse;
    use crate::fit::{FitConfig, RansacConfig, RobustLoss};
    use vm_primitives::{Ellipse2f, Point2f, Vec2f};

    fn on_ellipse(e: &Ellipse2f, n: usize) -> Vec<Point2f> {
        (0..n)
            .map(|i| e.point_at(i as f32 * core::f32::consts::TAU / n as f32))
            .collect()
    }

    #[test]
    fn recovers_an_exact_ellipse() {
        let truth = Ellipse2f {
            center: Point2f::new(80.0, 60.0),
            semi_axes: Vec2f::new(40.0, 25.0),
            angle: 0.7,
        };
        let pts = on_ellipse(&truth, 48);
        let fit = fit_ellipse(&pts, &FitConfig::default()).expect("fit");

        assert!((fit.model.center - truth.center).norm() < 0.05);
        assert!((fit.model.semi_major() - 40.0).abs() < 0.05);
        assert!((fit.model.semi_minor() - 25.0).abs() < 0.05);
        assert!(fit.rms < 0.05, "rms = {}", fit.rms);
    }

    /// A circle is an ellipse with equal axes; the fit must not diverge there.
    #[test]
    fn a_circle_is_a_valid_ellipse() {
        let truth = Ellipse2f {
            center: Point2f::new(30.0, 30.0),
            semi_axes: Vec2f::new(20.0, 20.0),
            angle: 0.0,
        };
        let fit = fit_ellipse(&on_ellipse(&truth, 36), &FitConfig::default()).expect("fit");
        assert!((fit.model.semi_major() - 20.0).abs() < 0.05);
        assert!((fit.model.semi_minor() - 20.0).abs() < 0.05);
    }

    #[test]
    fn ransac_plus_tukey_rejects_a_contaminating_arc() {
        let truth = Ellipse2f {
            center: Point2f::new(150.0, 120.0),
            semi_axes: Vec2f::new(60.0, 35.0),
            angle: 0.3,
        };
        let mut pts = on_ellipse(&truth, 40);
        for i in 0..14 {
            pts.push(Point2f::new(40.0 + i as f32 * 3.0, 30.0));
        }

        let fit = fit_ellipse(
            &pts,
            &FitConfig {
                ransac: Some(RansacConfig {
                    iters: 500,
                    inlier_tol: 1.0,
                    min_inliers: 20,
                    seed: 11,
                }),
                loss: RobustLoss::Tukey { c: 2.0 },
                ..FitConfig::default()
            },
        )
        .expect("fit");

        assert!(
            (fit.model.center - truth.center).norm() < 1.0,
            "c={:?}",
            fit.model.center
        );
        assert!((fit.model.semi_major() - 60.0).abs() < 1.0);
        assert!(
            fit.n_used >= 35 && fit.n_used <= 45,
            "n_used = {}",
            fit.n_used
        );
    }

    #[test]
    fn too_few_points_is_an_error() {
        let pts = vec![Point2f::new(0.0, 0.0); 4];
        assert!(fit_ellipse(&pts, &FitConfig::default()).is_err());
    }
}
