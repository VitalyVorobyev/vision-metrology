//! Ellipse fitting: algebraic initialisation followed by geometric refinement.

use std::borrow::Cow;

use nalgebra::{Matrix2, SMatrix, SVector, Vector2};
use vm_primitives::{Ellipse2f, Error, Point2f};

use super::conic::fit_fitzgibbon;
use super::ellipse_geom::EllipseF64;
use super::ransac::ransac_fit_ellipse;
use super::{Fit, FitConfig, RobustLoss, ensure_finite, positively_weighted};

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
/// and axes trade against each other. A small `rms` does not show this.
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
    if pts.len() < 5 {
        return Err(Error::InsufficientData {
            need: 5,
            got: pts.len(),
        });
    }
    ensure_finite(pts)?;

    let consensus = match cfg.ransac {
        Some(rc) => {
            let e = ransac_fit_ellipse(pts, rc.iters, rc.inlier_tol, rc.min_inliers, rc.seed)?;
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
    let subset: Cow<'_, [Point2f]> = match &consensus {
        Some(idx) => idx.iter().map(|&i| pts[i as usize]).collect(),
        None => Cow::Borrowed(pts),
    };

    let (ellipse, rows) = refine(&subset, cfg, fit_fitzgibbon(&subset)?);
    let used = if cfg.loss == RobustLoss::None {
        consensus.unwrap_or_default()
    } else {
        // At the configured radius, whatever the last annealing step used.
        let weights: Vec<f64> = rows
            .iter()
            .map(|r| cfg.loss.weight(r.dist as f32))
            .collect();
        let used = positively_weighted(consensus, &weights)?;
        if used.len() < 5 {
            return Err(Error::Degenerate(
                "ellipse fit: fewer than 5 points survive the robust loss",
            ));
        }
        used
    };

    // The residuals of the model as returned, after its rounding to `f32`.
    let model = ellipse.to_f32();
    let rounded = EllipseF64::from(&model);
    Fit::summarize(model, pts, used, |_, p| rounded.distance(p) as f32)
}

/// A point's signed distance and its gradient over `(cx, cy, s₁₁, s₁₂, s₂₂)`.
///
/// `S` is the symmetric matrix that maps the unit circle to the ellipse. Unlike the semi-axes
/// and the angle it stays regular at a circle, and all five parameters are lengths. They are
/// taken in the frame of the current axes, where `S` is diagonal.
struct Row {
    dist: f64,
    grad: SVector<f64, 5>,
}

fn linearize(e: &EllipseF64, pts: &[Point2f], rows: &mut Vec<Row>) {
    rows.clear();
    rows.extend(pts.iter().map(|&p| {
        let f = e.foot(p);
        // Moving the foot along the curve is first-order free, so only the normal
        // displacement of the curve at the foot counts.
        let (n, w) = (f.normal, f.param);
        Row {
            dist: f.dist,
            grad: -SVector::<f64, 5>::new(n.x, n.y, n.x * w.x, n.x * w.y + n.y * w.x, n.y * w.y),
        }
    }));
}

/// `e` with its centre and shape matrix displaced by `d`; `None` when that is no ellipse.
fn displaced(e: &EllipseF64, d: &SVector<f64, 5>) -> Option<EllipseF64> {
    let minor = Vector2::new(-e.major.y, e.major.x);
    let frame = Matrix2::from_columns(&[e.major, minor]);
    let shape = Matrix2::new(e.axes.x + d[2], d[3], d[3], e.axes.y + d[4]);
    EllipseF64::from_shape(
        e.center + frame * Vector2::new(d[0], d[1]),
        frame * shape * frame.transpose(),
    )
}

/// Levenberg–Marquardt on `Σ wᵢ dᵢ²`, returning the ellipse and its rows.
///
/// Each of the `cfg.max_iters` iterations tries one step. With its weights fixed, the sum
/// majorises the robust loss, so a step that lowers the one lowers the other.
fn refine(pts: &[Point2f], cfg: &FitConfig, start: EllipseF64) -> (EllipseF64, Vec<Row>) {
    let mut rows = Vec::with_capacity(pts.len());
    linearize(&start, pts, &mut rows);
    let max_resid = rows.iter().fold(0.0f64, |m, r| m.max(r.dist.abs())) as f32;
    let loss_of = |rows: &[Row]| rows.iter().map(|r| cfg.loss.rho(r.dist)).sum::<f64>();
    let start_loss = loss_of(&rows);

    let mut e = start;
    let mut trial = Vec::with_capacity(pts.len());
    let mut damping = 0.0f64;
    for iter in 0..cfg.max_iters {
        // Annealed as in the other fitters: a small Tukey radius on a contaminated start
        // would reject the inliers.
        let loss = cfg.loss.annealed(iter, max_resid);
        let mut a = SMatrix::<f64, 5, 5>::zeros();
        let mut b = SVector::<f64, 5>::zeros();
        let mut cost = 0.0f64;
        for r in &rows {
            let w = loss.weight(r.dist as f32);
            for j in 0..5 {
                let wj = w * r.grad[j];
                for i in j..5 {
                    a[(i, j)] += wj * r.grad[i];
                }
                b[j] -= wj * r.dist;
            }
            cost += w * r.dist * r.dist;
        }
        let ridge = damping * a.trace() / 5.0;
        for i in 0..5 {
            a[(i, i)] += ridge;
        }

        // Cholesky reads the lower triangle only.
        let step = a.cholesky().map(|c| c.solve(&b));
        let next = step.as_ref().and_then(|d| displaced(&e, d));
        if let (Some(d), Some(next)) = (step, next) {
            let moved = d.fixed_rows::<2>(0).norm()
                + (d[2] * d[2] + 2.0 * d[3] * d[3] + d[4] * d[4]).sqrt();
            let settled = moved < cfg.tol as f64 && loss == cfg.loss;
            linearize(&next, pts, &mut trial);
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

    // Annealing can leave the basin of a good start; the configured loss decides.
    if loss_of(&rows) <= start_loss {
        (e, rows)
    } else {
        linearize(&start, pts, &mut rows);
        (start, rows)
    }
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
