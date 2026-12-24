//! Planes `z(x, y)` through points in space.

use nalgebra::{Matrix3, RowVector3, Vector3};
use vm_primitives::{Error, Point3f};

use super::uncertainty::Used;
use super::{FitConfig, FitStatus, RobustLoss};

/// A plane fitted by [`fit_plane`] as a height over `x` and `y`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PlaneFit {
    /// The (weighted) mean `(x, y)` of the points used.
    pub center: [f64; 2],
    /// Height of the plane at [`center`](Self::center).
    pub height: f64,
    /// Change of the height along `x` and along `y`.
    pub slope: [f64; 2],
    /// Whether the refinement ended at the best fit.
    pub status: FitStatus,
    /// Root-mean-square distance of the points used from the plane, square to it.
    pub rms: f64,
    /// Largest distance of a point used from the plane, square to it. With a robust loss the points
    /// that it dropped are further off.
    pub max_dev: f64,
    /// How many points the fit used.
    pub n_used: usize,
    /// Inverse of the normal equations.
    inverse: Matrix3<f64>,
    /// The variance of a point along `z`.
    variance: Option<f64>,
}

impl PlaneFit {
    /// Height of the plane at `(x, y)`.
    #[inline]
    pub fn at(&self, x: f64, y: f64) -> f64 {
        self.height + self.slope[0] * (x - self.center[0]) + self.slope[1] * (y - self.center[1])
    }

    /// Unit normal of the plane, upwards.
    pub fn normal(&self) -> Vector3<f64> {
        Vector3::new(-self.slope[0], -self.slope[1], 1.0).normalize()
    }

    /// Cosine of the angle between the plane and the `xy` plane: a height difference times this is
    /// a distance from the plane.
    pub fn cosine(&self) -> f64 {
        1.0 / self.slope[0].hypot(self.slope[1]).hypot(1.0)
    }

    /// Covariance of `(height, slope x, slope y)`, where the first is independent of the others.
    ///
    /// It describes random errors of the points, whose size is taken from the residuals.
    /// [`fit_plane`] takes them as independent, and `HeightMap::plane` allows for the correlation
    /// that they show. A form error counts as noise. `None` when the fit did not converge or has no
    /// more points than parameters.
    pub fn covariance(&self) -> Option<Matrix3<f64>> {
        let sound = self.status == FitStatus::Converged;
        self.variance.filter(|_| sound).map(|v| self.inverse * v)
    }

    /// Standard deviation of the height of the plane at `(x, y)`.
    pub fn sigma_at(&self, x: f64, y: f64) -> Option<f64> {
        let g = RowVector3::new(1.0, x - self.center[0], y - self.center[1]);
        self.covariance()
            .map(|c| (g * c * g.transpose())[(0, 0)].max(0.0).sqrt())
    }

    /// Standard deviation of one point along `z`, as [`covariance`](Self::covariance) uses it.
    pub fn point_sigma(&self) -> Option<f64> {
        self.variance.map(f64::sqrt)
    }

    /// As `Fit::correlated`, for points of which `factor` count as one.
    #[cfg(feature = "profile")]
    pub(crate) fn correlated(mut self, factor: f64) -> Self {
        let n = self.n_used as f64;
        let enough = n > 4.0 * factor;
        let widened = factor * (n - 3.0) / (n - 3.0 * factor);
        self.variance = self.variance.filter(|_| enough).map(|v| v * widened);
        self
    }
}

/// Fit a plane `z(x, y)` to points in space, by the distance along `z`.
///
/// For a surface that a scanner sees from above, with its errors along `z`. The residuals are given
/// square to the plane. The loss works on those, in the unit of the points; [`FitConfig::ransac`]
/// is not supported.
///
/// # Errors
/// - [`Error::InvalidConfig`] for a setting that no fit accepts, and with a RANSAC start.
/// - [`Error::InsufficientData`] with fewer than 3 points.
/// - [`Error::Degenerate`] for a point that is not finite, points whose `(x, y)` lie on a line, and
///   a robust loss that drops all but a few.
pub fn fit_plane(points: &[Point3f], cfg: &FitConfig) -> Result<PlaneFit, Error> {
    cfg.validate()?;
    if cfg.ransac.is_some() {
        return Err(Error::InvalidConfig(
            "fit: a plane has no RANSAC start, use a mask or a robust loss",
        ));
    }
    if points.len() < 3 {
        return Err(Error::InsufficientData {
            need: 3,
            got: points.len(),
        });
    }
    let mut plane = solve(points, |_| 1.0)?;
    let residual = |plane: &PlaneFit, p: &Point3f| {
        let [x, y, z] = [p.x, p.y, p.z].map(f64::from);
        (z - plane.at(x, y)) * plane.cosine()
    };
    let mut status = FitStatus::Converged;
    if cfg.loss != RobustLoss::None {
        status = FitStatus::NotConverged;
        let worst = (points.iter()).fold(0.0f64, |m, p| m.max(residual(&plane, p).abs()));
        for i in 0..cfg.max_iters {
            let loss = cfg.loss.annealed(i, worst as f32);
            let next = solve(points, |p| loss.weight(residual(&plane, p) as f32))?;
            // The largest move of the plane within about two standard deviations of the points.
            let reach = next.inverse;
            let [sx, sy] = [reach[(1, 1)], reach[(2, 2)]].map(|v| {
                if v > 0.0 {
                    2.0 / (v * points.len() as f64).sqrt()
                } else {
                    0.0
                }
            });
            let moved = (next.height - plane.at(next.center[0], next.center[1])).abs()
                + (next.slope[0] - plane.slope[0]).abs() * sx
                + (next.slope[1] - plane.slope[1]).abs() * sy;
            plane = next;
            if loss == cfg.loss {
                status = FitStatus::after(moved, cfg.tol, plane.height.abs());
                if moved < f64::from(cfg.tol) {
                    break;
                }
            }
        }
    }
    let residuals = points.iter().map(|p| residual(&plane, p) as f32);
    let used = Used::collect(cfg.loss, None, residuals, 3)?;
    let n = used.inliers.len();
    let weight = plane.rms;
    let square = match cfg.loss {
        RobustLoss::None => used.sum_sq / n as f64,
        _ => used.mean_sq(weight, 3),
    };
    let along = plane.cosine();
    plane.status = status;
    plane.rms = (used.sum_sq / n as f64).sqrt();
    plane.max_dev = f64::from(used.max_dev);
    plane.n_used = n;
    plane.variance = (n > 3)
        .then(|| square * n as f64 / (n - 3) as f64 / (along * along))
        .filter(|v| v.is_finite());
    Ok(plane)
}

/// One weighted solve. The sum of the weights is left in `rms`.
fn solve(points: &[Point3f], weight: impl Fn(&Point3f) -> f64) -> Result<PlaneFit, Error> {
    let number = |p: &Point3f| Vector3::new(p.x, p.y, p.z).cast::<f64>();
    let (mut sum, mut total) = (Vector3::zeros(), 0.0);
    for p in points {
        let w = weight(p);
        sum += number(p) * w;
        total += w;
    }
    if total <= 0.0 {
        return Err(Error::Degenerate(
            "plane fit: all points were down-weighted",
        ));
    }
    let mean = sum / total;
    if !mean.iter().all(|v| v.is_finite()) {
        return Err(super::NOT_FINITE);
    }
    let [mut xx, mut xy, mut yy, mut xz, mut yz] = [0.0; 5];
    for p in points {
        let w = weight(p);
        let d = number(p) - mean;
        xx += w * d.x * d.x;
        xy += w * d.x * d.y;
        yy += w * d.y * d.y;
        xz += w * d.x * d.z;
        yz += w * d.y * d.z;
    }
    let det = xx * yy - xy * xy;
    // The smaller of the two spreads over the larger, squared: below this it is rounding.
    if det.is_nan() || det <= 1e-10 * (xx + yy) * (xx + yy) {
        return Err(Error::Degenerate("plane fit: the points lie on a line"));
    }
    let (a, b) = ((yy * xz - xy * yz) / det, (xx * yz - xy * xz) / det);
    Ok(PlaneFit {
        center: [mean.x, mean.y],
        height: mean.z,
        slope: [a, b],
        status: FitStatus::Converged,
        rms: total,
        max_dev: 0.0,
        n_used: points.len(),
        inverse: Matrix3::new(
            1.0 / total,
            0.0,
            0.0,
            0.0,
            yy / det,
            -xy / det,
            0.0,
            -xy / det,
            xx / det,
        ),
        variance: None,
    })
}
