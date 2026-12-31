//! A fitted line in `f64`, with what the relations need of it.

use nalgebra::{Matrix2, Vector2};
use vm_primitives::Line2f;

use crate::fit::{Fit, FitStatus};

/// A line through `p` along the unit vector `dir`, with points between `lo` and `hi` along it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Edge {
    pub(crate) p: Vector2<f64>,
    pub(crate) dir: Vector2<f64>,
    pub(crate) lo: f64,
    pub(crate) hi: f64,
    /// Covariance of the angle and the offset along [`normal`](Self::normal) at `p`.
    pub(crate) cov: Option<Matrix2<f64>>,
    pub(crate) status: FitStatus,
}

impl From<&Fit<Line2f>> for Edge {
    fn from(fit: &Fit<Line2f>) -> Self {
        let line = &fit.model;
        let dir = Vector2::new(f64::from(line.dir.x), f64::from(line.dir.y));
        let (lo, hi) = fit.extent();
        Self {
            p: Vector2::new(f64::from(line.p.x), f64::from(line.p.y)),
            // Unit length to `f32` precision only.
            dir: dir / dir.norm(),
            lo,
            hi,
            cov: fit.covariance(),
            status: fit.status,
        }
    }
}

impl Edge {
    /// `dir` turned by +90°.
    pub(crate) fn normal(&self) -> Vector2<f64> {
        Vector2::new(-self.dir.y, self.dir.x)
    }

    /// Station along the line and signed distance from it.
    pub(crate) fn coordinates(&self, q: Vector2<f64>) -> (f64, f64) {
        let d = q - self.p;
        (self.dir.dot(&d), self.normal().dot(&d))
    }

    /// Variance of `angle · e_angle + offset · e_offset`, with `e` the errors of the fit.
    pub(crate) fn variance(&self, angle: f64, offset: f64) -> Option<f64> {
        let c = self.cov?;
        Some(
            angle * angle * c[(0, 0)]
                + 2.0 * angle * offset * c[(0, 1)]
                + offset * offset * c[(1, 1)],
        )
    }

    /// The same line pointing the other way.
    pub(crate) fn reversed(self) -> Self {
        // The normal turns too, and with it the sign of the offset.
        let cov = self.cov.map(|mut c| {
            c[(0, 1)] = -c[(0, 1)];
            c[(1, 0)] = -c[(1, 0)];
            c
        });
        Self {
            dir: -self.dir,
            lo: -self.hi,
            hi: -self.lo,
            cov,
            ..self
        }
    }

    /// The same line pointing along `dir`, or as nearly as it can.
    pub(crate) fn along(self, dir: Vector2<f64>) -> Self {
        if self.dir.dot(&dir) < 0.0 {
            self.reversed()
        } else {
            self
        }
    }

    /// Angle from this line to `other`, in radians, -π to π.
    pub(crate) fn angle_to(&self, other: &Self) -> f64 {
        self.dir.perp(&other.dir).atan2(self.dir.dot(&other.dir))
    }
}
