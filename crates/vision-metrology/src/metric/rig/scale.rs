//! The scale of a trajectory against a length known from outside the rig.

use nalgebra::{Matrix2, SMatrix, Vector2};
use vm_primitives::{Error, Point2f};

use super::types::RigTrajectory;
use crate::relate::Measured;

/// A chord joins the path once it is this many times as long as its standard deviation. The
/// noise lengthens a chord by at most `1 / (2 · GATE²)` of itself, and that much is subtracted.
const GATE: f64 = 20.0;

/// Covariance of the errors of the point, of the open chord and of the length.
type Cov = SMatrix<f64, 5, 5>;

impl RigTrajectory {
    /// The length of the path of the substrate point `point` (substrate coordinates, mm) over
    /// the length `external` of the same path from an encoder, a robot or a gauge, mm. It is 1
    /// where the scale is right, and dividing a measured length by it corrects the scale.
    /// `Ok(None)` when the point does not move measurably, or `external` is 0.
    ///
    /// The [module docs](super#scale-is-not-checked-by-agreement) say what moves the ratio.
    ///
    /// **`sigma`** is the random error of the steps, from their
    /// [`increment_covariance`](super::RigFrame::increment_covariance), with that of `external`.
    /// It is `None` when `external` has none. It takes the errors of the steps as independent, so
    /// it is too small where steps are [`Bridged`](super::RigStep::Bridged) or their rotation is
    /// [held](super::RigStep::SingleView).
    ///
    /// **The path of a noisy point is too long**, by about `σ² / 2d` for each step of length `d`,
    /// and a point at rest adds length at every frame. Steps shorter than 20 of their own
    /// standard deviations are therefore joined until together they are longer, and the rest of
    /// the bias is subtracted. A motion back and forth within that distance does not count.
    /// [`path_length_ratio`](Self::path_length_ratio) does neither.
    ///
    /// # Errors
    /// [`Error::Degenerate`] for a point that is not finite, and for an `external` with a value
    /// or a `sigma` that is negative or not finite.
    pub fn scale_ratio(
        &self,
        point: Point2f,
        external: Measured,
    ) -> Result<Option<Measured>, Error> {
        if !(point.x.is_finite() && point.y.is_finite()) {
            return Err(Error::Degenerate("rig: the point is not finite"));
        }
        let valid = |v: f64| v.is_finite() && v >= 0.0;
        if !(valid(external.value) && external.sigma.is_none_or(valid)) {
            return Err(Error::Degenerate(
                "rig: the external length and its sigma must be finite and not negative",
            ));
        }
        let Some((length, variance)) = self.path_length(point) else {
            return Ok(None);
        };
        if external.value == 0.0 {
            return Ok(None);
        }
        let value = length / external.value;
        Ok(Some(Measured {
            value,
            sigma: external
                .sigma
                .map(|s| (variance.max(0.0) + (value * s).powi(2)).sqrt() / external.value),
        }))
    }

    /// The length of the path of `point` without the bias of the noise, and its variance. `None`
    /// when no chord stands out of the noise.
    fn path_length(&self, point: Point2f) -> Option<(f64, f64)> {
        let mut cov = Cov::zeros();
        let mut chord = Vector2::<f64>::zeros();
        let mut length = 0.0;
        let mut last: Option<Vector2<f64>> = None;
        for w in self.frames.windows(2) {
            let p = (w[0].pose * point).coords.cast::<f64>();
            let inc = w[1].increment;
            // `R − 1` from the angle: `cos θ − 1` has no digits left in f32.
            let theta = f64::from(inc.rotation.angle());
            let (s, half) = (theta.sin(), (0.5 * theta).sin());
            let turn = Matrix2::new(-2.0 * half * half, -s, s, -2.0 * half * half);
            chord += turn * p + inc.translation.vector.cast::<f64>();

            // Errors: p' = R p + t, chord' = chord + (R − 1) p + t.
            let mut a = Cov::identity();
            a.fixed_view_mut::<2, 2>(0, 0)
                .copy_from(&(Matrix2::identity() + turn));
            a.fixed_view_mut::<2, 2>(2, 0).copy_from(&turn);
            let dp = Vector2::new(-s * p.x - p.y * theta.cos(), theta.cos() * p.x - s * p.y);
            let mut b = SMatrix::<f64, 5, 3>::zeros();
            for row in [0, 2] {
                b[(row, 0)] = 1.0;
                b[(row + 1, 1)] = 1.0;
                b[(row, 2)] = dp.x;
                b[(row + 1, 2)] = dp.y;
            }
            let noise = w[1].increment_covariance.cast::<f64>();
            cov = a * cov * a.transpose() + b * noise * b.transpose();

            let var = cov.fixed_view::<2, 2>(2, 2).into_owned();
            let d = chord.norm();
            if d > GATE * var.trace().max(0.0).sqrt() {
                let u = chord / d;
                let across = var.trace() - (u.transpose() * var * u)[(0, 0)];
                length += d - across / (2.0 * d);
                last = Some(u);
                cov = close(&cov, u);
                chord = Vector2::zeros();
            }
        }
        // What is left is too short to have a direction of its own: it counts along the last.
        last.map(|u| (length + u.dot(&chord), close(&cov, u)[(4, 4)]))
    }
}

/// The covariance after a chord along `u` went into the length.
fn close(cov: &Cov, u: Vector2<f64>) -> Cov {
    let mut a = Cov::identity();
    a[(2, 2)] = 0.0;
    a[(3, 3)] = 0.0;
    a[(4, 2)] = u.x;
    a[(4, 3)] = u.y;
    a * cov * a.transpose()
}
