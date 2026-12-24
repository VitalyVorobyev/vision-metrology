//! Lifting one view's pixel translation to a plane displacement at one point.

use nalgebra::{Matrix2, Matrix3, Vector2, Vector3};
use vm_primitives::Projective2f;

use super::types::ViewShift;

// Invariant 20: every quantity here is f64.

/// A view's image→plane map, or `None` when the homography is not invertible.
pub(super) fn image_to_plane(h: &Projective2f) -> Option<Matrix3<f64>> {
    let m: Matrix3<f64> = h.matrix().cast::<f64>();
    if !m.iter().all(|v| v.is_finite()) {
        return None;
    }
    let inv = m.try_inverse()?;
    inv.iter().all(|v| v.is_finite()).then_some(inv)
}

/// One view's translation on the plane.
#[derive(Debug, Clone, Copy)]
pub(super) struct Lift {
    /// The region centroid on the plane, mm.
    pub lever: Vector2<f64>,
    /// The plane displacement of that point, mm.
    pub d: Vector2<f64>,
    /// Inverse covariance of `d`, 1/mm².
    pub info: Matrix2<f64>,
}

/// `g · (x, y, 1)`, perspective-divided, with the divisor.
fn map(g: &Matrix3<f64>, x: f64, y: f64) -> Option<(Vector2<f64>, f64)> {
    let p = g * Vector3::new(x, y, 1.0);
    let scale = p.x.abs().max(p.y.abs()).max(1.0);
    if p.z.is_nan() || p.z.abs() <= 1e-12 * scale {
        return None;
    }
    let q = Vector2::new(p.x / p.z, p.y / p.z);
    (q.x.is_finite() && q.y.is_finite()).then_some((q, p.z))
}

/// The Jacobian of `map` at `(x, y)`.
fn jacobian(g: &Matrix3<f64>, x: f64, y: f64) -> Option<Matrix2<f64>> {
    let (q, w) = map(g, x, y)?;
    Some(Matrix2::new(
        (g[(0, 0)] - q.x * g[(2, 0)]) / w,
        (g[(0, 1)] - q.x * g[(2, 1)]) / w,
        (g[(1, 0)] - q.y * g[(2, 0)]) / w,
        (g[(1, 1)] - q.y * g[(2, 1)]) / w,
    ))
}

/// Lift `shift` through the image→plane map `g` at the shift's centroid.
///
/// The displacement is the exact plane distance between `g(c)` and `g(c + d)`. Its
/// covariance is the pixel covariance (floored by `floor_px` in quadrature) through the
/// local Jacobian at the midpoint. `None` for non-finite input, a point sent to
/// infinity, a shift across the plane's horizon, or a covariance that is not positive definite.
pub(super) fn lift(g: &Matrix3<f64>, shift: &ViewShift, floor_px: f64) -> Option<Lift> {
    let (cx, cy) = (shift.centroid.x as f64, shift.centroid.y as f64);
    let (dx, dy) = (shift.d_px.x as f64, shift.d_px.y as f64);
    let [sxx, sxy, syy] = shift.covariance.map(f64::from);
    if ![cx, cy, dx, dy, sxx, sxy, syy]
        .iter()
        .all(|v| v.is_finite())
    {
        return None;
    }
    let (p0, w0) = map(g, cx, cy)?;
    let (p1, w1) = map(g, cx + dx, cy + dy)?;
    // The plane's horizon lies between the two points, so one of them does not
    // see the plane. Their signs, unlike either sign alone, do not depend on
    // the homography's arbitrary scale.
    if (w0 > 0.0) != (w1 > 0.0) {
        return None;
    }
    let j = jacobian(g, cx + 0.5 * dx, cy + 0.5 * dy)?;
    let f2 = floor_px * floor_px;
    let cov_px = Matrix2::new(sxx + f2, sxy, sxy, syy + f2);
    let cov = j * cov_px * j.transpose();
    let det = cov[(0, 0)] * cov[(1, 1)] - cov[(0, 1)] * cov[(1, 0)];
    if !(det > 0.0 && cov[(0, 0)] > 0.0) {
        return None;
    }
    let info = cov.try_inverse()?;
    Some(Lift {
        lever: p0,
        d: p1 - p0,
        info: 0.5 * (info + info.transpose()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vm_primitives::{Point2f, Vec2f};

    fn shift(c: (f32, f32), d: (f32, f32), var: f32) -> ViewShift {
        ViewShift {
            d_px: Vec2f::new(d.0, d.1),
            covariance: [var, 0.0, var],
            centroid: Point2f::new(c.0, c.1),
            accepted: true,
            closure_px: None,
        }
    }

    /// Under perspective the point and its displacement are mapped one by one, and the covariance
    /// goes through the derivatives halfway between them.
    #[test]
    fn a_perspective_lift_agrees_with_differences() {
        let g = Matrix3::new(0.05, 0.004, -16.0, -0.003, 0.06, -12.0, 2e-4, -3e-4, 1.0);
        let on = |x: f64, y: f64| {
            let p = g * Vector3::new(x, y, 1.0);
            Vector2::new(p.x / p.z, p.y / p.z)
        };
        let mut seen = shift((340.0, 260.0), (4.0, -2.0), 0.0);
        seen.covariance = [0.04, 0.01, 0.09];
        let l = lift(&g, &seen, 0.3).unwrap();
        assert!((l.lever - on(340.0, 260.0)).norm() < 1e-12);
        assert!((l.d - (on(344.0, 258.0) - on(340.0, 260.0))).norm() < 1e-12);
        let h = 1e-3;
        let dx = (on(342.0 + h, 259.0) - on(342.0 - h, 259.0)) / (2.0 * h);
        let dy = (on(342.0, 259.0 + h) - on(342.0, 259.0 - h)) / (2.0 * h);
        let j = Matrix2::from_columns(&[dx, dy]);
        // The floor adds to both variances.
        let cov = j * Matrix2::new(0.13, 0.01, 0.01, 0.18) * j.transpose();
        assert!(
            (l.info * cov - Matrix2::identity()).norm() < 1e-5,
            "{}",
            l.info
        );
    }

    #[test]
    fn a_singular_homography_and_a_point_at_infinity_do_not_lift() {
        let singular = Projective2f::from_matrix_unchecked(nalgebra::Matrix3::new(
            1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ));
        assert!(image_to_plane(&singular).is_none());
        // Image→plane is the identity with a horizon at x = 100.
        let g = Matrix3::new(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.01, 0.0, 1.0);
        assert!(lift(&g, &shift((100.0, 0.0), (1.0, 0.0), 0.01), 0.01).is_none());
        assert!(lift(&g, &shift((f32::NAN, 0.0), (1.0, 0.0), 0.01), 0.01).is_none());
    }

    /// The region would have to pass through infinity to make this shift, whichever sign
    /// the homography's scale has.
    #[test]
    fn a_shift_across_the_horizon_does_not_lift() {
        for scale in [1.0, -1.0, 512.0, -0.03125] {
            let g = scale * Matrix3::new(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.01, 0.0, 1.0);
            assert!(lift(&g, &shift((95.0, 0.0), (2.0, 0.0), 0.01), 0.01).is_some());
            assert!(lift(&g, &shift((99.0, 0.0), (3.0, 0.0), 0.01), 0.01).is_none());
        }
    }
}
