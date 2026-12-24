//! Direct algebraic ellipse fitting: Fitzgibbon DLS.
//!
//! Constraint: `4AC − B² = 1`, which forces an ellipse solution.
//! Reduced 3×3 eigenproblem `M a₁ = λ a₁` where
//! `M = C₁₁⁻¹ (S₁₁ − S₁₂ S₂₂⁻¹ S₂₁)`.
//! After selecting the ellipse eigenvector, the full coefficient vector is
//! rescaled to satisfy `a₁ᵀ C₁₁ a₁ = 1` (the actual constraint).
//!
//! Input coordinates are translated to their centroid and scaled to unit
//! variance before forming the scatter matrix. The ellipse is read off the
//! coefficients in that frame and then moved back, so its precision does not
//! depend on where the points are.
//!
//! # References
//! - Fitzgibbon, A., Pilu, M., Fisher, R.B. (1999). Direct least squares
//!   fitting of ellipses. IEEE TPAMI 21(5), 476–480.

use nalgebra::{Matrix2, Matrix3, Matrix6, SVD, Vector2, Vector3};
use vm_primitives::{Error, Point2f};

use super::ellipse_geom::{EllipseF64, wide};
use super::is_line_to_rounding;

// ---------------------------------------------------------------------------
// Coordinate normalisation helpers
// ---------------------------------------------------------------------------

/// Centroid and RMS distance from it: `x' = (x - cx) / scale`, `y' = (y - cy) / scale`
/// have zero mean and unit spread.
pub(super) fn normalise_params(pts: &[Point2f]) -> (Vector2<f64>, f64) {
    let n = pts.len() as f64;
    let c = pts.iter().map(|&p| wide(p)).sum::<Vector2<f64>>() / n;
    let var = pts
        .iter()
        .map(|&p| (wide(p) - c).norm_squared())
        .sum::<f64>()
        / n;
    (c, var.sqrt())
}

/// The ellipse through five points, or `None` when their conic is another one.
///
/// The conics through the first four are the mixtures of two pairs of lines through them, and
/// the fifth fixes the mixture.
pub(super) fn ellipse_through(p: [Point2f; 5]) -> Option<EllipseF64> {
    let (origin, scale) = normalise_params(&p);
    let q = p.map(|p| (wide(p) - origin) / scale);
    let line = |i: usize, j: usize| {
        let (a, b) = (q[i], q[j]);
        Vector3::new(a.y - b.y, b.x - a.x, a.perp(&b))
    };
    let at = |l: &Vector3<f64>| l.x * q[4].x + l.y * q[4].y + l.z;
    let ((a, b), (c, d)) = ((line(0, 1), line(2, 3)), (line(0, 2), line(1, 3)));
    let (ab, cd) = (at(&c) * at(&d), -at(&a) * at(&b));
    let pair = |l: Vector3<f64>, m: Vector3<f64>| {
        [
            l.x * m.x,
            l.x * m.y + l.y * m.x,
            l.y * m.y,
            l.x * m.z + l.z * m.x,
            l.y * m.z + l.z * m.y,
            l.z * m.z,
        ]
    };
    let (u, v) = (pair(a, b), pair(c, d));
    let conic: [f64; 6] = std::array::from_fn(|i| ab * u[i] + cd * v[i]);
    let discriminant = 4.0 * conic[0] * conic[2] - conic[1] * conic[1];
    if discriminant.is_nan() || discriminant <= 0.0 {
        return None;
    }
    ellipse_of(&conic, origin, scale)
}

// ---------------------------------------------------------------------------
// Design matrix helpers
// ---------------------------------------------------------------------------

/// Build the 6-column design matrix row for point `(x, y)`.
/// Row = `[x², xy, y², x, y, 1]`.
#[inline]
fn design_row_xy(x: f64, y: f64) -> [f64; 6] {
    [x * x, x * y, y * y, x, y, 1.0]
}

/// Accumulate `DᵀD` (6×6 scatter matrix) from a normalised set of points.
fn scatter_matrix_xy(pts: impl Iterator<Item = Vector2<f64>>) -> Matrix6<f64> {
    let mut s = Matrix6::<f64>::zeros();
    for p in pts {
        let r = design_row_xy(p.x, p.y);
        for i in 0..6 {
            for j in i..6 {
                let v = r[i] * r[j];
                s[(i, j)] += v;
                if i != j {
                    s[(j, i)] += v;
                }
            }
        }
    }
    s
}

// ---------------------------------------------------------------------------
// Denormalisation
// ---------------------------------------------------------------------------

/// The ellipse of a conic fitted in normalised coordinates, in the original ones. `None`
/// when it has no real points or its axes are not both finite and positive.
pub(super) fn ellipse_of(
    coeffs: &[f64; 6],
    origin: Vector2<f64>,
    scale: f64,
) -> Option<EllipseF64> {
    let [a, b, c, d, e, f] = *coeffs;
    let q = Matrix2::new(a, 0.5 * b, 0.5 * b, c);
    let center = q.try_inverse()? * Vector2::new(d, e) * -0.5;
    let at_center = 0.5 * (d * center.x + e * center.y) + f;
    // (p − center)ᵀ Q (p − center) = −F(center), so the shape matrix is (Q / −F)^(−1/2).
    let eig = (q / -at_center).symmetric_eigen();
    let axes = eig.eigenvalues.map(|l| l.sqrt().recip());
    let shape = eig.eigenvectors * Matrix2::from_diagonal(&axes) * eig.eigenvectors.transpose();
    EllipseF64::from_shape(origin + center * scale, shape * scale)
}

// ---------------------------------------------------------------------------
// Fitzgibbon DLS fit
// ---------------------------------------------------------------------------

/// Fit an ellipse using the Fitzgibbon DLS (`4AC − B² = 1`) constraint.
///
/// Solves the generalized 3×3 eigenproblem
/// `(S₁₁ − S₁₂ S₂₂⁻¹ S₂₁) a₁ = λ C₁₁ a₁`
/// using the Schur decomposition of `M = C₁₁⁻¹ T` (real, generally
/// non-symmetric). For each real eigenvalue `λ > 0`, the corresponding
/// eigenvector is recovered via SVD of `(M − λI)`. The candidate satisfying
/// the ellipse condition `4AC − B² > 0` (positive definite quadratic form) is
/// rescaled to `a₁ᵀ C₁₁ a₁ = 1` before recovering the full 6-vector.
///
/// # Errors
/// - [`Error::InsufficientData`] when `pts.len() < 5`.
/// - [`Error::Degenerate`] when no valid ellipse eigenvector is found or the
///   system is numerically singular.
///
/// The points must be finite; the public fitters check that.
pub(super) fn fit_fitzgibbon(pts: &[Point2f]) -> Result<EllipseF64, Error> {
    if pts.len() < 5 {
        return Err(Error::InsufficientData {
            need: 5,
            got: pts.len(),
        });
    }

    // Normalise coordinates for numerical stability.
    let (origin, scale) = normalise_params(pts);
    if scale <= 0.0 {
        return Err(Error::Degenerate("ellipse fit: points are coincident"));
    }

    // Scatter matrix in normalised coordinates.
    let s = scatter_matrix_xy(pts.iter().map(|&p| (wide(p) - origin) / scale));

    // Rounded points of a line pass through a thin ellipse, which measures the rounding.
    let max = pts.iter().fold(Vector2::zeros(), |m: Vector2<f64>, &p| {
        m.sup(&wide(p).abs())
    }) / scale;
    let mean = |i, j| s[(i, j)] / pts.len() as f64;
    if is_line_to_rounding(mean(3, 3), mean(3, 4), mean(4, 4), max.x, max.y) {
        return Err(Error::Degenerate("ellipse fit: points are collinear"));
    }

    // Block-partition S into 3×3 sub-blocks:
    //   S = [[S11, S12], [S21, S22]]
    let s11 = s.fixed_view::<3, 3>(0, 0).into_owned();
    let s12 = s.fixed_view::<3, 3>(0, 3).into_owned();
    let s21 = s.fixed_view::<3, 3>(3, 0).into_owned();
    let s22 = s.fixed_view::<3, 3>(3, 3).into_owned();

    // Fitzgibbon constraint matrix top-left block C₁₁ (encodes 4AC − B² = 1):
    //   C₁₁ = [[0, 0, 2],
    //           [0,-1, 0],
    //           [2, 0, 0]]
    let c11 = Matrix3::<f64>::from_row_slice(&[0.0, 0.0, 2.0, 0.0, -1.0, 0.0, 2.0, 0.0, 0.0]);

    let s22_inv = s22
        .try_inverse()
        .ok_or(Error::Degenerate("S22 block is singular in Fitzgibbon fit"))?;
    let c11_inv = c11.try_inverse().ok_or(Error::Degenerate(
        "Fitzgibbon constraint matrix C11 is singular",
    ))?;

    // T = S₁₁ − S₁₂ S₂₂⁻¹ S₂₁  (symmetric, positive semi-definite)
    let t = s11 - s12 * s22_inv * s21;

    // M = C₁₁⁻¹ T  — real but NOT symmetric in general.
    // The generalized eigenproblem T a₁ = λ C₁₁ a₁ has the same eigenvalues
    // as the standard problem M a₁ = λ a₁. Use the Schur decomposition to
    // obtain real eigenvalues, then recover each eigenvector via SVD of (M − λI).
    let m = c11_inv * t;

    // Real Schur decomposition: M = Q T Q^T where T is quasi-upper-triangular.
    // `eigenvalues()` returns Some(v) only when all eigenvalues are real.
    let schur = m.schur();
    let eigenvalues = schur
        .eigenvalues()
        .ok_or(Error::Degenerate("Fitzgibbon fit: complex eigenvalues"))?;

    // For each real eigenvalue λ, recover the eigenvector as the right singular
    // vector of (M − λI) corresponding to the smallest singular value, then
    // apply the ellipse condition check.
    let mut best_a1: Option<Vector3<f64>> = None;
    for &lam in eigenvalues.iter() {
        // Eigenvector via null space of (M − λI).
        let deflated = m - Matrix3::from_diagonal_element(lam);
        // SVD: the last right singular vector (smallest singular value) is the null vector.
        let svd = SVD::new(deflated, false, true);
        let vt = svd
            .v_t
            .ok_or(Error::Degenerate("SVD failed in Fitzgibbon fit"))?;
        // Last row of V^T = last column of V = null-space vector.
        let a1 = Vector3::new(vt[(2, 0)], vt[(2, 1)], vt[(2, 2)]);

        // Ellipse condition: 4AC − B² > 0.
        let cap_a = a1[0];
        let cap_b = a1[1];
        let cap_c = a1[2];
        if 4.0 * cap_a * cap_c - cap_b * cap_b <= 0.0 {
            continue;
        }

        // Rescale to satisfy a₁ᵀ C₁₁ a₁ = 1.
        let constraint_val = a1.dot(&(c11 * a1));
        if constraint_val <= 0.0 {
            continue;
        }
        best_a1 = Some(a1 / constraint_val.sqrt());
        break;
    }

    let a1 = best_a1.ok_or(Error::Degenerate(
        "Fitzgibbon fit: no valid ellipse eigenvector found",
    ))?;

    // Recover unconstrained bottom coefficients: a₂ = −S₂₂⁻¹ S₂₁ a₁.
    let a2 = -(s22_inv * s21) * a1;

    // Assemble full normalised-space coefficient vector.
    let raw_n = [a1[0], a1[1], a1[2], a2[0], a2[1], a2[2]];

    ellipse_of(&raw_n, origin, scale).ok_or(Error::Degenerate(
        "ellipse fit: the points do not determine an ellipse",
    ))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use core::f32::consts::PI;
    use vm_primitives::{Point2f, Vec2f};

    use vm_primitives::Ellipse2f;

    /// Generate exact points on an ellipse.
    fn ellipse_points(ell: &Ellipse2f, n: usize) -> Vec<Point2f> {
        (0..n)
            .map(|i| {
                let t = 2.0 * PI * i as f32 / n as f32;
                ell.point_at(t)
            })
            .collect()
    }

    #[test]
    fn fitzgibbon_fits_rotated_ellipse() {
        // 20 exact points on an ellipse: a=20, b=8, angle=45°, centre=(60,40).
        // Fitzgibbon fit should recover axes within 0.3 px.
        let ell = Ellipse2f {
            center: Point2f::new(60.0, 40.0),
            semi_axes: Vec2f::new(20.0, 8.0),
            angle: PI / 4.0,
        };
        let pts = ellipse_points(&ell, 20);
        let recovered = fit_fitzgibbon(&pts).expect("fitzgibbon fit").to_f32();
        assert!(
            (recovered.center.x - 60.0).abs() < 0.5,
            "cx={}",
            recovered.center.x
        );
        assert!(
            (recovered.center.y - 40.0).abs() < 0.5,
            "cy={}",
            recovered.center.y
        );
        assert!(
            (recovered.semi_major() - 20.0).abs() < 0.3,
            "a={}",
            recovered.semi_major()
        );
        assert!(
            (recovered.semi_minor() - 8.0).abs() < 0.3,
            "b={}",
            recovered.semi_minor()
        );
    }

    #[test]
    fn insufficient_data_returns_error() {
        let pts = vec![Point2f::new(1.0, 2.0); 3];
        assert!(fit_fitzgibbon(&pts).is_err());
    }
}
