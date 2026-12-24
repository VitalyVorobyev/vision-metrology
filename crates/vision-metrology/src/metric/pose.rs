//! A pose from its 4x4 matrix, the form calibration files and robot controllers use.

use nalgebra::{Matrix3, Matrix4, Quaternion, Rotation3, Translation3, UnitQuaternion};
use vm_primitives::Error;

use super::types::Pose3;

/// How far a number that a rotation fixes may be from its exact value: an entry of `R^T R`,
/// an entry of a homogeneous transform's bottom row, or the length of a quaternion.
///
/// Rounding a rotation matrix to three decimals moves each entry by at most `d = 5e-4`, and
/// so an entry of `R^T R` by at most `2 sqrt(3) d + 3 d^2 = 1.74e-3`: a column of a rotation
/// has a 1-norm of at most `sqrt(3)`. A quaternion's length moves by at most `2 d`. A scale
/// or a shear of 1 % moves any of them by 0.01 or more.
pub(super) const RIGID_TOLERANCE: f64 = 2e-3;

/// The pose that the homogeneous matrix `m` describes: `m * [p, 1] = [pose * p, 1]`.
///
/// `m` holds the rotation in its first three rows and columns and the translation, in
/// millimetres, in its last column. It is camera-from-reference where a [`Pose3`] is; the
/// direction cannot be checked. The matrix may be rounded, down to three decimals: the
/// result has the rotation nearest to it. The way back is `pose.to_homogeneous()`.
///
/// ```
/// use nalgebra::Matrix4;
/// use vision_metrology::metric::pose_from_matrix;
///
/// // Half a turn about y, 300 mm away.
/// let mut m = Matrix4::from_diagonal(&[-1.0, 1.0, -1.0, 1.0].into());
/// m[(2, 3)] = 300.0;
/// let pose = pose_from_matrix(&m)?;
/// assert_eq!(pose.translation.vector.z, 300.0);
///
/// // A scaled matrix is not a pose.
/// assert!(pose_from_matrix(&(m * 2.0)).is_err());
/// # Ok::<(), vision_metrology::Error>(())
/// ```
///
/// # Errors
/// [`Error::InvalidConfig`] when `m` holds a NaN or infinite entry or a translation too large
/// for `f32`, when its bottom row is not `[0, 0, 0, 1]`, as in a transposed matrix, or when
/// its 3x3 block `R` is not a rotation: a reflection, or an entry of `R^T R` or of the
/// bottom row is off by more than 0.002.
pub fn pose_from_matrix(m: &Matrix4<f64>) -> Result<Pose3, Error> {
    if !m.iter().all(|v| v.is_finite()) {
        return Err(Error::InvalidConfig("a pose matrix must be finite"));
    }
    let bottom = [m[(3, 0)], m[(3, 1)], m[(3, 2)], m[(3, 3)] - 1.0];
    if bottom.iter().any(|v| v.abs() > RIGID_TOLERANCE) {
        return Err(Error::InvalidConfig(
            "a pose matrix's bottom row must be [0, 0, 0, 1]; the translation goes in the \
             last column",
        ));
    }
    let not_a_rotation = Error::InvalidConfig(
        "a pose matrix's 3x3 block must be a rotation, without scale, shear or reflection",
    );
    let r: Matrix3<f64> = m.fixed_view::<3, 3>(0, 0).into_owned();
    let error = (r.transpose() * r - Matrix3::identity()).amax();
    // Written so that an overflow to NaN fails.
    if !(error <= RIGID_TOLERANCE && r.determinant() > 0.0) {
        return Err(not_a_rotation);
    }
    let translation = Translation3::new(m[(0, 3)] as f32, m[(1, 3)] as f32, m[(2, 3)] as f32);
    if !translation.vector.iter().all(|v| v.is_finite()) {
        return Err(Error::InvalidConfig(
            "a pose matrix's translation must fit an f32",
        ));
    }
    // From the SVD. An iterative extraction that starts at the identity, such as
    // `UnitQuaternion::from_matrix`, stays there for many half turns.
    let svd = r.svd(true, true);
    let (Some(u), Some(v_t)) = (svd.u, svd.v_t) else {
        return Err(not_a_rotation);
    };
    let q = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(u * v_t));
    // `nalgebra::convert` only widens, so the narrowing is done component-wise.
    let rotation = UnitQuaternion::new_normalize(Quaternion::new(
        q.scalar() as f32,
        q.imag().x as f32,
        q.imag().y as f32,
        q.imag().z as f32,
    ));
    Ok(Pose3::from_parts(translation, rotation))
}

#[cfg(test)]
mod tests {
    use nalgebra::Vector3;

    use super::*;

    fn tilted() -> Matrix4<f64> {
        let axis = Vector3::new(1.0, 2.0, 3.0).normalize() * 0.7;
        let mut m = Rotation3::new(axis).to_homogeneous();
        m[(0, 3)] = 4.0;
        m[(1, 3)] = -7.0;
        m[(2, 3)] = 300.0;
        m
    }

    #[test]
    fn takes_a_point_where_the_matrix_does() {
        for decimals in [None, Some(1e4), Some(1e3)] {
            let exact = tilted();
            let stored = decimals.map_or(exact, |d| exact.map(|v| (v * d).round() / d));
            let pose = pose_from_matrix(&stored).expect("a rigid transform");
            let p = Vector3::new(30.0, -20.0, 5.0);
            let want = (exact * p.push(1.0)).xyz().cast::<f32>();
            let got = (pose * nalgebra::Point3::from(p.cast::<f32>())).coords;
            let off = (got - want).norm();
            assert!(off < 0.05, "{off} mm off with {decimals:?}");
            assert!((pose.rotation.norm() - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn says_what_is_wrong() {
        let with = |i, j, v| {
            let mut m = tilted();
            m[(i, j)] = v;
            m
        };
        let mirrored = tilted() * Matrix4::from_diagonal(&[1.0, 1.0, -1.0, 1.0].into());
        for (m, word) in [
            (with(1, 1, f64::NAN), "finite"),
            (with(3, 0, f64::INFINITY), "finite"),
            (tilted().transpose(), "bottom row"),
            (tilted() * 2.0, "bottom row"),
            (with(0, 3, 1e39), "f32"),
            (mirrored, "rotation"),
            (with(0, 0, 1e200), "rotation"),
            (with(0, 0, 0.0), "rotation"),
            (
                with(3, 3, 1.0) - Matrix4::from_diagonal(&[0.01, 0.0, 0.0, 0.0].into()),
                "rotation",
            ),
        ] {
            match pose_from_matrix(&m) {
                Err(Error::InvalidConfig(why)) => assert!(why.contains(word), "{word}: {why}"),
                other => panic!("{word}: {other:?}"),
            }
        }
    }
}
