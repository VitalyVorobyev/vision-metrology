//! Canonical calibration types: pinhole intrinsics, Brown-Conrady distortion,
//! a camera model, poses, and the plane types used to turn a pixel into a
//! metric position.

use nalgebra::{Isometry3, Rotation3, UnitQuaternion};
use vm_primitives::{Error, Isometry3f, Point2f, Point3f, Vec3f};

use super::project::plane_basis;

/// Pinhole camera intrinsics, in pixels.
///
/// `fx`/`fy` are the focal lengths in pixel units, `cx`/`cy` the principal
/// point, and `skew` the (usually zero) pixel-axis non-orthogonality term.
/// The intrinsics matrix this represents is
/// `K = [[fx, skew, cx], [0, fy, cy], [0, 0, 1]]`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PinholeIntrinsics {
    /// Focal length along image x, in pixels.
    pub fx: f32,
    /// Focal length along image y, in pixels.
    pub fy: f32,
    /// Principal point x, in pixels.
    pub cx: f32,
    /// Principal point y, in pixels.
    pub cy: f32,
    /// Pixel-axis skew (usually `0.0`).
    pub skew: f32,
}

/// Brown-Conrady 5-parameter radial-tangential distortion model.
///
/// Applied to **normalized** camera coordinates `(x, y) = (X/Z, Y/Z)`:
///
/// ```text
/// r2 = x*x + y*y
/// radial = 1 + k1*r2 + k2*r2^2 + k3*r2^3
/// xd = x*radial + 2*p1*x*y + p2*(r2 + 2*x*x)
/// yd = y*radial + p1*(r2 + 2*y*y) + 2*p2*x*y
/// ```
///
/// With strong coefficients the model folds: past some angle, directions further out come
/// back over the image. Every conversion in this module stops at the first fold, see
/// [`distort_pixel`](super::distort_pixel).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BrownConrady5 {
    /// Radial coefficient k1.
    pub k1: f32,
    /// Radial coefficient k2.
    pub k2: f32,
    /// Radial coefficient k3.
    pub k3: f32,
    /// Tangential coefficient p1.
    pub p1: f32,
    /// Tangential coefficient p2.
    pub p2: f32,
}

/// A calibrated camera: intrinsics + distortion.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CameraModel {
    /// Pinhole intrinsics (pixels).
    pub intrinsics: PinholeIntrinsics,
    /// Brown-Conrady distortion (normalized-coordinate domain).
    pub distortion: BrownConrady5,
}

impl Default for PinholeIntrinsics {
    fn default() -> Self {
        Self {
            fx: 1.0,
            fy: 1.0,
            cx: 0.0,
            cy: 0.0,
            skew: 0.0,
        }
    }
}

/// A camera pose: **camera-from-reference**.
///
/// `Pose3 = Isometry3f`. For a point `p_ref` expressed in the reference
/// frame (the rig/table frame calibration was solved in), `pose * p_ref`
/// gives the same point in the **camera's** frame — i.e. `pose` is what
/// calibration-rs calls `cam_se3_rig` / `T_C_R`. This is the direction every
/// function in this module expects and every importer in
/// [`io`](super::io) produces; getting it backwards silently mirrors every
/// downstream projection through the origin.
///
/// This module works in **millimetres**.
/// The reference frame is whatever the calibration solved for (typically a
/// rig or table frame with a physical target on it); `io` importers convert
/// meters (`RigExtrinsicsExport`) to mm on import.
/// [`pose_from_matrix`](super::pose_from_matrix) makes one from a 4x4 matrix.
pub type Pose3 = Isometry3f;

/// An oriented plane in the reference frame: `n · X + d = 0`.
///
/// `n` is expected to be a **unit** vector; `d` is the signed distance from
/// the reference-frame origin to the plane divided by `|n|` (i.e. exactly
/// the offset term of the plane equation, not a physical distance in any
/// other sense once `n` is normalized).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Plane3 {
    /// Unit plane normal, in the reference frame.
    pub n: Vec3f,
    /// Signed offset: the plane is `{X : n·X + d = 0}`.
    pub d: f32,
}

impl Plane3 {
    /// The reference frame's `z = 0` plane (`n = (0, 0, 1)`, `d = 0`) — the
    /// default plane assumed by [`homography_plane_to_image`](super::homography_plane_to_image)
    /// and [`plane_grid_map`](super::plane_grid_map).
    #[inline]
    pub fn xy() -> Self {
        Self {
            n: Vec3f::new(0.0, 0.0, 1.0),
            d: 0.0,
        }
    }

    /// The pose of the plane's own frame: it takes a point of the plane, `(x, y, 0)` in the
    /// coordinates of [`ImageToPlane::calibrated`](super::ImageToPlane::calibrated), to the
    /// reference frame.
    ///
    /// [`plane_grid_map`](super::plane_grid_map), [`plane_to_pixel`](super::plane_to_pixel) and
    /// [`mosaic`](super::mosaic) work on the plane `z = 0`. Give them
    /// `pose * plane.reference_from_plane()` to work on this one.
    ///
    /// The origin is the point of the plane nearest to the reference origin. The `x` axis is the
    /// reference `x` axis projected onto the plane, or the `y` axis where the normal is within
    /// 26° of `x`, and `z` is the normal. For [`Plane3::xy`] it is the identity.
    pub fn reference_from_plane(&self) -> Pose3 {
        let length = self.n.cast::<f64>().norm();
        let n = self.n.cast::<f64>() / length;
        let (u, v) = plane_basis(&n);
        let turn = Rotation3::from_basis_unchecked(&[u, v, n]);
        let origin = n * (-f64::from(self.d) / length);
        Isometry3::from_parts(origin.into(), UnitQuaternion::from_rotation_matrix(&turn)).cast()
    }
}

/// A laser light sheet: a plane in the **camera frame**, millimetres.
///
/// The plane is `{X : n · X + d = 0}` with `X` a point in the camera frame (origin at the
/// projection centre, `z` along the optical axis), the same equation as [`Plane3`] but in
/// a fixed frame: the light sheet is calibrated against the camera that sees it, so a
/// reference-frame pose is never needed to lift a stripe.
///
/// **Construction normalises.** [`LaserPlane::new`] accepts any finite, non-zero normal and
/// scales `n` and `d` together to a unit normal. It then fixes the sign so that `d > 0`:
/// the camera centre (`X = 0`) evaluates to `+d`, so the stored normal points from the
/// sheet **towards the camera**, and `d` is the camera centre's distance from the sheet in
/// millimetres. A plane and its negation (`-n`, `-d`) therefore construct the same
/// `LaserPlane`, and nothing downstream depends on the sign a calibration exported.
///
/// A sheet through the camera centre (`d = 0`) is rejected: every ray then either lies in
/// the sheet or meets it only at the centre, so no stripe can be triangulated.
// No serde derive: deserialising the private fields would bypass `new`'s validation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LaserPlane {
    n: Vec3f,
    d: f32,
}

impl LaserPlane {
    /// The sheet `n · X + d = 0` in the camera frame, millimetres.
    ///
    /// `n` need not be unit length; it and `d` are scaled together, and the sign is chosen
    /// so the normal points towards the camera (see the type docs).
    ///
    /// # Errors
    /// [`Error::Degenerate`] when `n` or `d` is not finite, `n` is zero, or the plane passes
    /// through the camera centre.
    pub fn new(n: Vec3f, d: f32) -> Result<Self, Error> {
        if !(n.iter().all(|c| c.is_finite()) && d.is_finite()) {
            return Err(Error::Degenerate("laser plane is not finite"));
        }
        let n64 = n.cast::<f64>();
        let len = n64.norm();
        if len == 0.0 || !len.is_finite() {
            return Err(Error::Degenerate("laser plane normal is zero"));
        }
        let sign = if d < 0.0 { -1.0 } else { 1.0 };
        let unit = n64 * (sign / len);
        let offset = (d as f64 * sign / len) as f32;
        if offset <= 0.0 {
            return Err(Error::Degenerate(
                "laser plane passes through the camera centre",
            ));
        }
        Ok(Self {
            n: Vec3f::new(unit.x as f32, unit.y as f32, unit.z as f32),
            d: offset,
        })
    }

    /// The sheet through `point` with normal `normal`, both in the camera frame (mm).
    ///
    /// # Errors
    /// As [`LaserPlane::new`].
    pub fn from_point_normal(point: Point3f, normal: Vec3f) -> Result<Self, Error> {
        let d = -(normal.cast::<f64>().dot(&point.coords.cast::<f64>()));
        Self::new(normal, d as f32)
    }

    /// Unit normal, camera frame, pointing from the sheet towards the camera.
    #[inline]
    pub fn normal(&self) -> Vec3f {
        self.n
    }

    /// Offset `d > 0` of `n · X + d = 0`: the camera centre's distance from the sheet, mm.
    #[inline]
    pub fn offset(&self) -> f32 {
        self.d
    }

    /// The same plane as a [`Plane3`], expressed in the **camera** frame.
    #[inline]
    pub fn as_plane3(&self) -> Plane3 {
        Plane3 {
            n: self.n,
            d: self.d,
        }
    }
}

/// A metric raster laid out on the reference frame's `z = 0` plane.
///
/// The centre of grid pixel `(col, row)` lies at
/// `origin_mm + mm_per_px * (col, row)`, where the plane's own `(x, y)`
/// coordinates are the reference frame's `x`/`y` directly (the grid always
/// sits on [`Plane3::xy`] — see [`homography_plane_to_image`](super::homography_plane_to_image)'s
/// docs for why a general [`Plane3`] is not threaded through the
/// homography/warp path).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PlaneGrid {
    /// Plane-frame coordinate of the centre of grid pixel `(0, 0)`, in mm.
    pub origin_mm: Point2f,
    /// Millimetres per grid pixel (uniform in x and y).
    pub mm_per_px: f32,
    /// Grid width in pixels.
    pub w: usize,
    /// Grid height in pixels.
    pub h: usize,
}
