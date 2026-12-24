//! The runtime bird's-eye / rectify path: a [`Plane3::xy`] raster, its
//! ideal (undistorted) homography, and the `dst → src` [`warp::Map`] that
//! composes it with forward Brown-Conrady distortion.
//!
//! **A pure homography cannot carry Brown-Conrady distortion** — a
//! homography is linear in homogeneous coordinates, distortion is not.
//! [`homography_plane_to_image`] therefore returns the *ideal* (undistorted)
//! mapping only; [`plane_grid_map`] is the one to actually resample a raw
//! camera frame with, since it composes the homography with
//! [`distort_pixel`](super::distort_pixel) per destination pixel.
//!
//! **Measurements should use [`pixel_to_plane`](super::pixel_to_plane), not
//! this path.** `pixel_to_plane` is exact per-point (ray/plane
//! intersection); this module exists for the whole-image case — a live
//! bird's-eye preview or mosaic tile — where resampling every pixel through
//! the exact per-pixel ray would cost far more than a homography-plus-map
//! and buys nothing extra for a display surface.

use nalgebra::Matrix3;

use vm_primitives::{Point2f, Projective2f};

use super::distortion::Lens;
use super::project::min_visible_depth;
use super::types::{CameraModel, PlaneGrid, Pose3};
use crate::warp::{Map, NOWHERE};

/// `M`: the (camera-intrinsics-free) `dst grid → camera-frame direction`
/// homogeneous map for `grid` under `pose`.
///
/// `grid` lies on the reference frame's `z = 0` plane by construction (see
/// [`PlaneGrid`]'s docs), so a grid pixel `(col, row)` corresponds to the
/// 3-D point `(origin_mm.x + col*mm_per_px, origin_mm.y + row*mm_per_px, 0)`
/// in the reference frame. Substituting `z = 0` into `pose`'s affine map
/// leaves a homogeneous *linear* map of `(col, row, 1)` — this is exactly
/// what makes the plane-to-image relationship a homography rather than a
/// full 3-D projection.
///
/// Computed in `f64`: the matrix multiply that builds this is one-time
/// setup cost, not a per-pixel one, so there is no reason to pay for
/// `f32`'s precision loss here.
// Invariant 20.
fn plane_to_camera_matrix(pose: &Pose3, grid: &PlaneGrid) -> Matrix3<f64> {
    let iso: nalgebra::Isometry3<f64> = nalgebra::convert(*pose);
    let r = iso.rotation.to_rotation_matrix();
    let col0 = r.matrix().column(0).into_owned();
    let col1 = r.matrix().column(1).into_owned();
    let t = iso.translation.vector;

    let mm_per_px = grid.mm_per_px as f64;
    let origin = nalgebra::Vector2::new(grid.origin_mm.x as f64, grid.origin_mm.y as f64);

    let m0 = col0 * mm_per_px;
    let m1 = col1 * mm_per_px;
    let m2 = col0 * origin.x + col1 * origin.y + t;

    Matrix3::from_columns(&[m0, m1, m2])
}

/// Normalized camera coordinates of grid pixel `(x, y)`, or `None` when its
/// depth, the third component, is not above `min_depth`: the division would
/// mirror a point behind the camera back into the image. Entirely in `f64`.
#[inline]
fn project_grid_pixel(m: &Matrix3<f64>, min_depth: f64, x: f32, y: f32) -> Option<Point2f> {
    let p = m * nalgebra::Vector3::new(x as f64, y as f64, 1.0);
    (p.z > min_depth).then(|| Point2f::new((p.x / p.z) as f32, (p.y / p.z) as f32))
}

/// [`min_visible_depth`] of the grid's farthest corner.
fn grid_min_depth(pose: &Pose3, grid: &PlaneGrid) -> f64 {
    let end = |origin: f32, len: usize| {
        let origin = origin as f64;
        let last = origin + len as f64 * grid.mm_per_px as f64;
        origin.abs().max(last.abs())
    };
    let (x, y) = (end(grid.origin_mm.x, grid.w), end(grid.origin_mm.y, grid.h));
    min_visible_depth(pose, x.hypot(y))
}

/// The **ideal** (undistorted) homography mapping [`PlaneGrid`] pixel
/// coordinates `(col, row)` to undistorted image pixel coordinates.
///
/// This cannot include Brown-Conrady distortion (see this module's own docs) —
/// use [`plane_grid_map`] to get the actual `dst → src` map over the raw,
/// distorted camera image.
///
/// The matrix keeps its scale: the third homogeneous component of the image
/// of `(col, row, 1)` is that point's depth in the camera frame, in the
/// pose's length units. Where it is not positive the point is not visible,
/// and dividing by it gives a mirrored pixel.
pub fn homography_plane_to_image(
    camera: &CameraModel,
    pose: &Pose3,
    grid: &PlaneGrid,
) -> Projective2f {
    let m = plane_to_camera_matrix(pose, grid);
    let k = Matrix3::new(
        camera.intrinsics.fx as f64,
        camera.intrinsics.skew as f64,
        camera.intrinsics.cx as f64,
        0.0,
        camera.intrinsics.fy as f64,
        camera.intrinsics.cy as f64,
        0.0,
        0.0,
        1.0,
    );
    let h = k * m;
    let h32 = h.cast::<f32>();
    Projective2f::from_matrix_unchecked(h32)
}

/// The runtime bird's-eye `dst → src` [`Map`]: destination is [`PlaneGrid`]
/// pixel coordinates, source is the **raw** (distorted) camera image.
///
/// Composes [`homography_plane_to_image`]'s geometry with forward
/// distortion ([`distort_pixel`](super::distort_pixel)) per destination
/// pixel — the map [`Map::apply`]/[`Map::apply_with_mask`] actually needs to
/// resample a real camera frame. Apply with `BorderMode::Constant` +
/// [`Map::apply_with_mask`] (same reasoning as
/// [`crate::matching::CropSpec`]'s rectify path): a grid pixel outside the
/// camera's field of view has no real content, and `Clamp` would fabricate
/// texture there. That includes grid pixels on or behind the camera plane,
/// which a grid reaching past the plane's horizon in an oblique view has, and
/// directions past the first fold of the lens model.
///
/// For point-wise measurements, use [`pixel_to_plane`](super::pixel_to_plane)
/// instead — it is exact, this is a per-pixel resample built for a
/// whole-image preview/mosaic.
pub fn plane_grid_map(camera: &CameraModel, pose: &Pose3, grid: &PlaneGrid) -> Map {
    let m = plane_to_camera_matrix(pose, grid);
    let min_depth = grid_min_depth(pose, grid);
    let lens = Lens::for_many(camera);
    Map::from_fn(grid.w, grid.h, move |x, y| {
        project_grid_pixel(&m, min_depth, x, y)
            .and_then(|normalized| lens.distort(normalized))
            .map_or(NOWHERE, |p| (p.x, p.y))
    })
}
