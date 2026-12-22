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

use super::distortion::distort_pixel;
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
/// which a grid reaching past the plane's horizon in an oblique view has.
///
/// For point-wise measurements, use [`pixel_to_plane`](super::pixel_to_plane)
/// instead — it is exact, this is a per-pixel resample built for a
/// whole-image preview/mosaic.
pub fn plane_grid_map(camera: &CameraModel, pose: &Pose3, grid: &PlaneGrid) -> Map {
    let m = plane_to_camera_matrix(pose, grid);
    let min_depth = grid_min_depth(pose, grid);
    let camera = *camera;
    Map::from_fn(grid.w, grid.h, move |x, y| {
        match project_grid_pixel(&m, min_depth, x, y) {
            Some(normalized) => {
                let distorted = distort_pixel(&camera, normalized);
                (distorted.x, distorted.y)
            }
            None => NOWHERE,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metric::types::PinholeIntrinsics;
    use crate::warp::Interp;
    use vm_primitives::{BorderMode, Image, sample_bilinear};

    fn identity_camera() -> CameraModel {
        CameraModel {
            intrinsics: PinholeIntrinsics {
                fx: 1000.0,
                fy: 1000.0,
                cx: 320.0,
                cy: 240.0,
                skew: 0.0,
            },
            distortion: Default::default(),
        }
    }

    /// With zero distortion, `plane_grid_map`'s per-pixel source coordinate
    /// must equal `homography_plane_to_image`'s — `distort_pixel` reduces to
    /// the plain intrinsics map (pinned by `distortion::zero_distortion_is_the_identity_map`),
    /// so the two paths differ only in *how* they reach that coordinate
    /// (one matrix multiply vs. a homogeneous-map-then-distort closure).
    /// Verified indirectly through `Map::apply`: sample a source ramp with
    /// each and compare, plus an independent hand-computed reference at
    /// each homography-predicted coordinate.
    #[test]
    fn plane_grid_map_matches_homography_with_no_distortion() {
        let camera = identity_camera();
        let pose = Pose3::translation(0.0, 0.0, 1000.0);
        let grid = PlaneGrid {
            origin_mm: Point2f::new(-100.0, -100.0),
            mm_per_px: 1.0,
            w: 8,
            h: 8,
        };

        let h = homography_plane_to_image(&camera, &pose, &grid);
        let map = plane_grid_map(&camera, &pose, &grid);

        // A ramp source large enough to cover the whole projected footprint.
        let (sw, sh) = (640usize, 480usize);
        let src: Image<f32> = Image::from_vec(
            sw,
            sh,
            (0..sw * sh)
                .map(|i| (i % sw) as f32 + 1000.0 * (i / sw) as f32)
                .collect(),
        )
        .unwrap();

        let mut dst = vec![0.0f32; grid.w * grid.h];
        map.apply(
            src.as_view(),
            &mut dst,
            Interp::Bilinear,
            BorderMode::Constant(0.0),
        )
        .unwrap();

        for y in 0..grid.h {
            for x in 0..grid.w {
                let via_h = h * Point2f::new(x as f32, y as f32);
                let expected =
                    sample_bilinear(&src.as_view(), via_h.x, via_h.y, BorderMode::Constant(0.0));
                let got = dst[y * grid.w + x];
                assert!(
                    (got - expected).abs() < 1e-2,
                    "at ({x},{y}): map gave {got}, homography-derived reference {expected}"
                );
            }
        }
    }

    #[test]
    fn plane_grid_map_center_maps_to_principal_point_when_centered() {
        let camera = identity_camera();
        let pose = Pose3::translation(0.0, 0.0, 1000.0);
        // Grid centered under the camera: pixel (w/2, h/2)'s plane point is
        // (0, 0), which the identity intrinsics maps to (cx, cy).
        let grid = PlaneGrid {
            origin_mm: Point2f::new(-50.0, -50.0),
            mm_per_px: 1.0,
            w: 100,
            h: 100,
        };
        let h = homography_plane_to_image(&camera, &pose, &grid);
        let center = h * Point2f::new(50.0, 50.0);
        assert!((center.x - camera.intrinsics.cx).abs() < 1e-2);
        assert!((center.y - camera.intrinsics.cy).abs() < 1e-2);
    }

    /// A camera 300 mm above the plane, looking along `+x` and 10° down, so
    /// that the plane's horizon crosses the image and the grid reaches far
    /// behind the camera.
    fn oblique_view() -> (Pose3, PlaneGrid) {
        let (sn, cs) = 10.0f64.to_radians().sin_cos();
        // Rows are the camera's axes in the reference frame.
        let r = Matrix3::new(0.0, -1.0, 0.0, -sn, 0.0, -cs, cs, 0.0, -sn);
        let rot = nalgebra::Rotation3::from_matrix_unchecked(r);
        let t = -(rot * nalgebra::Vector3::new(0.0, 0.0, 300.0));
        let pose = nalgebra::Isometry3::from_parts(
            t.into(),
            nalgebra::UnitQuaternion::from_rotation_matrix(&rot),
        );
        let grid = PlaneGrid {
            origin_mm: Point2f::new(-4000.0, -2000.0),
            mm_per_px: 25.0,
            w: 321,
            h: 161,
        };
        (nalgebra::convert(pose), grid)
    }

    /// Scores the map cell by cell against point-wise projection, which
    /// refuses a point behind the camera.
    fn check_against_pointwise<P: vm_primitives::Pixel>(camera: &CameraModel, fill: f32) {
        let (pose, grid) = oblique_view();
        let (sw, sh) = (640usize, 480usize);
        let value = |x: f32, y: f32| 10.0 + 0.1 * x + 0.2 * y;
        let src = Image::<P>::from_vec(
            sw,
            sh,
            (0..sw * sh)
                .map(|i| P::from_f32_sat(value((i % sw) as f32, (i / sw) as f32)))
                .collect(),
        )
        .unwrap();

        let map = plane_grid_map(camera, &pose, &grid);
        let n = grid.w * grid.h;
        let (mut dst, mut masked, mut mask) = (vec![P::ZERO; n], vec![P::ZERO; n], vec![0u8; n]);
        let border = BorderMode::Constant(P::from_f32_sat(fill));
        map.apply(&src, &mut dst, Interp::Bilinear, border).unwrap();
        map.apply_with_mask(&src, &mut masked, &mut mask, Interp::Bilinear, border)
            .unwrap();

        let (mut seen, mut behind) = (0, 0);
        for i in 0..n {
            let at = Point2f::new(
                grid.origin_mm.x + (i % grid.w) as f32 * grid.mm_per_px,
                grid.origin_mm.y + (i / grid.w) as f32 * grid.mm_per_px,
            );
            assert_eq!(dst[i].to_f32(), masked[i].to_f32());
            match crate::metric::plane_to_pixel(camera, &pose, at) {
                None => {
                    behind += 1;
                    assert_eq!(mask[i], 0, "{at:?} is behind the camera");
                    assert_eq!(dst[i].to_f32(), fill, "{at:?} is behind the camera");
                }
                Some(px) => {
                    let inside = |v: f32, len: usize, m: f32| v > m && v < (len - 1) as f32 - m;
                    // A hundredth of a pixel of slack at the image border.
                    if inside(px.x, sw, 0.01) && inside(px.y, sh, 0.01) {
                        seen += 1;
                        assert_eq!(mask[i], 255, "{at:?} is seen at {px:?}");
                        let err = dst[i].to_f32() - value(px.x, px.y);
                        assert!(err.abs() < 1.1, "{at:?}: {err} grey levels off");
                    } else if !(inside(px.x, sw, -0.01) && inside(px.y, sh, -0.01)) {
                        assert_eq!(mask[i], 0, "{at:?} projects outside, to {px:?}");
                    }
                }
            }
        }
        assert!(
            seen > 1000 && behind > 1000,
            "the grid must cross the horizon: {seen} seen, {behind} behind"
        );
    }

    fn vga_camera() -> CameraModel {
        CameraModel {
            intrinsics: PinholeIntrinsics {
                fx: 500.0,
                fy: 500.0,
                cx: 320.0,
                cy: 240.0,
                skew: 0.0,
            },
            distortion: Default::default(),
        }
    }

    #[test]
    fn cells_behind_the_camera_are_outside_its_view() {
        let camera = vga_camera();
        check_against_pointwise::<u8>(&camera, 0.0);
        check_against_pointwise::<u16>(&camera, 0.0);
        check_against_pointwise::<f32>(&camera, -1.0);
    }

    #[test]
    fn cells_behind_a_distorted_camera_are_outside_its_view() {
        let mut camera = vga_camera();
        camera.distortion.k1 = 0.05;
        camera.distortion.p1 = 0.001;
        check_against_pointwise::<u8>(&camera, 0.0);
    }

    /// The centre cell stands for the camera centre itself, so its depth is
    /// zero up to rounding, of either sign.
    #[test]
    fn the_cell_at_the_camera_centre_is_outside_its_view() {
        let mut camera = vga_camera();
        // Bends a far-off direction back into the image.
        camera.distortion.k1 = -0.25;
        let src = Image::from_vec(640, 480, vec![200u8; 640 * 480]).unwrap();
        let mut wrong = Vec::new();
        for i in 0..200 {
            let angle = 0.1 + 0.013 * i as f32;
            let rot = nalgebra::UnitQuaternion::from_euler_angles(angle, 0.3, 0.2);
            let pose: Pose3 =
                nalgebra::convert(nalgebra::Isometry3::from_parts(Default::default(), rot));
            for (cell, mm_per_px) in [(5usize, 3.0f32), (13, 0.1), (7, 900.0)] {
                let at = -(cell as f32) * mm_per_px;
                let (w, h) = (2 * cell + 1, 2 * cell + 1);
                let origin_mm = Point2f::new(at, at);
                let grid = PlaneGrid {
                    origin_mm,
                    mm_per_px,
                    w,
                    h,
                };
                let (mut dst, mut mask) = (vec![0u8; w * h], vec![1u8; w * h]);
                plane_grid_map(&camera, &pose, &grid)
                    .apply_with_mask(
                        &src,
                        &mut dst,
                        &mut mask,
                        Interp::Nearest,
                        BorderMode::Constant(7),
                    )
                    .unwrap();
                if (mask[w * h / 2], dst[w * h / 2]) != (0, 7) {
                    wrong.push((angle, mm_per_px));
                }
            }
        }
        assert!(wrong.is_empty(), "sampled at (angle, mm/px): {wrong:?}");
    }
}
