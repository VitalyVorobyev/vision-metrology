//! The calibration bridge: pixel → millimetre.
//!
//! `metric` mirrors the parameter types a real calibration produces
//! ([`PinholeIntrinsics`], [`BrownConrady5`], [`CameraModel`], [`Pose3`],
//! [`Plane3`], [`PlaneGrid`]) on `nalgebra`, and turns them into pixel
//! ↔ millimetre conversions. `calibration-rs` remains the **offline**
//! calibration system and is not a dependency here; [`io`] imports its JSON
//! exports.
//!
//! ## Units: this module works in millimetres
//! Every 3-D/plane quantity here (`Pose3` translations, `Plane3::d`,
//! `PlaneGrid::origin_mm`/`mm_per_px`, the positions that
//! [`ImageToPlane::map`] returns) is in **millimetres**. Pixel-domain quantities
//! (`PinholeIntrinsics`, pixel coordinates passed to/from the functions
//! here) stay in pixels, same as the rest of the crate.
//! [`io::import_rig_extrinsics`] and [`io::import_laser_plane`] convert their source format's
//! meters to mm on import; [`io::import_table_calibration`] is already in mm (documented
//! in that importer, since the source format states no unit).
//!
//! ## `Pose3`: camera-from-reference
//! `Pose3 = Isometry3f`. For a point `p_ref` in the reference frame (the
//! frame the calibration solved for — typically a rig or table frame with a
//! physical target on it), `pose * p_ref` is the same point in the
//! **camera's** frame. This is `cam_se3_rig` / `T_C_R` in calibration-rs's
//! own naming, and every function and importer here follows it — read
//! [`Pose3`]'s own docs before writing a new call site, since the opposite
//! direction is a plausible-looking, silent bug (see the `warp` module's
//! own "direction trap" note for the same shape of mistake).
//!
//! ## Two ways to turn a pixel into a plane position
//! | Path | Function | Exact? | Cost | Use for |
//! |---|---|---|---|---|
//! | Ray/plane | [`ImageToPlane::calibrated`] | yes (per-point ray/plane intersection) | one point at a time | point-wise measurements: a caliper hit, a fitted circle center |
//! | Homography + warp | [`homography_plane_to_image`] / [`plane_grid_map`] | approximate off the ideal homography, restricted to [`Plane3::xy`] | O(1) setup, then a per-pixel gather via [`crate::warp::Map`] | whole-image bird's-eye preview/mosaic — not a substitute for the exact path in a measurement |
//!
//! A pure homography cannot carry Brown-Conrady distortion (it is linear in
//! homogeneous coordinates, distortion is not) — see
//! [`homography_plane_to_image`]'s own docs for how the two are composed.
//!
//! ## Without a calibration
//! [`ImageToPlane::scale`] takes the millimetres per pixel of a telecentric or square view, and goes
//! wherever a calibration does.
//!
//! ## A shape on the plane
//! [`fit_line_on_plane`] and [`fit_circle_on_plane`] (feature `fit`) repeat a fit to edge points
//! in pixels on the plane, in millimetres.
//!
//! ## Several cameras
//! [`mosaic`] draws the views of several cameras on one [`PlaneGrid`], and
//! [`PlaneGrid::covering`] finds the grid that holds them.
//!
//! ## Laser profiles
//! [`LaserPlane`] is a calibrated light sheet in the **camera** frame.
//! `laser_line_to_profile` (features `metric` and `laser`) lifts every sample of a
//! `laser::LaserLine` onto it: a 3-D point in millimetres with a conditioning figure, or a
//! typed rejection.
//!
//! ## `f32` storage, `f64` accumulation
//! Every type here stores `f32`. The undistortion solve, the ray/plane
//! intersection and the homography construction run in `f64`
//! internally — plane-adjacent quantities (millimetres, near-zero
//! ray/plane denominators) lose precision in `f32` first.

// Invariant 20: f32 storage, f64 accumulation.

mod distortion;
mod homography;
mod image_to_plane;
pub mod io;
#[cfg(feature = "laser")]
mod laser_profile;
mod mosaic;
#[cfg(feature = "fit")]
mod on_plane;
mod pose;
mod project;
pub mod rig;
mod types;
mod undistort_map;

pub use distortion::{distort_pixel, undistort_pixel};
pub use homography::{homography_plane_to_image, plane_grid_map};
pub use image_to_plane::ImageToPlane;
#[cfg(feature = "laser")]
pub use laser_profile::{
    LaserProfile, LaserProfileConfig, LaserProfilePoint, LaserProfileReject, LaserProfileSample,
    laser_line_to_profile,
};
pub use mosaic::{Mosaic, MosaicView, mosaic};
#[cfg(feature = "fit")]
pub use on_plane::{fit_circle_on_plane, fit_line_on_plane};
pub use pose::pose_from_matrix;
pub use project::{pixel_to_ray, plane_to_pixel, ray_plane_intersect};
pub use types::{
    BrownConrady5, CameraModel, LaserPlane, PinholeIntrinsics, Plane3, PlaneGrid, Pose3,
};
pub use undistort_map::undistort_map;
