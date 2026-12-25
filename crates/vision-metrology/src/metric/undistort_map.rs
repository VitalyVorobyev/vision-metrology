//! Build a whole-image undistortion [`warp::Map`](crate::warp::Map).

use vm_primitives::Point2f;

use super::distortion::{Lens, pixel_to_normalized_linear};
use super::types::CameraModel;
use crate::warp::{Map, NOWHERE};

/// Build a `dst → src` [`Map`] that undistorts a `w × h` image shot by
/// `camera`.
///
/// **Direction trap (read before touching this function).** A `dst → src`
/// map answers "for this destination (undistorted) pixel, where in the
/// source (raw, distorted) image do I look?" A destination pixel `(x, y)`
/// is first turned into a normalized ray under `camera`'s **linear**
/// intrinsics only (`fx`, `fy`, `skew`, `cx`, `cy` — no distortion, since
/// the destination image is defined to be the undistorted one), then that
/// same ray is run through the **forward** distortion model
/// ([`distort_pixel`](super::distort_pixel)) to find where it actually
/// landed in the raw sensor image. Using the *inverse* distortion model
/// here instead — the natural-sounding but wrong choice — would answer a
/// different question ("where does this distorted pixel undistort to?") and
/// produce a map that looks plausible (right shape, roughly right pixels)
/// while being subtly, silently wrong. See `crate::warp`'s own module docs
/// for the same `dst → src` convention used by every other map builder in
/// this library.
///
/// Destination and source share `camera`'s intrinsics/pixel grid — this
/// builds the "same field of view, distortion removed" map, not a resize. A
/// destination pixel whose ray lies past the first fold of the lens model has
/// no source, and [`Map::apply_with_mask`] reports it invalid.
pub fn undistort_map(camera: &CameraModel, w: usize, h: usize) -> Map {
    let lens = Lens::for_many(camera);
    let intrinsics = camera.intrinsics;
    Map::from_fn(w, h, move |x, y| {
        let normalized = pixel_to_normalized_linear(&intrinsics, Point2f::new(x, y));
        lens.distort(normalized).map_or(NOWHERE, |p| (p.x, p.y))
    })
}
