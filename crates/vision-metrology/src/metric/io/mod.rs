//! Importers for calibration-rs's exported calibration formats.
//!
//! Wire structs live only in the two submodules and are never public — only
//! [`CameraModel`] / [`Pose3`](super::Pose3) escape this
//! module: calibration stays an offline concern, and only its results cross
//! into this crate. Both importers return
//! `Vec<(CameraModel, Pose3)>` in camera-index order, `Pose3` always
//! **camera-from-reference** — see [`Pose3`](super::Pose3)'s own docs for
//! that direction convention, which every importer here follows regardless
//! of the source format's own field name.
//!
//! | Importer | Source | Reference frame | Units on disk |
//! |---|---|---|---|
//! | [`import_rig_extrinsics`] | calibration-rs 0.7 to 0.9 `RigExtrinsicsExport` (`cam_se3_rig`, `T_C_R`) | the rig frame the export was solved in | translation in **meters** — converted to mm on import |
//! | [`import_table_calibration`] | the `table_calibration` tool's `calibration.json` (`extrinsic.cameraN.sensor2camera`) | `camera0`'s own frame (its `sensor2camera` is the identity in every observed export) | translation already in **millimetres** by magnitude (~100 mm two-camera baseline) — see [`import_table_calibration`]'s own docs for the reasoning, not asserted by the source format itself |

use super::types::{BrownConrady5, CameraModel, PinholeIntrinsics};

/// How far a number that a rotation fixes may be from its exact value: an entry of `R^T R`,
/// an entry of a homogeneous transform's bottom row, or the length of a quaternion.
///
/// Rounding a rotation matrix to three decimals moves each entry by at most `d = 5e-4`, and
/// so an entry of `R^T R` by at most `2 sqrt(3) d + 3 d^2 = 1.74e-3`: a column of a rotation
/// has a 1-norm of at most `sqrt(3)`. A quaternion's length moves by at most `2 d`. A scale
/// or a shear of 1 % moves any of them by 0.01 or more.
const RIGID_TOLERANCE: f64 = 2e-3;

/// `"<format>: camera<index>: <what>"`. An `Error` carries a `&'static str`, so the names
/// are written out.
macro_rules! camera_message {
    ($index:expr, $format:literal, $what:literal) => {
        camera_message!(@ $index, $format, $what, 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15)
    };
    (@ $index:expr, $format:literal, $what:literal, $($n:literal)*) => {
        match $index {
            $($n => concat!($format, ": camera", $n, ": ", $what),)*
            _ => concat!($format, ": a camera above camera15: ", $what),
        }
    };
}

mod rig;
mod table;

pub use rig::import_rig_extrinsics;
pub use table::import_table_calibration;

/// A camera from `[fx, fy, cx, cy, skew]` and `[k1, k2, k3, p1, p2]`, or `None` when a value
/// does not fit an `f32` or a focal length is zero.
fn camera_model(k: [f64; 5], dist: [f64; 5]) -> Option<CameraModel> {
    let [fx, fy, cx, cy, skew] = k.map(|v| v as f32);
    let [k1, k2, k3, p1, p2] = dist.map(|v| v as f32);
    let finite = [fx, fy, cx, cy, skew, k1, k2, k3, p1, p2]
        .iter()
        .all(|v| v.is_finite());
    (finite && fx != 0.0 && fy != 0.0).then_some(CameraModel {
        intrinsics: PinholeIntrinsics {
            fx,
            fy,
            cx,
            cy,
            skew,
        },
        distortion: BrownConrady5 { k1, k2, k3, p1, p2 },
    })
}
