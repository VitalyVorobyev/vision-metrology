//! Importers for calibration-rs's exported calibration formats.
//!
//! Wire structs live only in the submodules and are never public — only
//! [`CameraModel`], [`Pose3`](super::Pose3) and [`LaserPlane`](super::LaserPlane) escape this
//! module: calibration stays an offline concern, and only its results cross
//! into this crate. Every importer returns
//! one `(CameraModel, Pose3)` per camera, in index order, and the laser importer a
//! `LaserPlane` with it. `Pose3` is always
//! **camera-from-reference** — see [`Pose3`](super::Pose3)'s own docs for
//! that direction convention, which every importer here follows regardless
//! of the source format's own field name.
//!
//! | Importer | Source | Reference frame | Units on disk |
//! |---|---|---|---|
//! | [`import_rig_extrinsics`] | calibration-rs 0.7 to 1.6 `RigExtrinsicsExport` (`cam_se3_rig`, `T_C_R`) | the rig frame the export was solved in | translation in **meters** — converted to mm on import |
//! | [`import_laser_plane`] | calibration-rs 1.0 to 1.6 laser exports (`laserline_device`, `rig_laserline_device`, `rig_handeye_laserline`) | the rig frame, or the camera's own for a single camera; each `LaserPlane` is in its camera's frame | **meters** — converted to mm on import |
//! | [`import_table_calibration`] | the `table_calibration` tool's `calibration.json` (`extrinsic.cameraN.sensor2camera`) | `camera0`'s own frame (its `sensor2camera` is the identity in every observed export) | translation already in **millimetres** by magnitude (~100 mm two-camera baseline) — see [`import_table_calibration`]'s own docs for the reasoning, not asserted by the source format itself |

use super::types::{BrownConrady5, CameraModel, PinholeIntrinsics};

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

mod laser;
mod rig;
mod table;

pub use laser::import_laser_plane;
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
