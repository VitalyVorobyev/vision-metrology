//! Import calibration-rs's `RigExtrinsicsExport` wire format
//! (`app/schemas-generated/diagnose_wire.json` in calibration-rs).

use vm_primitives::Error;

use super::camera_model;
use crate::metric::pose::RIGID_TOLERANCE;
use crate::metric::types::{CameraModel, Pose3};

/// The one export kind this importer accepts (`ExportKind::RigExtrinsics`).
const EXPECTED_KIND: &str = "rig_extrinsics";

#[derive(serde::Deserialize)]
struct WireIntrinsics {
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    skew: f64,
}

#[derive(serde::Deserialize)]
struct WireDistortion {
    k1: f64,
    k2: f64,
    k3: f64,
    p1: f64,
    p2: f64,
    // `iters` (undistortion iteration count) is present on the wire but not
    // carried into `BrownConrady5` — see that type's docs: this crate's
    // `undistort_pixel` solves to convergence instead.
}

#[derive(serde::Deserialize)]
struct WireCamera {
    k: WireIntrinsics,
    dist: WireDistortion,
    /// `null` for the identity sensor, the only one these versions write here.
    #[serde(default)]
    sensor: Option<serde::de::IgnoredAny>,
    // `proj` and `_phantom` are schema plumbing, always `null`, and are not read.
}

/// The largest tilt that counts as a flat sensor, radians: a flat one that was fitted with a
/// tilt does not come out at exactly zero.
const FLAT_SENSOR_RAD: f64 = 1e-6;

/// The Scheimpflug tilt of one camera's sensor, radians.
#[derive(serde::Deserialize)]
struct WireTilt {
    #[serde(alias = "tau_x")]
    tilt_x: f64,
    #[serde(alias = "tau_y")]
    tilt_y: f64,
}

/// Wire format of `nalgebra::Isometry3<f64>`: `{"rotation": [qx, qy, qz, qw],
/// "translation": [tx, ty, tz]}` (translation in **meters** — calibration-rs's
/// `Iso3Schema` proxy documents this explicitly, since `nalgebra` itself
/// carries no unit).
#[derive(serde::Deserialize)]
struct WireIso3 {
    rotation: [f64; 4],
    translation: [f64; 3],
}

#[derive(serde::Deserialize)]
struct WireRigExtrinsicsExport {
    kind: String,
    cameras: Vec<WireCamera>,
    cam_se3_rig: Vec<WireIso3>,
    /// `null` for a rig of untilted sensors, else one entry per camera.
    #[serde(default)]
    sensors: Option<Vec<WireTilt>>,
}

fn convert_camera(index: usize, c: &WireCamera) -> Result<CameraModel, Error> {
    let (k, d) = (&c.k, &c.dist);
    camera_model(
        [k.fx, k.fy, k.cx, k.cy, k.skew],
        [d.k1, d.k2, d.k3, d.p1, d.p2],
    )
    .ok_or(Error::InvalidConfig(camera_message!(
        index,
        "rig_extrinsics",
        "needs finite parameters and non-zero focal lengths"
    )))
}

/// Meters (the wire unit) to millimetres (this module's unit — see
/// `crate::metric`'s module docs).
const M_TO_MM: f64 = 1000.0;

fn convert_pose(index: usize, iso: &WireIso3) -> Result<Pose3, Error> {
    let [qx, qy, qz, qw] = iso.rotation;
    let length = nalgebra::Vector4::from(iso.rotation).norm();
    // JSON has no NaN, and a length that overflows is infinite.
    if (length - 1.0).abs() > RIGID_TOLERANCE {
        return Err(Error::InvalidConfig(camera_message!(
            index,
            "rig_extrinsics",
            "the rotation in cam_se3_rig is not a unit quaternion"
        )));
    }
    // `nalgebra::Quaternion::new` takes (w, i, j, k) — the wire order is
    // (qx, qy, qz, qw), so the components are reordered here. Normalized,
    // since the wire value may be rounded.
    let q = nalgebra::UnitQuaternion::new_normalize(nalgebra::Quaternion::new(
        qw as f32, qx as f32, qy as f32, qz as f32,
    ));
    let [tx, ty, tz] = iso.translation;
    let t = nalgebra::Translation3::new(
        (tx * M_TO_MM) as f32,
        (ty * M_TO_MM) as f32,
        (tz * M_TO_MM) as f32,
    );
    if !t.vector.iter().all(|v| v.is_finite()) {
        return Err(Error::InvalidConfig(camera_message!(
            index,
            "rig_extrinsics",
            "the translation in cam_se3_rig is not finite in millimetres"
        )));
    }
    Ok(Pose3::from_parts(t, q))
}

/// Parse a calibration-rs `RigExtrinsicsExport` document into
/// `(CameraModel, Pose3)` pairs, one per camera, in `cameras[]` index order.
///
/// Reads the exports of calibration-rs 0.7 to 0.9. Version 0.10 changed the
/// layout of a camera, and its exports are refused.
///
/// `Pose3` is **camera-from-reference** (`cam_se3_rig`, `T_C_R`), converted
/// from the wire's meters to this crate's millimetres. Only `kind`,
/// `cameras`, `cam_se3_rig` and `sensors` are read — every other field of the
/// export (reprojection diagnostics, image manifest, per-view rig poses) is
/// ignored.
///
/// # Errors
/// [`Error::InvalidConfig`] if `bytes` is not a `RigExtrinsicsExport` document
/// in a layout this importer reads (the message says which versions), if
/// `kind` is another one, or if `cameras`, `cam_se3_rig` and a present
/// `sensors` differ in length. Also, with a message that names the camera
/// (`camera0` is the first):
/// - a zero focal length, or a parameter too large for an `f32`;
/// - a rotation that is not a unit quaternion to within 0.002, which admits one
///   printed with three decimals, or a translation too large for an `f32`;
/// - a tilted (Scheimpflug) sensor, which [`CameraModel`] cannot represent. A
///   tilt of up to 1e-6 rad passes as flat: it moves a point 100 mm from the
///   axis by about 1e-5 mm.
pub fn import_rig_extrinsics(bytes: &[u8]) -> Result<Vec<(CameraModel, Pose3)>, Error> {
    let doc: WireRigExtrinsicsExport = serde_json::from_slice(bytes).map_err(|_| {
        Error::InvalidConfig(
            "not a rig extrinsics export in the layout of calibration-rs 0.7 to 0.9, the \
             versions that can be read",
        )
    })?;
    if doc.kind != EXPECTED_KIND {
        return Err(Error::InvalidConfig(
            "JSON document's \"kind\" is not \"rig_extrinsics\"",
        ));
    }
    let cameras = doc.cameras.len();
    if cameras != doc.cam_se3_rig.len() || doc.sensors.as_ref().is_some_and(|s| s.len() != cameras)
    {
        return Err(Error::InvalidConfig(
            "RigExtrinsicsExport: cameras[], cam_se3_rig[] and sensors[] length mismatch",
        ));
    }
    doc.cameras
        .iter()
        .zip(&doc.cam_se3_rig)
        .enumerate()
        .map(|(i, (camera, pose))| {
            let tilt = doc.sensors.as_ref().map(|s| &s[i]);
            let tilted = tilt.is_some_and(|t| t.tilt_x.abs().max(t.tilt_y.abs()) > FLAT_SENSOR_RAD);
            if camera.sensor.is_some() || tilted {
                return Err(Error::InvalidConfig(camera_message!(
                    i,
                    "rig_extrinsics",
                    "has a tilted (Scheimpflug) sensor, which is not supported"
                )));
            }
            Ok((convert_camera(i, camera)?, convert_pose(i, pose)?))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &[u8] = include_bytes!("../../../tests/fixtures/rig_extrinsics.json");

    #[test]
    fn imports_two_cameras_with_meters_to_mm_conversion() {
        let cams = import_rig_extrinsics(FIXTURE).expect("valid fixture");
        assert_eq!(cams.len(), 2);

        let (cam0, pose0) = &cams[0];
        assert_eq!(cam0.intrinsics.fx, 800.0);
        assert_eq!(cam0.distortion.k1, -0.12);
        // translation [0, 0, 1.0] m -> [0, 0, 1000] mm.
        assert!((pose0.translation.vector.z - 1000.0).abs() < 1e-4);
        assert!(pose0.rotation.angle().abs() < 1e-6);

        let (_, pose1) = &cams[1];
        assert!((pose1.translation.vector.x - 100.0).abs() < 1e-3);
        // 15 degrees, in radians.
        assert!((pose1.rotation.angle() - 15.0f32.to_radians()).abs() < 1e-3);
    }

    #[test]
    fn rejects_wrong_kind() {
        let bad = br#"{"kind":"planar_intrinsics","cameras":[],"cam_se3_rig":[]}"#;
        assert!(import_rig_extrinsics(bad).is_err());
    }

    #[test]
    fn rejects_length_mismatch() {
        let bad = br#"{"kind":"rig_extrinsics","cameras":[],"cam_se3_rig":[
            {"rotation":[0,0,0,1],"translation":[0,0,0]}
        ]}"#;
        assert!(import_rig_extrinsics(bad).is_err());
    }

    #[test]
    fn rejects_garbage() {
        assert!(import_rig_extrinsics(b"not json").is_err());
    }

    /// Two cameras; `edit` changes the second one's JSON or the document's.
    fn document(edit: impl Fn(&mut serde_json::Value)) -> Vec<u8> {
        let mut doc: serde_json::Value = serde_json::from_slice(FIXTURE).unwrap();
        edit(&mut doc);
        serde_json::to_vec(&doc).unwrap()
    }

    fn message(edit: impl Fn(&mut serde_json::Value)) -> Option<&'static str> {
        match import_rig_extrinsics(&document(edit)) {
            Ok(_) => None,
            Err(Error::InvalidConfig(m)) => Some(m),
            Err(other) => panic!("{other:?}"),
        }
    }

    #[test]
    fn refuses_a_camera_that_cannot_be_used_and_names_it() {
        use serde_json::json;
        let rotation = |q: [f64; 4]| message(|d| d["cam_se3_rig"][1]["rotation"] = json!(q));
        let translation = |t: [f64; 3]| message(|d| d["cam_se3_rig"][1]["translation"] = json!(t));
        let k = |key: &str, v: f64| message(|d| d["cameras"][1]["k"][key] = json!(v));
        let dist = |key: &str, v: f64| message(|d| d["cameras"][1]["dist"][key] = json!(v));
        let cases = [
            ("zero quaternion", rotation([0.0; 4])),
            ("quaternion of 1e30", rotation([0.0, 0.0, 1e30, 0.0])),
            ("quaternion of 1e200", rotation([0.0, 0.0, 1e200, 0.0])),
            ("tiny quaternion", rotation([0.0, 0.0, 0.0, 1e-30])),
            ("doubled quaternion", rotation([0.0, 0.0, 0.0, 2.0])),
            ("translation of 1e37 m", translation([1e37, 0.0, 0.0])),
            ("translation of 1e300 m", translation([0.0, 0.0, -1e300])),
            ("fx = 0", k("fx", 0.0)),
            ("fy = 0", k("fy", 0.0)),
            ("fx = 0 as f32", k("fx", 1e-60)),
            ("cx too large", k("cx", 1e40)),
            ("k1 too large", dist("k1", 1e40)),
        ];
        for (name, got) in cases {
            let got = got.unwrap_or_else(|| panic!("{name} was accepted"));
            assert!(got.contains("camera1:"), "{name}: {got}");
        }
        // Rounded numbers and either sign of the quaternion are fine.
        for q in [[0.0, 0.131, 0.0, 0.991], [0.0, -0.13053, 0.0, -0.99144]] {
            assert_eq!(rotation(q), None);
        }
        // A mirrored axis is a convention, not a mistake.
        assert_eq!(k("fy", -805.0), None);
    }

    #[test]
    fn refuses_a_tilted_sensor_and_accepts_a_zero_tilt() {
        use serde_json::json;
        let sensors = |v: serde_json::Value| message(|d| d["sensors"] = v.clone());
        let flat = json!({"tilt_x": 0.0, "tilt_y": 0.0});
        assert_eq!(sensors(json!(null)), None);
        assert_eq!(sensors(json!([flat, flat])), None);
        assert_eq!(sensors(json!([flat, {"tilt_x": -0.0, "tau_y": 0}])), None);
        // A flat sensor that was fitted with a tilt.
        let fitted = json!({"tilt_x": 1e-12, "tilt_y": -1e-6});
        assert_eq!(sensors(json!([flat, fitted])), None);
        for tilt in [
            json!({"tilt_x": 0.0873, "tilt_y": 0.0}),
            json!({"tilt_x": 0.0, "tilt_y": -0.01}),
            json!({"tilt_x": 1.1e-6, "tilt_y": 0.0}),
            json!({"tau_x": 0.01, "tau_y": 0.0}),
        ] {
            let got = sensors(json!([flat, tilt])).expect("a tilt is refused");
            assert!(got.contains("camera1:") && got.contains("tilt"), "{got}");
        }
        assert!(sensors(json!([flat])).unwrap().contains("length mismatch"));
        // A camera with a sensor model of its own.
        let own = message(|d| d["cameras"][1]["sensor"] = json!({"tilt_x": 0.1, "tilt_y": 0.0}));
        assert!(own.expect("refused").contains("camera1:"));
    }

    /// The layout calibration-rs has written since 0.10: a typed parameter block per camera.
    #[test]
    fn names_the_readable_versions_for_a_newer_layout() {
        let got = message(|d| {
            d["schema_version"] = 1.into();
            d["cameras"][0] = serde_json::json!({
                "projection": {"type": "pinhole"},
                "distortion": {"type": "brown_conrady5", "k1": 0, "k2": 0, "k3": 0, "p1": 0,
                               "p2": 0, "iters": 8},
                "sensor": {"type": "identity"},
                "intrinsics": {"fx": 2000, "fy": 2000, "cx": 1000, "cy": 750}
            });
        });
        let got = got.expect("not readable");
        assert!(got.contains("0.7 to 0.9"), "{got}");
    }
}
