//! Import calibration-rs's `RigExtrinsicsExport` wire format
//! (`app/schemas-generated/diagnose_wire.json` in calibration-rs). Version 0.10 made every
//! camera a set of typed parameter blocks; both layouts are read.

use vm_primitives::Error;

use super::camera_model;
use crate::metric::pose::RIGID_TOLERANCE;
use crate::metric::types::{CameraModel, Pose3};

/// The one export kind this importer accepts (`ExportKind::RigExtrinsics`).
const EXPECTED_KIND: &str = "rig_extrinsics";

/// The only `schema_version` there is. Exports from before 1.0 have none.
const SCHEMA_VERSION: u64 = 1;

#[derive(serde::Deserialize)]
pub(super) struct WireIntrinsics {
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    /// Absent in the typed layout.
    #[serde(default)]
    skew: f64,
}

#[derive(serde::Deserialize)]
pub(super) struct WireDistortion {
    k1: f64,
    k2: f64,
    k3: f64,
    p1: f64,
    p2: f64,
    // `iters` (undistortion iteration count) is present on the wire but not
    // carried into `BrownConrady5` — see that type's docs: this crate's
    // `undistort_pixel` solves to convergence instead.
}

/// A camera in either layout.
#[derive(serde::Deserialize)]
#[serde(untagged)]
pub(super) enum WireCamera {
    /// Since 0.10.
    Typed {
        projection: WireProjection,
        distortion: WireLens,
        sensor: WireSensor,
        intrinsics: WireIntrinsics,
    },
    /// 0.7 to 0.9. `proj` and `_phantom` are schema plumbing, always `null`, and are not read.
    Plain {
        k: WireIntrinsics,
        dist: WireDistortion,
        /// `null` for the identity sensor, the only one these versions write here.
        #[serde(default)]
        sensor: Option<serde::de::IgnoredAny>,
    },
}

#[derive(serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum WireProjection {
    Pinhole,
    #[serde(other)]
    Other,
}

#[derive(serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum WireLens {
    None,
    BrownConrady5(WireDistortion),
    #[serde(other)]
    Other,
}

#[derive(serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum WireSensor {
    Identity,
    Scheimpflug(WireTilt),
    #[serde(other)]
    Other,
}

/// The largest tilt that counts as a flat sensor, radians: a flat one that was fitted with a
/// tilt does not come out at exactly zero.
const FLAT_SENSOR_RAD: f64 = 1e-6;

/// The Scheimpflug tilt of one camera's sensor, radians.
#[derive(serde::Deserialize)]
pub(super) struct WireTilt {
    #[serde(alias = "tau_x")]
    tilt_x: f64,
    #[serde(alias = "tau_y")]
    tilt_y: f64,
}

impl WireTilt {
    fn is_flat(&self) -> bool {
        self.tilt_x.abs().max(self.tilt_y.abs()) <= FLAT_SENSOR_RAD
    }
}

/// Wire format of `nalgebra::Isometry3<f64>`: `{"rotation": [qx, qy, qz, qw],
/// "translation": [tx, ty, tz]}` (translation in **meters** — calibration-rs's
/// `Iso3Schema` proxy documents this explicitly, since `nalgebra` itself
/// carries no unit).
#[derive(serde::Deserialize)]
pub(super) struct WireIso3 {
    pub(super) rotation: [f64; 4],
    pub(super) translation: [f64; 3],
}

#[derive(serde::Deserialize)]
struct WireRigExtrinsicsExport {
    kind: String,
    #[serde(default)]
    schema_version: Option<u64>,
    cameras: Vec<WireCamera>,
    cam_se3_rig: Vec<WireIso3>,
    /// `null` for a rig of untilted sensors, else one entry per camera.
    #[serde(default)]
    sensors: Option<Vec<WireTilt>>,
}

pub(super) fn convert_camera(index: usize, c: &WireCamera) -> Result<CameraModel, Error> {
    let (k, d) = match c {
        WireCamera::Plain {
            sensor: Some(_), ..
        } => return Err(tilted(index)),
        WireCamera::Plain { k, dist, .. } => (k, [dist.k1, dist.k2, dist.k3, dist.p1, dist.p2]),
        WireCamera::Typed {
            projection,
            distortion,
            sensor,
            intrinsics,
        } => {
            if !matches!(projection, WireProjection::Pinhole) {
                return Err(Error::InvalidConfig(camera_message!(
                    index,
                    "calibration-rs export",
                    "its projection is not a pinhole, the only one that is supported"
                )));
            }
            match sensor {
                WireSensor::Identity => {}
                WireSensor::Scheimpflug(tilt) if tilt.is_flat() => {}
                WireSensor::Scheimpflug(_) => return Err(tilted(index)),
                WireSensor::Other => {
                    return Err(Error::InvalidConfig(camera_message!(
                        index,
                        "calibration-rs export",
                        "its sensor model is not supported, only a flat sensor is"
                    )));
                }
            }
            let d = match distortion {
                WireLens::None => [0.0; 5],
                WireLens::BrownConrady5(d) => [d.k1, d.k2, d.k3, d.p1, d.p2],
                WireLens::Other => {
                    return Err(Error::InvalidConfig(camera_message!(
                        index,
                        "calibration-rs export",
                        "its distortion model is not supported, only brown_conrady5 and none are"
                    )));
                }
            };
            (intrinsics, d)
        }
    };
    camera_model([k.fx, k.fy, k.cx, k.cy, k.skew], d).ok_or(Error::InvalidConfig(camera_message!(
        index,
        "calibration-rs export",
        "needs finite parameters and non-zero focal lengths"
    )))
}

fn tilted(index: usize) -> Error {
    Error::InvalidConfig(camera_message!(
        index,
        "calibration-rs export",
        "has a tilted (Scheimpflug) sensor, which is not supported"
    ))
}

/// Meters (the wire unit) to millimetres (this module's unit — see
/// `crate::metric`'s module docs).
pub(super) const M_TO_MM: f64 = 1000.0;

pub(super) fn convert_pose(index: usize, iso: &WireIso3) -> Result<Pose3, Error> {
    let [qx, qy, qz, qw] = iso.rotation;
    let length = nalgebra::Vector4::from(iso.rotation).norm();
    // JSON has no NaN, and a length that overflows is infinite.
    if (length - 1.0).abs() > RIGID_TOLERANCE {
        return Err(Error::InvalidConfig(camera_message!(
            index,
            "calibration-rs export",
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
            "calibration-rs export",
            "the translation in cam_se3_rig is not finite in millimetres"
        )));
    }
    Ok(Pose3::from_parts(t, q))
}

/// Parse a calibration-rs `RigExtrinsicsExport` document into
/// `(CameraModel, Pose3)` pairs, one per camera, in `cameras[]` index order.
///
/// Reads the exports of calibration-rs 0.7 to 1.6, which are `schema_version` 1 or have none.
///
/// `Pose3` is **camera-from-reference** (`cam_se3_rig`, `T_C_R`), converted
/// from the wire's meters to this crate's millimetres. Only `kind`, `schema_version`,
/// `cameras`, `cam_se3_rig` and `sensors` are read — every other field of the
/// export (reprojection diagnostics, image manifest, per-view rig poses) is
/// ignored.
///
/// # Errors
/// [`Error::InvalidConfig`] if `bytes` is not a `RigExtrinsicsExport` document
/// in a layout this importer reads (the message says which versions), if
/// `kind` or `schema_version` is another one, or if `cameras`, `cam_se3_rig` and a present
/// `sensors` differ in length. Also, with a message that names the camera
/// (`camera0` is the first):
/// - a zero focal length, or a parameter too large for an `f32`;
/// - a rotation that is not a unit quaternion to within 0.002, which admits one
///   printed with three decimals, or a translation too large for an `f32`;
/// - a projection that is not a pinhole, or a distortion that is neither Brown-Conrady with
///   five coefficients nor none;
/// - a tilted (Scheimpflug) sensor, which [`CameraModel`] cannot represent. A
///   tilt of up to 1e-6 rad passes as flat: it moves a point 100 mm from the
///   axis by about 1e-5 mm. A sensor given as a homography is refused too.
pub fn import_rig_extrinsics(bytes: &[u8]) -> Result<Vec<(CameraModel, Pose3)>, Error> {
    let doc: WireRigExtrinsicsExport = serde_json::from_slice(bytes).map_err(|_| {
        Error::InvalidConfig(
            "not a rig extrinsics export in the layout of calibration-rs 0.7 to 1.6, the \
             versions that can be read",
        )
    })?;
    if doc.kind != EXPECTED_KIND {
        return Err(Error::InvalidConfig(
            "JSON document's \"kind\" is not \"rig_extrinsics\"",
        ));
    }
    if doc.schema_version.is_some_and(|v| v != SCHEMA_VERSION) {
        return Err(Error::InvalidConfig(
            "the rig extrinsics export has a \"schema_version\" other than 1, which cannot be read",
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
            if doc.sensors.as_ref().is_some_and(|s| !s[i].is_flat()) {
                return Err(tilted(i));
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

    /// The export that calibration-rs 1.6.0 tests its own writer against
    /// (`rig_extrinsics.export.json`), unchanged.
    const TYPED: &[u8] = include_bytes!("../../../tests/fixtures/rig_extrinsics_typed.json");

    /// Its points in the target's frame land where the calibration projected them.
    #[test]
    fn projects_as_the_calibration_that_was_exported() {
        let doc: serde_json::Value = serde_json::from_slice(TYPED).unwrap();
        let cams = import_rig_extrinsics(TYPED).expect("a valid export");
        assert_eq!(cams.len(), 2);
        assert_eq!(cams[1].0.intrinsics.fx, 820.154_24);
        assert_eq!(cams[1].0.distortion.p2, 0.000_131_243_91);
        assert!((cams[1].1.translation.x + 59.878_35).abs() < 1e-4);

        let records = doc["diagnostics"]["per_feature_residuals"]["target"]
            .as_array()
            .unwrap();
        assert_eq!(records.len(), 4);
        for r in records {
            let index = |key: &str| r[key].as_u64().unwrap() as usize;
            let pair = |v: &serde_json::Value| [0, 1].map(|i| v[i].as_f64().unwrap());
            let view = serde_json::from_value(doc["rig_se3_target"][index("view")].clone());
            let target = convert_pose(0, &view.unwrap()).unwrap();
            let (camera, rig) = &cams[index("camera")];
            assert_eq!(r["target_xyz_m"][2], 0.0);
            let [x, y] = pair(&r["target_xyz_m"]).map(|v| (v * M_TO_MM) as f32);
            let point = vm_primitives::Point2f::new(x, y);
            let got = crate::metric::plane_to_pixel(camera, &(rig * target), point).unwrap();
            let [u, v] = pair(&r["projected_px"]);
            let off = (f64::from(got.x) - u).hypot(f64::from(got.y) - v);
            assert!(off < 2e-4, "{got} is {off} px from ({u}, {v})");
        }
    }

    #[test]
    fn a_typed_camera_that_this_crate_cannot_represent_is_refused_and_named() {
        use serde_json::json;
        let with = |block: &str, v: serde_json::Value| {
            let mut doc: serde_json::Value = serde_json::from_slice(TYPED).unwrap();
            doc["cameras"][1][block] = v;
            import_rig_extrinsics(&serde_json::to_vec(&doc).unwrap())
        };
        let none = with("distortion", json!({"type": "none"})).expect("no distortion");
        assert_eq!(none[1].0.distortion, Default::default());
        for flat in [
            json!({"type": "scheimpflug", "tilt_x": 0.0, "tilt_y": -1e-7}),
            json!({"type": "scheimpflug", "tau_x": 0.0, "tau_y": 0.0}),
        ] {
            assert!(with("sensor", flat).is_ok());
        }
        let k = json!({"fx": 0.0, "fy": 800.0, "cx": 640.0, "cy": 480.0});
        for (block, v, what) in [
            ("projection", json!({"type": "equidistant"}), "projection"),
            (
                "distortion",
                json!({"type": "kannala_brandt4", "k1": 0.1, "k2": 0, "k3": 0, "k4": 0}),
                "distortion",
            ),
            (
                "sensor",
                json!({"type": "scheimpflug", "tilt_x": 0.087, "tilt_y": 0.0}),
                "tilted",
            ),
            (
                "sensor",
                json!({"type": "homography", "h": [1, 0, 0, 0, 1, 0, 0, 0, 1]}),
                "sensor",
            ),
            ("intrinsics", k, "focal"),
        ] {
            let got = with(block, v.clone());
            let Err(Error::InvalidConfig(m)) = got else {
                panic!("{v} gave {got:?}");
            };
            assert!(m.contains("camera1:") && m.contains(what), "{v}: {m}");
        }
        // A block that is not there is another layout.
        assert!(with("intrinsics", json!(null)).is_err());
    }

    #[test]
    fn another_schema_version_is_refused() {
        assert_eq!(message(|d| d["schema_version"] = 1.into()), None);
        for v in [0, 2] {
            let got = message(|d| d["schema_version"] = v.into()).expect("refused");
            assert!(got.contains("schema_version"), "{got}");
        }
    }
}
