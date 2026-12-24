//! Import the laser planes of calibration-rs's `LaserlineDeviceExport`,
//! `RigLaserlineDeviceExport` and `RigHandeyeLaserlineExport`
//! (`schemas/*_laserline_export.json` and `schemas/*laserline_device_export.json` there).
//! Cameras and poses have the layout of the rig export, and `rig` converts them.

use nalgebra::{Isometry3, Quaternion, Translation3, UnitQuaternion, Vector3};
use vm_primitives::{Error, Point2f, Vec3f};

use super::rig::{M_TO_MM, WireCamera, WireIso3, convert_camera, convert_pose};
use crate::metric::distortion::undistort_pixel;
use crate::metric::types::{CameraModel, LaserPlane, Pose3};

/// The only `schema_version` of these exports.
const SCHEMA_VERSION: u64 = 1;

/// How far a normal's length may be from 1, and how far the two copies of a rig's plane may
/// be apart: their normals, and their distances in metres. An export has full precision.
const PLANE_TOLERANCE: f64 = 1e-4;

/// A sheet further than this from the camera, in metres, is one in millimetres. The distance
/// is at most the baseline of the triangulation.
const FARTHEST_SHEET_M: f64 = 10.0;

/// How far a point of a calibrated laser line may be from the sheet, as a fraction of its
/// distance from the camera. Without a cover the lines are exact.
const LINE_TOLERANCE: f64 = 0.01;

#[derive(serde::Deserialize)]
struct WireHeader {
    kind: String,
    schema_version: Option<u64>,
}

/// `normal · X + distance = 0`, metres, the normal of unit length.
#[derive(serde::Deserialize)]
struct WireSheet {
    normal: [f64; 3],
    distance: f64,
}

#[derive(serde::Deserialize)]
struct WireSingle {
    camera: WireCamera,
    /// In the camera frame.
    laser_plane: WireSheet,
    cam_se3_target: Vec<WireIso3>,
    #[serde(default)]
    target_cover: Option<WireCover>,
    #[serde(default)]
    diagnostics: WireDiagnostics,
}

#[derive(serde::Deserialize)]
struct WireRig {
    cameras: Vec<WireCamera>,
    /// Each in the frame of its own camera.
    laser_planes_cam: Vec<WireSheet>,
    /// The same planes in the rig frame.
    laser_planes_rig: Vec<WireSheet>,
    cam_se3_rig: Vec<WireIso3>,
    #[serde(default)]
    rig_se3_target: Vec<WireIso3>,
    #[serde(default)]
    target_cover: Option<WireCover>,
    #[serde(default)]
    diagnostics: WireDiagnostics,
}

/// A transparent layer over the target. The laser lines are then not on the target's plane.
#[derive(serde::Deserialize)]
struct WireCover {
    thickness_m: f64,
}

#[derive(Default, serde::Deserialize)]
struct WireDiagnostics {
    #[serde(default)]
    per_feature_residuals: WireResiduals,
}

#[derive(Default, serde::Deserialize)]
struct WireResiduals {
    #[serde(default)]
    laser_lines: Vec<WireLine>,
}

/// Where the calibrated laser plane meets the target of one view, in one camera's image.
#[derive(serde::Deserialize)]
struct WireLine {
    view: usize,
    camera: usize,
    points_px: Vec<[f64; 2]>,
}

fn layout<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T, Error> {
    serde_json::from_slice(bytes).map_err(|_| {
        Error::InvalidConfig(
            "not a laser calibration export in the layout of calibration-rs 1.0 to 1.6, the \
             versions that can be read",
        )
    })
}

// Invariant 20: the checks run in `f64`, in the export's metres.
fn isometry(iso: &WireIso3) -> Isometry3<f64> {
    let [x, y, z, w] = iso.rotation;
    Isometry3::from_parts(
        Translation3::from(iso.translation),
        UnitQuaternion::new_normalize(Quaternion::new(w, x, y, z)),
    )
}

fn convert_sheet(index: usize, sheet: &WireSheet) -> Result<LaserPlane, Error> {
    let n = Vector3::from(sheet.normal);
    // JSON has no NaN, and a length that overflows is infinite.
    if (n.norm() - 1.0).abs() > PLANE_TOLERANCE {
        return Err(Error::InvalidConfig(camera_message!(
            index,
            "calibration-rs export",
            "the normal of its laser plane does not have unit length"
        )));
    }
    if sheet.distance.abs() > FARTHEST_SHEET_M {
        return Err(Error::InvalidConfig(camera_message!(
            index,
            "calibration-rs export",
            "its laser plane is over 10 m away: the export must be in metres"
        )));
    }
    let normal = Vec3f::new(n.x as f32, n.y as f32, n.z as f32);
    LaserPlane::new(normal, (sheet.distance * M_TO_MM) as f32).map_err(|_| {
        Error::InvalidConfig(camera_message!(
            index,
            "calibration-rs export",
            "its laser plane passes through the camera centre"
        ))
    })
}

/// Whether `rig` is the plane `cam`, taken from the camera frame to the rig frame.
fn same_plane(cam: &WireSheet, rig: &WireSheet, cam_from_rig: &Isometry3<f64>) -> bool {
    let n = Vector3::from(cam.normal);
    let d = cam.distance + n.dot(&cam_from_rig.translation.vector);
    let n = cam_from_rig.rotation.inverse() * n;
    (n - Vector3::from(rig.normal)).norm() <= PLANE_TOLERANCE
        && (d - rig.distance).abs() <= PLANE_TOLERANCE
}

/// Whether most of the laser line's points, seen by `camera` on the target, are on `sheet`.
/// `None` for a line without a point that can be placed.
fn holds_line(
    camera: &CameraModel,
    sheet: &WireSheet,
    cam_from_target: &Isometry3<f64>,
    cover_m: f64,
    line: &WireLine,
) -> Option<bool> {
    let target_normal = cam_from_target.rotation * Vector3::z();
    let height = target_normal.dot(&cam_from_target.translation.vector);
    let (mut on, mut placed) = (0, 0);
    for [u, v] in &line.points_px {
        let ray = undistort_pixel(camera, Point2f::new(*u as f32, *v as f32));
        let ray = Vector3::new(f64::from(ray.x), f64::from(ray.y), 1.0);
        let point = ray * (height / target_normal.dot(&ray));
        // A NaN fails too.
        if !(point.z > 0.0 && point.z.is_finite()) {
            continue;
        }
        placed += 1;
        let off = Vector3::from(sheet.normal).dot(&point) + sheet.distance;
        // A cover moves the point by its thickness over the cosine of the viewing angle.
        if off.abs() <= LINE_TOLERANCE * point.norm() + 2.0 * cover_m {
            on += 1;
        }
    }
    (placed > 0).then_some(2 * on >= placed)
}

/// Parse a calibration-rs laser calibration into `(CameraModel, Pose3, LaserPlane)`, one per
/// camera, in index order: what `laser_line_to_profile` (feature `laser`) needs to turn a stripe
/// into points.
///
/// Reads the exports of calibration-rs 1.0 to 1.6 with these `kind`s:
/// - `laserline_device`, one camera and its laser. The pose is the identity: the reference
///   frame is the camera's own.
/// - `rig_laserline_device` and `rig_handeye_laserline`, several cameras, each with a laser.
///   The pose is **camera-from-rig** (`cam_se3_rig`, `T_C_R`), so that lifting with it puts
///   the points of all cameras into the rig frame.
///
/// The [`LaserPlane`] is in the frame of **its own camera** (`laser_plane`,
/// `laser_planes_cam`), whether or not there is a rig. Metres become millimetres. The export
/// may state either sign of a plane; [`LaserPlane`] always points its normal at the camera.
///
/// An export states no unit, so what can be checked is checked. A plane more than 10 m from
/// its camera is taken for one in millimetres. A rig's planes must be the same in the camera
/// and the rig frame. Where the export holds its laser lines
/// (`diagnostics.per_feature_residuals.laser_lines`), the plane must pass through them on the
/// target, to within 1% of their distance and twice the thickness of the target's cover: a
/// wrong sign, unit or frame fails that. Without these lines, a single camera's plane with a
/// wrong sign of `distance` goes unnoticed.
///
/// The order of a rig's lists is not checked by itself: an export whose cameras stand in
/// another order than its poses and planes can pass, and then each plane comes with the lens
/// of another camera.
///
/// # Errors
/// [`Error::InvalidConfig`] if `bytes` is not one of these exports: another `kind`, another
/// `schema_version` than 1, or another layout; if it has no camera, or lists of cameras, poses
/// and planes that differ in length. Also, with a message that names the camera (`camera0` is
/// the first):
/// - everything that [`import_rig_extrinsics`](super::import_rig_extrinsics) refuses in a
///   camera or a pose, a tilted (Scheimpflug) sensor among it;
/// - a plane whose normal is not of unit length, that passes through the camera centre, or
///   that fails one of the checks above.
///
/// ```
/// use vision_metrology::metric::io::import_laser_plane;
///
/// let export = std::fs::read("tests/fixtures/laserline_device.json")?;
/// let (camera, _pose, sheet) = import_laser_plane(&export)?[0];
/// assert_eq!(camera.intrinsics.fx, 899.70256);
/// assert!((sheet.offset() - 478.73).abs() < 0.01); // mm
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn import_laser_plane(bytes: &[u8]) -> Result<Vec<(CameraModel, Pose3, LaserPlane)>, Error> {
    let header: WireHeader = layout(bytes)?;
    let single = match header.kind.as_str() {
        "laserline_device" => true,
        "rig_laserline_device" | "rig_handeye_laserline" => false,
        _ => {
            return Err(Error::InvalidConfig(
                "JSON document's \"kind\" is not \"laserline_device\", \"rig_laserline_device\" \
                 or \"rig_handeye_laserline\"",
            ));
        }
    };
    if header.schema_version != Some(SCHEMA_VERSION) {
        return Err(Error::InvalidConfig(
            "the laser calibration export has a \"schema_version\" other than 1, which cannot \
             be read",
        ));
    }
    let doc = if single {
        let doc: WireSingle = layout(bytes)?;
        let WireSheet { normal, distance } = doc.laser_plane;
        // The rig frame is the camera's.
        WireRig {
            cameras: vec![doc.camera],
            laser_planes_cam: vec![WireSheet { normal, distance }],
            laser_planes_rig: vec![WireSheet { normal, distance }],
            cam_se3_rig: vec![WireIso3 {
                rotation: [0.0, 0.0, 0.0, 1.0],
                translation: [0.0; 3],
            }],
            rig_se3_target: doc.cam_se3_target,
            target_cover: doc.target_cover,
            diagnostics: doc.diagnostics,
        }
    } else {
        layout(bytes)?
    };
    convert(&doc)
}

fn convert(doc: &WireRig) -> Result<Vec<(CameraModel, Pose3, LaserPlane)>, Error> {
    let n = doc.cameras.len();
    let lengths = [
        doc.cam_se3_rig.len(),
        doc.laser_planes_cam.len(),
        doc.laser_planes_rig.len(),
    ];
    if n == 0 || lengths != [n; 3] {
        return Err(Error::InvalidConfig(
            "laser calibration export: cameras[], cam_se3_rig[], laser_planes_cam[] and \
             laser_planes_rig[] must have one entry per camera",
        ));
    }
    let cover_m = doc
        .target_cover
        .as_ref()
        .map_or(0.0, |c| c.thickness_m.abs());
    let lines = &doc.diagnostics.per_feature_residuals.laser_lines;

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let camera = convert_camera(i, &doc.cameras[i])?;
        let pose = convert_pose(i, &doc.cam_se3_rig[i])?;
        let wire = &doc.laser_planes_cam[i];
        let sheet = convert_sheet(i, wire)?;
        let cam_from_rig = isometry(&doc.cam_se3_rig[i]);
        if !same_plane(wire, &doc.laser_planes_rig[i], &cam_from_rig) {
            return Err(Error::InvalidConfig(camera_message!(
                i,
                "calibration-rs export",
                "laser_planes_cam and laser_planes_rig are not the same plane: one is in \
                 another frame or unit"
            )));
        }
        let (mut on, mut checked) = (0, 0);
        for line in lines.iter().filter(|l| l.camera == i) {
            let Some(view) = doc.rig_se3_target.get(line.view) else {
                continue;
            };
            let target = cam_from_rig * isometry(view);
            if let Some(held) = holds_line(&camera, wire, &target, cover_m, line) {
                checked += 1;
                on += usize::from(held);
            }
        }
        if 2 * on < checked {
            return Err(Error::InvalidConfig(camera_message!(
                i,
                "calibration-rs export",
                "its laser plane does not pass through the laser lines of the same export: the \
                 plane has another sign, unit or frame"
            )));
        }
        out.push((camera, pose, sheet));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    // The exports that calibration-rs 1.6.0 tests its own writers against
    // (`crates/vision-calibration-bench/tests/golden/*.export.json`), unchanged. MIT, the
    // same author.
    const SINGLE: &[u8] = include_bytes!("../../../tests/fixtures/laserline_device.json");
    const RIG: &[u8] = include_bytes!("../../../tests/fixtures/rig_laserline_device.json");
    const HANDEYE: &[u8] = include_bytes!("../../../tests/fixtures/rig_handeye_laserline.json");

    fn edited(doc: &[u8], edit: impl Fn(&mut Value)) -> Option<&'static str> {
        let mut doc: Value = serde_json::from_slice(doc).unwrap();
        edit(&mut doc);
        match import_laser_plane(&serde_json::to_vec(&doc).unwrap()) {
            Ok(_) => None,
            Err(Error::InvalidConfig(m)) => Some(m),
            Err(other) => panic!("{other:?}"),
        }
    }

    /// Every laser pixel of the export, put on the target by the export's own camera and
    /// poses, is off the imported plane by what the export says, and on the side it says.
    #[test]
    fn the_calibrations_own_laser_points_are_on_the_planes() {
        for (doc, cameras) in [(SINGLE, 1), (RIG, 2), (HANDEYE, 2)] {
            let got = import_laser_plane(doc).expect("a valid export");
            assert_eq!(got.len(), cameras);
            let doc: Value = serde_json::from_slice(doc).unwrap();
            let (views, sheets) = if cameras == 1 {
                (&doc["cam_se3_target"], json!([doc["laser_plane"]]))
            } else {
                (&doc["rig_se3_target"], doc["laser_planes_cam"].clone())
            };
            let place = |camera: usize, view: &Value, px: &Value| {
                let view: WireIso3 = serde_json::from_value(view.clone()).unwrap();
                let (model, pose, sheet) = &got[camera];
                let target = pose.cast::<f64>() * convert_pose(0, &view).unwrap().cast::<f64>();
                let px = [0, 1].map(|k| px[k].as_f64().unwrap() as f32);
                let ray = undistort_pixel(model, Point2f::new(px[0], px[1]));
                let ray = Vector3::new(f64::from(ray.x), f64::from(ray.y), 1.0);
                let z = target.rotation * Vector3::z();
                let point = ray * (z.dot(&target.translation.vector) / z.dot(&ray));
                sheet.normal().cast::<f64>().dot(&point) + f64::from(sheet.offset())
            };
            let residuals = &doc["diagnostics"]["per_feature_residuals"];
            for r in residuals["laser"].as_array().unwrap() {
                let camera = r["camera"].as_u64().unwrap() as usize;
                let view = &views[r["view"].as_u64().unwrap() as usize];
                // The import turns the normal towards the camera.
                let sign = sheets[camera]["distance"].as_f64().unwrap().signum();
                let want = sign * r["residual_m"].as_f64().unwrap() * M_TO_MM;
                let off = place(camera, view, &r["observed_px"]);
                assert!(
                    (off - want).abs() < 1e-3,
                    "{off} mm, the export says {want}"
                );
            }
            let mut seen = [false; 2];
            for l in residuals["laser_lines"].as_array().unwrap() {
                let camera = l["camera"].as_u64().unwrap() as usize;
                seen[camera] = true;
                let view = &views[l["view"].as_u64().unwrap() as usize];
                for px in l["points_px"].as_array().unwrap() {
                    let off = place(camera, view, px);
                    assert!(off.abs() < 1e-3, "camera {camera}: {off} mm off the plane");
                }
            }
            assert_eq!(seen[..cameras], vec![true; cameras]);
        }
    }

    #[test]
    fn units_and_frames() {
        let (_, pose, sheet) = import_laser_plane(SINGLE).unwrap()[0];
        assert_eq!(pose, Pose3::identity());
        assert!((sheet.offset() - 478.730_1).abs() < 1e-3);
        assert!((sheet.normal().x + 0.287_217_35).abs() < 1e-6);

        let rig = import_laser_plane(HANDEYE).unwrap();
        assert!((rig[1].1.translation.x + 120.357_85).abs() < 1e-3);
        // Not `laser_planes_rig[1]`, which is 0.17 mm away.
        assert!((rig[1].2.offset() - 911.825_87).abs() < 1e-3);
        // The first plane has the other sign on the wire.
        assert!(rig.iter().all(|r| r.2.offset() > 0.0));
    }

    #[test]
    fn a_wrong_kind_or_version_is_refused() {
        for kind in ["rig_extrinsics", "planar_intrinsics", "", "LaserlineDevice"] {
            let got = edited(SINGLE, |d| d["kind"] = kind.into()).expect("refused");
            assert!(got.contains("kind"), "{got}");
        }
        let rig = include_bytes!("../../../tests/fixtures/rig_extrinsics_typed.json");
        assert!(edited(rig, |_| ()).unwrap().contains("kind"));
        for v in [json!(0), json!(2), json!(null)] {
            let got = edited(RIG, |d| d["schema_version"] = v.clone()).expect("refused");
            assert!(got.contains("schema_version"), "{got}");
        }
        // One export under the other's kind, and no export at all.
        for (doc, kind) in [(SINGLE, "rig_laserline_device"), (RIG, "laserline_device")] {
            assert!(edited(doc, |d| d["kind"] = kind.into()).is_some());
        }
        for bad in [&b""[..], b"[]", b"{}", b"not json", &SINGLE[..5000]] {
            assert!(import_laser_plane(bad).is_err());
        }
    }

    #[test]
    fn a_wrong_unit_frame_or_sign_is_refused() {
        let scale = |v: &mut Value, s: f64| *v = json!(v.as_f64().unwrap() * s);
        let no_lines = |d: &mut Value| d["diagnostics"] = json!({});

        // A plane in millimetres, with and without the lines to check it against.
        for lines in [true, false] {
            let got = edited(SINGLE, |d| {
                scale(&mut d["laser_plane"]["distance"], 1e3);
                if !lines {
                    no_lines(d);
                }
            });
            assert!(got.unwrap().contains("metres"), "{got:?}");
        }
        // Units and signs that only the lines give away.
        for s in [-1.0, 0.1, 0.0254, 1.05] {
            let got = edited(SINGLE, |d| scale(&mut d["laser_plane"]["distance"], s));
            assert!(got.unwrap().contains("laser lines"), "{s}: {got:?}");
        }
        for sheets in ["laser_planes_cam", "laser_planes_rig"] {
            let got = edited(RIG, |d| scale(&mut d[sheets][1]["distance"], -1.0));
            assert!(got.unwrap().contains("camera1:"), "{got:?}");
        }
        // The planes of the two frames, exchanged: 0.17 mm apart here.
        let got = edited(HANDEYE, |d| {
            let cam = d["laser_planes_cam"].take();
            d["laser_planes_cam"] = d["laser_planes_rig"].take();
            d["laser_planes_rig"] = cam;
        });
        assert!(got.unwrap().contains("frame"), "{got:?}");

        // The other sign of the whole equation is the same plane.
        let flipped = edited(SINGLE, |d| {
            for v in d["laser_plane"]["normal"].as_array_mut().unwrap() {
                scale(v, -1.0);
            }
            scale(&mut d["laser_plane"]["distance"], -1.0);
        });
        assert_eq!(flipped, None);
        // Lines are evidence, not a requirement.
        assert_eq!(edited(RIG, no_lines), None);
    }

    #[test]
    fn a_target_cover_does_not_fail_the_check() {
        // A plane 8 mm off its lines, which are 500 mm away.
        let covered = |thickness: Option<f64>| {
            edited(SINGLE, |d| {
                let sheet = &mut d["laser_plane"]["distance"];
                *sheet = json!(sheet.as_f64().unwrap() - 0.008);
                if let Some(t) = thickness {
                    d["target_cover"] = json!({"thickness_m": t, "refractive_index": 1.5});
                }
            })
        };
        assert!(covered(None).is_some());
        assert_eq!(covered(Some(0.006)), None);
    }

    #[test]
    fn a_camera_or_plane_that_cannot_be_used_is_refused_and_named() {
        let tilt = json!({"type": "scheimpflug", "tilt_x": 0.087, "tilt_y": 0.0});
        let got = edited(SINGLE, |d| d["camera"]["sensor"] = tilt.clone()).unwrap();
        assert!(got.contains("camera0:") && got.contains("tilted"), "{got}");
        let got = edited(RIG, |d| d["cameras"][1]["sensor"] = tilt.clone()).unwrap();
        assert!(got.contains("camera1:") && got.contains("tilted"), "{got}");

        let sheet = |n: [f64; 3], distance: f64| {
            edited(SINGLE, |d| {
                d["laser_plane"] = json!({"normal": n, "distance": distance});
            })
            .expect("refused")
        };
        assert!(sheet([0.0, 0.0, 2.0], -1.0).contains("unit length"));
        assert!(sheet([0.0; 3], 0.5).contains("unit length"));
        assert!(sheet([1e200, 0.0, 0.0], 0.5).contains("unit length"));
        assert!(sheet([0.0, 0.0, 1.0], 0.0).contains("camera centre"));
        assert!(sheet([0.0, 0.0, 1.0], 1e300).contains("metres"));

        for list in [
            "cameras",
            "cam_se3_rig",
            "laser_planes_cam",
            "laser_planes_rig",
        ] {
            let got = edited(RIG, |d| drop(d[list].as_array_mut().unwrap().pop())).unwrap();
            assert!(got.contains("one entry per camera"), "{list}: {got}");
        }
        let none = edited(RIG, |d| {
            for list in [
                "cameras",
                "cam_se3_rig",
                "laser_planes_cam",
                "laser_planes_rig",
            ] {
                d[list] = json!([]);
            }
        });
        assert!(none.is_some());
    }

    #[test]
    fn a_line_that_names_no_view_or_camera_is_not_evidence() {
        let line = json!({"view": 99, "camera": 0, "points_px": [[1e300, 0.0]]});
        let other = json!({"view": 0, "camera": 7, "points_px": [[0.0, 0.0]]});
        let empty = json!({"view": 0, "camera": 0, "points_px": []});
        let lines = json!([line, other, empty]);
        let got = edited(SINGLE, |d| {
            d["diagnostics"]["per_feature_residuals"]["laser_lines"] = lines.clone();
        });
        assert_eq!(got, None);
    }
}
