//! Import the `table_calibration` tool's `calibration.json` format
//! (`intrinsic.cameraN.{matrix, distortion, frame_cols, frame_rows}` +
//! `extrinsic.cameraN.sensor2camera`).
//!
//! **Unit decision, by inspection, not by spec.** Unlike `RigExtrinsicsExport`
//! this format carries no documented unit for `sensor2camera`'s translation.
//! The real fixture (`25_09_17_Table_Calibration/calibration.json`, trimmed
//! into `tests/fixtures/table_calibration.json`) has `camera1`'s translation
//! at magnitude ~111 mm relative to `camera0` — a plausible two-camera rig
//! baseline in **millimetres**; read as meters it would claim an
//! 111-**meter** baseline, absurd for a benchtop rig. This importer treats
//! the translation as already being in millimetres and applies no
//! conversion. This is a magnitude judgment call about one real dataset, not
//! a documented contract — if a future export from this tool turns out to
//! use meters, this importer will be quietly wrong, which is why the
//! reasoning is spelled out here rather than asserted as fact.
//!
//! **Reference frame.** `camera0`'s `sensor2camera` is the identity in every
//! observed export, so this importer treats `camera0`'s own frame as the
//! reference frame and every camera's `sensor2camera` (however many
//! cameras) as directly the `Pose3` (camera-from-reference) this crate
//! wants — no extra composition needed.

use std::collections::BTreeMap;

use nalgebra::{Matrix3, Matrix4, Quaternion, Rotation3, UnitQuaternion, Vector3};
use vm_primitives::Error;

use super::{RIGID_TOLERANCE, camera_model};
use crate::metric::types::{CameraModel, Pose3};

#[derive(serde::Deserialize)]
struct WireIntrinsicEntry {
    /// OpenCV order: `[k1, k2, p1, p2, k3]`.
    distortion: [f64; 5],
    /// Row-major 3x3: `[[fx, skew, cx], [0, fy, cy], [0, 0, 1]]`.
    matrix: [[f64; 3]; 3],
}

#[derive(serde::Deserialize)]
struct WireExtrinsicEntry {
    /// Row-major 4x4 homogeneous transform, rotation + translation.
    sensor2camera: [[f64; 4]; 4],
}

#[derive(serde::Deserialize)]
struct WireCalibration {
    intrinsic: BTreeMap<String, WireIntrinsicEntry>,
    extrinsic: BTreeMap<String, WireExtrinsicEntry>,
}

/// Parse `"camera7"` -> `7`, for sorting camera keys numerically rather than
/// lexicographically (`"camera10"` must sort after `"camera9"`).
fn camera_index(key: &str) -> Option<u32> {
    key.strip_prefix("camera")?.parse().ok()
}

/// Camera `index`'s intrinsics and distortion.
///
/// The entries that a camera matrix fixes must hold their value, up to the rounding noise of
/// a matrix product. That tells apart a transposed matrix, whose principal point is below.
fn convert_intrinsics(index: u32, e: &WireIntrinsicEntry) -> Result<CameraModel, Error> {
    let [[fx, skew, cx], [m10, fy, cy], [m20, m21, m22]] = e.matrix;
    let [k1, k2, p1, p2, k3] = e.distortion;
    let shaped = [m10, m20, m21, m22 - 1.0].iter().all(|v| v.abs() <= 1e-9);
    camera_model([fx, fy, cx, cy, skew], [k1, k2, k3, p1, p2])
        .filter(|_| shaped)
        .ok_or(Error::InvalidConfig(camera_message!(
            index,
            "table_calibration",
            "needs a matrix [[fx, skew, cx], [0, fy, cy], [0, 0, 1]] with non-zero focal \
             lengths, and finite values"
        )))
}

/// Camera `index`'s `sensor2camera` as a pose.
///
/// The rotation is the nearest one to the 3x3 block, from its SVD. An iterative extraction
/// that starts at the identity, such as `UnitQuaternion::from_matrix`, stays there for many
/// half turns.
fn convert_pose(index: u32, e: &WireExtrinsicEntry) -> Result<Pose3, Error> {
    let error = Error::InvalidConfig(camera_message!(
        index,
        "table_calibration",
        "sensor2camera is not a rigid transform"
    ));
    let m = Matrix4::from_fn(|i, j| e.sensor2camera[i][j]);
    let rot64: Matrix3<f64> = m.fixed_view::<3, 3>(0, 0).into_owned();
    let translation = Vector3::new(m[(0, 3)] as f32, m[(1, 3)] as f32, m[(2, 3)] as f32);
    let bottom = [m[(3, 0)], m[(3, 1)], m[(3, 2)], m[(3, 3)] - 1.0];
    let rigid = m.iter().all(|v| v.is_finite())
        && translation.iter().all(|v| v.is_finite())
        && bottom.iter().all(|v| v.abs() <= RIGID_TOLERANCE)
        && (rot64.transpose() * rot64 - Matrix3::identity()).amax() <= RIGID_TOLERANCE
        && rot64.determinant() > 0.0;
    if !rigid {
        return Err(error);
    }
    let svd = rot64.svd(true, true);
    let (Some(u), Some(v_t)) = (svd.u, svd.v_t) else {
        return Err(error);
    };
    let q64 = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(u * v_t));
    // `nalgebra::convert` only widens, so the narrowing is done component-wise.
    let rotation = UnitQuaternion::new_normalize(Quaternion::new(
        q64.scalar() as f32,
        q64.imag().x as f32,
        q64.imag().y as f32,
        q64.imag().z as f32,
    ));
    Ok(Pose3::from_parts(translation.into(), rotation))
}

/// Parse a `table_calibration` `calibration.json` document into
/// `(CameraModel, Pose3)` pairs, sorted by numeric camera index
/// (`camera0`, `camera1`, ...).
///
/// Only `intrinsic.cameraN` and `extrinsic.cameraN` are read; `handeye` and
/// any other top-level key are ignored.
///
/// # Errors
/// [`Error::InvalidConfig`] if `bytes` is not valid JSON matching the
/// expected shape, if `intrinsic` and `extrinsic` don't carry the same set
/// of camera keys, or if there are no cameras at all. Also, with a message that
/// names the camera:
/// - a `matrix` that is not `[[fx, skew, cx], [0, fy, cy], [0, 0, 1]]`, such as
///   a transposed one, a zero focal length, or a value too large for an `f32`;
/// - a `sensor2camera` that is not a rigid transform: a rotation and a
///   translation, with `[0, 0, 0, 1]` below them, to within 0.002, which admits
///   a transform printed with three decimals.
pub fn import_table_calibration(bytes: &[u8]) -> Result<Vec<(CameraModel, Pose3)>, Error> {
    let doc: WireCalibration = serde_json::from_slice(bytes)
        .map_err(|_| Error::InvalidConfig("not a valid table_calibration document"))?;

    // Before any camera is read, so that a message that names one means a complete file.
    if doc.intrinsic.is_empty() || !doc.intrinsic.keys().eq(doc.extrinsic.keys()) {
        return Err(Error::InvalidConfig(
            "table_calibration: intrinsic/extrinsic camera sets are empty or mismatched",
        ));
    }

    let mut indexed: Vec<(u32, &str)> = doc
        .intrinsic
        .keys()
        .map(|k| {
            camera_index(k)
                .map(|i| (i, k.as_str()))
                .ok_or(Error::InvalidConfig("camera key is not \"cameraN\""))
        })
        .collect::<Result<_, _>>()?;
    indexed.sort_by_key(|(i, _)| *i);

    indexed
        .into_iter()
        .map(|(index, key)| {
            Ok((
                convert_intrinsics(index, &doc.intrinsic[key])?,
                convert_pose(index, &doc.extrinsic[key])?,
            ))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use nalgebra::Unit;

    use super::*;

    const FIXTURE: &[u8] = include_bytes!("../../../tests/fixtures/table_calibration.json");

    #[test]
    fn imports_two_cameras_in_index_order() {
        let cams = import_table_calibration(FIXTURE).expect("valid fixture");
        assert_eq!(cams.len(), 2);

        let (cam0, pose0) = &cams[0];
        assert!((cam0.intrinsics.fx - 21_440.34).abs() < 1e-2);
        assert!((cam0.intrinsics.cx - 1023.5).abs() < 1e-6);
        assert!((cam0.distortion.k1 - 0.959_967_13).abs() < 1e-5);
        // camera0's sensor2camera is the identity.
        assert!(pose0.translation.vector.norm() < 1e-9);
        assert!(pose0.rotation.angle().abs() < 1e-9);

        let (cam1, pose1) = &cams[1];
        assert!((cam1.intrinsics.fx - 21_343.379).abs() < 1e-2);
        // Baseline magnitude ~111 mm, treated as already-mm (see module docs).
        assert!((pose1.translation.vector.x - 111.382_93).abs() < 1e-3);
        assert!(pose1.translation.vector.norm() > 50.0 && pose1.translation.vector.norm() < 200.0);
    }

    #[test]
    fn rejects_garbage() {
        assert!(import_table_calibration(b"{}").is_err());
    }

    /// `camera0` at the reference and `camera1` at `sensor2camera`, its numbers written with
    /// `decimals` decimals, or in full.
    fn document(sensor2camera: &Matrix4<f64>, decimals: Option<usize>) -> Vec<u8> {
        let rows = |m: &Matrix4<f64>| {
            let row = |i: usize| {
                let text = |v: f64| decimals.map_or(format!("{v:e}"), |d| format!("{v:.d$}"));
                let cells: Vec<String> = m.row(i).iter().map(|&v| text(v)).collect();
                format!("[{}]", cells.join(","))
            };
            format!("[{},{},{},{}]", row(0), row(1), row(2), row(3))
        };
        let lens = r#"{"distortion":[0,0,0,0,0],"matrix":[[800,0,320],[0,800,240],[0,0,1]]}"#;
        format!(
            r#"{{"intrinsic":{{"camera0":{lens},"camera1":{lens}}},"extrinsic":{{
                "camera0":{{"sensor2camera":{}}},"camera1":{{"sensor2camera":{}}}}}}}"#,
            rows(&Matrix4::identity()),
            rows(sensor2camera),
        )
        .into_bytes()
    }

    fn homogeneous(rotation: &Matrix3<f64>) -> Matrix4<f64> {
        let mut m = Matrix4::identity();
        m.fixed_view_mut::<3, 3>(0, 0).copy_from(rotation);
        m
    }

    /// Degrees between `rotation` and the rotation `camera1` is imported with.
    fn import_error_deg(rotation: &Matrix3<f64>, decimals: Option<usize>) -> f64 {
        let bytes = document(&homogeneous(rotation), decimals);
        let cameras = import_table_calibration(&bytes).expect("a valid rotation");
        let got = cameras[1].1.rotation.to_rotation_matrix();
        let got: Matrix3<f64> = nalgebra::convert(got.into_inner());
        let d = got.transpose() * rotation;
        let skew = Vector3::new(
            d[(2, 1)] - d[(1, 2)],
            d[(0, 2)] - d[(2, 0)],
            d[(1, 0)] - d[(0, 1)],
        );
        (skew.norm() / 2.0)
            .atan2((d.trace() - 1.0) / 2.0)
            .to_degrees()
    }

    fn about(axis: [f64; 3], degrees: f64) -> Matrix3<f64> {
        let axis = Unit::new_normalize(Vector3::from(axis));
        Rotation3::from_axis_angle(&axis, degrees.to_radians()).into_inner()
    }

    /// The exact half turn about `axis`, `2 n n' - I`, as a file would hold it.
    fn half_turn(axis: [f64; 3]) -> Matrix3<f64> {
        let n = Vector3::from(axis);
        n * n.transpose() * (2.0 / n.norm_squared()) - Matrix3::identity()
    }

    /// `count` axes spread evenly over a hemisphere.
    fn axes(count: usize) -> impl Iterator<Item = [f64; 3]> {
        let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
        (0..count).map(move |i| {
            let z = (i as f64 + 0.5) / count as f64;
            let (s, c) = (golden * i as f64).sin_cos();
            let r = (1.0 - z * z).sqrt();
            [r * c, r * s, z]
        })
    }

    #[test]
    fn imports_half_turns_and_near_half_turns() {
        let named = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 2.0],
            [1.0, 1.0, 1.0],
        ];
        let mut wrong = Vec::new();
        for axis in named.into_iter().chain(axes(300)) {
            let near = [1e-9, 1e-5, 1e-3].map(|below| about(axis, 180.0 - below));
            for (k, rotation) in [half_turn(axis)].iter().chain(&near).enumerate() {
                for decimals in [None, Some(6)] {
                    let error = import_error_deg(rotation, decimals);
                    if error > 0.01 {
                        wrong.push((axis, k, decimals, error.round()));
                    }
                }
            }
        }
        assert!(
            wrong.is_empty(),
            "{} misread, first {:?}",
            wrong.len(),
            &wrong[..wrong.len().min(4)]
        );
    }

    #[test]
    fn imports_a_rotation_written_with_six_decimals() {
        for (i, axis) in axes(100).enumerate() {
            let degrees = (i as f64 * 137.508) % 360.0;
            let error = import_error_deg(&about(axis, degrees), Some(6));
            assert!(error < 0.01, "{axis:?} by {degrees}: off by {error} deg");
        }
    }

    #[test]
    fn imports_a_rotation_written_with_three_decimals() {
        for (i, axis) in axes(2000).enumerate() {
            let degrees = (i as f64 * 137.508) % 360.0;
            let error = import_error_deg(&about(axis, degrees), Some(3));
            assert!(error < 0.1, "{axis:?} by {degrees}: off by {error} deg");
        }
    }

    /// JSON cannot hold a NaN, so this one goes to the conversion itself.
    #[test]
    fn rejects_a_nan() {
        for (row, column) in [(0, 0), (0, 3), (3, 3)] {
            let mut sensor2camera = [[0.0; 4]; 4];
            (0..4).for_each(|i| sensor2camera[i][i] = 1.0);
            sensor2camera[row][column] = f64::NAN;
            let entry = WireExtrinsicEntry { sensor2camera };
            assert!(convert_pose(1, &entry).is_err());
        }
    }

    #[test]
    fn rejects_a_matrix_that_is_not_a_rigid_transform() {
        let turn = about([1.0, 2.0, 3.0], 40.0);
        let diagonal = |x, y, z| Matrix3::from_diagonal(&Vector3::new(x, y, z));
        let mut shear = Matrix3::identity();
        shear[(0, 1)] = 0.01;
        let mut bottom_row = homogeneous(&turn);
        bottom_row[(3, 0)] = 0.1;
        let mut overflow = homogeneous(&turn);
        overflow[(0, 3)] = 1e39;
        let cases = [
            ("point reflection", homogeneous(&-Matrix3::identity())),
            ("zero", Matrix4::zeros()),
            ("reflected", homogeneous(&diagonal(1.0, 1.0, -1.0))),
            ("scaled", homogeneous(&(turn * 2.0))),
            ("slightly scaled", homogeneous(&(turn * 1.01))),
            ("sheared", homogeneous(&shear)),
            ("bottom row", bottom_row),
            ("translation", overflow),
        ];
        for (name, matrix) in cases {
            // On a thread of its own, so that an importer that never returns fails here.
            let (send, receive) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let result = import_table_calibration(&document(&matrix, None));
                let _ = send.send(result.map(|_| ()));
            });
            let result = receive
                .recv_timeout(std::time::Duration::from_secs(10))
                .unwrap_or_else(|_| panic!("{name}: the import did not return"));
            match result {
                Err(Error::InvalidConfig(message)) => {
                    assert!(message.contains("camera1:"), "{name}: {message}");
                }
                other => panic!("{name}: {other:?}"),
            }
        }
    }

    #[test]
    fn refuses_a_matrix_that_is_not_a_camera_matrix_and_names_the_camera() {
        let good = "[[800,0,320],[0,800,240],[0,0,1]]";
        let lens = "\"distortion\":[0,0,0,0,0]";
        let import = |matrix: &str, distortion: &str| {
            let text = String::from_utf8(document(&Matrix4::identity(), None)).unwrap();
            // The last camera's own lens.
            let at = text.rfind(&format!("{lens},\"matrix\":{good}")).unwrap();
            let (head, tail) = text.split_at(at);
            let tail = tail.replacen(good, matrix, 1).replacen(lens, distortion, 1);
            import_table_calibration(format!("{head}{tail}").as_bytes())
        };
        assert!(import(good, lens).is_ok());
        // Skew, and a zero written with rounding noise.
        assert!(import("[[800,2,320],[1e-14,790,240],[0,-1e-17,1]]", lens).is_ok());
        let cases = [
            ("zero", "[[0,0,0],[0,0,0],[0,0,0]]", lens),
            ("transposed", "[[800,0,0],[0,800,0],[320,240,1]]", lens),
            ("identity scale", "[[800,0,320],[0,800,240],[0,0,2]]", lens),
            ("fx = 0", "[[0,0,320],[0,800,240],[0,0,1]]", lens),
            ("fy = 0", "[[800,0,320],[0,0,240],[0,0,1]]", lens),
            ("shear below", "[[800,0,320],[5,800,240],[0,0,1]]", lens),
            ("fx too large", "[[1e40,0,320],[0,800,240],[0,0,1]]", lens),
            ("k1 too large", good, "\"distortion\":[1e40,0,0,0,0]"),
        ];
        for (name, matrix, distortion) in cases {
            match import(matrix, distortion) {
                Err(Error::InvalidConfig(message)) => {
                    assert!(message.contains("camera1:"), "{name}: {message}");
                }
                other => panic!("{name}: {other:?}"),
            }
        }
    }

    /// A camera missing from one of the two sets is reported before what is wrong with
    /// another camera.
    #[test]
    fn refuses_mismatched_camera_sets_before_it_reads_a_camera() {
        for (from, to) in [("intrinsic", "extrinsic"), ("extrinsic", "intrinsic")] {
            let mut doc: serde_json::Value = serde_json::from_slice(FIXTURE).unwrap();
            doc["intrinsic"]["camera0"]["matrix"][0][0] = 0.0.into();
            let moved = doc[from]
                .as_object_mut()
                .unwrap()
                .remove("camera1")
                .unwrap();
            doc[from]["camera2"] = moved;
            assert!(doc[to].get("camera2").is_none());
            match import_table_calibration(&serde_json::to_vec(&doc).unwrap()) {
                Err(Error::InvalidConfig(m)) => assert!(m.contains("camera sets"), "{m}"),
                other => panic!("{other:?}"),
            }
        }
    }
}
