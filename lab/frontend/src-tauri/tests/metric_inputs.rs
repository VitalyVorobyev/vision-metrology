//! Planes and calibrations that cannot be measured with are refused, with the browser
//! server's messages (`lab/backend/tests/test_library.py`, `test_measure.py`).

mod common;

use common::{Lab, calibrate, read, teach, upload};
use serde_json::{Value, json};
use vm_lab_desktop::commands;
use vm_lab_desktop::types::{MeasureRequest, PlaneIn};

#[test]
fn a_plane_without_a_direction_or_an_offset_is_refused() {
    let Lab { state, .. } = &Lab::new();
    let image = upload(state, "disc.png");
    let request: MeasureRequest = serde_json::from_value(json!({
        "image_id": image, "model_id": teach(state, &image, json!({})), "min_score": 0.5,
        "calibration_id": calibrate(state, read("calibration.json")), "camera_index": 1,
        "objects": [{"kind": "circle", "cx": 64.0, "cy": 64.0, "r": 24.0}],
    }))
    .expect("measure request");

    let plane = |nx, ny, nz, d| PlaneIn { nx, ny, nz, d };
    for bad in [
        plane(0.0, 0.0, 0.0, 0.0),
        plane(f32::NAN, 0.0, 1.0, 0.0),
        plane(0.0, 0.0, f32::INFINITY, 0.0),
        plane(0.0, 0.0, 1.0, f32::NAN),
        plane(0.0, 0.0, 1.0, f32::INFINITY),
    ] {
        let mut request = request.clone();
        request.plane = bad;
        let error = commands::measure::measure(state, request).expect_err("a bad plane");
        assert_eq!(
            error.to_string(),
            "plane needs a finite, non-zero normal and a finite offset"
        );
    }
}

/// Files that hold no usable camera, or not the same cameras in both of their parts.
#[test]
fn a_calibration_that_cannot_be_used_is_refused() {
    let lab = Lab::new();
    let edited = |name: &str, path: &str, value: Value| {
        let mut doc: Value = serde_json::from_slice(&read(name)).expect("JSON");
        *doc.pointer_mut(path).expect(path) = value;
        doc
    };
    let mut refused: Vec<(String, Vec<u8>)> = [
        ("/cameras/0/k/fx", json!(0.0)),
        ("/cameras/0/k/fy", json!(0.0)),
        ("/cameras/0/k/cx", json!(1e39)),
        ("/cam_se3_rig/0/translation", json!([0.0, 0.0, 1e39])),
        ("/cam_se3_rig/0/rotation", json!([0.0, 0.0, 0.0, 0.0])),
    ]
    .map(|(path, value)| {
        let doc = edited("tilted_calibration.json", path, value);
        (path.into(), doc.to_string().into_bytes())
    })
    .into();

    // A table of two cameras, the first unusable and one of them moved or removed.
    for (part, from, to) in [
        ("extrinsic", "camera1", Some("camera2")),
        ("intrinsic", "camera1", Some("camera2")),
        ("extrinsic", "camera0", Some("camera2")),
        ("intrinsic", "camera1", Some("left")),
        ("extrinsic", "camera1", None),
    ] {
        let mut doc = edited(
            "calibration.json",
            "/intrinsic/camera0/matrix/0/0",
            json!(0.0),
        );
        let cameras = doc[part].as_object_mut().expect("cameras");
        let camera = cameras.remove(from).expect("camera");
        if let Some(to) = to {
            cameras.insert(to.into(), camera);
        }
        refused.push((
            format!("{part} {from} {to:?}"),
            doc.to_string().into_bytes(),
        ));
    }
    for (path, value) in [
        ("/extrinsic", json!({})),
        ("/extrinsic", json!([])),
        ("/extrinsic/camera1", json!(null)),
    ] {
        let mut doc = edited(
            "calibration.json",
            "/intrinsic/camera0/matrix/0/0",
            json!(0.0),
        );
        *doc.pointer_mut(path).expect(path) = value;
        refused.push((doc[&path[1..10]].to_string(), doc.to_string().into_bytes()));
    }
    let deep = [vec![b'['; 100_000], vec![b']'; 100_000]].concat();
    for bytes in [b"[]", &b"\"kind\""[..], b"\xff\xfe\xfa", &deep] {
        refused.push((format!("{} bytes", bytes.len()), bytes.to_vec()));
    }

    for (name, bytes) in refused {
        let result = commands::calibration::calibration_upload(&lab.state, "bad".into(), bytes);
        assert!(!result.expect_err(&name).to_string().is_empty(), "{name}");
    }
    assert!(commands::calibration::calibration_list(&lab.state).is_empty());
}
