//! Planes and calibrations that cannot be measured with are refused, with the browser
//! server's messages (`lab/backend/tests/test_metric_inputs.py`).

use serde_json::{Value, json};
use vm_lab_desktop::commands;
use vm_lab_desktop::state::AppState;
use vm_lab_desktop::types::{MeasureRequest, ModelCreateRequest, PlaneIn};

fn fixture(name: &str) -> Vec<u8> {
    let path = format!(
        "{}/../../contract/fixtures/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read(&path).unwrap_or_else(|e| panic!("reading {path}: {e}"))
}

#[test]
fn a_plane_without_a_direction_or_an_offset_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let state = AppState::new(dir.path().to_path_buf()).expect("state");
    let image = commands::images::images_upload(&state, "disc.png".into(), &fixture("disc.png"))
        .expect("upload")
        .id;
    let calibration = commands::calibration::calibration_upload(
        &state,
        "calibration.json".into(),
        fixture("calibration.json"),
    )
    .expect("upload calibration")
    .id;
    let model = commands::models::models_create(
        &state,
        ModelCreateRequest {
            image_id: image.clone(),
            roi: [24.0, 24.0, 80.0, 80.0],
            min_contrast: 0.15,
            num_levels: None,
            keep_contours: None,
            origin: None,
            reference_angle: 0.0,
        },
    )
    .expect("teach")
    .id;
    let request: MeasureRequest = serde_json::from_value(json!({
        "image_id": image,
        "model_id": model,
        "min_score": 0.5,
        "calibration_id": calibration,
        "camera_index": 1,
        "objects": [{"kind": "circle", "cx": 64.0, "cy": 64.0, "r": 24.0,
                     "n_calipers": 12, "caliper_len": 8.0, "caliper_width": 4.0}],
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
        let error = commands::measure::measure(&state, request).expect_err("a bad plane");
        assert_eq!(
            error.to_string(),
            "plane needs a finite, non-zero normal and a finite offset"
        );
    }
}

#[test]
fn a_calibration_no_camera_can_be_built_from_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let state = AppState::new(dir.path().to_path_buf()).expect("state");
    let good: Value = serde_json::from_slice(&fixture("tilted_calibration.json")).expect("JSON");

    for (path, value) in [
        ("/cameras/0/k/fx", json!(0.0)),
        ("/cameras/0/k/fy", json!(0.0)),
        ("/cameras/0/k/cx", json!(1e39)),
        ("/cam_se3_rig/0/translation", json!([0.0, 0.0, 1e39])),
        ("/cam_se3_rig/0/rotation", json!([0.0, 0.0, 0.0, 0.0])),
    ] {
        let mut doc = good.clone();
        *doc.pointer_mut(path).expect("field") = value;
        let bytes = serde_json::to_vec(&doc).expect("serialize");
        let error = commands::calibration::calibration_upload(&state, "bad.json".into(), bytes)
            .expect_err(path);
        assert!(error.to_string().contains("calibration"), "{path}: {error}");
    }
    assert!(commands::calibration::calibration_list(&state).is_empty());
}

/// A calibration saved before uploads were checked is read again from disk.
#[test]
fn a_stored_calibration_no_camera_can_be_built_from_is_not_loaded() {
    let dir = tempfile::tempdir().expect("tempdir");
    let good: Value = serde_json::from_slice(&fixture("tilted_calibration.json")).expect("JSON");
    {
        let state = AppState::new(dir.path().to_path_buf()).expect("state");
        commands::calibration::calibration_upload(
            &state,
            "calibration.json".into(),
            fixture("tilted_calibration.json"),
        )
        .expect("upload");
    }
    let reloaded = || {
        let state = AppState::rehydrated(dir.path().to_path_buf()).expect("state");
        commands::calibration::calibration_list(&state).len()
    };
    assert_eq!(reloaded(), 1);

    let mut bad = good;
    *bad.pointer_mut("/cameras/0/k/fx").expect("field") = json!(0.0);
    let bytes = serde_json::to_vec(&bad).expect("serialize");
    std::fs::write(dir.path().join("calibrations/cal-1.json"), bytes).expect("overwrite");
    assert_eq!(reloaded(), 0);
}
