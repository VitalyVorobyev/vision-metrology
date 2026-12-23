//! Which grid a mosaic gets when the image borders say nothing about it, as in the browser
//! server (`lab/backend/tests/test_mosaic.py`).

use std::io::Cursor;

use serde_json::{Value, json};
use vm_lab_desktop::commands;
use vm_lab_desktop::commands::mosaic::MosaicResponse;
use vm_lab_desktop::state::AppState;

/// A mosaic of two flat 320×240 images under two cameras 160 mm apart, `z` mm from the plane.
fn mosaic(f: f64, k1: f64, z: f64, grid: Value) -> Result<MosaicResponse, String> {
    let dir = tempfile::tempdir().expect("tempdir");
    let state = AppState::new(dir.path().to_path_buf()).expect("state");
    let intrinsic = json!({
        "matrix": [[f, 0.0, 160.0], [0.0, f, 120.0], [0.0, 0.0, 1.0]],
        "distortion": [k1, 0.0, 0.0, 0.0, 0.0],
    });
    let extrinsic = |x: f64| {
        json!({"sensor2camera": [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, 0.0],
                                 [0.0, 0.0, 1.0, z], [0.0, 0.0, 0.0, 1.0]]})
    };
    let doc = json!({
        "intrinsic": {"camera0": intrinsic, "camera1": intrinsic},
        "extrinsic": {"camera0": extrinsic(80.0), "camera1": extrinsic(-80.0)},
    });
    let calibration = commands::calibration::calibration_upload(
        &state,
        "calibration.json".into(),
        serde_json::to_vec(&doc).expect("JSON"),
    )
    .expect("calibration")
    .id;
    let mut png = Vec::new();
    image::GrayImage::from_pixel(320, 240, image::Luma([160]))
        .write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png)
        .expect("png");
    let image = commands::images::images_upload(&state, "raw.png".into(), &png)
        .expect("image")
        .id;
    let request = serde_json::from_value(json!({
        "calibration_id": calibration,
        "cameras": [{"camera_index": 0, "image_id": image}, {"camera_index": 1, "image_id": image}],
        "grid": grid,
    }))
    .expect("request");
    commands::mosaic::mosaic(&state, request).map_err(|e| e.to_string())
}

fn grid() -> Value {
    json!({"origin_mm": [-60.0, -40.0], "mm_per_px": 1.0, "width": 120, "height": 80})
}

/// The lens model ends 98 px from the centre, inside every border of the image.
#[test]
fn a_lens_that_sees_no_image_border_gets_a_mosaic() {
    let explicit = mosaic(150.0, -0.35, 500.0, grid()).expect("an explicit grid");
    assert_eq!(explicit.union_coverage_fraction, 1.0);
    assert_eq!(explicit.origin_mm, [-60.0, -40.0]);

    let fitted = mosaic(150.0, -0.35, 500.0, json!({})).expect("a fitted grid");
    // Each view is a disc of 488 mm radius, and the discs are 160 mm apart.
    let span = fitted.width as f32 * fitted.mm_per_px;
    assert!((850.0..1180.0).contains(&span), "{span} mm");
    assert!(fitted.union_coverage_fraction > 0.6);
}

#[test]
fn a_plane_that_no_camera_sees_needs_an_explicit_grid() {
    let mut partial = grid();
    partial.as_object_mut().expect("grid").remove("height");
    for grid in [json!({}), partial] {
        let error = mosaic(450.0, 0.0, -500.0, grid).expect_err("nothing to fit");
        assert!(error.contains("pass a full grid"), "{error}");
    }
    let explicit = mosaic(450.0, 0.0, -500.0, grid()).expect("an explicit grid");
    assert_eq!(explicit.union_coverage_fraction, 0.0);
}
