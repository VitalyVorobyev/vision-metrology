//! Replays `lab/contract/fixtures/*.json` through the Tauri command layer (native Rust,
//! `commands::*` plain functions over `&AppState` — no GUI, see `lib.rs`'s module docs)
//! and asserts numeric agreement with the golden captured from the FastAPI backend.
//!
//! This is the desktop-path half of the contract anti-drift gate; the
//! browser-path half is `lab/backend/tests/test_contract_fixtures.py`. See
//! `lab/contract/README.md` for what "agreement" means here: field-by-field numeric
//! comparison, not a byte-identical JSON shape — the two backends' response *types*
//! differ in places (this crate's own `types.rs`, not `lab_backend`'s Pydantic models),
//! but the fields both report (pose, score, measured radius/rms, each caliper's verdict,
//! edge and residual, the measure overlay, mm values, displacement dx/dy/score) must agree
//! within float tolerance.

use std::path::PathBuf;

use serde_json::{Value, json};
use vm_lab_desktop::commands;
use vm_lab_desktop::state::AppState;
use vm_lab_desktop::types::{
    CropSpecIn, DisplacementRequest, FindRequest, MeasureObjectIn, MeasureRequest,
    MeasureShapeKind, ModelCreateRequest, PlaneIn, RectifyRequest,
};

const REL_TOL: f64 = 1e-2;
const ABS_TOL: f64 = 1e-2;
/// Millimetre values are compared much more tightly: on a small part an absolute 1e-2 is
/// larger than an rms, or than the error of a radius.
const MM_REL_TOL: f64 = 1e-3;
const MM_ABS_TOL: f64 = 1e-5;

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("contract")
        .join("fixtures")
}

fn golden(name: &str) -> Value {
    let path = fixtures_dir().join(format!("{name}.json"));
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
    serde_json::from_slice(&bytes).expect("valid JSON")
}

/// Asserts `actual` agrees with `expected` at every key path present in `expected` —
/// `actual` may carry extra fields `expected` does not (this crate's response types are
/// not required to be a structural subset of the Python backend's), floats compare
/// within tolerance, everything else must match exactly.
fn assert_agrees(actual: &Value, expected: &Value, path: &str) {
    match expected {
        Value::Object(map) => {
            let Value::Object(actual_map) = actual else {
                panic!("{path}: expected an object, got {actual:?}");
            };
            for (k, v) in map {
                let a = actual_map
                    .get(k)
                    .unwrap_or_else(|| panic!("{path}.{k}: missing in actual response"));
                assert_agrees(a, v, &format!("{path}.{k}"));
            }
        }
        Value::Array(items) => {
            let Value::Array(actual_items) = actual else {
                panic!("{path}: expected an array, got {actual:?}");
            };
            assert_eq!(actual_items.len(), items.len(), "{path}: length mismatch");
            for (i, (a, e)) in actual_items.iter().zip(items).enumerate() {
                assert_agrees(a, e, &format!("{path}[{i}]"));
            }
        }
        Value::Number(n) => {
            let e = n.as_f64().expect("finite number");
            let a = actual
                .as_f64()
                .unwrap_or_else(|| panic!("{path}: expected a number, got {actual:?}"));
            let (abs_tol, rel_tol) = if path.ends_with("_mm") {
                (MM_ABS_TOL, MM_REL_TOL)
            } else {
                (ABS_TOL, REL_TOL)
            };
            let ok = (a - e).abs() <= abs_tol || (a - e).abs() <= rel_tol * e.abs();
            assert!(
                ok,
                "{path}: {a} != {e} (tolerance {abs_tol} abs / {rel_tol} rel)"
            );
        }
        other => {
            assert_eq!(actual, other, "{path}");
        }
    }
}

/// A fixture request's ids are the `$PLACEHOLDER` tokens (see `lab/contract/README.md`)
/// — this run's own freshly-assigned ids are substituted in before the command call.
struct Ids {
    image: String,
    frame_a: String,
    frame_b: String,
    model: String,
    calibration: String,
}

fn setup(state: &AppState) -> Ids {
    let disc = std::fs::read(fixtures_dir().join("disc.png")).expect("disc.png");
    let frame_a_bytes = std::fs::read(fixtures_dir().join("frame_a.png")).expect("frame_a.png");
    let frame_b_bytes = std::fs::read(fixtures_dir().join("frame_b.png")).expect("frame_b.png");
    let cal_bytes =
        std::fs::read(fixtures_dir().join("calibration.json")).expect("calibration.json");

    let image = commands::images::images_upload(state, "disc.png".into(), &disc)
        .expect("upload disc")
        .id;
    let frame_a = commands::images::images_upload(state, "frame_a.png".into(), &frame_a_bytes)
        .expect("upload frame_a")
        .id;
    let frame_b = commands::images::images_upload(state, "frame_b.png".into(), &frame_b_bytes)
        .expect("upload frame_b")
        .id;
    let calibration =
        commands::calibration::calibration_upload(state, "calibration.json".into(), cal_bytes)
            .expect("upload calibration")
            .id;

    // teach (same roi/min_contrast the fixtures were generated with).
    let model = commands::models::models_create(
        state,
        ModelCreateRequest {
            image_id: image.clone(),
            roi: [24.0, 24.0, 80.0, 80.0],
            min_contrast: 0.15,
            max_levels: None,
            // The parity fixtures predate curated teaching, and must keep
            // describing the plain rectangle-ROI build: `None` here is "keep
            // everything the ROI holds", the behaviour they were generated
            // against.
            keep_contours: None,
            origin: None,
            reference_angle: 0.0,
        },
    )
    .expect("teach")
    .id;

    Ids {
        image,
        frame_a,
        frame_b,
        model,
        calibration,
    }
}

#[test]
fn teach_matches_the_golden() {
    let dir = tempfile::tempdir().expect("tempdir");
    let state = AppState::new(dir.path().to_path_buf()).expect("state");
    let ids = setup(&state);

    let out = commands::models::models_list(&state)
        .into_iter()
        .find(|m| m.id == ids.model)
        .expect("model exists");
    let actual = json!({
        "roi": out.roi,
        "min_contrast": out.min_contrast,
        "num_levels_built": out.num_levels_built,
        "origin": out.origin,
        "point_counts": out.point_counts,
    });
    let golden = golden("teach");
    let expected = &golden["response"];
    let expected_subset = json!({
        "roi": expected["roi"],
        "min_contrast": expected["min_contrast"],
        "num_levels_built": expected["num_levels_built"],
        "origin": expected["origin"],
        "point_counts": expected["point_counts"],
    });
    assert_agrees(&actual, &expected_subset, "teach");
}

#[test]
fn find_matches_the_golden() {
    let dir = tempfile::tempdir().expect("tempdir");
    let state = AppState::new(dir.path().to_path_buf()).expect("state");
    let ids = setup(&state);

    let fixture = golden("find");
    let mut request: FindRequest =
        serde_json::from_value(fixture["request"].clone()).expect("find request");
    request.image_id = ids.image.clone();
    request.model_id = ids.model.clone();
    assert_eq!(
        commands::find::search_config(&request)
            .expect("a valid search")
            .tuning
            .proposal_min_score,
        Some(0.45)
    );
    let resp = commands::find::find(&state, request).expect("find");
    let actual = serde_json::to_value(&resp).expect("serialize");
    assert_agrees(&actual, &fixture["response"], "find");
}

#[test]
fn measure_matches_the_golden() {
    let dir = tempfile::tempdir().expect("tempdir");
    let state = AppState::new(dir.path().to_path_buf()).expect("state");
    let ids = setup(&state);

    let objects = vec![MeasureObjectIn {
        kind: MeasureShapeKind::Circle,
        label: Some("outer edge".to_string()),
        cx: Some(64.0),
        cy: Some(64.0),
        r: Some(24.0),
        arc: None,
        ax: None,
        ay: None,
        bx: None,
        by: None,
        n_calipers: 12,
        caliper_half_len: 8.0,
        caliper_half_width: 4.0,
        measure: None,
        fit: None,
    }];

    let resp = commands::measure::measure(
        &state,
        MeasureRequest {
            image_id: ids.image.clone(),
            model_id: ids.model.clone(),
            fixture: None,
            min_score: 0.5,
            objects: objects.clone(),
            calibration_id: None,
            camera_index: 0,
            plane: PlaneIn::default(),
        },
    )
    .expect("measure");
    let actual = serde_json::to_value(&resp).expect("serialize");
    let expected = &golden("measure")["response"];
    // The two backends' calipers arrays are the full detail from each — compare the
    // structural/numeric fields the contract cares about rather than every raw profile
    // sample, whose exact values depend on caliper-order-sensitive floating point sums.
    assert_agrees(&actual["fixture"], &expected["fixture"], "measure.fixture");
    assert_eq!(actual["fixture_source"], expected["fixture_source"]);
    let (a_obj, e_obj) = (&actual["objects"][0], &expected["objects"][0]);
    for field in [
        "kind",
        "circle_cx",
        "circle_cy",
        "circle_r",
        "rms",
        "max_dev",
        "n_used",
    ] {
        assert_agrees(
            &a_obj[field],
            &e_obj[field],
            &format!("measure.objects[0].{field}"),
        );
    }
    assert_eq!(
        a_obj["calipers"].as_array().unwrap().len(),
        e_obj["calipers"].as_array().unwrap().len(),
        "measure: caliper count"
    );
    // The caliper list: each caliper's verdict, edge (position, polarity, amplitude),
    // residual against the fit, and where its profile's samples sit along it.
    let calipers = a_obj["calipers"].as_array().unwrap();
    for (i, (a, e)) in calipers
        .iter()
        .zip(e_obj["calipers"].as_array().unwrap())
        .enumerate()
    {
        for field in ["index", "status", "reason", "residual"] {
            assert_agrees(
                &a[field],
                &e[field],
                &format!("measure.calipers[{i}].{field}"),
            );
        }
        for field in ["start_px", "end_px", "edges"] {
            assert_agrees(
                &a["profile"][field],
                &e["profile"][field],
                &format!("measure.calipers[{i}].profile.{field}"),
            );
        }
    }
    // The overlay, primitive by primitive: the same boxes in the same places, linked to
    // their rows by the same ids. Only the fields the golden sets: FastAPI writes every
    // absent one as `null`, and this crate leaves them out.
    let overlay = a_obj["overlay"].as_array().unwrap();
    let golden_overlay = e_obj["overlay"].as_array().unwrap();
    assert_eq!(
        overlay.len(),
        golden_overlay.len(),
        "measure: overlay length"
    );
    for (i, (a, e)) in overlay.iter().zip(golden_overlay).enumerate() {
        for (k, v) in e.as_object().unwrap() {
            if !v.is_null() {
                assert_agrees(&a[k], v, &format!("measure.overlay[{i}].{k}"));
            }
        }
    }

    // -- measure with calibration/mm --------------------------------------------------
    let resp_mm = commands::measure::measure(
        &state,
        MeasureRequest {
            image_id: ids.image,
            model_id: ids.model,
            fixture: None,
            min_score: 0.5,
            objects,
            calibration_id: Some(ids.calibration),
            camera_index: 1,
            plane: PlaneIn {
                nx: 0.0,
                ny: 0.0,
                nz: 1.0,
                d: -100.0,
            },
        },
    )
    .expect("measure mm");
    let actual_mm = serde_json::to_value(&resp_mm).expect("serialize");
    let expected_mm = &golden("measure_mm")["response"];
    let (a_obj, e_obj) = (&actual_mm["objects"][0], &expected_mm["objects"][0]);
    for field in [
        "circle_cx_mm",
        "circle_cy_mm",
        "circle_r_mm",
        "rms_mm",
        "n_used_mm",
    ] {
        assert_agrees(
            &a_obj[field],
            &e_obj[field],
            &format!("measure_mm.objects[0].{field}"),
        );
    }
}

/// A circle of known size seen by a camera tilted 40 degrees: the millimetre values come
/// from a fit on the plane, and agree with the browser path's.
#[test]
fn measure_tilted_matches_the_golden_and_the_true_circle() {
    let dir = tempfile::tempdir().expect("tempdir");
    let state = AppState::new(dir.path().to_path_buf()).expect("state");
    let ids = setup(&state);
    let png = std::fs::read(fixtures_dir().join("tilted_circle.png")).expect("tilted_circle.png");
    let cal = std::fs::read(fixtures_dir().join("tilted_calibration.json"))
        .expect("tilted_calibration.json");

    let fixture = golden("measure_tilted");
    let mut request = fixture["request"].clone();
    request["image_id"] = json!(
        commands::images::images_upload(&state, "tilted_circle.png".into(), &png)
            .expect("upload tilted image")
            .id
    );
    request["model_id"] = json!(ids.model);
    request["calibration_id"] = json!(
        commands::calibration::calibration_upload(&state, "tilted_calibration.json".into(), cal)
            .expect("upload tilted calibration")
            .id
    );
    let request: MeasureRequest = serde_json::from_value(request).expect("measure request");
    let resp = commands::measure::measure(&state, request).expect("measure");
    let actual = serde_json::to_value(&resp).expect("serialize");
    let obj = &actual["objects"][0];
    let number = |field: &str| {
        obj[field]
            .as_f64()
            .unwrap_or_else(|| panic!("{field}: {obj}"))
    };

    // The true circle (`export_contract_fixtures.TILTED_CIRCLE_*`).
    let radius_error = (number("circle_r_mm") - 40.0).abs();
    let center_error = (number("circle_cx_mm") - 20.0).hypot(number("circle_cy_mm") - 10.0);
    assert!(radius_error < 0.05, "radius {radius_error} mm off");
    assert!(center_error < 0.05, "centre {center_error} mm off");

    let expected = &fixture["response"]["objects"][0];
    for field in [
        "kind",
        "circle_cx",
        "circle_cy",
        "circle_r",
        "rms",
        "n_used",
        "circle_cx_mm",
        "circle_cy_mm",
        "circle_r_mm",
        "rms_mm",
        "n_used_mm",
    ] {
        assert_agrees(&obj[field], &expected[field], field);
    }
}

/// Camera 0 of the table rig sits on the default plane, so every pixel meets it at the
/// camera centre. The measurement still comes back, in pixels only.
#[test]
fn a_plane_through_the_camera_centre_gives_no_millimetre_result() {
    let dir = tempfile::tempdir().expect("tempdir");
    let state = AppState::new(dir.path().to_path_buf()).expect("state");
    let ids = setup(&state);

    for loss in ["l2", "huber", "tukey"] {
        let request: MeasureRequest = serde_json::from_value(json!({
            "image_id": ids.image,
            "model_id": ids.model,
            "min_score": 0.5,
            "calibration_id": ids.calibration,
            "camera_index": 0,
            "objects": [
                {"kind": "circle", "cx": 64.0, "cy": 64.0, "r": 24.0,
                 "n_calipers": 12, "caliper_half_len": 8.0, "caliper_half_width": 4.0,
                 "fit": {"loss": loss}},
                {"kind": "line", "ax": 40.0, "ay": 52.0, "bx": 40.0, "by": 76.0,
                 "n_calipers": 12, "caliper_half_len": 8.0, "caliper_half_width": 4.0,
                 "fit": {"loss": loss}},
            ],
        }))
        .expect("measure request");
        let resp = commands::measure::measure(&state, request).expect("measure");
        let actual = serde_json::to_value(&resp).expect("serialize");
        let radius = actual["objects"][0]["circle_r"].as_f64().expect("a circle");
        assert!((radius - 24.0).abs() < 0.1, "{loss}: r = {radius}");
        for obj in actual["objects"].as_array().expect("objects") {
            for field in [
                "circle_cx_mm",
                "circle_cy_mm",
                "circle_r_mm",
                "rms_mm",
                "n_used_mm",
            ] {
                assert!(obj[field].is_null(), "{loss}: {field} = {}", obj[field]);
            }
        }
    }
}

#[test]
fn rectify_matches_the_golden() {
    let dir = tempfile::tempdir().expect("tempdir");
    let state = AppState::new(dir.path().to_path_buf()).expect("state");
    let ids = setup(&state);

    let resp = commands::rectify::rectify(
        &state,
        RectifyRequest {
            image_id: ids.image,
            model_id: ids.model,
            crop: CropSpecIn {
                rect: [24.0, 24.0, 80.0, 80.0],
                px_per_unit: 1.0,
                normalize_scale: true,
            },
            min_score: 0.5,
            max_matches: None,
            // The fixture is the plain rectify the contract describes: default
            // search everywhere else.
            angle_range: None,
            scale_range: None,
            refinement: None,
            min_contrast: None,
            tuning: None,
        },
    )
    .expect("rectify");

    let expected = golden("rectify");
    assert_eq!(
        resp.width,
        expected["response"]["width"].as_u64().unwrap() as usize
    );
    assert_eq!(
        resp.height,
        expected["response"]["height"].as_u64().unwrap() as usize
    );
    assert_eq!(resp.matches.len(), 1);
    let m = &resp.matches[0];
    let em = &expected["response"]["matches"][0];
    let actual = json!({"x": m.x, "y": m.y, "angle": m.angle, "scale": m.scale, "score": m.score, "validity": m.validity});
    let expected_fields = json!({"x": em["x"], "y": em["y"], "angle": em["angle"], "scale": em["scale"], "score": em["score"], "validity": em["validity"]});
    assert_agrees(&actual, &expected_fields, "rectify.matches[0]");
}

#[test]
fn displacement_matches_the_golden() {
    let dir = tempfile::tempdir().expect("tempdir");
    let state = AppState::new(dir.path().to_path_buf()).expect("state");
    let ids = setup(&state);

    let resp = commands::displacement::displacement(
        &state,
        DisplacementRequest {
            image_ids: vec![ids.frame_a, ids.frame_b],
            window: [20.0, 20.0, 70.0, 70.0],
            search_x: 10,
            search_y: 10,
            refine: "lucas_kanade".to_string(),
            lk_iters: 3,
            min_score: 0.5,
        },
    )
    .expect("displacement");
    let golden = golden("displacement");
    let expected = &golden["response"];
    assert_agrees(
        &json!({"cumulative_x": resp.cumulative_x, "cumulative_y": resp.cumulative_y}),
        &json!({"cumulative_x": expected["cumulative_x"], "cumulative_y": expected["cumulative_y"]}),
        "displacement.cumulative",
    );
    assert_eq!(
        resp.pairs.len(),
        expected["pairs"].as_array().unwrap().len()
    );
    let (p, ep) = (&resp.pairs[0], &expected["pairs"][0]);
    // `from_image_id`/`to_image_id` are this run's own ids, not comparable to the
    // golden's `$FRAME_A_ID`/`$FRAME_B_ID` placeholders — only the numeric fields agree.
    assert_agrees(
        &json!({"dx": p.dx, "dy": p.dy, "score": p.score}),
        &json!({"dx": ep["dx"], "dy": ep["dy"], "score": ep["score"]}),
        "displacement.pairs[0]",
    );
    assert_eq!(json!(p.status), ep["status"]);
}

#[test]
fn mosaic_samples_formats_and_delete_lifecycle_work_end_to_end() {
    use std::io::Cursor;
    use vm_lab_desktop::commands::mosaic::{MosaicCameraIn, MosaicGridIn, MosaicRequest};

    let dir = tempfile::tempdir().expect("tempdir");
    let state = AppState::new(dir.path().to_path_buf()).expect("state");
    let ids = setup(&state);

    // Format decoding: PNG, JPEG, BMP, WebP, TIFF, PGM.
    let img = image::GrayImage::from_raw(32, 32, vec![160u8; 32 * 32]).expect("img");
    for (ext, fmt) in [
        ("png", image::ImageFormat::Png),
        ("jpg", image::ImageFormat::Jpeg),
        ("bmp", image::ImageFormat::Bmp),
        ("webp", image::ImageFormat::WebP),
        ("tif", image::ImageFormat::Tiff),
        ("pgm", image::ImageFormat::Pnm),
    ] {
        let mut buf = Vec::new();
        img.write_to(&mut Cursor::new(&mut buf), fmt)
            .expect("encode");
        let uploaded = commands::images::images_upload(&state, format!("f.{ext}"), &buf)
            .unwrap_or_else(|e| panic!("upload {ext}: {e}"));
        assert_eq!((uploaded.width, uploaded.height), (32, 32));
        commands::images::images_delete(&state, &uploaded.id).expect("delete uploaded image");
    }

    // Idempotent synthetic sample suite.
    let s1 = commands::samples::load_samples(&state).expect("samples 1");
    assert_eq!(s1.len(), 8);
    let s2 = commands::samples::load_samples(&state).expect("samples 2");
    assert_eq!(
        s1.iter().map(|i| &i.id).collect::<Vec<_>>(),
        s2.iter().map(|i| &i.id).collect::<Vec<_>>()
    );

    // Native mosaic over calibrated cameras (same non-degenerate 2-camera rig as test_mosaic.py).
    let cal_json = json!({
        "intrinsic": {
            "camera0": { "matrix": [[450.0, 0.0, 160.0], [0.0, 450.0, 120.0], [0.0, 0.0, 1.0]], "distortion": [-0.06, 0.008, 0.0004, -0.0002, 0.0], "frame_cols": 320, "frame_rows": 240 },
            "camera1": { "matrix": [[450.0, 0.0, 160.0], [0.0, 450.0, 120.0], [0.0, 0.0, 1.0]], "distortion": [-0.06, 0.008, 0.0004, -0.0002, 0.0], "frame_cols": 320, "frame_rows": 240 }
        },
        "extrinsic": {
            "camera0": { "sensor2camera": [[1.0, 0.0, 0.0, 80.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 500.0], [0.0, 0.0, 0.0, 1.0]] },
            "camera1": { "sensor2camera": [[1.0, 0.0, 0.0, -80.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 500.0], [0.0, 0.0, 0.0, 1.0]] }
        }
    });
    let cal_mosaic = commands::calibration::calibration_upload(
        &state,
        "mosaic_cal.json".into(),
        serde_json::to_vec(&cal_json).expect("cal json"),
    )
    .expect("upload mosaic cal");
    let raw_img = image::GrayImage::from_raw(320, 240, vec![160u8; 320 * 240]).expect("raw");
    let mut raw_png = Vec::new();
    raw_img
        .write_to(&mut Cursor::new(&mut raw_png), image::ImageFormat::Png)
        .expect("raw png");
    let cam0_img =
        commands::images::images_upload(&state, "cam0.png".into(), &raw_png).expect("c0");
    let cam1_img =
        commands::images::images_upload(&state, "cam1.png".into(), &raw_png).expect("c1");

    let mosaic_resp = commands::mosaic::mosaic(
        &state,
        MosaicRequest {
            calibration_id: cal_mosaic.id.clone(),
            cameras: vec![
                MosaicCameraIn {
                    camera_index: 0,
                    image_id: cam0_img.id,
                },
                MosaicCameraIn {
                    camera_index: 1,
                    image_id: cam1_img.id,
                },
            ],
            grid: MosaicGridIn::default(),
        },
    )
    .expect("mosaic");
    assert_eq!(mosaic_resp.width, 800);
    assert!(mosaic_resp.union_coverage_fraction > 0.5);
    assert!(mosaic_resp.overlap_fraction > 0.0);
    let plain_png = commands::mosaic::mosaic_image(&mosaic_resp.id, false).expect("plain png");
    let feather_png = commands::mosaic::mosaic_image(&mosaic_resp.id, true).expect("feather png");
    let sid_png = commands::mosaic::mosaic_source_id(&mosaic_resp.id).expect("source_id png");
    assert!(!plain_png.is_empty() && !feather_png.is_empty() && !sid_png.is_empty());

    // Delete lifecycle for model and calibration.
    commands::models::models_delete(&state, &ids.model).expect("delete model");
    assert!(commands::models::models_delete(&state, &ids.model).is_err());
    commands::calibration::calibration_delete(&state, &cal_mosaic.id).expect("delete cal");
    assert!(commands::calibration::calibration_delete(&state, &cal_mosaic.id).is_err());
}

#[test]
fn match_limits_follow_the_lab_contract() {
    let dir = tempfile::tempdir().expect("tempdir");
    let state = AppState::new(dir.path().to_path_buf()).expect("state");
    let ids = setup(&state);
    let bytes = std::fs::read(fixtures_dir().join("multi_disc.png")).expect("multi_disc.png");
    let scene = commands::images::images_upload(&state, "multi_disc.png".into(), &bytes)
        .expect("upload multi_disc")
        .id;
    let fixture = golden("match_limits");
    let centers = fixture["centers"].as_array().expect("centers");
    let cases = fixture["cases"].as_array().expect("cases");
    for (operation, request) in fixture["requests"].as_object().expect("requests") {
        let request_json = request
            .to_string()
            .replace("$SCENE", &scene)
            .replace("$IMAGE_ID", &ids.image)
            .replace("$MODEL_ID", &ids.model);
        for case in cases {
            let context = format!("{operation}.{}", case["name"].as_str().expect("case name"));
            let count = case[if operation == "scale" {
                "scale_count"
            } else {
                "count"
            }]
            .as_u64();
            let mut request: Value = serde_json::from_str(&request_json).expect("request JSON");
            request
                .as_object_mut()
                .expect("request object")
                .extend(case["fields"].as_object().expect("limit fields").clone());

            // Deserialize the request exactly as Tauri does, including missing vs null.
            macro_rules! invoke {
                ($call:expr) => {
                    match serde_json::from_value(request) {
                        Ok(req) => serde_json::to_value($call(req).expect(&context))
                            .expect("response JSON"),
                        Err(err) if count.is_none() => {
                            assert!(err.to_string().contains("nonzero"), "{context}: {err}");
                            continue;
                        }
                        Err(err) => panic!("{context}: {err}"),
                    }
                };
            }
            let response = match operation.as_str() {
                "find" => invoke!(|req| commands::find::find(&state, req)),
                "batch" => invoke!(|req| commands::batch::batch_find(&state, &req, |_| {})),
                "rectify" => invoke!(|req| commands::rectify::rectify(&state, req)),
                "scale" => invoke!(|req| commands::scale_find::find_scale(&state, req)),
                _ => panic!("unknown operation: {operation}"),
            };

            let count = count.expect("invalid max_matches must be rejected") as usize;
            let matches = if operation == "batch" {
                let items = response["items"].as_array().expect("batch items");
                assert_eq!(items.len(), 2, "{context}");
                assert!(
                    items.iter().all(|item| item["error"].is_null()),
                    "{context}: {items:?}"
                );
                assert_match_centers(&items[1]["matches"], &centers[..1], 1, &context);
                &items[0]["matches"]
            } else {
                &response["matches"]
            };
            assert_match_centers(matches, centers, count, &context);
        }
    }
}

fn assert_match_centers(matches: &Value, centers: &[Value], count: usize, context: &str) {
    let matches = matches.as_array().expect("matches");
    assert_eq!(matches.len(), count, "{context}: {matches:?}");
    let mut seen = std::collections::HashSet::new();
    for m in matches {
        let x = m["x"].as_f64().expect("match x");
        let y = m["y"].as_f64().expect("match y");
        let index = centers
            .iter()
            .position(|c| {
                let cx = c[0].as_f64().expect("center x");
                let cy = c[1].as_f64().expect("center y");
                (x - cx).hypot(y - cy) < 1.0
            })
            .unwrap_or_else(|| panic!("{context}: spurious match at ({x}, {y})"));
        assert!(
            seen.insert(index),
            "{context}: duplicate match at ({x}, {y})"
        );
    }
}
