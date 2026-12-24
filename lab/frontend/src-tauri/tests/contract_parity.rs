//! Replays `lab/contract/fixtures/*.json` through the Tauri command layer: the desktop's half
//! of the gate against drift. The browser's half is
//! `lab/backend/tests/test_contract_fixtures.py`; see `lab/contract/README.md`. The recipes
//! are in `recipes.rs`, the mosaic is in `mosaic.rs`.

mod common;

use common::{Lab, assert_agrees, calibrate, golden, read, teach, upload};
use serde_json::{Value, json};
use vm_lab_desktop::commands;
use vm_lab_desktop::state::AppState;

/// The command's response to a request, read as Tauri reads it. A request that cannot be
/// read is an error; a command that fails is a panic.
fn invoke(state: &AppState, operation: &str, request: Value) -> Result<Value, String> {
    macro_rules! call {
        ($command:expr) => {{
            let request = serde_json::from_value(request).map_err(|e| e.to_string())?;
            let response = $command(request).unwrap_or_else(|e| panic!("{operation}: {e}"));
            Ok(serde_json::to_value(response).expect("JSON"))
        }};
    }
    match operation {
        "teach" => call!(|r| commands::models::models_create(state, r)),
        "find" => call!(|r| commands::find::find(state, r)),
        "batch" => call!(|r| commands::batch::batch_find(state, &r, |_| {})),
        "rectify" => call!(|r| commands::rectify::rectify(state, r)),
        "scale" => call!(|r| commands::scale_find::find_scale(state, r)),
        "displacement" => call!(|r| commands::displacement::displacement(state, r)),
        "measure" | "measure_mm" | "measure_tilted" => {
            call!(|r| commands::measure::measure(state, r))
        }
        _ => panic!("unknown operation: {operation}"),
    }
}

#[test]
fn the_responses_match_the_goldens() {
    let mut lab = Lab::new();
    for (placeholder, name) in [
        ("$IMAGE_ID", "disc.png"),
        ("$FRAME_A_ID", "frame_a.png"),
        ("$FRAME_B_ID", "frame_b.png"),
        ("$TILTED_IMAGE_ID", "tilted_circle.png"),
    ] {
        lab.ids.push((placeholder, upload(&lab.state, name)));
    }
    for (placeholder, name) in [
        ("$CALIBRATION_ID", "calibration.json"),
        ("$TILTED_CALIBRATION_ID", "tilted_calibration.json"),
    ] {
        lab.ids
            .push((placeholder, calibrate(&lab.state, read(name))));
    }

    for name in [
        "teach",
        "find",
        "measure",
        "measure_mm",
        "measure_tilted",
        "rectify",
        "displacement",
    ] {
        let mut fixture = golden(name);
        let request = lab.here(&fixture["request"]);
        let actual = invoke(&lab.state, name, request.clone()).expect(name);
        match name {
            "teach" => {
                let id = actual["id"].as_str().expect("an id").to_string();
                lab.ids.push(("$MODEL_ID", id));
            }
            "find" => {
                let request = serde_json::from_value(request).expect("find request");
                let config = commands::find::search_config(&request).expect("a valid search");
                assert_eq!(config.tuning.proposal_min_score, Some(0.45));
            }
            "measure_tilted" => {
                // The true circle (`export_contract_fixtures.TILTED_CIRCLE_*`).
                let circle = &actual["objects"][0];
                for (field, mm) in [
                    ("circle_cx_mm", 20.0),
                    ("circle_cy_mm", 10.0),
                    ("circle_r_mm", 40.0),
                ] {
                    let value = circle[field].as_f64().expect(field);
                    assert!((value - mm).abs() < 0.05, "{field}: {value}");
                }
            }
            "rectify" => {
                // The desktop has no URL: the crop comes from a command of its own.
                fixture["response"]["matches"][0]["crop_url"] = Value::Null;
                let id = |name: &str| request[name].as_str().expect("an id").to_string();
                let png = commands::rectify::rectify_crop(&id("image_id"), &id("model_id"), 0);
                let grey = |png: &[u8]| image::load_from_memory(png).expect("PNG").into_luma8();
                let (crop, golden) = (grey(&png.expect("crop")), grey(&read("rectify_crop.png")));
                assert_eq!(crop.dimensions(), golden.dimensions());
                let apart = crop.iter().zip(golden.iter()).map(|(a, b)| a.abs_diff(*b));
                assert!(apart.max() <= Some(2));
            }
            _ => {}
        }
        assert_agrees(&actual, &lab.here(&fixture["response"]), name);
    }
}

/// Camera 0 of the table rig sits on the default plane, so every pixel meets it at the
/// camera centre. The measurement still comes back, in pixels only.
#[test]
fn a_plane_through_the_camera_centre_gives_no_millimetre_result() {
    let lab = Lab::new();
    let image = upload(&lab.state, "disc.png");
    let mut objects = Vec::new();
    for loss in ["l2", "huber", "tukey"] {
        let own = json!({"n_calipers": 12, "caliper_half_len": 8.0, "caliper_half_width": 4.0,
                         "fit": {"loss": loss}});
        for shape in [
            json!({"kind": "circle", "cx": 64.0, "cy": 64.0, "r": 24.0}),
            json!({"kind": "line", "ax": 40.0, "ay": 52.0, "bx": 40.0, "by": 76.0}),
        ] {
            let mut object = shape;
            let own = own.as_object().expect("settings").clone();
            object.as_object_mut().expect("object").extend(own);
            objects.push(object);
        }
    }
    let request = json!({"image_id": image, "model_id": teach(&lab.state, &image, json!({})),
                         "min_score": 0.5, "camera_index": 0, "objects": objects,
                         "calibration_id": calibrate(&lab.state, read("calibration.json"))});
    let response = invoke(&lab.state, "measure", request).expect("a request");
    for obj in response["objects"].as_array().expect("objects") {
        assert_ne!(obj["kind"], "error", "{obj}");
        if let Some(radius) = obj["circle_r"].as_f64() {
            assert!((radius - 24.0).abs() < 0.1, "r = {radius}");
        }
        for field in [
            "circle_cx_mm",
            "circle_cy_mm",
            "circle_r_mm",
            "rms_mm",
            "n_used_mm",
        ] {
            assert!(obj[field].is_null(), "{field} = {}", obj[field]);
        }
    }
}

#[test]
fn match_limits_follow_the_lab_contract() {
    let mut lab = Lab::new();
    let disc = upload(&lab.state, "disc.png");
    let model = teach(&lab.state, &disc, json!({}));
    let scene = upload(&lab.state, "multi_disc.png");
    lab.ids = vec![("$IMAGE_ID", disc), ("$MODEL_ID", model), ("$SCENE", scene)];
    let fixture = golden("match_limits");
    let centers = fixture["centers"].as_array().expect("centers");
    for (operation, request) in fixture["requests"].as_object().expect("requests") {
        for case in fixture["cases"].as_array().expect("cases") {
            let context = format!("{operation}.{}", case["name"].as_str().expect("case name"));
            let expected = if operation == "scale" {
                "scale_count"
            } else {
                "count"
            };
            let mut request = lab.here(request);
            let fields = case["fields"].as_object().expect("limit fields").clone();
            request.as_object_mut().expect("request").extend(fields);
            let response = invoke(&lab.state, operation, request);
            let Some(count) = case[expected].as_u64() else {
                let error = response.expect_err(&context);
                assert!(error.contains("nonzero"), "{context}: {error}");
                continue;
            };
            let response = response.expect(&context);
            let matches = if operation == "batch" {
                let items = response["items"].as_array().expect("batch items");
                assert!(
                    items.iter().all(|item| item["error"].is_null()),
                    "{context}"
                );
                assert_eq!(items.len(), 2, "{context}");
                assert_match_centers(&items[1]["matches"], &centers[..1], 1, &context);
                &items[0]["matches"]
            } else {
                &response["matches"]
            };
            assert_match_centers(matches, centers, count as usize, &context);
        }
    }
}

fn assert_match_centers(matches: &Value, centers: &[Value], count: usize, context: &str) {
    let matches = matches.as_array().expect("matches");
    assert_eq!(matches.len(), count, "{context}: {matches:?}");
    let mut seen = std::collections::HashSet::new();
    for m in matches {
        let at = |v: &Value| v.as_f64().expect("a coordinate");
        let near = |c: &Value| (at(&m["x"]) - at(&c[0])).hypot(at(&m["y"]) - at(&c[1])) < 1.0;
        let index = centers.iter().position(near);
        let index = index.unwrap_or_else(|| panic!("{context}: spurious match {m}"));
        assert!(seen.insert(index), "{context}: duplicate match {m}");
    }
}
