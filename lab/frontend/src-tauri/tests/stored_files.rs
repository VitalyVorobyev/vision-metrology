//! A restart and an upload never overwrite a stored file, and a calibration that cannot be
//! used stays listed. The browser side is `lab/backend/tests/test_stored_files.py`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use vm_lab_desktop::commands;
use vm_lab_desktop::commands::mosaic::MosaicRequest;
use vm_lab_desktop::state::AppState;
use vm_lab_desktop::types::{MeasureRequest, ModelCreateRequest};

fn fixture(name: &str) -> Vec<u8> {
    let path = format!(
        "{}/../../contract/fixtures/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read(&path).unwrap_or_else(|e| panic!("reading {path}: {e}"))
}

fn upload_image(state: &AppState, name: &str) -> String {
    commands::images::images_upload(state, name.into(), &fixture(name))
        .expect("upload image")
        .id
}

fn upload_calibration(state: &AppState, bytes: Vec<u8>) -> String {
    commands::calibration::calibration_upload(state, "rig.json".into(), bytes)
        .expect("upload calibration")
        .id
}

fn teach(state: &AppState, image_id: &str, min_contrast: f32) -> String {
    let request = ModelCreateRequest {
        image_id: image_id.into(),
        roi: [24.0, 24.0, 80.0, 80.0],
        min_contrast,
        max_levels: None,
        keep_contours: None,
        origin: None,
        reference_angle: 0.0,
    };
    commands::models::models_create(state, request)
        .expect("teach")
        .id
}

fn rig_with_a_bad_camera() -> Vec<u8> {
    let mut doc: Value = serde_json::from_slice(&fixture("calibration.json")).expect("JSON");
    *doc.pointer_mut("/intrinsic/camera0/matrix/0/0")
        .expect("fx") = json!(0.0);
    serde_json::to_vec(&doc).expect("serialize")
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Damage {
    Truncated,
    Unreadable,
    Missing,
}

/// Returns `false` where a file cannot be made unreadable.
fn set_readable(path: &Path, readable: bool) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = if readable { 0o644 } else { 0o000 };
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).expect("chmod");
        true
    }
    #[cfg(not(unix))]
    {
        let _ = (path, readable);
        false
    }
}

fn contents(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    std::fs::read_dir(dir)
        .expect("read_dir")
        .map(|entry| {
            let path = entry.expect("entry").path();
            let bytes = std::fs::read(&path).expect("read");
            (path, bytes)
        })
        .collect()
}

#[test]
fn a_restart_and_an_upload_overwrite_no_stored_file() {
    // (directory, id of the first record, data suffix, sidecar suffix)
    let kinds = [
        ("images", "img-1", ".png", ".json"),
        ("models", "model-1", ".bin", ".json"),
        ("calibrations", "cal-1", ".json", ".meta"),
    ];
    let damages = [Damage::Truncated, Damage::Unreadable, Damage::Missing];

    for (kind, first, data, sidecar) in kinds {
        for suffix in [data, sidecar] {
            for damage in damages {
                let case = format!("{kind}/{first}{suffix} {damage:?}");
                let tmp = tempfile::tempdir().expect("tempdir");
                let image;
                {
                    let state = AppState::new(tmp.path().to_path_buf()).expect("state");
                    image = upload_image(&state, "disc.png");
                    let id = match kind {
                        "images" => image.clone(),
                        "models" => teach(&state, &image, 0.15),
                        _ => upload_calibration(&state, fixture("calibration.json")),
                    };
                    assert_eq!(id, first);
                }

                let dir = tmp.path().join(kind);
                let target = dir.join(format!("{first}{suffix}"));
                if damage == Damage::Truncated {
                    let bytes = std::fs::read(&target).expect("read");
                    std::fs::write(&target, &bytes[..17]).expect("truncate");
                }
                let mut kept = contents(&dir);
                match damage {
                    Damage::Unreadable if !set_readable(&target, false) => continue,
                    Damage::Missing => {
                        std::fs::remove_file(&target).expect("remove");
                        kept.remove(&target);
                    }
                    _ => {}
                }

                let second = {
                    let state = AppState::rehydrated(tmp.path().to_path_buf()).expect("rehydrate");
                    match kind {
                        "images" => upload_image(&state, "frame_a.png"),
                        "models" => teach(&state, &image, 0.2),
                        _ => upload_calibration(&state, fixture("tilted_calibration.json")),
                    }
                };

                if damage == Damage::Unreadable {
                    set_readable(&target, true);
                }
                assert_ne!(second, first, "{case}");
                let now = contents(&dir);
                for (path, bytes) in &kept {
                    assert!(
                        now.get(path) == Some(bytes),
                        "{case}: {} changed",
                        path.display()
                    );
                }
            }
        }
    }
}

fn measure_request(image: &str, model: &str, calibration: &str, camera: usize) -> MeasureRequest {
    serde_json::from_value(json!({
        "image_id": image,
        "model_id": model,
        "min_score": 0.5,
        "calibration_id": calibration,
        "camera_index": camera,
        "plane": {"d": -100.0},
        "objects": [{"kind": "circle", "cx": 64.0, "cy": 64.0, "r": 24.0,
                     "n_calipers": 12, "caliper_half_len": 8.0, "caliper_half_width": 4.0}],
    }))
    .expect("measure request")
}

#[test]
fn a_rig_with_one_bad_camera_is_usable_through_the_others() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let (image, model, calibration);
    {
        let state = AppState::new(tmp.path().to_path_buf()).expect("state");
        image = upload_image(&state, "disc.png");
        model = teach(&state, &image, 0.15);
        calibration = upload_calibration(&state, rig_with_a_bad_camera());
    }
    let state = AppState::rehydrated(tmp.path().to_path_buf()).expect("rehydrate");

    let listed = commands::calibration::calibration_list(&state);
    assert_eq!(listed.len(), 1);
    assert_eq!(
        (listed[0].id.as_str(), listed[0].n_cameras),
        (&*calibration, 2)
    );

    let request = measure_request(&image, &model, &calibration, 1);
    let good = commands::measure::measure(&state, request).expect("the good camera");
    assert!(good.objects[0].circle_r_mm.is_some());

    let request = measure_request(&image, &model, &calibration, 0);
    let error = commands::measure::measure(&state, request).expect_err("the bad camera");
    assert!(
        error.to_string().contains("calibration camera 0"),
        "{error}"
    );

    let request: MosaicRequest = serde_json::from_value(json!({
        "calibration_id": calibration,
        "cameras": [{"camera_index": 0, "image_id": image},
                    {"camera_index": 1, "image_id": image}],
    }))
    .expect("mosaic request");
    let error = commands::mosaic::mosaic(&state, request).expect_err("the bad camera");
    assert!(
        error.to_string().contains("calibration camera 0"),
        "{error}"
    );
}

#[test]
fn a_rig_export_with_a_tilted_second_camera_is_usable_through_the_first() {
    let mut doc: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../../crates/vision-metrology/tests/fixtures/rig_extrinsics.json"
    ))
    .expect("fixture");
    doc["sensors"] = json!([{"tilt_x": 0.0, "tilt_y": 0.0}, {"tilt_x": 0.1, "tilt_y": 0.0}]);
    let tmp = tempfile::tempdir().expect("tempdir");
    let state = AppState::new(tmp.path().to_path_buf()).expect("state");
    let image = upload_image(&state, "disc.png");
    let model = teach(&state, &image, 0.15);
    let calibration = upload_calibration(&state, serde_json::to_vec(&doc).expect("json"));

    let request = measure_request(&image, &model, &calibration, 0);
    commands::measure::measure(&state, request).expect("the good camera");
    let request = measure_request(&image, &model, &calibration, 1);
    let error = commands::measure::measure(&state, request).expect_err("the tilted camera");
    assert!(
        error
            .to_string()
            .contains("calibration camera 1: has a tilted"),
        "{error}"
    );
}

#[test]
fn a_calibration_that_cannot_be_read_stays_listed_and_says_why_when_used() {
    for damage in [Damage::Truncated, Damage::Unreadable] {
        let tmp = tempfile::tempdir().expect("tempdir");
        let (image, model, calibration);
        {
            let state = AppState::new(tmp.path().to_path_buf()).expect("state");
            image = upload_image(&state, "disc.png");
            model = teach(&state, &image, 0.15);
            calibration = upload_calibration(&state, fixture("calibration.json"));
        }
        let path = tmp.path().join(format!("calibrations/{calibration}.json"));
        if damage == Damage::Truncated {
            let bytes = std::fs::read(&path).expect("read");
            std::fs::write(&path, &bytes[..17]).expect("truncate");
        } else if !set_readable(&path, false) {
            continue;
        }

        let state = AppState::rehydrated(tmp.path().to_path_buf()).expect("rehydrate");
        let listed = commands::calibration::calibration_list(&state);
        assert_eq!(listed.len(), 1, "{damage:?}");
        assert_eq!(listed[0].n_cameras, 2, "{damage:?}");
        let request = measure_request(&image, &model, &calibration, 0);
        let error = commands::measure::measure(&state, request).expect_err("unusable");
        assert!(
            error.to_string().starts_with("loading calibration")
                || error.to_string().contains("cannot be read"),
            "{damage:?}: {error}"
        );
        commands::calibration::calibration_delete(&state, &calibration).expect("delete");
        assert!(!path.exists());
    }
}

#[test]
fn a_model_stored_by_version_0_4_is_still_listed() {
    let (data, cache) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let open = || {
        AppState::with_cache_dir(data.path().to_path_buf(), cache.path().to_path_buf())
            .expect("state")
    };
    let state = open();
    let image = upload_image(&state, "disc.png");
    let model = teach(&state, &image, 0.15);
    let path = data.path().join(format!("models/{model}.json"));
    let mut old: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let fields = old.as_object_mut().unwrap();
    assert!(fields.remove("max_levels").is_some());
    fields.insert("num_levels".into(), json!(3));
    std::fs::write(&path, old.to_string()).unwrap();

    let state = open();
    state.rehydrate().expect("rehydrate");

    let listed = commands::models::models_list(&state);
    assert_eq!(listed.len(), 1);
    assert_eq!((&listed[0].id, listed[0].max_levels), (&model, Some(3)));
}

#[test]
fn a_stored_request_with_an_old_name_is_refused_by_name() {
    let mut circle = json!({"kind": "circle", "cx": 64.0, "cy": 64.0, "r": 24.0});
    circle["caliper_half_len"] = json!(8.0);
    circle["caliper_half_width"] = json!(4.0);
    let measure = |object: &Value| {
        serde_json::from_value::<MeasureRequest>(
            json!({"image_id": "img-1", "model_id": "model-1", "objects": [object]}),
        )
    };
    assert_eq!(
        measure(&circle).expect("today's names").objects[0].caliper_half_len,
        8.0
    );
    for (old, new) in [
        ("caliper_len", "`caliper_half_len`"),
        ("caliper_width", "`caliper_half_width`"),
    ] {
        let mut stored = circle.clone();
        stored[old] = json!(8.0);
        let message = measure(&stored).expect_err("an old name").to_string();
        assert!(message.contains(old) && message.contains(new), "{message}");
    }
    let teach = json!({"image_id": "img-1", "roi": [0.0, 0.0, 9.0, 9.0], "num_levels": 3});
    let message = serde_json::from_value::<ModelCreateRequest>(teach)
        .expect_err("an old name")
        .to_string();
    assert!(message.contains("`max_levels`"), "{message}");

    let find = serde_json::from_value(
        json!({"image_id": "img-1", "model_id": "model-1", "refinement": "interpolate"}),
    )
    .expect("a request");
    let message = commands::find::search_config(&find)
        .expect_err("an old name")
        .0;
    assert!(message.contains("single_fit"), "{message}");
}
