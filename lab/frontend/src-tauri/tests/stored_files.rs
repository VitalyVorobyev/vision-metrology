//! A restart and an upload never overwrite a stored file, and a calibration that cannot be
//! used stays listed. The browser side is `lab/backend/tests/test_stored_files.py`.

mod common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use common::{Lab, calibrate, read, teach, upload};
use serde_json::{Value, json};
use vm_lab_desktop::commands;
use vm_lab_desktop::state::AppState;
use vm_lab_desktop::types::{FindRequest, MeasureRequest, ModelCreateRequest};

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

/// `false` where a file cannot be made unreadable.
fn inflict(damage: Damage, path: &Path) -> bool {
    match damage {
        Damage::Truncated => {
            let bytes = std::fs::read(path).expect("read");
            std::fs::write(path, &bytes[..17]).expect("truncate");
        }
        Damage::Unreadable => return set_readable(path, false),
        Damage::Missing => std::fs::remove_file(path).expect("remove"),
    }
    true
}

#[test]
fn a_restart_and_an_upload_overwrite_no_stored_file() {
    // (directory, id of the first record, data suffix, sidecar suffix)
    for (kind, first, data, sidecar) in [
        ("images", "img-1", ".png", ".json"),
        ("models", "model-1", ".bin", ".json"),
        ("calibrations", "cal-1", ".json", ".meta"),
    ] {
        for suffix in [data, sidecar] {
            for damage in [Damage::Truncated, Damage::Unreadable, Damage::Missing] {
                let case = format!("{kind}/{first}{suffix} {damage:?}");
                let lab = Lab::new();
                let image = upload(&lab.state, "disc.png");
                let store = |state: &AppState, second: bool| match (kind, second) {
                    ("images", false) => image.clone(),
                    ("images", true) => upload(state, "frame_a.png"),
                    ("models", false) => teach(state, &image, json!({})),
                    ("models", true) => teach(state, &image, json!({"min_contrast": 0.2})),
                    (_, false) => calibrate(state, read("calibration.json")),
                    (_, true) => calibrate(state, read("tilted_calibration.json")),
                };
                assert_eq!(store(&lab.state, false), first);
                let dir = lab.dir.path().join(kind);
                let target = dir.join(format!("{first}{suffix}"));
                let mut kept = contents(&dir);
                if !inflict(damage, &target) {
                    continue;
                }
                match damage {
                    Damage::Truncated => kept.get_mut(&target).expect("kept").truncate(17),
                    Damage::Missing => drop(kept.remove(&target)),
                    Damage::Unreadable => {}
                }
                let second = store(&lab.restarted(), true);
                if damage == Damage::Unreadable {
                    set_readable(&target, true);
                }
                assert_ne!(second, first, "{case}");
                let now = contents(&dir);
                for (path, bytes) in &kept {
                    assert!(now.get(path) == Some(bytes), "{case}: {}", path.display());
                }
            }
        }
    }
}

/// The disc's radius in pixels, measured with a camera of the calibration.
fn measure(state: &AppState, ids: [&str; 3], camera: usize) -> Result<f32, String> {
    let request = json!({
        "image_id": ids[0], "model_id": ids[1], "calibration_id": ids[2], "camera_index": camera,
        "min_score": 0.5, "plane": {"d": -100.0},
        "objects": [{"kind": "circle", "cx": 64.0, "cy": 64.0, "r": 24.0}],
    });
    let request: MeasureRequest = serde_json::from_value(request).expect("measure request");
    let measured = commands::measure::measure(state, request).map_err(|e| e.to_string())?;
    Ok(measured.objects[0].circle_r.expect("a circle"))
}

#[test]
fn a_rig_with_one_bad_camera_is_usable_through_the_others() {
    let mut table: Value = serde_json::from_slice(&read("calibration.json")).expect("JSON");
    table["intrinsic"]["camera0"]["matrix"][0][0] = json!(0.0);
    let mut tilted: Value = serde_json::from_slice(include_bytes!(
        "../../../../crates/vision-metrology/tests/fixtures/rig_extrinsics.json"
    ))
    .expect("JSON");
    tilted["sensors"] = json!([{"tilt_x": 0.0, "tilt_y": 0.0}, {"tilt_x": 0.1, "tilt_y": 0.0}]);
    for (rig, good, bad, says) in [
        (table, 1, 0, "calibration camera 0"),
        (tilted, 0, 1, "calibration camera 1: has a tilted"),
    ] {
        let lab = Lab::new();
        let image = upload(&lab.state, "disc.png");
        let model = teach(&lab.state, &image, json!({}));
        let rig = calibrate(&lab.state, rig.to_string().into_bytes());
        let state = lab.restarted();
        let listed = commands::calibration::calibration_list(&state);
        assert_eq!((&listed[0].id, listed[0].n_cameras), (&rig, 2));

        let ids = [&*image, &*model, &*rig];
        let radius = measure(&state, ids, good).expect("the good camera");
        assert!((radius - 24.0).abs() < 0.1, "{radius}");
        let error = measure(&state, ids, bad).expect_err("the bad camera");
        assert!(error.contains(says), "{error}");
        let cameras = [0, 1].map(|i| json!({"camera_index": i, "image_id": image}));
        let request = json!({"calibration_id": rig, "cameras": cameras});
        let request = serde_json::from_value(request).expect("mosaic request");
        let error = commands::mosaic::mosaic(&state, request).expect_err("the bad camera");
        assert!(error.to_string().contains(says), "{error}");
    }
}

#[test]
fn a_calibration_that_cannot_be_read_stays_listed_and_says_why_when_used() {
    for damage in [Damage::Truncated, Damage::Unreadable] {
        let lab = Lab::new();
        let image = upload(&lab.state, "disc.png");
        let model = teach(&lab.state, &image, json!({}));
        let rig = calibrate(&lab.state, read("calibration.json"));
        let path = lab.dir.path().join(format!("calibrations/{rig}.json"));
        if !inflict(damage, &path) {
            continue;
        }
        let state = lab.restarted();
        let listed = commands::calibration::calibration_list(&state);
        assert_eq!((listed.len(), listed[0].n_cameras), (1, 2), "{damage:?}");
        let error = measure(&state, [&image, &model, &rig], 0).expect_err("unusable");
        assert!(
            error.starts_with("loading calibration") || error.contains("cannot be read"),
            "{damage:?}: {error}"
        );
        commands::calibration::calibration_delete(&state, &rig).expect("delete");
        assert!(!path.exists());
    }
}

#[test]
fn a_model_stored_by_version_0_4_is_still_listed() {
    let lab = Lab::new();
    let model = teach(&lab.state, &upload(&lab.state, "disc.png"), json!({}));
    let path = lab.dir.path().join(format!("models/{model}.json"));
    let mut old: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let fields = old.as_object_mut().unwrap();
    assert!(fields.remove("max_levels").is_some());
    fields.insert("num_levels".into(), json!(3));
    std::fs::write(&path, old.to_string()).unwrap();
    let listed = commands::models::models_list(&lab.restarted());
    assert_eq!(listed.len(), 1);
    assert_eq!((&listed[0].id, listed[0].max_levels), (&model, Some(3)));
}

/// A misspelled setting inside a request was once ignored, and the default used.
#[test]
fn an_old_or_unknown_name_is_refused_by_name() {
    fn read_as<T: serde::de::DeserializeOwned>(own: Value) -> Result<T, String> {
        let mut request = json!({"image_id": "img-1", "model_id": "model-1"});
        let own = own.as_object().expect("fields").clone();
        request.as_object_mut().expect("request").extend(own);
        serde_json::from_value(request).map_err(|e| e.to_string())
    }
    let measure = |own: Value, plane: Value| {
        let mut circle = json!({"kind": "circle", "cx": 64.0, "cy": 64.0, "r": 24.0});
        circle
            .as_object_mut()
            .unwrap()
            .extend(own.as_object().unwrap().clone());
        read_as::<MeasureRequest>(json!({"objects": [circle], "plane": plane})).map(|_| ())
    };
    let none = || json!({});
    measure(json!({"caliper_half_len": 8.0}), json!({"d": 1.0})).expect("today's names");
    let unknown = || json!({"offest": 1.0});
    let teach = json!({"roi": [0.0, 0.0, 9.0, 9.0], "num_levels": 3});
    let mut teach_request = teach;
    teach_request["image_id"] = json!("img-1");
    let teach = serde_json::from_value::<ModelCreateRequest>(teach_request);
    let find = read_as::<FindRequest>(json!({"refinement": "interpolate"})).expect("a request");
    for (result, says) in [
        (
            measure(json!({"caliper_len": 8.0}), none()),
            "`caliper_half_len`",
        ),
        (
            measure(json!({"caliper_width": 8.0}), none()),
            "`caliper_half_width`",
        ),
        (measure(json!({"measure": unknown()}), none()), "offest"),
        (measure(json!({"fit": unknown()}), none()), "offest"),
        (measure(none(), unknown()), "offest"),
        (
            read_as::<FindRequest>(json!({"tuning": unknown()})).map(|_| ()),
            "offest",
        ),
        (teach.map(|_| ()).map_err(|e| e.to_string()), "`max_levels`"),
        (
            commands::find::search_config(&find)
                .map(|_| ())
                .map_err(|e| e.0),
            "single_fit",
        ),
    ] {
        let error = result.expect_err(says);
        assert!(error.contains(says), "{error}");
    }
}
