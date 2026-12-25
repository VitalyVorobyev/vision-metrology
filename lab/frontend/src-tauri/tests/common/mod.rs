//! The committed fixtures of `lab/contract/fixtures`, and what agreement with them means.
//! Shared by the replays; each test binary uses only some of it.
#![allow(dead_code)]

use std::path::PathBuf;

use serde_json::{Value, json};
use vm_lab_desktop::commands::{calibration, images, models, samples};
use vm_lab_desktop::state::AppState;

const REL_TOL: f64 = 1e-2;
const ABS_TOL: f64 = 1e-2;
/// Millimetre values are compared much more tightly: on a small part an absolute 1e-2 is
/// larger than an rms, or than the error of a radius.
const MM_REL_TOL: f64 = 1e-3;
const MM_ABS_TOL: f64 = 1e-5;

pub fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("contract")
        .join("fixtures")
}

pub fn read(name: &str) -> Vec<u8> {
    let path = fixtures_dir().join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()))
}

pub fn golden(name: &str) -> Value {
    serde_json::from_slice(&read(&format!("{name}.json"))).expect("valid JSON")
}

/// An app over an empty data directory of its own.
pub struct Lab {
    pub state: AppState,
    pub dir: tempfile::TempDir,
    /// Placeholder of a fixture (see `lab/contract/README.md`) and the id here.
    pub ids: Vec<(&'static str, String)>,
}

impl Lab {
    pub fn new() -> Self {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = AppState::new(dir.path().to_path_buf()).expect("state");
        let ids = Vec::new();
        Self { state, dir, ids }
    }

    /// Another process, as after a restart.
    pub fn restarted(&self) -> AppState {
        AppState::rehydrated(self.dir.path().to_path_buf()).expect("rehydrate")
    }

    /// `value` with the ids of this lab for the placeholders.
    pub fn here(&self, value: &Value) -> Value {
        let mut text = value.to_string();
        for (placeholder, id) in &self.ids {
            text = text.replace(&format!("\"{placeholder}\""), &format!("\"{id}\""));
        }
        serde_json::from_str(&text).expect("JSON")
    }

    /// The ids of the lab's samples, by file name.
    pub fn sample(&self, name: &str) -> String {
        let all = samples::load_samples(&self.state).expect("samples");
        let found = all.into_iter().find(|s| s.filename == name);
        found.expect(name).id
    }
}

/// The id of an uploaded fixture.
pub fn upload(state: &AppState, name: &str) -> String {
    let image = images::images_upload(state, name.into(), &read(name));
    image.expect(name).id
}

pub fn calibrate(state: &AppState, bytes: Vec<u8>) -> String {
    let rig = calibration::calibration_upload(state, "rig.json".into(), bytes);
    rig.expect("calibration").id
}

/// The id of a model taught on the disc of the fixtures, or as `own` says.
pub fn teach(state: &AppState, image: &str, own: Value) -> String {
    let mut request =
        json!({"image_id": image, "roi": [24.0, 24.0, 80.0, 80.0], "min_contrast": 0.15});
    let own = own.as_object().expect("settings").clone();
    request.as_object_mut().expect("a request").extend(own);
    let request = serde_json::from_value(request).expect("teach request");
    models::models_create(state, request).expect("teach").id
}

/// Asserts `actual` agrees with `expected` at every key path present in `expected`:
/// `actual` may carry fields that `expected` does not, and may leave out a `null`. Floats
/// compare within tolerance, everything else must match exactly.
pub fn assert_agrees(actual: &Value, expected: &Value, path: &str) {
    match expected {
        Value::Object(map) => {
            for (k, v) in map {
                assert_agrees(&actual[k], v, &format!("{path}.{k}"));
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
            assert!(
                (a - e).abs() <= abs_tol.max(rel_tol * e.abs()),
                "{path}: {a} != {e} (tolerance {abs_tol} abs / {rel_tol} rel)"
            );
        }
        other => assert_eq!(actual, other, "{path}"),
    }
}
