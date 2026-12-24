//! The committed fixtures of `lab/contract/fixtures`, and what agreement with them means.
//! Shared by the replays; each test binary uses only some of it.
#![allow(dead_code)]

use std::path::PathBuf;

use serde_json::Value;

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

pub fn golden(name: &str) -> Value {
    let path = fixtures_dir().join(format!("{name}.json"));
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
    serde_json::from_slice(&bytes).expect("valid JSON")
}

/// Asserts `actual` agrees with `expected` at every key path present in `expected` —
/// `actual` may carry extra fields `expected` does not (this crate's response types are
/// not required to be a structural subset of the Python backend's), floats compare
/// within tolerance, everything else must match exactly.
pub fn assert_agrees(actual: &Value, expected: &Value, path: &str) {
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
