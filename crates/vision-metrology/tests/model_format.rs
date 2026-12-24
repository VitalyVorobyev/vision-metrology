//! Stored models written before a change still load after it.
//!
//! `fixtures/shape_model_v5.json` is a format-5 document written by the
//! `ShapeModel::to_bytes` of the release that introduced format 5, from an
//! L-shaped polyline model (`IgnoreLocal`, `reference_angle` 0.25, 3 levels,
//! 88 teach points). It is frozen: never regenerate it. A change to the
//! in-memory model must keep reading it, and must keep writing it back byte for
//! byte, or bump the format version (ADR-0005). The format-3 and format-4
//! documents are derived from it by removing the fields those versions lacked.

use vision_metrology::matching::{ContourOrientation, Polarity, ShapeModel, ShapeModelConfig};
use vision_metrology::surface::ReferenceModel;
use vision_metrology::{Error, Point2f, Polyline2f};

const V5: &[u8] = include_bytes!("fixtures/shape_model_v5.json");

#[test]
fn a_format_5_document_loads_and_writes_back_byte_for_byte() {
    let model = ShapeModel::from_bytes(V5).expect("a format-5 document loads");
    assert_eq!(model.num_levels(), 3);
    assert_eq!(model.teach_point_count(), 88);
    assert_eq!(model.polarity(), Polarity::IgnoreLocal);
    assert_eq!(model.reference_angle(), 0.25);
    assert!(model.point_count(0) > 0);

    let written = model.to_bytes().expect("serializes");
    assert!(
        written == V5,
        "the stored format changed: bump FORMAT_VERSION instead"
    );
}

/// Removes `fields` from the model object and stamps `version` on the envelope.
fn older(version: u32, fields: &[&str]) -> Vec<u8> {
    let mut doc: serde_json::Value = serde_json::from_slice(V5).expect("valid json");
    doc["format_version"] = serde_json::json!(version);
    let model = doc["model"].as_object_mut().expect("model is an object");
    for f in fields {
        assert!(model.remove(*f).is_some(), "{f} is in format 5");
    }
    serde_json::to_vec(&doc).expect("re-serializes")
}

#[test]
fn format_4_and_3_documents_still_load() {
    let v5 = ShapeModel::from_bytes(V5).expect("format 5 loads");

    // Format 4 predates `reference_angle`, which reads 0.0.
    let v4 = ShapeModel::from_bytes(&older(4, &["reference_angle"])).expect("format 4 loads");
    assert_eq!(v4.reference_angle(), 0.0);
    assert_eq!(v4.teach_point_count(), 88);

    // Format 3 also predates `teach_points`, so `resample_at` refuses.
    let v3 = ShapeModel::from_bytes(&older(3, &["reference_angle", "teach_points"]))
        .expect("format 3 loads");
    assert_eq!(v3.teach_point_count(), 0);
    assert!(v3.resample_at(1.2).is_err());

    for m in [&v4, &v3] {
        assert_eq!(m.num_levels(), v5.num_levels());
        for l in 0..v5.num_levels() {
            assert_eq!(m.point_count(l), v5.point_count(l));
            assert_eq!(m.model_geometry(l), v5.model_geometry(l));
        }
        assert_eq!(m.origin(), v5.origin());
        assert_eq!(m.polarity(), v5.polarity());
    }

    for bad in [2, 6] {
        assert!(
            ShapeModel::from_bytes(&older(bad, &[])).is_err(),
            "format {bad}"
        );
    }
}

/// A number beyond the range of `f32` would load as infinite, and could not be saved again.
#[test]
fn a_document_with_a_number_beyond_f32_is_refused() {
    let doc: serde_json::Value = serde_json::from_slice(V5).expect("valid json");
    let mut numbers = Vec::new();
    collect_floats("", &doc["model"], &mut numbers);
    assert!(numbers.len() > 500, "{} numbers", numbers.len());
    // Every field, at its first and last place in the document.
    let mut seen = std::collections::BTreeMap::<String, Vec<String>>::new();
    for path in numbers {
        let field = path
            .split('/')
            .filter(|s| s.parse::<usize>().is_err())
            .collect::<Vec<_>>()
            .join("/");
        seen.entry(field).or_default().push(path);
    }
    assert_eq!(seen.len(), 16, "{:?}", seen.keys());
    for paths in seen.values() {
        for path in [&paths[0], &paths[paths.len() - 1]] {
            for beyond in [1e39, -1e39] {
                let mut doc = doc.clone();
                *doc["model"].pointer_mut(path).expect("a number") = beyond.into();
                let bytes = serde_json::to_vec(&doc).expect("re-serializes");
                assert!(
                    matches!(ShapeModel::from_bytes(&bytes), Err(Error::InvalidConfig(_))),
                    "{path} = {beyond}"
                );
            }
        }
    }
}

fn collect_floats(path: &str, v: &serde_json::Value, out: &mut Vec<String>) {
    match v {
        serde_json::Value::Number(n) if n.is_f64() => out.push(path.to_owned()),
        serde_json::Value::Array(a) => {
            for (i, v) in a.iter().enumerate() {
                collect_floats(&format!("{path}/{i}"), v, out);
            }
        }
        serde_json::Value::Object(o) => {
            for (k, v) in o {
                collect_floats(&format!("{path}/{k}"), v, out);
            }
        }
        _ => {}
    }
}

/// A model without a limit on its angles or scales works in memory, and says that it cannot be
/// stored. It was written as a document that no version could read.
#[test]
fn a_model_with_an_open_range_is_not_saved() {
    let square: Vec<Point2f> = (0..=80)
        .map(|i| {
            let k = (i % 20) as f32 * 2.0;
            match i / 20 {
                0 => Point2f::new(k, 0.0),
                1 => Point2f::new(40.0, k),
                2 => Point2f::new(40.0 - k, 40.0),
                3 => Point2f::new(0.0, 40.0 - k),
                _ => Point2f::new(0.0, 0.0),
            }
        })
        .collect();
    let inf = f32::INFINITY;
    for (angle_range, scale_range, stored) in [
        ((-1.0, 1.0), (0.9, 1.1), true),
        ((-inf, inf), (1.0, 1.0), false),
        ((0.0, 1.0), (1.0, inf), false),
    ] {
        let model = ShapeModel::from_polylines(
            &[Polyline2f {
                points: square.clone(),
            }],
            ContourOrientation::Outward,
            &ShapeModelConfig {
                angle_range,
                scale_range,
                ..Default::default()
            },
        )
        .expect("the model builds");
        match model.to_bytes() {
            Ok(bytes) => {
                assert!(stored, "{angle_range:?} {scale_range:?}");
                assert_eq!(ShapeModel::from_bytes(&bytes).expect("loads"), model);
            }
            Err(e) => assert!(!stored && matches!(e, Error::InvalidConfig(_)), "{e}"),
        }
    }
}

/// The same promise for a reference model: `fixtures/reference_model_v1.bin` was learned from
/// five 4×3 images, each with one other pixel left out. Never regenerate it.
#[test]
fn a_format_1_reference_loads_and_writes_back_byte_for_byte() {
    const V1: &[u8] = include_bytes!("fixtures/reference_model_v1.bin");
    let model = ReferenceModel::from_bytes(V1).expect("a format-1 document loads");
    assert_eq!((model.width(), model.height(), model.images()), (4, 3, 5));
    assert_eq!(model.count().data(), [4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5]);
    assert!(
        model.to_bytes() == V1,
        "the stored format changed: bump the version instead"
    );
}
