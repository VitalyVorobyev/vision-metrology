//! `commands::{preprocess, features, features_seg, ribbon, scale_find, displacement}` over the
//! lab's samples, as `lab/backend/tests/test_features.py` has it for the browser server.

mod common;

use common::{Lab, teach};
use serde_json::{Value, json};
use vm_lab_desktop::commands::{
    ribbon, displacement, features, features_seg, images, preprocess, samples, scale_find,
};

/// A request as Tauri reads it, with the defaults of the fields it leaves out.
fn request<T: serde::de::DeserializeOwned>(value: Value) -> T {
    serde_json::from_value(value).expect("a request")
}

#[test]
fn filters_and_saving_a_result() {
    let lab = Lab::new();
    let shapes = lab.sample("sample_shapes.png");
    let mut last = String::new();
    for own in [
        json!({"op": "box_mean", "radius": 2}),
        json!({"op": "binomial", "order": 4}),
        json!({"op": "gaussian", "sigma": 1.2, "border": "reflect101"}),
        json!({"op": "median", "radius": 1}),
        json!({"op": "top_hat", "radius": 3}),
        json!({"op": "erode_binary", "radius": 1, "structuring_element": "disk"}),
        json!({"op": "chamfer_distance"}),
    ] {
        let mut own = own;
        own["image_id"] = json!(shapes);
        let result = preprocess::preprocess(&lab.state, request(own.clone()));
        let result = result.unwrap_or_else(|e| panic!("{own}: {e}"));
        assert_eq!((result.width, result.height), (256, 256));
        let png = preprocess::preprocess_image(&result.result_id).expect("png");
        assert!(png.starts_with(b"\x89PNG"), "{own}");
        last = result.result_id;
    }
    let saved = preprocess::preprocess_save(&lab.state, &last, None).expect("save");
    assert!(saved.filename.ends_with(".png"));
    // The samples are added once, however often they are loaded.
    assert_eq!(samples::load_samples(&lab.state).expect("samples").len(), 8);
    assert_eq!(images::images_list(&lab.state).len(), 9);
}

#[test]
fn features_of_the_samples() {
    let lab = Lab::new();
    let shapes = lab.sample("sample_shapes.png");
    let edges = |max_line_dev: f32| {
        let edges = json!({"image_id": shapes, "build_contours": true,
                           "segment_primitives": true, "max_line_dev": max_line_dev});
        features::features_edges(&lab.state, request(edges)).expect("edges")
    };
    let (edges, coarse) = (edges(1.0), edges(5.0));
    assert!(coarse.line_count > edges.line_count);
    assert!(edges.node_count > 0 && edges.junction_count == 0);
    assert!(edges.edgel_count > 100 && edges.contour_count >= 4);
    assert!(edges.line_count + edges.arc_count >= 4 && !edges.overlay.is_empty());

    let lsd = json!({"image_id": shapes, "downscale_levels": 0, "density_th": 0.5,
                     "min_length": 15.0});
    let lsd = features::features_lsd(&lab.state, request(lsd)).expect("lsd");
    assert!(lsd.segment_count >= 4);
    assert_eq!(lsd.overlay.len(), lsd.segment_count);

    for mode in ["otsu", "region_grow"] {
        let blobs = json!({"image_id": shapes, "mode": mode, "min_area": 50});
        let blobs = features_seg::features_segment(&lab.state, request(blobs)).expect(mode);
        assert!(blobs.blob_count >= 4, "{mode}");
        let png = features_seg::features_mask_image(&blobs.result_id).expect("mask");
        assert!(png.starts_with(b"\x89PNG"), "{mode}");
    }

    let laser = json!({"image_id": lab.sample("sample_laser_stripe.png"), "axis": "cols",
                       "sigma": 1.5, "min_score": 5.0});
    let laser = features::features_laser(&lab.state, request(laser)).expect("laser");
    assert!(laser.sample_count > 150 && laser.coverage > 0.6 && laser.overlay.len() > 50);

    let ribbon = json!({"image_id": lab.sample("sample_ribbon.png"), "polarity": "light",
                      "prior": [[16.0, 96.0], [240.0, 96.0]], "min_width": 6.0,
                      "max_width": 36.0, "spacing": 4.0, "max_offset": 28.0, "coupled": true});
    let ribbon = ribbon::features_ribbon(&lab.state, request(ribbon)).expect("ribbon");
    assert!(ribbon.station_count >= 50 && ribbon.n_used >= 35 && ribbon.support > 0.7);
    assert!(ribbon.path_evidence.expect("coupled") > 0.4 && ribbon.overlay.len() > 50);
    let width = ribbon.width_mean.expect("a width");
    assert!((width - 18.0).abs() < 2.0, "{width}");
}

#[test]
fn the_scale_of_a_part_and_a_displacement_behind_a_mask() {
    let lab = Lab::new();
    let roi = json!({"roi": [40.0, 40.0, 176.0, 176.0]});
    let model = teach(&lab.state, &lab.sample("sample_flange_ref.png"), roi);
    for own in [
        json!({"method": "moments", "polarity": "bright_on_dark",
               "roi": [24.0, 16.0, 208.0, 216.0]}),
        json!({"method": "logpolar", "center": [132.0, 124.0], "angle_margin_deg": 45.0}),
    ] {
        let mut find = own;
        find["image_id"] = json!(lab.sample("sample_flange_scaled.png"));
        find["model_id"] = json!(model);
        find["min_score"] = json!(0.5);
        let found = scale_find::find_scale(&lab.state, request(find.clone())).expect("a scale");
        assert!((found.scale - 1.25).abs() < 0.15, "{find}: {}", found.scale);
        let scale = found.matches.first().expect("a match").scale;
        assert!((scale - 1.25).abs() < 0.12, "{find}: {scale}");
    }

    let frames = ["sample_motion_a.png", "sample_motion_b.png"].map(|name| lab.sample(name));
    let masked = |exclude: Value| {
        let masked = json!({"image_ids": frames, "search_radius": 16, "min_support": 200,
                            "exclude_roi": exclude, "region_check": true});
        let masked = displacement::displacement_masked(&lab.state, request(masked));
        let mut pairs = masked.expect("masked").pairs;
        assert_eq!(pairs.len(), 1);
        pairs.remove(0)
    };
    let (whole, pair) = (masked(json!(null)), masked(json!([10.0, 10.0, 24.0, 24.0])));
    // The region is left out of both images, which have moved: that is more than its area.
    assert!(whole.support - pair.support > 24 * 24 * 6 / 5);
    assert_eq!(pair.status, "accepted");
    let (dx, dy) = (pair.dx.expect("dx"), pair.dy.expect("dy"));
    assert!(
        (dx - 4.5).abs() < 0.35 && (dy + 2.75).abs() < 0.35,
        "{dx} {dy}"
    );
}
