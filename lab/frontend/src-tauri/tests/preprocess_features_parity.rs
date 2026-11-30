//! Parity tests for `commands::{preprocess, features, features_seg}` on synthetic
//! built-in samples (verifies native Rust command execution without GUI).

use vm_lab_desktop::commands;
use vm_lab_desktop::commands::features::{EdgesRequest, LaserRequest, LsdRequest};
use vm_lab_desktop::commands::features_seg::SegmentRequest;
use vm_lab_desktop::commands::preprocess::{PreprocessRequest, PreprocessSaveRequest};
use vm_lab_desktop::state::AppState;

fn default_preprocess(image_id: &str, op: &str) -> PreprocessRequest {
    PreprocessRequest {
        image_id: image_id.to_string(),
        op: op.to_string(),
        radius: 2,
        sigma: 1.2,
        order: 4,
        border: "clamp".to_string(),
        constant_value: 0,
        structuring_element: "square".to_string(),
        threshold: None,
    }
}

#[test]
fn preprocess_ops_and_save_work_end_to_end() {
    let dir = tempfile::tempdir().expect("tempdir");
    let state = AppState::new(dir.path().to_path_buf()).expect("state");
    let samples = commands::samples::load_samples(&state).expect("samples");
    let shapes_id = samples
        .iter()
        .find(|s| s.filename == "sample_shapes.png")
        .expect("sample_shapes")
        .id
        .clone();

    let mut last_id = String::new();
    for op in [
        "box_mean",
        "binomial",
        "gaussian",
        "median",
        "top_hat",
        "erode_binary",
        "chamfer_distance",
    ] {
        let resp = commands::preprocess::preprocess(&state, default_preprocess(&shapes_id, op))
            .unwrap_or_else(|e| panic!("preprocess {op}: {e}"));
        assert_eq!((resp.width, resp.height), (256, 256));
        let png = commands::preprocess::preprocess_image(&resp.result_id).expect("png");
        assert!(png.starts_with(b"\x89PNG"));
        last_id = resp.result_id;
    }

    let saved = commands::preprocess::preprocess_save(
        &state,
        &last_id,
        Some(PreprocessSaveRequest { filename: None }),
    )
    .expect("save preprocess");
    assert!(saved.filename.ends_with(".png"));
    assert_eq!(
        commands::images::images_list(&state).len(),
        samples.len() + 1
    );
}

#[test]
fn features_edges_lsd_segment_and_laser_work_end_to_end() {
    let dir = tempfile::tempdir().expect("tempdir");
    let state = AppState::new(dir.path().to_path_buf()).expect("state");
    let samples = commands::samples::load_samples(&state).expect("samples");
    let shapes_id = samples
        .iter()
        .find(|s| s.filename == "sample_shapes.png")
        .expect("sample_shapes")
        .id
        .clone();
    let laser_id = samples
        .iter()
        .find(|s| s.filename == "sample_laser_stripe.png")
        .expect("sample_laser_stripe")
        .id
        .clone();

    let edges = commands::features::features_edges(
        &state,
        EdgesRequest {
            image_id: shapes_id.clone(),
            smooth_kind: "binomial3".to_string(),
            low_thresh: None,
            high_thresh: None,
            subpix: "parabolic_along_normal".to_string(),
            build_contours: true,
            connectivity: 8,
            min_component_size: 8,
            segment_primitives: true,
            max_line_dev: 1.0,
            max_arc_dev: 1.0,
            min_segment_points: 8,
        },
    )
    .expect("edges");
    assert!(edges.edgel_count > 100);
    assert!(edges.contour_count >= 4);
    assert!(edges.line_count + edges.arc_count >= 4);
    assert!(!edges.overlay.is_empty());

    let lsd = commands::features::features_lsd(
        &state,
        LsdRequest {
            image_id: shapes_id.clone(),
            downscale_levels: 0,
            pre_smooth: "none".to_string(),
            ang_th: 22.5,
            density_th: 0.5,
            min_length: 15.0,
        },
    )
    .expect("lsd");
    assert!(lsd.segment_count >= 4);
    assert_eq!(lsd.overlay.len(), lsd.segment_count);

    let seg = commands::features_seg::features_segment(
        &state,
        SegmentRequest {
            image_id: shapes_id.clone(),
            mode: "otsu".to_string(),
            threshold: 128,
            invert: false,
            radius: 15,
            offset: 5.0,
            max_gap: 2.0,
            connectivity: 8,
            min_area: 50,
            morph_op: "none".to_string(),
            morph_radius: 1,
        },
    )
    .expect("segment");
    assert!(seg.blob_count >= 4);
    let mask_png = commands::features_seg::features_mask_image(&seg.result_id).expect("mask png");
    assert!(mask_png.starts_with(b"\x89PNG"));

    let rg = commands::features_seg::features_segment(
        &state,
        SegmentRequest {
            image_id: shapes_id,
            mode: "region_grow".to_string(),
            threshold: 128,
            invert: false,
            radius: 15,
            offset: 5.0,
            max_gap: 2.0,
            connectivity: 8,
            min_area: 50,
            morph_op: "none".to_string(),
            morph_radius: 1,
        },
    )
    .expect("region_grow");
    assert!(rg.blob_count >= 4);

    let laser = commands::features::features_laser(
        &state,
        LaserRequest {
            image_id: laser_id,
            axis: "cols".to_string(),
            sigma: 1.5,
            min_score: 5.0,
            min_width: 1.5,
            max_width: 25.0,
        },
    )
    .expect("laser");
    assert!(laser.sample_count > 150);
    assert!(laser.coverage > 0.6);
    assert!(laser.overlay.len() > 50);
}
