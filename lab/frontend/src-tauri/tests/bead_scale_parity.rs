//! Native parity checks for BeadTracker, scale-invariant Find, and TranslationEstimator.

use std::sync::Arc;

use tempfile::tempdir;
use vm_lab_desktop::commands;
use vm_lab_desktop::state::AppState;
use vm_lab_desktop::types::{ModelCreateRequest, TeachPreviewRequest};

#[test]
fn bead_scale_and_masked_translation_work_end_to_end() {
    let dir = tempdir().expect("tempdir");
    let state = Arc::new(AppState::new(dir.path().to_path_buf()).expect("state"));

    let samples = commands::samples::load_samples(&state).expect("samples");
    assert_eq!(samples.len(), 8);
    let by_name = |name: &str| {
        samples
            .iter()
            .find(|s| s.filename == name)
            .expect(name)
            .id
            .clone()
    };

    // 1. BeadTracker on sample_bead_ribbon.png
    let bead = commands::bead::features_bead(
        &state,
        commands::bead::BeadRequest {
            image_id: by_name("sample_bead_ribbon.png"),
            prior: vec![[16.0, 96.0], [240.0, 96.0]],
            polarity: "light".into(),
            min_width: 6.0,
            max_width: 36.0,
            spacing: 4.0,
            max_offset: 28.0,
            half_width: 2.0,
            threshold: 12.0,
            coupled: true,
            passes: 3,
        },
    )
    .expect("bead");
    assert!(bead.station_count >= 50);
    assert!(bead.n_used >= 35);
    assert!(bead.support > 0.7);
    assert!(bead.path_evidence.expect("coupled") > 0.4);
    let wm = bead.width_mean.expect("width_mean");
    assert!((wm - 18.0).abs() < 2.0, "unexpected width_mean={wm}");
    assert!(bead.overlay.len() > 50);

    // 2. Teach flange_ref and find scaled flange via moments and logpolar
    let ref_id = by_name("sample_flange_ref.png");
    let preview = commands::teach::teach_preview(
        &state,
        TeachPreviewRequest {
            image_id: ref_id.clone(),
            roi: [40.0, 40.0, 176.0, 176.0],
            min_contrast: 0.12,
        },
    )
    .expect("preview");
    let keep_ids: Vec<usize> = preview.contours.iter().map(|c| c.id).collect();
    let model = commands::models::models_create(
        &state,
        ModelCreateRequest {
            image_id: ref_id,
            roi: [40.0, 40.0, 176.0, 176.0],
            min_contrast: 0.12,
            num_levels: None,
            keep_contours: Some(keep_ids),
            origin: None,
            reference_angle: 0.0,
        },
    )
    .expect("model");

    let scaled_id = by_name("sample_flange_scaled.png");
    let moments = commands::scale_find::find_scale(
        &state,
        commands::scale_find::ScaleFindRequest {
            image_id: scaled_id.clone(),
            model_id: model.id.clone(),
            method: "moments".into(),
            polarity: "bright_on_dark".into(),
            roi: Some([24.0, 16.0, 208.0, 216.0]),
            center: None,
            angle_margin_deg: Some(45.0),
            verify: true,
            min_score: 0.5,
            max_matches: Some(std::num::NonZeroUsize::MIN),
        },
    )
    .expect("moments");
    assert!(
        (moments.scale - 1.25).abs() < 0.15,
        "scale={}",
        moments.scale
    );
    assert!(!moments.matches.is_empty());
    assert!((moments.matches[0].scale - 1.25).abs() < 0.12);

    let logpolar = commands::scale_find::find_scale(
        &state,
        commands::scale_find::ScaleFindRequest {
            image_id: scaled_id,
            model_id: model.id,
            method: "logpolar".into(),
            polarity: "bright_on_dark".into(),
            roi: None,
            center: Some([132.0, 124.0]),
            angle_margin_deg: Some(45.0),
            verify: true,
            min_score: 0.5,
            max_matches: Some(std::num::NonZeroUsize::MIN),
        },
    )
    .expect("logpolar");
    assert!(
        (logpolar.scale - 1.25).abs() < 0.18,
        "scale={}",
        logpolar.scale
    );
    assert!(!logpolar.matches.is_empty());

    // 3. Masked TranslationEstimator on sample_motion_a / sample_motion_b
    let reg = commands::displacement::displacement_masked(
        &state,
        commands::displacement::MaskedTranslationRequest {
            image_ids: vec![
                by_name("sample_motion_a.png"),
                by_name("sample_motion_b.png"),
            ],
            search_radius: 16,
            min_support: 200,
            min_score: 0.5,
            min_margin: 0.02,
            exclude_roi: Some([10.0, 10.0, 24.0, 24.0]),
            region_check: true,
        },
    )
    .expect("masked translation");
    assert_eq!(reg.pairs.len(), 1);
    let pair = &reg.pairs[0];
    assert_eq!(pair.status, "accepted");
    let dx = pair.dx.expect("dx");
    let dy = pair.dy.expect("dy");
    assert!((dx - 4.5).abs() < 0.35, "dx={dx}");
    assert!((dy + 2.75).abs() < 0.35, "dy={dy}");
}
