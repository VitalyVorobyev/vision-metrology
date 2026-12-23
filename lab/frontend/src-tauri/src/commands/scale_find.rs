//! `find_scale` — mirrors `lab/backend/src/vm_lab/routers/find.py::find_scale`.

use std::num::NonZeroUsize;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use vision_metrology::matching::ShapeSearchConfig;
use vision_metrology::scale::{
    BlobPolarity, LogPolarScaleConfig, MomentScaleConfig, ScaleHint, ScaleInvariantConfig,
    estimate_scale_logpolar, estimate_scale_moments, find_scale_invariant,
};
use vm_primitives::{Point2f, Rect2f};

use crate::commands::find::to_match_out;
use crate::error::{AppError, AppResult, not_found};
use crate::state::AppState;
use crate::types::MatchOut;

#[derive(Debug, Clone, Deserialize)]
pub struct ScaleFindRequest {
    pub image_id: String,
    pub model_id: String,
    #[serde(default = "default_method")]
    pub method: String,
    #[serde(default = "default_polarity")]
    pub polarity: String,
    #[serde(default)]
    pub roi: Option<[f32; 4]>,
    #[serde(default)]
    pub center: Option<[f32; 2]>,
    #[serde(default = "default_angle_margin_deg")]
    pub angle_margin_deg: Option<f32>,
    #[serde(default = "default_verify")]
    pub verify: bool,
    #[serde(default = "default_min_score")]
    pub min_score: f32,
    #[serde(default = "default_max_matches")]
    pub max_matches: Option<NonZeroUsize>,
}

fn default_method() -> String {
    "moments".to_string()
}
fn default_polarity() -> String {
    "bright_on_dark".to_string()
}
fn default_angle_margin_deg() -> Option<f32> {
    Some(45.0)
}
fn default_verify() -> bool {
    true
}
fn default_min_score() -> f32 {
    0.6
}
fn default_max_matches() -> Option<NonZeroUsize> {
    Some(NonZeroUsize::MIN)
}

#[derive(Debug, Clone, Serialize)]
pub struct ScaleFindResponse {
    pub elapsed_ms: f64,
    pub scale: f32,
    pub angle: Option<f32>,
    pub estimate_score: f32,
    pub matches: Vec<MatchOut>,
}

pub fn find_scale(state: &AppState, req: ScaleFindRequest) -> AppResult<ScaleFindResponse> {
    let model = {
        let models = state.models.lock().expect("models mutex poisoned");
        models
            .get(&req.model_id)
            .ok_or_else(|| not_found("model", &req.model_id))?
            .model
            .clone()
    };
    let image = state.decoded(&req.image_id)?;
    let (w, h) = (image.width() as f32, image.height() as f32);

    let polarity = match req.polarity.as_str() {
        "dark_on_bright" => BlobPolarity::DarkOnBright,
        _ => BlobPolarity::BrightOnDark,
    };
    let moments = MomentScaleConfig {
        polarity,
        ..MomentScaleConfig::default()
    };
    let angle_margin = req
        .angle_margin_deg
        .filter(|deg| *deg > 0.0)
        .map(f32::to_radians);
    let logpolar = LogPolarScaleConfig {
        angle_margin,
        ..LogPolarScaleConfig::default()
    };
    let search = ShapeSearchConfig {
        min_score: Some(req.min_score),
        max_matches: req.max_matches,
        ..ShapeSearchConfig::default()
    };
    let inv_cfg = ScaleInvariantConfig {
        moments,
        logpolar: logpolar.clone(),
        search,
    };

    let roi = req.roi.unwrap_or([0.0, 0.0, w, h]);
    let roi_rect = Rect2f {
        x: roi[0],
        y: roi[1],
        width: roi[2],
        height: roi[3],
    };
    let c = req.center.unwrap_or([w * 0.5, h * 0.5]);
    let center_pt = Point2f::new(c[0], c[1]);

    let t0 = Instant::now();
    let (est, hint) = if req.method == "logpolar" {
        let est = estimate_scale_logpolar(&model, &*image, center_pt, &logpolar)
            .map_err(|e| AppError(e.to_string()))?;
        (est, ScaleHint::Center(center_pt))
    } else {
        let est = estimate_scale_moments(&model, &*image, roi_rect, &moments)
            .map_err(|e| AppError(e.to_string()))?;
        (est, ScaleHint::Roi(roi_rect))
    };
    let est =
        est.ok_or_else(|| AppError("found nothing to estimate the scale from".to_string()))?;
    let matches = if req.verify {
        find_scale_invariant(&model, &*image, hint, &inv_cfg)
            .map_err(|e| AppError(e.to_string()))?
    } else {
        Vec::new()
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    Ok(ScaleFindResponse {
        elapsed_ms,
        scale: est.scale,
        angle: est.angle,
        estimate_score: est.score,
        matches: matches.iter().map(to_match_out).collect(),
    })
}
