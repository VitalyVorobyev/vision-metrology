//! `displacement` — mirrors `lab/backend/src/vm_lab/routers/displacement.py`.

use std::num::NonZeroUsize;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use vision_metrology::corr::{
    DisplacementConfig, DisplacementStatus, Refine, RegionCheck, TranslationConfig,
    TranslationEstimator, displacement as native_displacement,
};
use vm_primitives::{Image, Rect2f};

use crate::error::{AppError, AppResult, not_found};
use crate::state::AppState;
use crate::types::{DisplacementPairOut, DisplacementRequest, DisplacementResponse};

fn refine_from(req: &DisplacementRequest) -> Refine {
    if req.refine == "none" {
        Refine::None
    } else {
        Refine::LucasKanade {
            iters: req.lk_iters,
        }
    }
}

pub fn displacement(state: &AppState, req: DisplacementRequest) -> AppResult<DisplacementResponse> {
    {
        let images = state.images.lock().expect("images mutex poisoned");
        for id in &req.image_ids {
            if !images.contains_key(id) {
                return Err(not_found("image", id));
            }
        }
        // Released before `decoded` below, which takes this lock itself.
    }

    let cfg = DisplacementConfig {
        window: Rect2f {
            x: req.window[0],
            y: req.window[1],
            width: req.window[2],
            height: req.window[3],
        },
        search: (req.search_x, req.search_y),
        refine: refine_from(&req),
        min_score: Some(req.min_score),
    };

    let mut pairs = Vec::with_capacity(req.image_ids.len().saturating_sub(1));
    let mut cumulative_x = vec![0.0f32];
    let mut cumulative_y = vec![0.0f32];
    for w in req.image_ids.windows(2) {
        let (prev_id, curr_id) = (&w[0], &w[1]);
        let prev = state.decoded(prev_id)?;
        let curr = state.decoded(curr_id)?;
        let d = native_displacement(prev.as_view(), curr.as_view(), &cfg).map_err(|e| {
            crate::error::AppError(format!(
                "displacement failed between {prev_id} and {curr_id}: {e}"
            ))
        })?;
        pairs.push(DisplacementPairOut {
            from_image_id: prev_id.clone(),
            to_image_id: curr_id.clone(),
            dx: d.shift.map(|s| s.x),
            dy: d.shift.map(|s| s.y),
            score: d.score,
            status: d.status.as_str().to_string(),
        });
        // The trajectory holds its last value over a pair whose window was not found.
        let step = match d.status {
            DisplacementStatus::Accepted | DisplacementStatus::ImageEdge => d.shift,
            _ => None,
        }
        .unwrap_or_default();
        cumulative_x.push(cumulative_x.last().unwrap() + step.x);
        cumulative_y.push(cumulative_y.last().unwrap() + step.y);
    }

    Ok(DisplacementResponse {
        pairs,
        cumulative_x,
        cumulative_y,
    })
}

#[derive(Debug, Clone, Deserialize)]
pub struct MaskedTranslationRequest {
    pub image_ids: Vec<String>,
    #[serde(default = "default_radius")]
    pub search_radius: usize,
    #[serde(default = "default_min_support")]
    pub min_support: usize,
    #[serde(default = "default_min_score")]
    pub min_score: f32,
    #[serde(default = "default_min_margin")]
    pub min_margin: f32,
    #[serde(default)]
    pub exclude_roi: Option<[f32; 4]>,
    #[serde(default = "default_region_check")]
    pub region_check: bool,
}

fn default_radius() -> usize {
    16
}
fn default_min_support() -> usize {
    200
}
fn default_min_score() -> f32 {
    0.5
}
fn default_min_margin() -> f32 {
    0.02
}
fn default_region_check() -> bool {
    true
}

#[derive(Debug, Clone, Serialize)]
pub struct MaskedTranslationPairOut {
    pub from_image_id: String,
    pub to_image_id: String,
    pub status: String,
    pub dx: Option<f32>,
    pub dy: Option<f32>,
    pub score: Option<f32>,
    pub margin: Option<f32>,
    pub support: usize,
    pub residual_rms: Option<f32>,
    pub region_chi2: Option<f32>,
    pub gain: Option<f32>,
    pub offset: Option<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MaskedTranslationResponse {
    pub elapsed_ms: f64,
    pub pairs: Vec<MaskedTranslationPairOut>,
    pub cumulative_x: Vec<f32>,
    pub cumulative_y: Vec<f32>,
}

fn exclusion_mask(w: usize, h: usize, roi: Option<[f32; 4]>) -> Option<Image<u8>> {
    let roi = roi?;
    let mut mask = Image::<u8>::new_fill(w, h, 255);
    let x0 = (roi[0].round() as isize).clamp(0, w as isize) as usize;
    let y0 = (roi[1].round() as isize).clamp(0, h as isize) as usize;
    let x1 = ((roi[0] + roi[2]).round() as isize).clamp(0, w as isize) as usize;
    let y1 = ((roi[1] + roi[3]).round() as isize).clamp(0, h as isize) as usize;
    {
        let mut view = mask.as_view_mut();
        for y in y0..y1 {
            view.row_mut(y)[x0..x1].fill(0);
        }
    }
    Some(mask)
}

pub fn displacement_masked(
    state: &AppState,
    req: MaskedTranslationRequest,
) -> AppResult<MaskedTranslationResponse> {
    if req.image_ids.len() < 2 {
        return Err(AppError("pick at least two frames".to_string()));
    }
    {
        let images = state.images.lock().expect("images mutex poisoned");
        for id in &req.image_ids {
            if !images.contains_key(id) {
                return Err(not_found("image", id));
            }
        }
    }

    let search_radius = NonZeroUsize::new(req.search_radius.clamp(1, 128))
        .ok_or_else(|| AppError("invalid search_radius".to_string()))?;
    let min_support = NonZeroUsize::new(req.min_support.max(16))
        .ok_or_else(|| AppError("invalid min_support".to_string()))?;
    let cfg = TranslationConfig {
        search_radius,
        min_support,
        min_score: Some(req.min_score),
        min_margin: req.min_margin,
        region_check: req.region_check.then(RegionCheck::default),
        ..TranslationConfig::default()
    };

    let mut estimator = TranslationEstimator::new();
    let mut pairs = Vec::with_capacity(req.image_ids.len().saturating_sub(1));
    let mut cumulative_x = vec![0.0_f32];
    let mut cumulative_y = vec![0.0_f32];

    let t0 = Instant::now();
    for w in req.image_ids.windows(2) {
        let (prev_id, curr_id) = (&w[0], &w[1]);
        let prev = state.decoded(prev_id)?;
        let curr = state.decoded(curr_id)?;
        let prev_mask = exclusion_mask(prev.width(), prev.height(), req.exclude_roi);
        let curr_mask = exclusion_mask(curr.width(), curr.height(), req.exclude_roi);
        let res = estimator
            .estimate(
                &*prev,
                &*curr,
                prev_mask.as_ref().map(|m| m.as_view()).as_ref(),
                curr_mask.as_ref().map(|m| m.as_view()).as_ref(),
                None,
                &cfg,
            )
            .map_err(|e| {
                AppError(format!(
                    "masked displacement failed between {prev_id} and {curr_id}: {e}"
                ))
            })?;
        let status = res.status.as_str().to_string();
        let dx = res.shift.map(|v| v.x);
        let dy = res.shift.map(|v| v.y);
        pairs.push(MaskedTranslationPairOut {
            from_image_id: prev_id.clone(),
            to_image_id: curr_id.clone(),
            status: status.clone(),
            dx,
            dy,
            score: res.score,
            margin: res.margin,
            support: res.support,
            residual_rms: res.residual_rms,
            region_chi2: res.region_chi2,
            gain: res.gain,
            offset: res.offset,
        });
        if status == "accepted"
            && let (Some(vx), Some(vy)) = (dx, dy)
        {
            cumulative_x.push(cumulative_x.last().unwrap() + vx);
            cumulative_y.push(cumulative_y.last().unwrap() + vy);
        } else {
            cumulative_x.push(*cumulative_x.last().unwrap());
            cumulative_y.push(*cumulative_y.last().unwrap());
        }
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    Ok(MaskedTranslationResponse {
        elapsed_ms,
        pairs,
        cumulative_x,
        cumulative_y,
    })
}
