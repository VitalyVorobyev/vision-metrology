//! `features_ribbon` — mirrors `lab/backend/src/vm_lab/routers/features.py::features_ribbon`.

use std::num::NonZeroUsize;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use vision_metrology::Contrast;
use vision_metrology::curve::Curve;
use vision_metrology::measure::{
    RibbonCaliper, RibbonConfig, RibbonCoupling, RibbonPairing, RibbonPolarity, RibbonTracker,
    RibbonTuning,
};
use vm_primitives::Point2f;

use crate::error::{AppError, AppResult, not_found};
use crate::state::AppState;
use crate::types::OverlayPrimitiveOut;

#[derive(Debug, Clone, Deserialize)]
pub struct RibbonRequest {
    pub image_id: String,
    pub prior: Vec<[f32; 2]>,
    #[serde(default = "default_polarity")]
    pub polarity: String,
    #[serde(default = "default_min_width")]
    pub min_width: f32,
    #[serde(default = "default_max_width")]
    pub max_width: f32,
    #[serde(default = "default_spacing")]
    pub spacing: f32,
    #[serde(default = "default_max_offset")]
    pub max_offset: f32,
    #[serde(default = "default_half_width")]
    pub half_width: f32,
    #[serde(default = "default_threshold")]
    pub threshold: f32,
    #[serde(default = "default_coupled")]
    pub coupled: bool,
    #[serde(default = "default_passes")]
    pub passes: usize,
}

fn default_polarity() -> String {
    "light".to_string()
}
fn default_min_width() -> f32 {
    6.0
}
fn default_max_width() -> f32 {
    40.0
}
fn default_spacing() -> f32 {
    4.0
}
fn default_max_offset() -> f32 {
    24.0
}
fn default_half_width() -> f32 {
    2.0
}
fn default_threshold() -> f32 {
    12.0
}
fn default_coupled() -> bool {
    true
}
fn default_passes() -> usize {
    3
}

#[derive(Debug, Clone, Serialize)]
pub struct RibbonStationOut {
    pub x: f32,
    pub y: f32,
    pub width: Option<f32>,
    pub offset: Option<f32>,
    pub confidence: Option<f32>,
    pub reject: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RibbonResponse {
    pub elapsed_ms: f64,
    pub stop: String,
    pub station_count: usize,
    pub n_used: usize,
    pub support: f32,
    /// The first pass's, whose window is the prior's; `None` with per-station pairing.
    pub path_evidence: Option<f32>,
    pub longest_gap: f32,
    pub width_mean: Option<f32>,
    pub width_std: Option<f32>,
    pub width_min: Option<f32>,
    pub width_max: Option<f32>,
    pub center_rms: Option<f32>,
    pub center_max_dev: Option<f32>,
    pub stations: Vec<RibbonStationOut>,
    pub overlay: Vec<OverlayPrimitiveOut>,
}

pub fn features_ribbon(state: &AppState, req: RibbonRequest) -> AppResult<RibbonResponse> {
    if !state
        .images
        .lock()
        .expect("images mutex poisoned")
        .contains_key(&req.image_id)
    {
        return Err(not_found("image", &req.image_id));
    }
    if req.min_width >= req.max_width {
        return Err(AppError(
            "min_width must be smaller than max_width".to_string(),
        ));
    }
    let passes = NonZeroUsize::new(req.passes.clamp(1, 10))
        .ok_or_else(|| AppError("passes must be positive".to_string()))?;
    let image = state.decoded(&req.image_id)?;

    let polarity = match req.polarity.as_str() {
        "dark" => RibbonPolarity::Dark,
        _ => RibbonPolarity::Light,
    };
    let track = RibbonCaliper {
        max_offset: req.max_offset,
        half_width: req.half_width,
        threshold: Contrast::gray_levels(req.threshold),
        ..RibbonCaliper::default()
    };
    let measure = RibbonCaliper {
        max_offset: req.max_offset.min(10.0),
        half_width: req.half_width,
        threshold: Contrast::gray_levels(req.threshold),
        ..RibbonCaliper::default()
    };
    let tuning = RibbonTuning {
        passes,
        ..RibbonTuning::default()
    };
    let pairing = if req.coupled {
        RibbonPairing::Coupled(RibbonCoupling::default())
    } else {
        RibbonPairing::PerStation
    };
    let cfg = RibbonConfig {
        polarity,
        min_width: req.min_width,
        max_width: req.max_width,
        spacing: req.spacing,
        track,
        measure,
        tuning,
        pairing,
        ..RibbonConfig::default()
    };
    let prior: Vec<Point2f> = req
        .prior
        .iter()
        .map(|[x, y]| Point2f::new(*x, *y))
        .collect();

    let prior = Curve::open(prior).map_err(|e| AppError(e.to_string()))?;

    let t0 = Instant::now();
    let mut tracker = RibbonTracker::new(cfg).map_err(|e| AppError(e.to_string()))?;
    let tracked = tracker
        .track(&*image, &prior, None)
        .map_err(|e| AppError(e.to_string()))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut stations = Vec::with_capacity(tracked.samples.len().min(500));
    let mut overlay = Vec::with_capacity(tracked.samples.len() * 3 + req.prior.len());

    for seg in req.prior.windows(2) {
        overlay.push(OverlayPrimitiveOut {
            kind: "segment",
            tone: Some("muted"),
            dashed: Some(true),
            x1: Some(seg[0][0]),
            y1: Some(seg[0][1]),
            x2: Some(seg[1][0]),
            y2: Some(seg[1][1]),
            ..Default::default()
        });
    }

    for (idx, sample) in tracked.samples.iter().enumerate() {
        let (width, offset, confidence, reject) = match &sample.hit {
            Ok(hit) => (
                Some(hit.pair.width),
                Some(hit.offset),
                Some(hit.confidence),
                None,
            ),
            Err(r) => (None, None, None, Some(r.as_str().to_string())),
        };
        if idx < 500 {
            stations.push(RibbonStationOut {
                x: sample.point.x,
                y: sample.point.y,
                width,
                offset,
                confidence,
                reject: reject.clone(),
            });
        }
        if reject.is_some() {
            overlay.push(OverlayPrimitiveOut {
                kind: "point",
                tone: Some("defect"),
                x: Some(sample.point.x),
                y: Some(sample.point.y),
                ..Default::default()
            });
        }
    }

    for pair in tracked.samples.windows(2) {
        overlay.push(OverlayPrimitiveOut {
            kind: "segment",
            tone: Some("normal"),
            x1: Some(pair[0].point.x),
            y1: Some(pair[0].point.y),
            x2: Some(pair[1].point.x),
            y2: Some(pair[1].point.y),
            ..Default::default()
        });
        if let (Ok(h0), Ok(h1)) = (&pair[0].hit, &pair[1].hit) {
            overlay.push(OverlayPrimitiveOut {
                kind: "segment",
                tone: Some("signal"),
                x1: Some(h0.pair.first.p.x),
                y1: Some(h0.pair.first.p.y),
                x2: Some(h1.pair.first.p.x),
                y2: Some(h1.pair.first.p.y),
                ..Default::default()
            });
            overlay.push(OverlayPrimitiveOut {
                kind: "segment",
                tone: Some("warn"),
                x1: Some(h0.pair.second.p.x),
                y1: Some(h0.pair.second.p.y),
                x2: Some(h1.pair.second.p.x),
                y2: Some(h1.pair.second.p.y),
                ..Default::default()
            });
        }
    }

    let stats = tracked.summary.stats;
    Ok(RibbonResponse {
        elapsed_ms,
        stop: tracked.track.stop.as_str().to_string(),
        station_count: tracked.centerline.len(),
        n_used: stats.map_or(0, |s| s.n_used),
        support: tracked.summary.support,
        path_evidence: tracked
            .track
            .passes
            .first()
            .and_then(|p| p.path)
            .map(|p| p.evidence),
        longest_gap: tracked.summary.longest_gap,
        width_mean: stats.map(|s| s.width_mean),
        width_std: stats.map(|s| s.width_std),
        width_min: stats.map(|s| s.width_min),
        width_max: stats.map(|s| s.width_max),
        center_rms: stats.map(|s| s.center_rms),
        center_max_dev: stats.map(|s| s.center_max_dev),
        stations,
        overlay,
    })
}
