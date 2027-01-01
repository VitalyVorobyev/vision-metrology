//! `features_edges`, `features_lsd`, `features_laser` — native Rust counterparts
//! of `lab/backend/src/vm_lab/routers/features.py`.

use std::f32::consts::TAU;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use vision_metrology::contour::{NodeKind, build_graph_from_edgels};
use vision_metrology::laser::{ColAccess, LaserExtractConfig, LaserExtractor, ScanAxis};
use vision_metrology::prelude::*;
use vm_primitives::edge::Subpix2D;

use crate::error::{AppError, AppResult};
use crate::state::AppState;
use crate::types::OverlayPrimitiveOut;

#[derive(Debug, Clone, Deserialize)]
pub struct EdgesRequest {
    pub image_id: String,
    #[serde(default = "default_smooth_kind")]
    pub smooth_kind: String,
    #[serde(default)]
    pub low_thresh: Option<f32>,
    #[serde(default)]
    pub high_thresh: Option<f32>,
    #[serde(default = "default_subpix")]
    pub subpix: String,
    #[serde(default = "default_true")]
    pub build_contours: bool,
    #[serde(default = "default_connectivity")]
    pub connectivity: u8,
    #[serde(default = "default_min_comp")]
    pub min_component_size: usize,
    #[serde(default = "default_true")]
    pub segment_primitives: bool,
    #[serde(default = "default_dev")]
    pub max_line_dev: f32,
    #[serde(default = "default_dev")]
    pub max_arc_dev: f32,
    #[serde(default = "default_min_seg_pts")]
    pub min_segment_points: usize,
}

fn default_smooth_kind() -> String {
    "binomial3".to_string()
}
fn default_subpix() -> String {
    "parabolic_along_normal".to_string()
}
fn default_true() -> bool {
    true
}
fn default_connectivity() -> u8 {
    8
}
fn default_min_comp() -> usize {
    8
}
fn default_dev() -> f32 {
    1.0
}
fn default_min_seg_pts() -> usize {
    8
}

#[derive(Debug, Clone, Serialize)]
pub struct FeatureContourOut {
    pub id: usize,
    pub point_count: usize,
    pub length: f32,
    pub closed: bool,
    pub mean_strength: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct FeaturePrimitiveOut {
    pub kind: &'static str,
    pub rms: f32,
    pub max_dev: f32,
    pub n_points: usize,
    pub length: f32,
    pub radius: Option<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct EdgesResponse {
    pub elapsed_ms: f64,
    pub edgel_count: usize,
    pub contour_count: usize,
    pub node_count: usize,
    pub junction_count: usize,
    pub line_count: usize,
    pub arc_count: usize,
    /// Stretches of a contour that no line and no arc describes.
    pub unexplained_count: usize,
    pub contours: Vec<FeatureContourOut>,
    pub primitives: Vec<FeaturePrimitiveOut>,
    pub overlay: Vec<OverlayPrimitiveOut>,
}

pub fn features_edges(state: &AppState, req: EdgesRequest) -> AppResult<EdgesResponse> {
    let img = state.decoded(&req.image_id)?;
    let smooth_kind = match req.smooth_kind.as_str() {
        "none" => SmoothKind::None,
        "binomial3" => SmoothKind::Binomial3,
        other => return Err(AppError(format!("invalid smooth_kind: {other}"))),
    };
    let subpix = match req.subpix.as_str() {
        "none" => Subpix2D::None,
        "parabolic_along_normal" => Subpix2D::ParabolicAlongNormal,
        other => return Err(AppError(format!("invalid subpix: {other}"))),
    };
    let hysteresis = match (req.low_thresh, req.high_thresh) {
        (Some(low), Some(high)) => Hysteresis::Manual { low, high },
        _ => Hysteresis::Auto,
    };
    let edge_cfg = Edge2DConfig {
        smooth_kind,
        hysteresis,
        subpix,
    };

    let t0 = Instant::now();
    let mut det = Edge2DDetector::new();
    let edgels = det.detect(img.as_ref(), &edge_cfg)?;

    let mut contours_out = Vec::new();
    let mut primitives_out = Vec::new();
    let mut overlay = Vec::new();
    let mut node_count = 0usize;
    let mut junction_count = 0usize;
    let mut line_count = 0usize;
    let mut arc_count = 0usize;
    let mut unexplained_count = 0usize;

    if req.build_contours {
        let conn = if req.connectivity == 4 {
            Connectivity::C4
        } else {
            Connectivity::C8
        };
        let contour_cfg = ContourBuildConfig {
            connectivity: conn,
            min_component_size: req.min_component_size,
            record_strengths: true,
            ..Default::default()
        };
        let graph = build_graph_from_edgels(img.width(), img.height(), &edgels, &contour_cfg);
        node_count = graph.nodes.len();
        junction_count = graph
            .nodes
            .iter()
            .filter(|n| n.kind == NodeKind::Junction)
            .count();

        let seg_cfg = ContourSegmentConfig {
            max_line_dev: req.max_line_dev,
            max_arc_dev: req.max_arc_dev,
            min_segment_points: req.min_segment_points,
            ..Default::default()
        };

        let mut order: Vec<usize> = (0..graph.edges.len()).collect();
        order.sort_by(|&a, &b| graph.edges[b].length.total_cmp(&graph.edges[a].length));

        for idx in order {
            let edge = &graph.edges[idx];
            contours_out.push(FeatureContourOut {
                id: idx,
                point_count: edge.points.len(),
                length: edge.length,
                closed: edge.is_loop,
                mean_strength: edge.score,
            });

            if overlay.len() < 1500 && edge.points.len() >= 2 {
                let stride = (edge.points.len() / 80).max(1);
                let sampled: Vec<_> = edge.points.iter().step_by(stride).copied().collect();
                for win in sampled.windows(2) {
                    overlay.push(OverlayPrimitiveOut {
                        kind: "segment",
                        tone: Some("signal"),
                        x1: Some(win[0].x),
                        y1: Some(win[0].y),
                        x2: Some(win[1].x),
                        y2: Some(win[1].y),
                        ..Default::default()
                    });
                }
                if (edge.is_loop || stride > 1) && !sampled.is_empty() {
                    let last_src = sampled[sampled.len() - 1];
                    let last_dst = if edge.is_loop {
                        edge.points[0]
                    } else {
                        edge.points[edge.points.len() - 1]
                    };
                    if (last_dst - last_src).norm() > 1e-3 {
                        overlay.push(OverlayPrimitiveOut {
                            kind: "segment",
                            tone: Some("signal"),
                            x1: Some(last_src.x),
                            y1: Some(last_src.y),
                            x2: Some(last_dst.x),
                            y2: Some(last_dst.y),
                            ..Default::default()
                        });
                    }
                }
            }

            if req.segment_primitives {
                let total_pts = edge.points.len();
                let found = segment_polyline(&edge.points, edge.is_loop, &seg_cfg)?;
                unexplained_count += found.unexplained.len();
                for stretch in &found.unexplained {
                    let (first, mut last) = stretch.range;
                    if last < first {
                        last += total_pts;
                    }
                    for k in first..last {
                        let (a, b) = (edge.points[k % total_pts], edge.points[(k + 1) % total_pts]);
                        overlay.push(OverlayPrimitiveOut {
                            kind: "segment",
                            tone: Some("defect"),
                            x1: Some(a.x),
                            y1: Some(a.y),
                            x2: Some(b.x),
                            y2: Some(b.y),
                            ..Default::default()
                        });
                    }
                }
                for prim in found.primitives {
                    match prim {
                        ContourPrimitive::Line(l) => {
                            line_count += 1;
                            let n_pts = if l.range.1 >= l.range.0 {
                                l.range.1 - l.range.0 + 1
                            } else {
                                (total_pts - l.range.0) + l.range.1 + 1
                            };
                            primitives_out.push(FeaturePrimitiveOut {
                                kind: "line",
                                rms: l.rms,
                                max_dev: l.max_dev,
                                n_points: n_pts,
                                length: (l.end - l.start).norm(),
                                radius: None,
                            });
                            overlay.push(OverlayPrimitiveOut {
                                kind: "segment",
                                tone: Some("normal"),
                                x1: Some(l.start.x),
                                y1: Some(l.start.y),
                                x2: Some(l.end.x),
                                y2: Some(l.end.y),
                                ..Default::default()
                            });
                        }
                        ContourPrimitive::Arc(a) => {
                            arc_count += 1;
                            let n_pts = if a.range.1 >= a.range.0 {
                                a.range.1 - a.range.0 + 1
                            } else {
                                (total_pts - a.range.0) + a.range.1 + 1
                            };
                            let r = a.circle.radius;
                            primitives_out.push(FeaturePrimitiveOut {
                                kind: "arc",
                                rms: a.rms,
                                max_dev: a.max_dev,
                                n_points: n_pts,
                                length: a.sweep_angle.abs() * r,
                                radius: Some(r),
                            });
                            if a.sweep_angle.abs() >= TAU - 1e-3 {
                                overlay.push(OverlayPrimitiveOut {
                                    kind: "circle",
                                    tone: Some("warn"),
                                    cx: Some(a.circle.center.x),
                                    cy: Some(a.circle.center.y),
                                    r: Some(r),
                                    ..Default::default()
                                });
                            } else {
                                let (a0, a1) = if a.sweep_angle >= 0.0 {
                                    (a.start_angle, a.start_angle + a.sweep_angle)
                                } else {
                                    (a.start_angle + a.sweep_angle, a.start_angle)
                                };
                                overlay.push(OverlayPrimitiveOut {
                                    kind: "arc",
                                    tone: Some("warn"),
                                    cx: Some(a.circle.center.x),
                                    cy: Some(a.circle.center.y),
                                    r: Some(r),
                                    start_angle: Some(a0),
                                    end_angle: Some(a1),
                                    ..Default::default()
                                });
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    } else {
        let step = (edgels.len() / 1500).max(1);
        for e in edgels.iter().step_by(step) {
            overlay.push(OverlayPrimitiveOut {
                kind: "point",
                tone: Some("signal"),
                x: Some(e.p.x),
                y: Some(e.p.y),
                ..Default::default()
            });
        }
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let contour_count = contours_out.len();
    contours_out.truncate(200);
    primitives_out.truncate(200);

    Ok(EdgesResponse {
        elapsed_ms,
        edgel_count: edgels.len(),
        contour_count,
        node_count,
        junction_count,
        line_count,
        arc_count,
        unexplained_count,
        contours: contours_out,
        primitives: primitives_out,
        overlay,
    })
}

#[derive(Debug, Clone, Deserialize)]
pub struct LsdRequest {
    pub image_id: String,
    #[serde(default)]
    pub downscale_levels: u32,
    #[serde(default = "default_pre_smooth")]
    pub pre_smooth: String,
    #[serde(default = "default_angle_tolerance_deg")]
    pub angle_tolerance_deg: f32,
    #[serde(default = "default_density_th")]
    pub density_th: f32,
    #[serde(default = "default_min_length")]
    pub min_length: f32,
}

fn default_pre_smooth() -> String {
    "none".to_string()
}
fn default_angle_tolerance_deg() -> f32 {
    22.5
}
fn default_density_th() -> f32 {
    0.7
}
fn default_min_length() -> f32 {
    10.0
}

#[derive(Debug, Clone, Serialize)]
pub struct LineSegmentOut {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub width: f32,
    pub length: f32,
    pub angle_deg: f32,
    pub nfa: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct LsdResponse {
    pub elapsed_ms: f64,
    pub segment_count: usize,
    pub segments: Vec<LineSegmentOut>,
    pub overlay: Vec<OverlayPrimitiveOut>,
}

pub fn features_lsd(state: &AppState, req: LsdRequest) -> AppResult<LsdResponse> {
    let img = state.decoded(&req.image_id)?;
    let pre_smooth = match req.pre_smooth.as_str() {
        "none" => PreSmooth::None,
        "binomial121" => PreSmooth::Binomial121,
        "binomial5" => PreSmooth::Binomial5,
        "binomial7" => PreSmooth::Binomial7,
        other => return Err(AppError(format!("invalid pre_smooth: {other}"))),
    };
    let cfg = LsdConfig {
        downscale_levels: req.downscale_levels,
        pre_smooth,
        angle_tolerance: req.angle_tolerance_deg.to_radians(),
        density_th: req.density_th,
        min_length: req.min_length,
        ..Default::default()
    };

    let t0 = Instant::now();
    let mut det = LsdDetector::new();
    let mut segs = det
        .detect(img.as_ref(), &cfg)
        .map_err(|e| AppError(e.to_string()))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    segs.sort_by(|a, b| b.length.total_cmp(&a.length));

    let segment_count = segs.len();
    let mut out = Vec::with_capacity(segment_count.min(300));
    let mut overlay = Vec::with_capacity(segment_count);
    for (idx, s) in segs.iter().enumerate() {
        let ang = (s.p2.y - s.p1.y).atan2(s.p2.x - s.p1.x).to_degrees();
        if idx < 300 {
            out.push(LineSegmentOut {
                x1: s.p1.x,
                y1: s.p1.y,
                x2: s.p2.x,
                y2: s.p2.y,
                width: s.width,
                length: s.length,
                angle_deg: ang,
                nfa: s.nfa,
            });
        }
        overlay.push(OverlayPrimitiveOut {
            kind: "segment",
            tone: Some("signal"),
            id: Some(format!("lsd-{idx}")),
            x1: Some(s.p1.x),
            y1: Some(s.p1.y),
            x2: Some(s.p2.x),
            y2: Some(s.p2.y),
            ..Default::default()
        });
    }

    Ok(LsdResponse {
        elapsed_ms,
        segment_count,
        segments: out,
        overlay,
    })
}

#[derive(Debug, Clone, Deserialize)]
pub struct LaserRequest {
    pub image_id: String,
    #[serde(default = "default_axis")]
    pub axis: String,
    #[serde(default = "default_laser_sigma")]
    pub sigma: f32,
    #[serde(default = "default_laser_min_score")]
    pub min_score: f32,
    #[serde(default = "default_laser_min_width")]
    pub min_width: f32,
    #[serde(default = "default_laser_max_width")]
    pub max_width: f32,
}

fn default_axis() -> String {
    "cols".to_string()
}
fn default_laser_sigma() -> f32 {
    1.5
}
fn default_laser_min_score() -> f32 {
    15.0
}
fn default_laser_min_width() -> f32 {
    1.5
}
fn default_laser_max_width() -> f32 {
    25.0
}

#[derive(Debug, Clone, Serialize)]
pub struct LaserSampleOut {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub score: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct LaserResponse {
    pub elapsed_ms: f64,
    pub sample_count: usize,
    pub coverage: f64,
    pub mean_width: Option<f32>,
    pub mean_score: Option<f32>,
    pub samples: Vec<LaserSampleOut>,
    pub overlay: Vec<OverlayPrimitiveOut>,
}

pub fn features_laser(state: &AppState, req: LaserRequest) -> AppResult<LaserResponse> {
    let img = state.decoded(&req.image_id)?;
    let (axis, range) = match req.axis.as_str() {
        "rows" => (ScanAxis::Rows, 0..img.height()),
        "cols" => (
            ScanAxis::Cols {
                access: ColAccess::Gather,
            },
            0..img.width(),
        ),
        other => return Err(AppError(format!("invalid laser scan axis: {other}"))),
    };

    let mut cfg = LaserExtractConfig {
        axis,
        min_score: req.min_score,
        min_width: req.min_width,
        max_width: req.max_width,
        ..Default::default()
    };
    cfg.tuning.edge_cfg.sigma = req.sigma;

    let t0 = Instant::now();
    let mut ext = LaserExtractor::new();
    let line = ext
        .extract_line(img.as_ref(), range, &cfg, None)
        .map_err(|e| AppError(e.to_string()))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let total_scans = line.samples.len().max(1);
    let mut valid_samples = Vec::new();
    for s in &line.samples {
        let Some(stripe) = s.stripe else { continue };
        let (x, y) = if req.axis == "cols" {
            (s.scan_i as f32, stripe.center)
        } else {
            (stripe.center, s.scan_i as f32)
        };
        valid_samples.push(LaserSampleOut {
            x,
            y,
            width: stripe.width,
            score: stripe.score,
        });
    }

    let sample_count = valid_samples.len();
    let coverage = sample_count as f64 / total_scans as f64;
    let (mean_width, mean_score) = if sample_count > 0 {
        let sw: f32 = valid_samples.iter().map(|s| s.width).sum();
        let ss: f32 = valid_samples.iter().map(|s| s.score).sum();
        (
            Some(sw / sample_count as f32),
            Some(ss / sample_count as f32),
        )
    } else {
        (None, None)
    };

    let mut overlay = Vec::new();
    for win in valid_samples.windows(2) {
        let dx = win[1].x - win[0].x;
        let dy = win[1].y - win[0].y;
        if dx.hypot(dy) <= 4.0 {
            overlay.push(OverlayPrimitiveOut {
                kind: "segment",
                tone: Some("signal"),
                x1: Some(win[0].x),
                y1: Some(win[0].y),
                x2: Some(win[1].x),
                y2: Some(win[1].y),
                ..Default::default()
            });
        }
    }
    if overlay.is_empty() && !valid_samples.is_empty() {
        let step = (valid_samples.len() / 400).max(1);
        for s in valid_samples.iter().step_by(step) {
            overlay.push(OverlayPrimitiveOut {
                kind: "point",
                tone: Some("signal"),
                x: Some(s.x),
                y: Some(s.y),
                ..Default::default()
            });
        }
    }

    valid_samples.truncate(500);
    Ok(LaserResponse {
        elapsed_ms,
        sample_count,
        coverage,
        mean_width,
        mean_score,
        samples: valid_samples,
        overlay,
    })
}
