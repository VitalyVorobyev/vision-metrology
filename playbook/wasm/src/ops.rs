//! Pure-Rust recipe runners executed identically from WASM and native unit tests.

use std::num::NonZeroUsize;

use serde::{Deserialize, Serialize};
use vision_metrology::contour::{
    ContourBuildConfig, ContourPrimitive, ContourSegmentConfig, NodeKind, build_graph_from_edgels,
    segment_polyline, simplify_polyline_rdp,
};
use vision_metrology::fit::{
    FitConfig, RansacConfig, RobustLoss, fit_circle, fit_ellipse, fit_line,
};
use vision_metrology::laser::{CenterSmoothing, LaserExtractConfig, LaserExtractor, ScanAxis};
use vision_metrology::matching::{
    Contrast, Polarity, ShapeMatcher, ShapeModelBuilder, ShapeModelConfig, ShapeSearchConfig,
    ShapeSearchTuning,
};
use vision_metrology::measure::{
    BeadConfig, BeadCoupling, BeadPairing, BeadPolarity, BeadTracker, Caliper, Derivative,
    EdgeSelect, MeasureConfig, MeasureRect, PolaritySelect, ProfileConfig,
};
use vision_metrology::segment::{
    AdaptiveThreshConfig, CcLabel, RegionGrowConfig, adaptive_threshold, blob_features,
    grow_regions, label_connected_components, otsu_threshold,
};
use vision_metrology::vm_primitives::edge::{
    Derivative1D, Edge1DConfig, Edge1DDetector, Edge2DConfig, Edge2DDetector, EdgePolarity,
    Hysteresis, SmoothKind, SubpixRefine,
};
use vision_metrology::vm_primitives::filter::FilterWorkspace;
use vision_metrology::vm_primitives::morph::{
    StructuringElement, close_binary, dilate_binary, erode_binary, open_binary, thin_binary,
};
use vision_metrology::{BorderMode, Image, Point2f, Rect2f};

#[derive(Debug, Deserialize)]
pub struct EdgesParams {
    pub smooth_binomial: bool,
    pub auto_hyst: bool,
    pub low_thresh: f32,
    pub high_thresh: f32,
    pub thin: bool,
    pub min_component_size: usize,
    pub segment_primitives: bool,
    pub max_line_dev: f32,
    pub max_arc_dev: f32,
    pub corner_angle_deg: f32,
}

#[derive(Debug, Serialize)]
pub struct EdgelDto {
    pub x: f32,
    pub y: f32,
    pub nx: f32,
    pub ny: f32,
    pub strength: f32,
}

#[derive(Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PrimitiveDto {
    Line {
        p0: [f32; 2],
        p1: [f32; 2],
        rms: f32,
    },
    Arc {
        cx: f32,
        cy: f32,
        radius: f32,
        start_angle: f32,
        end_angle: f32,
        rms: f32,
    },
}

#[derive(Debug, Serialize)]
pub struct EdgesContoursResult {
    pub edgel_count: usize,
    pub edge_count: usize,
    pub junction_count: usize,
    pub edgels: Vec<EdgelDto>,
    pub polylines: Vec<Vec<[f32; 2]>>,
    pub junctions: Vec<[f32; 2]>,
    pub primitives: Vec<PrimitiveDto>,
}

#[derive(Debug, Deserialize)]
pub struct BlobsParams {
    pub mode: String,
    pub adaptive_radius: usize,
    pub adaptive_offset: f32,
    pub morph_op: String,
    pub morph_radius: usize,
    pub min_area: u32,
}

#[derive(Debug, Serialize)]
pub struct BlobDto {
    pub label: u32,
    pub pixel_count: u32,
    pub centroid: [f32; 2],
    pub semi_major: f32,
    pub semi_minor: f32,
    pub orientation: f32,
    pub elongation: f32,
    pub perimeter: f32,
    pub circularity: f32,
    pub solidity: f32,
    pub rectangularity: f32,
    pub convex_hull: Vec<[f32; 2]>,
    pub min_area_rect_corners: [[f32; 2]; 4],
}

#[derive(Debug, Serialize)]
pub struct BlobsResult {
    pub threshold_used: u8,
    pub mask_pixels: Vec<u8>,
    pub blobs: Vec<BlobDto>,
}

#[derive(Debug, Deserialize)]
pub struct FitParams {
    pub shape: String,
    pub loss: String,
    pub loss_param: f32,
    pub use_ransac: bool,
    pub inlier_tol: f32,
    pub ransac_iters: usize,
    pub low_thresh: f32,
    pub high_thresh: f32,
}

#[derive(Debug, Serialize)]
#[serde(tag = "shape", rename_all = "snake_case")]
pub enum FitShapeModel {
    Circle {
        cx: f32,
        cy: f32,
        radius: f32,
    },
    Ellipse {
        cx: f32,
        cy: f32,
        a: f32,
        b: f32,
        angle: f32,
    },
    Line {
        nx: f32,
        ny: f32,
        d: f32,
        p0: [f32; 2],
        p1: [f32; 2],
    },
}

#[derive(Debug, Serialize)]
pub struct FitResult {
    pub total_edgels: usize,
    pub n_used: usize,
    pub rms: f32,
    pub max_dev: f32,
    pub model: Option<FitShapeModel>,
    pub points: Vec<[f32; 2]>,
    pub inlier_flags: Vec<bool>,
}

#[derive(Debug, Deserialize)]
pub struct CaliperParams {
    pub cx: f32,
    pub cy: f32,
    pub angle_deg: f32,
    pub half_len: f32,
    pub half_width: f32,
    pub sigma: f32,
    pub derivative: String,
    pub polarity: String,
    pub threshold: f32,
}

#[derive(Debug, Serialize)]
pub struct CaliperHitDto {
    pub x: f32,
    pub y: f32,
    pub t: f32,
    pub amplitude: f32,
    pub polarity: &'static str,
}

#[derive(Debug, Serialize)]
pub struct CaliperResult {
    pub corners: [[f32; 2]; 4],
    pub axis_start: [f32; 2],
    pub axis_end: [f32; 2],
    pub profile: Vec<f32>,
    pub response: Vec<f32>,
    pub hits: Vec<CaliperHitDto>,
}

#[derive(Debug, Deserialize)]
pub struct LaserParams {
    pub min_width: f32,
    pub max_width: f32,
    pub sigma: f32,
    pub max_jump_px: f32,
    pub median_half_win: usize,
}

#[derive(Debug, Serialize)]
pub struct LaserSampleDto {
    pub scan_i: usize,
    pub left: f32,
    pub center: f32,
    pub right: f32,
    pub width: f32,
    pub valid: bool,
}

#[derive(Debug, Serialize)]
pub struct LaserResult {
    pub valid_count: usize,
    pub total_rows: usize,
    pub mean_width: f32,
    pub samples: Vec<LaserSampleDto>,
}

#[derive(Debug, Deserialize)]
pub struct BeadParams {
    pub prior: Vec<[f32; 2]>,
    pub light_bead: bool,
    pub min_width: f32,
    pub max_width: f32,
    pub spacing: f32,
    pub clearance: f32,
    pub coupled: bool,
}

#[derive(Debug, Serialize)]
pub struct BeadStationDto {
    pub x: f32,
    pub y: f32,
    pub hit: bool,
    pub width: Option<f32>,
    pub left: Option<[f32; 2]>,
    pub right: Option<[f32; 2]>,
    pub reason: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct BeadResult {
    pub support: f32,
    pub longest_gap: f32,
    pub n_used: usize,
    pub center_rms: Option<f32>,
    pub width_mean: Option<f32>,
    pub width_std: Option<f32>,
    pub stations: Vec<BeadStationDto>,
}

#[derive(Debug, Deserialize)]
pub struct MatchParams {
    pub roi_x: f32,
    pub roi_y: f32,
    pub roi_w: f32,
    pub roi_h: f32,
    pub min_score: f32,
    pub polarity: String,
    pub greediness: f32,
}

#[derive(Debug, Serialize)]
pub struct MatchDto {
    pub x: f32,
    pub y: f32,
    pub angle_deg: f32,
    pub score: f32,
    pub support: usize,
    pub contour: Vec<[f32; 2]>,
}

#[derive(Debug, Serialize)]
pub struct MatchResult {
    pub model_points: usize,
    pub roi: [f32; 4],
    pub matches: Vec<MatchDto>,
}

fn image_u8(pixels: &[u8], w: usize, h: usize) -> Result<Image<u8>, String> {
    Image::from_vec(w, h, pixels.to_vec()).map_err(|e| format!("invalid image dimensions: {e:?}"))
}

/// Execute image filter or grayscale morphology returning processed `u8` buffer.
pub fn run_filter(
    pixels: &[u8],
    w: usize,
    h: usize,
    op: &str,
    param: f32,
) -> Result<Vec<u8>, String> {
    let img = image_u8(pixels, w, h)?;
    let mut ws = FilterWorkspace::new();
    let mut dst = Image::<u8>::new_fill(w, h, 0);
    let r = (param.round().max(0.0) as usize).min(45);

    match op {
        "original" => return Ok(pixels.to_vec()),
        "box_mean" => {
            ws.box_mean_into(&img.as_view(), r, BorderMode::Clamp, &mut dst.as_view_mut())
                .map_err(|e| format!("{e:?}"))?;
        }
        "binomial" => {
            let order = r.clamp(1, 4);
            ws.binomial_into(
                &img.as_view(),
                order,
                BorderMode::Clamp,
                &mut dst.as_view_mut(),
            )
            .map_err(|e| format!("{e:?}"))?;
        }
        "gaussian" => {
            let sigma = (param as f64).clamp(0.3, 12.0);
            let f_data: Vec<f32> = pixels.iter().map(|&p| p as f32).collect();
            let src_f32 = Image::from_vec(w, h, f_data).map_err(|e| format!("{e:?}"))?;
            let mut out_f32 = Image::<f32>::new_fill(w, h, 0.0);
            ws.gaussian_into(
                &src_f32.as_view(),
                sigma,
                BorderMode::Reflect101,
                &mut out_f32.as_view_mut(),
            )
            .map_err(|e| format!("{e:?}"))?;
            return Ok(out_f32
                .data()
                .iter()
                .map(|&v| v.clamp(0.0, 255.0).round() as u8)
                .collect());
        }
        "median" => {
            ws.median_into(&img.as_view(), r, BorderMode::Clamp, &mut dst.as_view_mut())
                .map_err(|e| format!("{e:?}"))?;
        }
        "erode_gray" => {
            ws.erode_gray_into(&img.as_view(), r, BorderMode::Clamp, &mut dst.as_view_mut())
                .map_err(|e| format!("{e:?}"))?;
        }
        "dilate_gray" => {
            ws.dilate_gray_into(&img.as_view(), r, BorderMode::Clamp, &mut dst.as_view_mut())
                .map_err(|e| format!("{e:?}"))?;
        }
        "open_gray" => {
            ws.open_gray_into(&img.as_view(), r, BorderMode::Clamp, &mut dst.as_view_mut())
                .map_err(|e| format!("{e:?}"))?;
        }
        "close_gray" => {
            ws.close_gray_into(&img.as_view(), r, BorderMode::Clamp, &mut dst.as_view_mut())
                .map_err(|e| format!("{e:?}"))?;
        }
        "morph_gradient" => {
            ws.morph_gradient_into(&img.as_view(), r, BorderMode::Clamp, &mut dst.as_view_mut())
                .map_err(|e| format!("{e:?}"))?;
        }
        "top_hat" => {
            ws.top_hat_into(&img.as_view(), r, BorderMode::Clamp, &mut dst.as_view_mut())
                .map_err(|e| format!("{e:?}"))?;
        }
        "black_hat" => {
            ws.black_hat_into(&img.as_view(), r, BorderMode::Clamp, &mut dst.as_view_mut())
                .map_err(|e| format!("{e:?}"))?;
        }
        other => return Err(format!("unknown filter op: {other}")),
    }

    Ok(dst.data().to_vec())
}

/// Extract subpixel 2-D edgels, build contour graph, and fit lines/arcs.
pub fn run_edges_contours(
    pixels: &[u8],
    w: usize,
    h: usize,
    params: &EdgesParams,
) -> Result<EdgesContoursResult, String> {
    let img = image_u8(pixels, w, h)?;
    let mut det = Edge2DDetector::new();
    let hysteresis = if params.auto_hyst {
        Hysteresis::Auto
    } else {
        Hysteresis::Manual {
            low: params.low_thresh.min(params.high_thresh),
            high: params.low_thresh.max(params.high_thresh),
        }
    };
    let ecfg = Edge2DConfig {
        smooth_kind: if params.smooth_binomial {
            SmoothKind::Binomial3
        } else {
            SmoothKind::None
        },
        hysteresis,
        ..Default::default()
    };
    let edgels = det.detect(&img.as_view(), &ecfg);
    let bcfg = ContourBuildConfig {
        thin: params.thin,
        min_component_size: params.min_component_size.max(2),
        ..Default::default()
    };
    let graph = build_graph_from_edgels(w, h, &edgels, &bcfg);

    let mut polylines = Vec::with_capacity(graph.edges.len());
    let mut primitives = Vec::new();
    let seg_cfg = ContourSegmentConfig {
        max_line_dev: params.max_line_dev.max(0.1),
        max_arc_dev: params.max_arc_dev.max(0.1),
        corner_angle_rad: params.corner_angle_deg.to_radians().max(0.1),
        ..Default::default()
    };

    for edge in &graph.edges {
        let keep = simplify_polyline_rdp(&edge.points, 0.35);
        polylines.push(
            keep.iter()
                .map(|&idx| [edge.points[idx].x, edge.points[idx].y])
                .collect(),
        );
        if params.segment_primitives && edge.points.len() >= seg_cfg.min_segment_points {
            let closed = edge.a == edge.b;
            for prim in segment_polyline(&edge.points, closed, &seg_cfg) {
                match prim {
                    ContourPrimitive::Line(lp) => primitives.push(PrimitiveDto::Line {
                        p0: [lp.start.x, lp.start.y],
                        p1: [lp.end.x, lp.end.y],
                        rms: lp.rms,
                    }),
                    ContourPrimitive::Arc(ap) => primitives.push(PrimitiveDto::Arc {
                        cx: ap.circle.center.x,
                        cy: ap.circle.center.y,
                        radius: ap.circle.radius,
                        start_angle: ap.start_angle,
                        end_angle: ap.start_angle + ap.sweep_angle,
                        rms: ap.rms,
                    }),
                    _ => {}
                }
            }
        }
    }

    let junctions: Vec<[f32; 2]> = graph
        .nodes
        .iter()
        .filter(|n| n.kind == NodeKind::Junction)
        .map(|n| [n.p.x, n.p.y])
        .collect();

    // Downsample visual edgel list only when dense so JSON stays lightweight in browser.
    let stride = (edgels.len() / 2500).max(1);
    let edgel_dtos = edgels
        .iter()
        .step_by(stride)
        .map(|e| EdgelDto {
            x: e.p.x,
            y: e.p.y,
            nx: e.n.x,
            ny: e.n.y,
            strength: e.strength,
        })
        .collect();

    Ok(EdgesContoursResult {
        edgel_count: edgels.len(),
        edge_count: graph.edges.len(),
        junction_count: junctions.len(),
        edgels: edgel_dtos,
        polylines,
        junctions,
        primitives,
    })
}

/// Segment foreground objects and compute geometric blob descriptors.
pub fn run_segment_blobs(
    pixels: &[u8],
    w: usize,
    h: usize,
    params: &BlobsParams,
) -> Result<BlobsResult, String> {
    let img = image_u8(pixels, w, h)?;
    let (mut mask, threshold_used) = match params.mode.as_str() {
        "adaptive" => {
            let m = adaptive_threshold(
                &img.as_view(),
                &AdaptiveThreshConfig {
                    radius: params.adaptive_radius.clamp(1, 60),
                    offset: params.adaptive_offset,
                },
            );
            (m, 0u8)
        }
        "edge_regions" => {
            let mut det = Edge2DDetector::new();
            let edgels = det.detect(&img.as_view(), &Edge2DConfig::default());
            let graph = build_graph_from_edgels(w, h, &edgels, &ContourBuildConfig::default());
            let reg = grow_regions(
                &graph,
                &img.as_view(),
                &RegionGrowConfig {
                    min_area: params.min_area.max(10),
                    ..Default::default()
                },
            );
            let m_vec: Vec<u8> = reg
                .data()
                .iter()
                .map(|&v| if v > 0 { 255 } else { 0 })
                .collect();
            let m = Image::from_vec(w, h, m_vec).map_err(|e| format!("{e:?}"))?;
            (m, 0u8)
        }
        _ => {
            let t = otsu_threshold(&img.as_view());
            let m_vec: Vec<u8> = pixels
                .iter()
                .map(|&p| if p > t { 255 } else { 0 })
                .collect();
            let m = Image::from_vec(w, h, m_vec).map_err(|e| format!("{e:?}"))?;
            (m, t)
        }
    };

    let mr = params.morph_radius.clamp(1, 12);
    let se = StructuringElement::Disk(mr);
    mask = match params.morph_op.as_str() {
        "erode" => erode_binary(&mask.as_view(), &se),
        "dilate" => dilate_binary(&mask.as_view(), &se),
        "open" => open_binary(&mask.as_view(), &se),
        "close" => close_binary(&mask.as_view(), &se),
        "thin" => thin_binary(&mask.as_view()),
        _ => mask,
    };

    let cc: CcLabel =
        label_connected_components(&mask.as_view(), vision_metrology::contour::Connectivity::C8);
    let feats = blob_features(&cc, params.min_area.max(4));
    let blobs = feats
        .into_iter()
        .map(|f| BlobDto {
            label: f.label,
            pixel_count: f.pixel_count,
            centroid: [f.centroid.x, f.centroid.y],
            semi_major: f.semi_major,
            semi_minor: f.semi_minor,
            orientation: f.orientation,
            elongation: f.elongation,
            perimeter: f.perimeter,
            circularity: f.circularity,
            solidity: f.solidity,
            rectangularity: f.rectangularity,
            convex_hull: f.convex_hull.iter().map(|p| [p.x, p.y]).collect(),
            min_area_rect_corners: f.min_area_rect.corners.map(|p| [p.x, p.y]),
        })
        .collect();

    Ok(BlobsResult {
        threshold_used,
        mask_pixels: mask.data().to_vec(),
        blobs,
    })
}

/// Extract high-contrast edgels and fit a line, circle, or ellipse robustly.
pub fn run_fit_shape(
    pixels: &[u8],
    w: usize,
    h: usize,
    params: &FitParams,
) -> Result<FitResult, String> {
    let img = image_u8(pixels, w, h)?;
    let mut det = Edge2DDetector::new();
    let edgels = det.detect(
        &img.as_view(),
        &Edge2DConfig {
            hysteresis: Hysteresis::Manual {
                low: params.low_thresh.min(params.high_thresh),
                high: params.low_thresh.max(params.high_thresh),
            },
            ..Default::default()
        },
    );
    let pts: Vec<Point2f> = edgels.iter().map(|e| e.p).collect();

    let loss = match params.loss.as_str() {
        "huber" => RobustLoss::Huber {
            k: params.loss_param.max(0.1),
        },
        "tukey" => RobustLoss::Tukey {
            c: params.loss_param.max(0.2),
        },
        _ => RobustLoss::None,
    };
    let ransac = if params.use_ransac {
        Some(RansacConfig {
            iters: params.ransac_iters.clamp(10, 500),
            inlier_tol: params.inlier_tol.max(0.1),
            min_inliers: 12,
            seed: 42,
        })
    } else {
        None
    };
    let cfg = FitConfig {
        loss,
        ransac,
        ..Default::default()
    };

    let mut flags = vec![false; pts.len()];
    let (model, rms, max_dev, n_used) = match params.shape.as_str() {
        "ellipse" => match fit_ellipse(&pts, &cfg) {
            Ok(f) => {
                mark_inliers(&pts, &f.inliers, &mut flags, f.n_used, |p| {
                    let dx = p.x - f.model.center.x;
                    let dy = p.y - f.model.center.y;
                    let (ca, sa) = (f.model.angle.cos(), f.model.angle.sin());
                    let lx = dx * ca + dy * sa;
                    let ly = -dx * sa + dy * ca;
                    let a = f.model.semi_major().max(1e-3);
                    let b = f.model.semi_minor().max(1e-3);
                    let nr = ((lx / a).powi(2) + (ly / b).powi(2)).sqrt();
                    ((nr - 1.0) * b).abs() <= f.max_dev + 0.5
                });
                (
                    Some(FitShapeModel::Ellipse {
                        cx: f.model.center.x,
                        cy: f.model.center.y,
                        a: f.model.semi_major(),
                        b: f.model.semi_minor(),
                        angle: f.model.angle,
                    }),
                    f.rms,
                    f.max_dev,
                    f.n_used,
                )
            }
            Err(_) => (None, 0.0, 0.0, 0),
        },
        "line" => match fit_line(&pts, &cfg) {
            Ok(f) => {
                let len = f.model.dir.norm().max(1e-6);
                let (tx, ty) = (f.model.dir.x / len, f.model.dir.y / len);
                let (nx, ny) = (-ty, tx);
                let d = -(nx * f.model.p.x + ny * f.model.p.y);
                mark_inliers(&pts, &f.inliers, &mut flags, f.n_used, |p| {
                    (nx * (p.x - f.model.p.x) + ny * (p.y - f.model.p.y)).abs() <= f.max_dev + 0.5
                });
                let p0 = [f.model.p.x - tx * 400.0, f.model.p.y - ty * 400.0];
                let p1 = [f.model.p.x + tx * 400.0, f.model.p.y + ty * 400.0];
                (
                    Some(FitShapeModel::Line { nx, ny, d, p0, p1 }),
                    f.rms,
                    f.max_dev,
                    f.n_used,
                )
            }
            Err(_) => (None, 0.0, 0.0, 0),
        },
        _ => match fit_circle(&pts, &cfg) {
            Ok(f) => {
                mark_inliers(&pts, &f.inliers, &mut flags, f.n_used, |p| {
                    ((p - f.model.center).norm() - f.model.radius).abs() <= f.max_dev + 0.5
                });
                (
                    Some(FitShapeModel::Circle {
                        cx: f.model.center.x,
                        cy: f.model.center.y,
                        radius: f.model.radius,
                    }),
                    f.rms,
                    f.max_dev,
                    f.n_used,
                )
            }
            Err(_) => (None, 0.0, 0.0, 0),
        },
    };

    Ok(FitResult {
        total_edgels: pts.len(),
        n_used,
        rms,
        max_dev,
        model,
        points: pts.iter().map(|p| [p.x, p.y]).collect(),
        inlier_flags: flags,
    })
}

fn mark_inliers<F>(
    pts: &[Point2f],
    inliers: &[u32],
    flags: &mut [bool],
    _n_used: usize,
    fallback: F,
) where
    F: Fn(Point2f) -> bool,
{
    if !inliers.is_empty() {
        for &idx in inliers {
            if let Some(slot) = flags.get_mut(idx as usize) {
                *slot = true;
            }
        }
    } else {
        for (p, flag) in pts.iter().zip(flags.iter_mut()) {
            *flag = fallback(*p);
        }
    }
}

/// Measure a single rectangular caliper and return profile, derivative, and edge hits.
pub fn run_caliper(
    pixels: &[u8],
    w: usize,
    h: usize,
    params: &CaliperParams,
) -> Result<CaliperResult, String> {
    let img = image_u8(pixels, w, h)?;
    let ang = params.angle_deg.to_radians();
    let rect = MeasureRect {
        center: Point2f::new(params.cx, params.cy),
        angle: ang,
        half_len: params.half_len.clamp(4.0, 150.0),
        half_width: params.half_width.clamp(0.0, 40.0),
    };

    let deriv = match params.derivative.as_str() {
        "central" => Derivative::SmoothThenCentral {
            radius_px: (3.0 * params.sigma).max(1.0),
        },
        "continuous" => Derivative::Continuous,
        _ => Derivative::DerivativeOfGaussian,
    };
    let polarity = match params.polarity.as_str() {
        "rising" => PolaritySelect::Rising,
        "falling" => PolaritySelect::Falling,
        _ => PolaritySelect::Any,
    };
    let sigma = params.sigma.clamp(0.4, 5.0);
    let cfg = MeasureConfig {
        threshold: params.threshold.max(0.5),
        polarity,
        select: EdgeSelect::All,
        profile: ProfileConfig {
            sigma,
            derivative: deriv,
            ..Default::default()
        },
        ..Default::default()
    };

    let mut cal = Caliper::rect(rect, cfg);
    let hits: Vec<CaliperHitDto> = cal
        .measure(&img.as_view())
        .into_iter()
        .flat_map(|edges| edges.iter())
        .map(|e| CaliperHitDto {
            x: e.p.x,
            y: e.p.y,
            t: e.t,
            amplitude: e.amplitude,
            polarity: if e.polarity == EdgePolarity::Rising {
                "rising"
            } else {
                "falling"
            },
        })
        .collect();

    let profile = cal.profile().to_vec();
    let mut e1d = Edge1DDetector::new(sigma);
    let e1d_cfg = Edge1DConfig {
        sigma,
        derivative: match params.derivative.as_str() {
            "central" => Derivative1D::SmoothThenCentral {
                radius: NonZeroUsize::new((3.0 * sigma).round().max(1.0) as usize)
                    .unwrap_or(NonZeroUsize::MIN),
            },
            _ => Derivative1D::DerivativeOfGaussian,
        },
        refine: SubpixRefine::Parabolic3,
        ..Default::default()
    };
    let _ = e1d.detect_in(&profile, &e1d_cfg);
    let response = e1d.response().to_vec();

    let (ca, sa) = (ang.cos(), ang.sin());
    let (nx, ny) = (-sa, ca);
    let hl = rect.half_len;
    let hw = rect.half_width;
    let corners = [
        [
            rect.center.x - hl * ca - hw * nx,
            rect.center.y - hl * sa - hw * ny,
        ],
        [
            rect.center.x + hl * ca - hw * nx,
            rect.center.y + hl * sa - hw * ny,
        ],
        [
            rect.center.x + hl * ca + hw * nx,
            rect.center.y + hl * sa + hw * ny,
        ],
        [
            rect.center.x - hl * ca + hw * nx,
            rect.center.y - hl * sa + hw * ny,
        ],
    ];

    Ok(CaliperResult {
        corners,
        axis_start: [rect.center.x - hl * ca, rect.center.y - hl * sa],
        axis_end: [rect.center.x + hl * ca, rect.center.y + hl * sa],
        profile,
        response,
        hits,
    })
}

/// Extract laser stripe centerline and walls row-by-row.
pub fn run_laser(
    pixels: &[u8],
    w: usize,
    h: usize,
    params: &LaserParams,
) -> Result<LaserResult, String> {
    let img = image_u8(pixels, w, h)?;
    let mut cfg = LaserExtractConfig {
        axis: ScanAxis::Rows,
        min_width: params.min_width.max(0.5),
        max_width: params.max_width.max(params.min_width + 0.5),
        ..Default::default()
    };
    cfg.tuning.edge_cfg.sigma = params.sigma.clamp(0.5, 4.0);
    cfg.tuning.max_jump_px = params.max_jump_px.max(1.0);
    cfg.tuning.smoothing = if params.median_half_win > 0 {
        CenterSmoothing::Median {
            half_window: params.median_half_win.min(10),
        }
    } else {
        CenterSmoothing::None
    };

    let mut ext = LaserExtractor::new(cfg.tuning.edge_cfg.sigma);
    let line = ext
        .extract_line(&img.as_view(), 0..h, &cfg, None)
        .map_err(|e| format!("{e:?}"))?;
    let valid_widths: Vec<f32> = line
        .samples
        .iter()
        .filter(|s| s.valid)
        .map(|s| s.width)
        .collect();
    let mean_width = if valid_widths.is_empty() {
        0.0
    } else {
        valid_widths.iter().sum::<f32>() / valid_widths.len() as f32
    };

    Ok(LaserResult {
        valid_count: valid_widths.len(),
        total_rows: line.samples.len(),
        mean_width,
        samples: line
            .samples
            .into_iter()
            .map(|s| LaserSampleDto {
                scan_i: s.scan_i,
                left: s.left,
                center: s.center,
                right: s.right,
                width: s.width,
                valid: s.valid,
            })
            .collect(),
    })
}

/// Track a bead from a nominal prior polyline.
pub fn run_bead(
    pixels: &[u8],
    w: usize,
    h: usize,
    params: &BeadParams,
) -> Result<BeadResult, String> {
    if params.prior.len() < 2 {
        return Err("bead prior needs at least 2 points".to_string());
    }
    let img = image_u8(pixels, w, h)?;
    let prior: Vec<Point2f> = params
        .prior
        .iter()
        .map(|&[x, y]| Point2f::new(x, y))
        .collect();
    let mut cfg = BeadConfig::default();
    cfg.polarity = if params.light_bead {
        BeadPolarity::Light
    } else {
        BeadPolarity::Dark
    };
    cfg.min_width = params.min_width.max(1.0);
    cfg.max_width = params.max_width.max(cfg.min_width + 1.0);
    cfg.spacing = params.spacing.clamp(2.0, 20.0);
    cfg.clearance = if params.clearance > 0.0 {
        Some(params.clearance)
    } else {
        None
    };
    cfg.pairing = if params.coupled {
        BeadPairing::Coupled(BeadCoupling::default())
    } else {
        BeadPairing::PerStation
    };

    let mut tracker = BeadTracker::new(cfg).map_err(|e| format!("{e:?}"))?;
    let tracked = tracker
        .track(&img.as_view(), &prior)
        .map_err(|e| format!("{e:?}"))?;

    let stations = tracked
        .samples
        .iter()
        .map(|s| match s.hit {
            Ok(hit) => BeadStationDto {
                x: s.point.x,
                y: s.point.y,
                hit: true,
                width: Some(hit.pair.width),
                left: Some([hit.pair.first.p.x, hit.pair.first.p.y]),
                right: Some([hit.pair.second.p.x, hit.pair.second.p.y]),
                reason: None,
            },
            Err(rej) => BeadStationDto {
                x: s.point.x,
                y: s.point.y,
                hit: false,
                width: None,
                left: None,
                right: None,
                reason: Some(rej.as_str().to_string()),
            },
        })
        .collect();

    Ok(BeadResult {
        support: tracked.summary.support,
        longest_gap: tracked.summary.longest_gap,
        n_used: tracked.summary.stats.map_or(0, |s| s.n_used),
        center_rms: tracked.summary.stats.map(|s| s.center_rms),
        width_mean: tracked.summary.stats.map(|s| s.width_mean),
        width_std: tracked.summary.stats.map(|s| s.width_std),
        stations,
    })
}

/// Build a shape model from a reference ROI and search across full 360° rotation.
pub fn run_shape_match(
    pixels: &[u8],
    w: usize,
    h: usize,
    params: &MatchParams,
) -> Result<MatchResult, String> {
    let img = image_u8(pixels, w, h)?;
    let roi = Rect2f {
        x: params.roi_x.clamp(0.0, (w as f32) - 4.0),
        y: params.roi_y.clamp(0.0, (h as f32) - 4.0),
        width: params.roi_w.clamp(8.0, w as f32),
        height: params.roi_h.clamp(8.0, h as f32),
    };
    let polarity = match params.polarity.as_str() {
        "ignore_global" => Polarity::IgnoreGlobal,
        "ignore_local" => Polarity::IgnoreLocal,
        _ => Polarity::Match,
    };
    let mcfg = ShapeModelConfig {
        min_contrast: Contrast::Raw(12.0),
        polarity,
        ..Default::default()
    };
    let mut builder = ShapeModelBuilder::new();
    let model = builder
        .build(&img.as_view(), roi, &mcfg)
        .map_err(|e| format!("{e:?}"))?;
    let ref_pts = model.reference_points();

    let scfg = ShapeSearchConfig {
        min_score: params.min_score.clamp(0.2, 0.99),
        max_matches: NonZeroUsize::new(8),
        tuning: ShapeSearchTuning {
            greediness: params.greediness.clamp(0.0, 1.0),
            ..Default::default()
        },
        ..Default::default()
    };
    let mut matcher = ShapeMatcher::new();
    let found = matcher.find(&img.as_view(), &model, &scfg);
    let stride = (ref_pts.len() / 240).max(1);

    let matches = found
        .into_iter()
        .map(|m| {
            let contour = ref_pts
                .iter()
                .step_by(stride)
                .map(|&p| {
                    let tp = m.pose * p;
                    [tp.x, tp.y]
                })
                .collect();
            MatchDto {
                x: m.position.x,
                y: m.position.y,
                angle_deg: m.angle().to_degrees(),
                score: m.score,
                support: m.support,
                contour,
            }
        })
        .collect();

    Ok(MatchResult {
        model_points: ref_pts.len(),
        roi: [roi.x, roi.y, roi.width, roi.height],
        matches,
    })
}
