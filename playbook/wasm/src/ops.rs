//! Pure-Rust recipe runners executed identically from WASM and native unit tests.

use serde::{Deserialize, Serialize};
use vision_metrology::contour::{ContourBuildConfig, build_graph_from_edgels};
use vision_metrology::curve::Curve;
use vision_metrology::fit::{
    FitConfig, RansacConfig, RobustLoss, fit_circle, fit_ellipse, fit_line,
};
use vision_metrology::measure::{
    RibbonConfig, RibbonCoupling, RibbonPairing, RibbonPolarity, RibbonTracker,
};
use vision_metrology::segment::{
    AdaptiveThreshConfig, RegionGrowConfig, adaptive_threshold, blob_features, grow_regions,
    label_components, otsu_threshold,
};
use vision_metrology::vm_primitives::edge::{Edge2DConfig, Edge2DDetector, Hysteresis};
use vision_metrology::vm_primitives::filter::FilterWorkspace;
use vision_metrology::vm_primitives::morph::{
    StructuringElement, close_binary, dilate_binary, erode_binary, open_binary, thin_binary,
};
use vision_metrology::{BorderMode, Connectivity, Image, Point2f};
use vm_wasm::contour_primitives::{self, ContourPrimitivesConfig, ContourPrimitivesOutput};

#[derive(Debug, Serialize)]
pub struct EdgelDto {
    pub x: f32,
    pub y: f32,
    pub nx: f32,
    pub ny: f32,
    pub strength: f32,
}

/// `contour_primitives` output, plus the edge points the viewport draws.
#[derive(Debug, Serialize)]
pub struct EdgesContoursResult {
    #[serde(flatten)]
    pub contours: ContourPrimitivesOutput,
    pub edgels: Vec<EdgelDto>,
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
pub struct RibbonParams {
    pub prior: Vec<[f32; 2]>,
    pub light_ribbon: bool,
    pub min_width: f32,
    pub max_width: f32,
    pub spacing: f32,
    pub clearance: f32,
    pub coupled: bool,
}

#[derive(Debug, Serialize)]
pub struct RibbonStationDto {
    pub x: f32,
    pub y: f32,
    pub hit: bool,
    pub width: Option<f32>,
    pub left: Option<[f32; 2]>,
    pub right: Option<[f32; 2]>,
    pub reason: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct RibbonResult {
    pub support: f32,
    pub longest_gap: f32,
    pub n_used: usize,
    pub center_rms: Option<f32>,
    pub width_mean: Option<f32>,
    pub width_std: Option<f32>,
    pub stations: Vec<RibbonStationDto>,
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
    let mut dst = Image::empty();
    let r = (param.round().max(0.0) as usize).min(45);

    match op {
        "original" => return Ok(pixels.to_vec()),
        "box_mean" => {
            ws.box_mean_into(&img, r, &mut dst)
                .map_err(|e| format!("{e:?}"))?;
        }
        "binomial" => {
            let order = ((r.max(1) * 2).min(12)) & !1;
            ws.binomial_into(&img, order, &mut dst)
                .map_err(|e| format!("{e:?}"))?;
        }
        "gaussian" => {
            let sigma = param.clamp(0.3, 12.0);
            let out_f32 = ws
                .gaussian_with_border(&img, sigma, BorderMode::Reflect101)
                .map_err(|e| format!("{e:?}"))?;
            return Ok(out_f32
                .data()
                .iter()
                .map(|&v| v.clamp(0.0, 255.0).round() as u8)
                .collect());
        }
        "median" => {
            ws.median_into(&img, r, &mut dst)
                .map_err(|e| format!("{e:?}"))?;
        }
        "erode_gray" => {
            ws.erode_gray_into(&img, r, &mut dst)
                .map_err(|e| format!("{e:?}"))?;
        }
        "dilate_gray" => {
            ws.dilate_gray_into(&img, r, &mut dst)
                .map_err(|e| format!("{e:?}"))?;
        }
        "open_gray" => {
            ws.open_gray_into(&img, r, &mut dst)
                .map_err(|e| format!("{e:?}"))?;
        }
        "close_gray" => {
            ws.close_gray_into(&img, r, &mut dst)
                .map_err(|e| format!("{e:?}"))?;
        }
        "morph_gradient" => {
            ws.morph_gradient_into(&img, r, &mut dst)
                .map_err(|e| format!("{e:?}"))?;
        }
        "top_hat" => {
            ws.top_hat_into(&img, r, &mut dst)
                .map_err(|e| format!("{e:?}"))?;
        }
        "black_hat" => {
            ws.black_hat_into(&img, r, &mut dst)
                .map_err(|e| format!("{e:?}"))?;
        }
        other => return Err(format!("unknown filter op: {other}")),
    }

    Ok(dst.data().to_vec())
}

/// The `contour_primitives` tool, with a thinned list of its edge points.
pub fn run_edges_contours(
    pixels: &[u8],
    w: usize,
    h: usize,
    config: &ContourPrimitivesConfig,
) -> Result<EdgesContoursResult, String> {
    let img = image_u8(pixels, w, h)?;
    let (contours, edgels) = contour_primitives::run_with_edgels(img.as_view(), config)?;
    // Downsample visual edgel list only when dense so JSON stays lightweight in browser.
    let stride = (edgels.len() / 2500).max(1);
    let edgels = edgels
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
    Ok(EdgesContoursResult { contours, edgels })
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
                img.as_view(),
                &AdaptiveThreshConfig {
                    radius: params.adaptive_radius.clamp(1, 60),
                    offset: params.adaptive_offset,
                },
            )
            .map_err(|e| e.to_string())?;
            (m, 0u8)
        }
        "edge_regions" => {
            let mut det = Edge2DDetector::new();
            let edgels = det
                .detect(img.as_view(), &Edge2DConfig::default())
                .map_err(|e| e.to_string())?;
            let graph = build_graph_from_edgels(w, h, &edgels, &ContourBuildConfig::default());
            let reg = grow_regions(
                &graph,
                &RegionGrowConfig {
                    min_area: params.min_area.max(10),
                    ..Default::default()
                },
            )
            .map_err(|e| e.to_string())?;
            let m_vec: Vec<u8> = reg
                .labels()
                .data()
                .iter()
                .map(|&v| if v > 0 { 255 } else { 0 })
                .collect();
            let m = Image::from_vec(w, h, m_vec).map_err(|e| format!("{e:?}"))?;
            (m, 0u8)
        }
        _ => {
            let t = otsu_threshold(img.as_view());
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
        "erode" => erode_binary(mask.as_view(), &se),
        "dilate" => dilate_binary(mask.as_view(), &se),
        "open" => open_binary(mask.as_view(), &se),
        "close" => close_binary(mask.as_view(), &se),
        "thin" => thin_binary(mask.as_view()),
        _ => mask,
    };

    let cc = label_components(mask.as_view(), Connectivity::C8);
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
    let edge_cfg = Edge2DConfig {
        hysteresis: Hysteresis::Manual {
            low: params.low_thresh.min(params.high_thresh),
            high: params.low_thresh.max(params.high_thresh),
        },
        ..Default::default()
    };
    let edgels = det
        .detect(img.as_view(), &edge_cfg)
        .map_err(|e| e.to_string())?;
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

/// Track a ribbon from a nominal prior polyline.
pub fn run_ribbon(
    pixels: &[u8],
    w: usize,
    h: usize,
    params: &RibbonParams,
) -> Result<RibbonResult, String> {
    if params.prior.len() < 2 {
        return Err("ribbon prior needs at least 2 points".to_string());
    }
    let img = image_u8(pixels, w, h)?;
    let prior: Vec<Point2f> = params
        .prior
        .iter()
        .map(|&[x, y]| Point2f::new(x, y))
        .collect();
    let mut cfg = RibbonConfig::default();
    cfg.polarity = if params.light_ribbon {
        RibbonPolarity::Light
    } else {
        RibbonPolarity::Dark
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
        RibbonPairing::Coupled(RibbonCoupling::default())
    } else {
        RibbonPairing::PerStation
    };

    let prior = Curve::open(prior).map_err(|e| format!("{e:?}"))?;
    let mut tracker = RibbonTracker::new(cfg).map_err(|e| format!("{e:?}"))?;
    let tracked = tracker
        .track(img.as_view(), &prior, None)
        .map_err(|e| format!("{e:?}"))?;

    let stations = tracked
        .samples
        .iter()
        .map(|s| match s.hit {
            Ok(hit) => RibbonStationDto {
                x: s.point.x,
                y: s.point.y,
                hit: true,
                width: Some(hit.pair.width),
                left: Some([hit.pair.first.p.x, hit.pair.first.p.y]),
                right: Some([hit.pair.second.p.x, hit.pair.second.p.y]),
                reason: None,
            },
            Err(rej) => RibbonStationDto {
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

    Ok(RibbonResult {
        support: tracked.summary.support,
        longest_gap: tracked.summary.longest_gap,
        n_used: tracked.summary.stats.map_or(0, |s| s.n_used),
        center_rms: tracked.summary.stats.map(|s| s.center_rms),
        width_mean: tracked.summary.stats.map(|s| s.width_mean),
        width_std: tracked.summary.stats.map(|s| s.width_std),
        stations,
    })
}
