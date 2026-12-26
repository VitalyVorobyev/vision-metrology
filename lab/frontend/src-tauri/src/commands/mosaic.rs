//! `mosaic`, `mosaic_image`, `mosaic_source_id` — native Rust counterpart of
//! `lab/backend/src/vm_lab/routers/mosaic.py`.
//!
//! `metric::mosaic` takes each pixel from the camera that reads it closest to its principal point.

use std::collections::HashMap;
use std::io::Cursor;
use std::sync::{Mutex, OnceLock};

use serde::{Deserialize, Serialize};
use vision_metrology::corr::masked_zncc;
use vision_metrology::metric::{self, PlaneGrid};
use vm_primitives::Point2f;

use super::measure::plane_from;
use crate::error::{AppError, AppResult, not_found};
use crate::state::AppState;
use crate::types::PlaneIn;

const UNCOVERED_FILL: u8 = 30;
/// The grid fitted to the cameras' footprints: its width in pixels, and its margin on each side
/// as a share of the footprint.
const AUTO_TARGET_W: usize = 800;
const AUTO_MARGIN: f32 = 0.02;
const PALETTE: [[u8; 3]; 6] = [
    [80, 140, 255],
    [255, 160, 60],
    [90, 220, 120],
    [230, 90, 200],
    [240, 220, 60],
    [120, 200, 230],
];

#[derive(Debug, Clone, Deserialize)]
pub struct MosaicCameraIn {
    pub camera_index: usize,
    pub image_id: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct MosaicGridIn {
    pub origin_mm: Option<[f32; 2]>,
    pub mm_per_px: Option<f32>,
    pub width: Option<usize>,
    pub height: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MosaicRequest {
    pub calibration_id: String,
    pub cameras: Vec<MosaicCameraIn>,
    /// The plane to composite on; the grid is in its own coordinates.
    #[serde(default)]
    pub plane: PlaneIn,
    #[serde(default)]
    pub grid: MosaicGridIn,
}

#[derive(Debug, Clone, Serialize)]
pub struct MosaicCameraCoverageOut {
    pub camera_index: usize,
    pub image_id: String,
    pub coverage_fraction: f64,
}

/// How well two views agree where both cover the grid. `zncc` is `None` when one of them has
/// no contrast there.
#[derive(Debug, Clone, Serialize)]
pub struct MosaicOverlapOut {
    pub camera_a: usize,
    pub camera_b: usize,
    pub pixels: usize,
    pub zncc: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MosaicResponse {
    pub id: String,
    pub width: usize,
    pub height: usize,
    pub origin_mm: [f32; 2],
    pub mm_per_px: f32,
    pub image_url: String,
    pub source_id_url: String,
    pub cameras: Vec<MosaicCameraCoverageOut>,
    pub union_coverage_fraction: f64,
    pub overlap_fraction: f64,
    pub seam_disparity_p50: Option<f64>,
    pub seam_disparity_p95: Option<f64>,
    /// Every pair of cameras that share a pixel.
    pub overlaps: Vec<MosaicOverlapOut>,
}

struct CachedMosaic {
    mosaic_png: Vec<u8>,
    feather_png: Vec<u8>,
    source_id_png: Vec<u8>,
}

#[derive(Default)]
struct MosaicStore {
    next_id: u64,
    items: HashMap<String, CachedMosaic>,
}

static MOSAIC_CACHE: OnceLock<Mutex<MosaicStore>> = OnceLock::new();

fn cache() -> &'static Mutex<MosaicStore> {
    MOSAIC_CACHE.get_or_init(|| Mutex::new(MosaicStore::default()))
}

fn percentile_linear(sorted: &[f64], p: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    if sorted.len() == 1 {
        return Some(sorted[0]);
    }
    let idx = (p / 100.0) * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    Some(sorted[lo] * (1.0 - frac) + sorted[hi] * frac)
}

fn encode_luma_png(w: usize, h: usize, data: Vec<u8>) -> AppResult<Vec<u8>> {
    let img = image::GrayImage::from_raw(w as u32, h as u32, data)
        .ok_or_else(|| AppError("invalid mosaic grayscale buffer".to_string()))?;
    let mut buf = Vec::new();
    img.write_to(&mut Cursor::new(&mut buf), image::ImageFormat::Png)?;
    Ok(buf)
}

fn encode_rgb_png(w: usize, h: usize, data: Vec<u8>) -> AppResult<Vec<u8>> {
    let img = image::RgbImage::from_raw(w as u32, h as u32, data)
        .ok_or_else(|| AppError("invalid mosaic RGB buffer".to_string()))?;
    let mut buf = Vec::new();
    img.write_to(&mut Cursor::new(&mut buf), image::ImageFormat::Png)?;
    Ok(buf)
}

pub fn mosaic(state: &AppState, req: MosaicRequest) -> AppResult<MosaicResponse> {
    if req.cameras.len() < 2 {
        return Err(AppError(
            "at least 2 cameras are required for a mosaic".to_string(),
        ));
    }

    let cal_cameras = {
        let cals = state
            .calibrations
            .lock()
            .expect("calibrations mutex poisoned");
        let entry = cals
            .get(&req.calibration_id)
            .ok_or_else(|| not_found("calibration", &req.calibration_id))?;
        req.cameras
            .iter()
            .map(|c| entry.camera(c.camera_index))
            .collect::<AppResult<Vec<_>>>()?
    };

    let from_plane = plane_from(&req.plane)?.reference_from_plane();
    let mut cams = Vec::with_capacity(req.cameras.len());
    let mut imgs = Vec::with_capacity(req.cameras.len());
    for (c, (camera, pose)) in req.cameras.iter().zip(cal_cameras) {
        cams.push((camera, pose * from_plane));
        imgs.push(state.decoded(&c.image_id)?);
    }

    let g = &req.grid;
    let (origin, mm_per_px, w, h) = match (g.origin_mm, g.mm_per_px, g.width, g.height) {
        (Some([x, y]), Some(mm_per_px), Some(w), Some(h)) => (Point2f::new(x, y), mm_per_px, w, h),
        _ => {
            let shapes: Vec<_> = imgs.iter().map(|i| (i.width(), i.height())).collect();
            let auto = PlaneGrid::covering(&cams, &shapes, AUTO_MARGIN, AUTO_TARGET_W);
            let auto = auto.map_err(|_| {
                AppError(
                    "none of the requested cameras sees the plane -- check the plane and the \
                     calibration, or pass a full grid: origin_mm, mm_per_px, width and height"
                        .to_string(),
                )
            })?;
            (
                g.origin_mm
                    .map_or(auto.origin_mm, |[x, y]| Point2f::new(x, y)),
                g.mm_per_px.unwrap_or(auto.mm_per_px),
                g.width.unwrap_or(auto.w),
                g.height.unwrap_or(auto.h),
            )
        }
    };
    if mm_per_px <= 0.0 || !mm_per_px.is_finite() {
        return Err(AppError("mm_per_px must be positive".to_string()));
    }
    let (w, h) = (w.clamp(1, 2000), h.clamp(1, 2000));

    let grid = PlaneGrid {
        origin_mm: origin,
        mm_per_px,
        w,
        h,
    };

    let n_pix = w * h;
    let views: Vec<_> = imgs.iter().map(|img| img.as_view()).collect();
    let composed = metric::mosaic(&cams, &views, &grid, UNCOVERED_FILL)
        .map_err(|e| AppError(format!("mosaic: {e}")))?;
    let (views, source) = (&composed.views, composed.source.data());

    let mut overlaps = Vec::new();
    for (i, a) in views.iter().enumerate() {
        for (j, b) in views.iter().enumerate().skip(i + 1) {
            let (on_a, on_b) = (a.mask.as_view(), b.mask.as_view());
            let agreement = masked_zncc(&a.image, &b.image, Some(&on_a), Some(&on_b))
                .map_err(|e| AppError(format!("mosaic: {e}")))?;
            if agreement.pixels > 0 {
                overlaps.push(MosaicOverlapOut {
                    camera_a: req.cameras[i].camera_index,
                    camera_b: req.cameras[j].camera_index,
                    pixels: agreement.pixels,
                    zncc: agreement.zncc,
                });
            }
        }
    }

    // What the views show together, for display and for the seam statistics.
    let mut feather_buf = vec![UNCOVERED_FILL; n_pix];
    let mut per_cam_counts = vec![0usize; views.len()];
    let (mut union_count, mut overlap_count) = (0usize, 0usize);
    let mut disparities = Vec::new();

    for (idx, feather) in feather_buf.iter_mut().enumerate() {
        let (mut weight_sum, mut weighted_val, mut n_valid) = (0.0_f64, 0.0_f64, 0usize);
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for (view, count) in views.iter().zip(&mut per_cam_counts) {
            if view.mask.data()[idx] == 255 {
                n_valid += 1;
                *count += 1;
                let val = f64::from(view.image.data()[idx]);
                (lo, hi) = (lo.min(val), hi.max(val));
                let weight = 1.0 / (f64::from(view.off_axis.data()[idx]) + 1.0);
                weight_sum += weight;
                weighted_val += weight * val;
            }
        }
        if n_valid > 0 {
            union_count += 1;
            *feather = (weighted_val / weight_sum).round().clamp(0.0, 255.0) as u8;
        }
        if n_valid >= 2 {
            overlap_count += 1;
            disparities.push(hi - lo);
        }
    }

    disparities.sort_by(f64::total_cmp);
    let p50 = percentile_linear(&disparities, 50.0);
    let p95 = percentile_linear(&disparities, 95.0);

    let mut rgb = vec![0u8; n_pix * 3];
    for idx in 0..n_pix {
        let sid = source[idx];
        if sid == 255 {
            rgb[idx * 3] = 24;
            rgb[idx * 3 + 1] = 24;
            rgb[idx * 3 + 2] = 28;
        } else {
            let color = PALETTE[(sid as usize) % PALETTE.len()];
            let k = composed.image.data()[idx] as f64 / 255.0;
            for ch in 0..3 {
                rgb[idx * 3 + ch] = (color[ch] as f64 * k).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    let cached = CachedMosaic {
        mosaic_png: encode_luma_png(w, h, composed.image.data().to_vec())?,
        feather_png: encode_luma_png(w, h, feather_buf)?,
        source_id_png: encode_rgb_png(w, h, rgb)?,
    };

    let mosaic_id = {
        let mut guard = cache().lock().expect("mosaic cache mutex poisoned");
        guard.next_id += 1;
        let id = format!("mosaic-{}", guard.next_id);
        guard.items.insert(id.clone(), cached);
        id
    };

    let cameras_out = req
        .cameras
        .iter()
        .enumerate()
        .map(|(i, c)| MosaicCameraCoverageOut {
            camera_index: c.camera_index,
            image_id: c.image_id.clone(),
            coverage_fraction: per_cam_counts[i] as f64 / n_pix.max(1) as f64,
        })
        .collect();

    Ok(MosaicResponse {
        id: mosaic_id.clone(),
        width: w,
        height: h,
        origin_mm: [origin.x, origin.y],
        mm_per_px,
        image_url: format!("mosaic:{mosaic_id}:plain"),
        source_id_url: format!("mosaic:{mosaic_id}:source_id"),
        cameras: cameras_out,
        union_coverage_fraction: union_count as f64 / n_pix.max(1) as f64,
        overlap_fraction: if union_count > 0 {
            overlap_count as f64 / union_count as f64
        } else {
            0.0
        },
        seam_disparity_p50: p50,
        seam_disparity_p95: p95,
        overlaps,
    })
}

pub fn mosaic_image(mosaic_id: &str, feather: bool) -> AppResult<Vec<u8>> {
    let guard = cache().lock().expect("mosaic cache mutex poisoned");
    let entry = guard
        .items
        .get(mosaic_id)
        .ok_or_else(|| not_found("mosaic", mosaic_id))?;
    Ok(if feather {
        entry.feather_png.clone()
    } else {
        entry.mosaic_png.clone()
    })
}

pub fn mosaic_source_id(mosaic_id: &str) -> AppResult<Vec<u8>> {
    let guard = cache().lock().expect("mosaic cache mutex poisoned");
    let entry = guard
        .items
        .get(mosaic_id)
        .ok_or_else(|| not_found("mosaic", mosaic_id))?;
    Ok(entry.source_id_png.clone())
}
