//! `mosaic`, `mosaic_image`, `mosaic_source_id` — native Rust counterpart of
//! `lab/backend/src/vm_lab/routers/mosaic.py`.
//!
//! Composites calibrated cameras' rectified views of a plane using the **no-blending, nearest-camera-centre priority** rule: each pixel picks the valid
//! camera whose reprojection lands closest to its principal point (ties broken by camera order).

use std::collections::HashMap;
use std::io::Cursor;
use std::sync::{Mutex, OnceLock};

use serde::{Deserialize, Serialize};
use vision_metrology::metric::{
    CameraModel, Plane3, PlaneGrid, Pose3, pixel_to_plane, plane_grid_map, plane_to_pixel,
    undistort_pixel,
};
use vision_metrology::warp::Interp;
use vm_primitives::{BorderMode, Point2f, Point3f, Vec3f};

use super::measure::plane_from;
use crate::error::{AppError, AppResult, not_found};
use crate::state::AppState;
use crate::types::PlaneIn;

const UNCOVERED_FILL: u8 = 30;
const BORDER_SAMPLES: usize = 40;
const AUTO_TARGET_W: usize = 800;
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

/// The pose of the plane's own frame, whose axes are those `pixel_to_plane` reports
/// coordinates in. `plane_grid_map` and `plane_to_pixel` know only `z = 0`, and in this frame
/// the plane is that. `tests/mosaic.rs` holds the two together.
fn reference_from_plane(plane: &Plane3) -> Pose3 {
    let n = plane.n;
    let seed = if n.x.abs() > 0.9 {
        Vec3f::y()
    } else {
        Vec3f::x()
    };
    let u = (seed - n * seed.dot(&n)).normalize();
    let mut pose = Pose3::face_towards(&Point3f::origin(), &Point3f::from(n), &n.cross(&u));
    pose.translation.vector = n * -plane.d;
    pose
}

/// Zero-mean normalised correlation of two views over the pixels that both cover.
fn overlap(a: (&[u8], &[u8]), b: (&[u8], &[u8])) -> (usize, Option<f64>) {
    let both = || {
        a.0.iter()
            .zip(b.0)
            .zip(a.1.iter().zip(b.1))
            .filter(|(_, masks)| *masks == (&255, &255))
            .map(|((&x, &y), _)| (f64::from(x), f64::from(y)))
    };
    let n = both().count();
    let (sum_a, sum_b) = both().fold((0.0, 0.0), |s, (x, y)| (s.0 + x, s.1 + y));
    let (mean_a, mean_b) = (sum_a / n as f64, sum_b / n as f64);
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (x, y) in both().map(|(x, y)| (x - mean_a, y - mean_b)) {
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    let spread = (aa * bb).sqrt();
    (n, (spread > 0.0).then_some(ab / spread))
}

/// The border pixel, or, where the lens model does not cover it, the last covered pixel on the
/// way to it from the principal point. Only the lens counts here, not the horizon: samples
/// from inside the image would lie anywhere up to infinity on a plane seen across it.
fn covered(cam: &CameraModel, max: Point2f, border: Point2f) -> Point2f {
    let k = &cam.intrinsics;
    let (cx, cy) = (k.cx.max(0.0).min(max.x), k.cy.max(0.0).min(max.y));
    let at = |t: f32| Point2f::new(cx + t * (border.x - cx), cy + t * (border.y - cy));
    let seen = |t: f32| undistort_pixel(cam, at(t)).x.is_finite();
    if seen(1.0) {
        return border;
    }
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..20 {
        let mid = 0.5 * (lo + hi);
        if seen(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    at(lo)
}

/// The grid that covers every camera's own image border on the plane, plus a small margin.
/// Where the lens model does not reach the border, as with a strong barrel lens, the edge of
/// what it covers counts.
fn auto_fit_grid(
    cams: &[(CameraModel, Pose3)],
    shapes: &[(usize, usize)],
) -> AppResult<(Point2f, f32, usize, usize)> {
    let plane = Plane3::xy();
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut any = false;

    for ((cam, pose), &(w, h)) in cams.iter().zip(shapes.iter()) {
        if w == 0 || h == 0 {
            continue;
        }
        let max_u = (w - 1) as f32;
        let max_v = (h - 1) as f32;
        let at = |i: usize| i as f32 / (BORDER_SAMPLES - 1) as f32;
        let border = (0..BORDER_SAMPLES).flat_map(|i| {
            let (u, v) = (at(i) * max_u, at(i) * max_v);
            [(u, 0.0), (u, max_v), (0.0, v), (max_u, v)]
        });
        for (u, v) in border {
            let px = covered(cam, Point2f::new(max_u, max_v), Point2f::new(u, v));
            let on_plane = pixel_to_plane(cam, pose, &plane, px);
            let Some(pt) = on_plane.filter(|p| p.x.is_finite() && p.y.is_finite()) else {
                continue;
            };
            min_x = min_x.min(pt.x);
            max_x = max_x.max(pt.x);
            min_y = min_y.min(pt.y);
            max_y = max_y.max(pt.y);
            any = true;
        }
    }

    if !any {
        return Err(AppError(
            "none of the requested cameras sees the plane -- check the plane and the \
             calibration, or pass a full grid: origin_mm, mm_per_px, width and height"
                .to_string(),
        ));
    }

    let margin_x = 0.02 * (max_x - min_x).max(1.0);
    let margin_y = 0.02 * (max_y - min_y).max(1.0);
    let x0 = min_x - margin_x;
    let x1 = max_x + margin_x;
    let y0 = min_y - margin_y;
    let y1 = max_y + margin_y;

    let width_mm = (x1 - x0).max(1e-6);
    let mm_per_px = width_mm / AUTO_TARGET_W as f32;
    let w = AUTO_TARGET_W;
    let h = ((y1 - y0) / mm_per_px).round().max(1.0) as usize;
    Ok((Point2f::new(x0, y0), mm_per_px, w, h))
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

    let from_plane = reference_from_plane(&plane_from(&req.plane)?);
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
            let (origin, mm_per_px, w, h) = auto_fit_grid(&cams, &shapes)?;
            (
                g.origin_mm.map_or(origin, |[x, y]| Point2f::new(x, y)),
                g.mm_per_px.unwrap_or(mm_per_px),
                g.width.unwrap_or(w),
                g.height.unwrap_or(h),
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
    let c_count = cams.len();
    let mut rectified: Vec<Vec<u8>> = Vec::with_capacity(c_count);
    let mut masks: Vec<Vec<u8>> = Vec::with_capacity(c_count);
    let mut dists: Vec<Vec<f64>> = Vec::with_capacity(c_count);

    for ((cam, pose), img) in cams.iter().zip(imgs.iter()) {
        let map = plane_grid_map(cam, pose, &grid);
        let mut dst = vec![0u8; n_pix];
        let mut mask = vec![0u8; n_pix];
        map.apply_with_mask(
            img.as_view(),
            &mut dst,
            &mut mask,
            Interp::Bilinear,
            BorderMode::Constant(UNCOVERED_FILL),
        )
        .map_err(|e| AppError(format!("mosaic warp: {e}")))?;
        rectified.push(dst);
        masks.push(mask);

        let (cx, cy) = (cam.intrinsics.cx as f64, cam.intrinsics.cy as f64);
        let mut d_vec = vec![f64::INFINITY; n_pix];
        for gy in 0..h {
            let py_mm = origin.y + gy as f32 * mm_per_px;
            for gx in 0..w {
                let px_mm = origin.x + gx as f32 * mm_per_px;
                if let Some(p) = plane_to_pixel(cam, pose, Point2f::new(px_mm, py_mm)) {
                    d_vec[gy * w + gx] = (p.x as f64 - cx).hypot(p.y as f64 - cy);
                }
            }
        }
        dists.push(d_vec);
    }

    let mut overlaps = Vec::new();
    for i in 0..c_count {
        for j in i + 1..c_count {
            let (pixels, zncc) = overlap((&rectified[i], &masks[i]), (&rectified[j], &masks[j]));
            if pixels > 0 {
                overlaps.push(MosaicOverlapOut {
                    camera_a: req.cameras[i].camera_index,
                    camera_b: req.cameras[j].camera_index,
                    pixels,
                    zncc,
                });
            }
        }
    }

    let mut mosaic_buf = vec![UNCOVERED_FILL; n_pix];
    let mut feather_buf = vec![UNCOVERED_FILL; n_pix];
    let mut source_id_buf = vec![255u8; n_pix];
    let mut per_cam_counts = vec![0usize; c_count];
    let mut union_count = 0usize;
    let mut overlap_count = 0usize;
    let mut disparities = Vec::new();

    for idx in 0..n_pix {
        let mut best_cam = usize::MAX;
        let mut best_dist = f64::INFINITY;
        let mut weight_sum = 0.0_f64;
        let mut weighted_val = 0.0_f64;
        let mut n_valid = 0usize;
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;

        for c in 0..c_count {
            if masks[c][idx] == 255 {
                n_valid += 1;
                per_cam_counts[c] += 1;
                let val = rectified[c][idx] as f64;
                lo = lo.min(val);
                hi = hi.max(val);
                let d = dists[c][idx];
                if d < best_dist || best_cam == usize::MAX {
                    best_dist = d;
                    best_cam = c;
                }
                let wt = if d.is_finite() { 1.0 / (d + 1.0) } else { 0.0 };
                weight_sum += wt;
                weighted_val += wt * val;
            }
        }

        if n_valid > 0 {
            union_count += 1;
            mosaic_buf[idx] = rectified[best_cam][idx];
            source_id_buf[idx] = best_cam as u8;
            if weight_sum > 0.0 {
                feather_buf[idx] = (weighted_val / weight_sum).round().clamp(0.0, 255.0) as u8;
            } else {
                feather_buf[idx] = mosaic_buf[idx];
            }
            if n_valid >= 2 {
                overlap_count += 1;
                disparities.push(hi - lo);
            }
        }
    }

    disparities.sort_by(f64::total_cmp);
    let p50 = percentile_linear(&disparities, 50.0);
    let p95 = percentile_linear(&disparities, 95.0);

    let mut rgb = vec![0u8; n_pix * 3];
    for idx in 0..n_pix {
        let sid = source_id_buf[idx];
        if sid == 255 {
            rgb[idx * 3] = 24;
            rgb[idx * 3 + 1] = 24;
            rgb[idx * 3 + 2] = 28;
        } else {
            let color = PALETTE[(sid as usize) % PALETTE.len()];
            let k = mosaic_buf[idx] as f64 / 255.0;
            for ch in 0..3 {
                rgb[idx * 3 + ch] = (color[ch] as f64 * k).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    let cached = CachedMosaic {
        mosaic_png: encode_luma_png(w, h, mosaic_buf)?,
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
