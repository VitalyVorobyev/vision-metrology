//! `preprocess`, `preprocess_image`, `preprocess_save` — native Rust counterpart
//! of `lab/backend/src/vm_lab/routers/preprocess.py`.

use std::collections::{HashMap, VecDeque};
use std::io::Cursor;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use vision_metrology::prelude::*;
use vm_primitives::filter::{
    binomial_with_border, black_hat_with_border, box_mean_with_border, close_gray_with_border,
    dilate_gray_with_border, erode_gray_with_border, gaussian_with_border, median_with_border,
    morph_gradient_with_border, open_gray_with_border, top_hat_with_border,
};

use crate::commands::images;
use crate::error::{AppError, AppResult, not_found};
use crate::state::AppState;
use crate::types::ImageOut;

const MAX_CACHE: usize = 64;

#[derive(Debug, Clone, Deserialize)]
pub struct PreprocessRequest {
    pub image_id: String,
    pub op: String,
    #[serde(default = "default_radius")]
    pub radius: usize,
    #[serde(default = "default_sigma")]
    pub sigma: f32,
    #[serde(default = "default_order")]
    pub order: u8,
    #[serde(default = "default_border")]
    pub border: String,
    #[serde(default)]
    pub constant_value: u8,
    #[serde(default = "default_se")]
    pub structuring_element: String,
    #[serde(default)]
    pub threshold: Option<u8>,
}

fn default_radius() -> usize {
    2
}
fn default_sigma() -> f32 {
    1.2
}
fn default_order() -> u8 {
    4
}
fn default_border() -> String {
    "clamp".to_string()
}
fn default_se() -> String {
    "square".to_string()
}

#[derive(Debug, Clone, Serialize)]
pub struct PreprocessResponse {
    pub result_id: String,
    pub op: String,
    pub width: usize,
    pub height: usize,
    pub elapsed_ms: f64,
    pub threshold_used: Option<u8>,
    pub min_value: f64,
    pub max_value: f64,
    pub mean_value: f64,
    pub image_url: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct PreprocessSaveRequest {
    #[serde(default)]
    pub filename: Option<String>,
}

#[derive(Default)]
struct PreprocessCache {
    next_id: u64,
    order: VecDeque<String>,
    items: HashMap<String, (Vec<u8>, String)>,
}

static PREPROCESS_CACHE: OnceLock<Mutex<PreprocessCache>> = OnceLock::new();

fn cache() -> &'static Mutex<PreprocessCache> {
    PREPROCESS_CACHE.get_or_init(|| Mutex::new(PreprocessCache::default()))
}

fn put_cache(png: Vec<u8>, suggested_name: String) -> String {
    let mut guard = cache().lock().expect("preprocess cache poisoned");
    guard.next_id += 1;
    let id = format!("pre-{}", guard.next_id);
    guard.order.push_back(id.clone());
    guard.items.insert(id.clone(), (png, suggested_name));
    while guard.order.len() > MAX_CACHE {
        if let Some(old) = guard.order.pop_front() {
            guard.items.remove(&old);
        }
    }
    id
}

fn parse_border_u8(kind: &str, val: u8) -> AppResult<BorderMode<u8>> {
    match kind {
        "clamp" => Ok(BorderMode::Clamp),
        "reflect101" => Ok(BorderMode::Reflect101),
        "constant" => Ok(BorderMode::Constant(val)),
        other => Err(AppError(format!("invalid border mode: {other}"))),
    }
}

fn parse_se(shape: &str, radius: usize) -> AppResult<StructuringElement> {
    match shape {
        "square" => Ok(StructuringElement::Square(radius)),
        "disk" => Ok(StructuringElement::Disk(radius)),
        other => Err(AppError(format!("invalid structuring element: {other}"))),
    }
}

fn encode_u8_png(img: &Image<u8>) -> AppResult<Vec<u8>> {
    let buf =
        image::GrayImage::from_raw(img.width() as u32, img.height() as u32, img.data().to_vec())
            .ok_or_else(|| AppError("invalid grayscale dimensions".to_string()))?;
    let mut out = Vec::new();
    buf.write_to(&mut Cursor::new(&mut out), image::ImageFormat::Png)
        .map_err(|e| AppError(format!("encoding png: {e}")))?;
    Ok(out)
}

fn stats_u8(data: &[u8]) -> (f64, f64, f64) {
    if data.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut min_v = u8::MAX;
    let mut max_v = u8::MIN;
    let mut sum = 0u64;
    for &px in data {
        min_v = min_v.min(px);
        max_v = max_v.max(px);
        sum += u64::from(px);
    }
    (
        f64::from(min_v),
        f64::from(max_v),
        sum as f64 / data.len() as f64,
    )
}

fn stats_f32(data: &[f32]) -> (f64, f64, f64) {
    if data.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut sum = 0.0f64;
    for &px in data {
        let v = f64::from(px);
        min_v = min_v.min(v);
        max_v = max_v.max(v);
        sum += v;
    }
    (min_v, max_v, sum / data.len() as f64)
}

pub fn preprocess(state: &AppState, req: PreprocessRequest) -> AppResult<PreprocessResponse> {
    let filename = {
        let images = state.images.lock().expect("images mutex poisoned");
        images
            .get(&req.image_id)
            .ok_or_else(|| not_found("image", &req.image_id))?
            .filename
            .clone()
    };
    let img = state.decoded(&req.image_id)?;
    let border = parse_border_u8(&req.border, req.constant_value)?;
    let mut threshold_used = None;

    if req.op == "binomial" && (!req.order.is_multiple_of(2) || !(2..=12).contains(&req.order)) {
        return Err(AppError(
            "binomial order must be an even integer in 2..=12".to_string(),
        ));
    }

    let t0 = Instant::now();
    let (disp, (min_value, max_value, mean_value)) = match req.op.as_str() {
        "box_mean" => {
            let out = box_mean_with_border(img.as_ref(), req.radius, border)?;
            let st = stats_u8(out.data());
            (out, st)
        }
        "binomial" => {
            let out = binomial_with_border(img.as_ref(), req.order.into(), border)?;
            let st = stats_u8(out.data());
            (out, st)
        }
        "gaussian" => {
            let b_f32 = match req.border.as_str() {
                "clamp" => BorderMode::Clamp,
                "reflect101" => BorderMode::Reflect101,
                "constant" => BorderMode::Constant(f32::from(req.constant_value)),
                other => return Err(AppError(format!("invalid border mode: {other}"))),
            };
            let out = gaussian_with_border(img.as_ref(), req.sigma, b_f32)?;
            let st = stats_f32(out.data());
            let u8_data = out
                .data()
                .iter()
                .map(|&v| v.round().clamp(0.0, 255.0) as u8)
                .collect();
            (Image::from_vec(out.width(), out.height(), u8_data)?, st)
        }
        "median" => {
            let out = median_with_border(img.as_ref(), req.radius, border)?;
            let st = stats_u8(out.data());
            (out, st)
        }
        "erode_gray" => {
            let out = erode_gray_with_border(img.as_ref(), req.radius, border)?;
            let st = stats_u8(out.data());
            (out, st)
        }
        "dilate_gray" => {
            let out = dilate_gray_with_border(img.as_ref(), req.radius, border)?;
            let st = stats_u8(out.data());
            (out, st)
        }
        "open_gray" => {
            let out = open_gray_with_border(img.as_ref(), req.radius, border)?;
            let st = stats_u8(out.data());
            (out, st)
        }
        "close_gray" => {
            let out = close_gray_with_border(img.as_ref(), req.radius, border)?;
            let st = stats_u8(out.data());
            (out, st)
        }
        "morph_gradient" => {
            let out = morph_gradient_with_border(img.as_ref(), req.radius, border)?;
            let st = stats_u8(out.data());
            (out, st)
        }
        "top_hat" => {
            let out = top_hat_with_border(img.as_ref(), req.radius, border)?;
            let st = stats_u8(out.data());
            (out, st)
        }
        "black_hat" => {
            let out = black_hat_with_border(img.as_ref(), req.radius, border)?;
            let st = stats_u8(out.data());
            (out, st)
        }
        "erode_binary" | "dilate_binary" | "open_binary" | "close_binary" | "thin_binary"
        | "chamfer_distance" => {
            let t = req
                .threshold
                .unwrap_or_else(|| otsu_threshold(img.as_ref()));
            threshold_used = Some(t);
            let mask = threshold_binary(img.as_ref(), t);
            let se = parse_se(&req.structuring_element, req.radius)?;
            match req.op.as_str() {
                "erode_binary" => {
                    let out = erode_binary(&mask, &se);
                    let st = stats_u8(out.data());
                    (out, st)
                }
                "dilate_binary" => {
                    let out = dilate_binary(&mask, &se);
                    let st = stats_u8(out.data());
                    (out, st)
                }
                "open_binary" => {
                    let out = open_binary(&mask, &se);
                    let st = stats_u8(out.data());
                    (out, st)
                }
                "close_binary" => {
                    let out = close_binary(&mask, &se);
                    let st = stats_u8(out.data());
                    (out, st)
                }
                "thin_binary" => {
                    let out = thin_binary(&mask);
                    let st = stats_u8(out.data());
                    (out, st)
                }
                "chamfer_distance" => {
                    let out = chamfer_distance(&mask);
                    let st = stats_f32(out.data());
                    let span = st.1 - st.0;
                    let u8_data = if span > 1e-6 {
                        out.data()
                            .iter()
                            .map(|&v| {
                                ((f64::from(v) - st.0) * (255.0 / span))
                                    .round()
                                    .clamp(0.0, 255.0) as u8
                            })
                            .collect()
                    } else {
                        vec![0u8; out.width() * out.height()]
                    };
                    (Image::from_vec(out.width(), out.height(), u8_data)?, st)
                }
                _ => unreachable!(),
            }
        }
        other => return Err(AppError(format!("unsupported preprocess op: {other}"))),
    };

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let width = disp.width();
    let height = disp.height();
    let stem = filename
        .rsplit_once('.')
        .map_or(filename.as_str(), |(s, _)| s);
    let png = encode_u8_png(&disp)?;
    let result_id = put_cache(png, format!("{stem}_{}.png", req.op));

    Ok(PreprocessResponse {
        image_url: format!("preprocess:{result_id}"),
        result_id,
        op: req.op,
        width,
        height,
        elapsed_ms,
        threshold_used,
        min_value,
        max_value,
        mean_value,
    })
}

pub fn preprocess_image(result_id: &str) -> AppResult<Vec<u8>> {
    let guard = cache().lock().expect("preprocess cache poisoned");
    guard
        .items
        .get(result_id)
        .map(|(png, _)| png.clone())
        .ok_or_else(|| not_found("preprocess result", result_id))
}

pub fn preprocess_save(
    state: &AppState,
    result_id: &str,
    req: Option<PreprocessSaveRequest>,
) -> AppResult<ImageOut> {
    let (png, default_name) = {
        let guard = cache().lock().expect("preprocess cache poisoned");
        guard
            .items
            .get(result_id)
            .cloned()
            .ok_or_else(|| not_found("preprocess result", result_id))?
    };
    let custom = req.and_then(|r| r.filename).unwrap_or_default();
    let filename = if custom.trim().is_empty() {
        default_name
    } else {
        custom.trim().to_string()
    };
    images::images_upload(state, filename, &png)
}
