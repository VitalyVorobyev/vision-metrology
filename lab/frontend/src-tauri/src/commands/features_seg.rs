//! `features_segment`, `features_mask_image` — segmentation & blob features
//! native Rust counterpart of `lab/backend/src/vm_lab/routers/features.py`.

use std::collections::{HashMap, VecDeque};
use std::io::Cursor;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use vision_metrology::contour::build_graph_from_detector_output;
use vision_metrology::prelude::*;

use crate::error::{AppError, AppResult, not_found};
use crate::state::AppState;
use crate::types::OverlayPrimitiveOut;

const MAX_MASK_CACHE: usize = 32;
const BLOB_PALETTE: [[u8; 3]; 8] = [
    [91, 157, 255],
    [61, 220, 132],
    [242, 169, 61],
    [51, 198, 227],
    [255, 107, 107],
    [192, 132, 252],
    [250, 204, 21],
    [244, 114, 182],
];

#[derive(Debug, Clone, Deserialize)]
pub struct SegmentRequest {
    pub image_id: String,
    #[serde(default = "default_mode")]
    pub mode: String,
    #[serde(default = "default_thresh")]
    pub threshold: u8,
    #[serde(default)]
    pub invert: bool,
    #[serde(default = "default_radius")]
    pub radius: usize,
    #[serde(default = "default_offset")]
    pub offset: f32,
    #[serde(default = "default_max_gap")]
    pub max_gap: f32,
    #[serde(default = "default_conn")]
    pub connectivity: u8,
    #[serde(default = "default_min_area")]
    pub min_area: u32,
    #[serde(default = "default_morph_op")]
    pub morph_op: String,
    #[serde(default = "default_morph_r")]
    pub morph_radius: usize,
}

fn default_mode() -> String {
    "otsu".to_string()
}
fn default_thresh() -> u8 {
    128
}
fn default_radius() -> usize {
    15
}
fn default_offset() -> f32 {
    5.0
}
fn default_max_gap() -> f32 {
    2.0
}
fn default_conn() -> u8 {
    8
}
fn default_min_area() -> u32 {
    25
}
fn default_morph_op() -> String {
    "none".to_string()
}
fn default_morph_r() -> usize {
    1
}

#[derive(Debug, Clone, Serialize)]
pub struct BlobOut {
    pub label: u32,
    pub pixel_count: u32,
    pub cx: f32,
    pub cy: f32,
    pub bbox: [f32; 4],
    pub orientation_deg: f32,
    pub semi_major: f32,
    pub semi_minor: f32,
    pub elongation: f32,
    pub perimeter: f32,
    pub circularity: f32,
    pub solidity: f32,
    pub rectangularity: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct SegmentResponse {
    pub elapsed_ms: f64,
    pub threshold_used: Option<u8>,
    pub blob_count: usize,
    pub result_id: String,
    pub mask_url: String,
    pub blobs: Vec<BlobOut>,
    pub overlay: Vec<OverlayPrimitiveOut>,
}

#[derive(Default)]
struct MaskCache {
    next_id: u64,
    order: VecDeque<String>,
    items: HashMap<String, Vec<u8>>,
}

static MASK_CACHE: OnceLock<Mutex<MaskCache>> = OnceLock::new();

fn mask_cache() -> &'static Mutex<MaskCache> {
    MASK_CACHE.get_or_init(|| Mutex::new(MaskCache::default()))
}

fn put_mask(ccl: &CcLabel) -> AppResult<String> {
    let w = ccl.label_map.width();
    let h = ccl.label_map.height();
    let mut rgb = Vec::with_capacity(w * h * 3);
    for &lbl in ccl.label_map.data() {
        if lbl == 0 {
            rgb.extend_from_slice(&[12, 18, 32]);
        } else {
            let color = BLOB_PALETTE[((lbl - 1) as usize) % BLOB_PALETTE.len()];
            rgb.extend_from_slice(&color);
        }
    }
    let img = image::RgbImage::from_raw(w as u32, h as u32, rgb)
        .ok_or_else(|| AppError("invalid mask dimensions".to_string()))?;
    let mut png = Vec::new();
    img.write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png)
        .map_err(|e| AppError(format!("encoding mask png: {e}")))?;

    let mut guard = mask_cache().lock().expect("mask cache poisoned");
    guard.next_id += 1;
    let id = format!("mask-{}", guard.next_id);
    guard.order.push_back(id.clone());
    guard.items.insert(id.clone(), png);
    while guard.order.len() > MAX_MASK_CACHE {
        if let Some(old) = guard.order.pop_front() {
            guard.items.remove(&old);
        }
    }
    Ok(id)
}

pub fn features_segment(state: &AppState, req: SegmentRequest) -> AppResult<SegmentResponse> {
    let img = state.decoded(&req.image_id)?;
    let conn = if req.connectivity == 4 {
        Connectivity::C4
    } else {
        Connectivity::C8
    };

    let t0 = Instant::now();
    let mut threshold_used = None;

    let ccl = if req.mode == "region_grow" {
        let mut det = Edge2DDetector::new();
        let ccfg = ContourBuildConfig {
            connectivity: conn,
            ..Default::default()
        };
        let graph = build_graph_from_detector_output(
            img.as_ref(),
            &mut det,
            &Edge2DConfig::default(),
            &ccfg,
        );
        let rcfg = RegionGrowConfig {
            max_gap: req.max_gap,
            min_area: req.min_area,
        };
        let raw_labels = grow_regions(&graph, &rcfg);
        let mapped: Vec<u32> = raw_labels
            .data()
            .iter()
            .map(|&v| if v >= 0 { (v + 1) as u32 } else { 0 })
            .collect();
        let num_labels = mapped.iter().copied().max().unwrap_or(0);
        let label_map = Image::from_vec(raw_labels.width(), raw_labels.height(), mapped)?;
        CcLabel {
            label_map,
            num_labels,
        }
    } else {
        let mut mask = match req.mode.as_str() {
            "otsu" => {
                let t = otsu_threshold(img.as_ref());
                threshold_used = Some(t);
                threshold_binary(img.as_ref(), t)
            }
            "fixed" => {
                threshold_used = Some(req.threshold);
                threshold_binary(img.as_ref(), req.threshold)
            }
            "adaptive" => adaptive_threshold(
                img.as_ref(),
                &AdaptiveThreshConfig {
                    radius: req.radius,
                    offset: req.offset,
                },
            ),
            other => return Err(AppError(format!("invalid segment mode: {other}"))),
        };

        if req.invert {
            for px in mask.data_mut() {
                *px = if *px > 0 { 0 } else { 255 };
            }
        }

        let se = StructuringElement::Square(req.morph_radius);
        mask = match req.morph_op.as_str() {
            "none" => mask,
            "open" => open_binary(&mask, &se),
            "close" => close_binary(&mask, &se),
            "erode" => erode_binary(&mask, &se),
            "dilate" => dilate_binary(&mask, &se),
            other => return Err(AppError(format!("invalid morph_op: {other}"))),
        };

        label_connected_components(&mask, conn)
    };

    let mut blobs = blob_features(&ccl, req.min_area);
    blobs.sort_by_key(|a| std::cmp::Reverse(a.pixel_count));
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let result_id = put_mask(&ccl)?;
    let blob_count = blobs.len();
    let mut blobs_out = Vec::with_capacity(blob_count.min(150));
    let mut overlay = Vec::new();

    for b in blobs.into_iter().take(150) {
        blobs_out.push(BlobOut {
            label: b.label,
            pixel_count: b.pixel_count,
            cx: b.centroid.x,
            cy: b.centroid.y,
            bbox: [b.bbox.x, b.bbox.y, b.bbox.width, b.bbox.height],
            orientation_deg: b.orientation.to_degrees(),
            semi_major: b.semi_major,
            semi_minor: b.semi_minor,
            elongation: b.elongation,
            perimeter: b.perimeter,
            circularity: b.circularity,
            solidity: b.solidity,
            rectangularity: b.rectangularity,
        });
        overlay.push(OverlayPrimitiveOut {
            kind: "point",
            tone: Some("signal"),
            id: Some(format!("blob-{}", b.label)),
            x: Some(b.centroid.x),
            y: Some(b.centroid.y),
            label: Some(format!("#{}", b.label)),
            cross: Some(true),
            ..Default::default()
        });
        let corners = b.min_area_rect.corners;
        for idx in 0..corners.len() {
            let p0 = corners[idx];
            let p1 = corners[(idx + 1) % corners.len()];
            overlay.push(OverlayPrimitiveOut {
                kind: "segment",
                tone: Some("normal"),
                id: Some(format!("blob-{}", b.label)),
                x1: Some(p0.x),
                y1: Some(p0.y),
                x2: Some(p1.x),
                y2: Some(p1.y),
                ..Default::default()
            });
        }
        let hull = &b.convex_hull;
        if hull.len() >= 3 {
            for idx in 0..hull.len() {
                let p0 = hull[idx];
                let p1 = hull[(idx + 1) % hull.len()];
                overlay.push(OverlayPrimitiveOut {
                    kind: "segment",
                    tone: Some("warn"),
                    id: Some(format!("blob-{}", b.label)),
                    x1: Some(p0.x),
                    y1: Some(p0.y),
                    x2: Some(p1.x),
                    y2: Some(p1.y),
                    dashed: Some(true),
                    ..Default::default()
                });
            }
        }
    }

    Ok(SegmentResponse {
        elapsed_ms,
        threshold_used,
        blob_count,
        mask_url: format!("mask:{result_id}"),
        result_id,
        blobs: blobs_out,
        overlay,
    })
}

pub fn features_mask_image(result_id: &str) -> AppResult<Vec<u8>> {
    let guard = mask_cache().lock().expect("mask cache poisoned");
    guard
        .items
        .get(result_id)
        .cloned()
        .ok_or_else(|| not_found("mask result", result_id))
}
