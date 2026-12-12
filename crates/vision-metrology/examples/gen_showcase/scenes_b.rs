//! Remaining four real-image showcase generators (blobs/watershed, bead tracking, registration, laser).

use anyhow::{Context, Result};
use image::{Rgb, RgbImage};
use vision_metrology::corr::TranslationStatus;
use vision_metrology::laser::{ColAccess, LaserExtractConfig, LaserExtractor, ScanAxis};
use vision_metrology::measure::BeadPolarity;
use vision_metrology::prelude::*;

use crate::bench::{TaskBenchmark, bench_median_ms};
use crate::draw::{
    AMBER, BG_DARK, BLUE, CYAN, GREEN, ROSE, WHITE, aa_cross, aa_dashed_line, aa_disc, aa_line,
    aa_polyline, blend_px, blit_zoom_inset, dimmed, draw_pill, fill_rect_alpha, load_source,
    save_asset,
};

/// 6. Segmentation, Binary Morphology, Connected Components & Blob Features (`pico2_pcb.png`).
pub fn run_blobs() -> Result<TaskBenchmark> {
    let photo = load_source("pico2_pcb.png")?;
    let (w, h) = (photo.luma.width(), photo.luma.height());

    let se = StructuringElement::Disk(2);
    let mut ws = FilterWorkspace::new();
    let mut tophat = Image::empty();
    let run_once = |ws: &mut FilterWorkspace, tophat: &mut Image<u8>| -> Vec<BlobFeatures> {
        ws.top_hat_into(&photo.luma, 14, tophat).unwrap();
        let bin = threshold_binary(&*tophat, 72);
        let cleaned = open_binary(&bin, &se);
        let ccl = label_connected_components(&cleaned, Connectivity::C8);
        blob_features(&ccl, 50)
    };

    let (median_ms, fps) = bench_median_ms(2, 12, || run_once(&mut ws, &mut tophat).len());
    let blobs: Vec<BlobFeatures> = run_once(&mut ws, &mut tophat)
        .into_iter()
        .filter(|b| b.pixel_count <= 2500)
        .collect();

    // Crop cleanly around the board (y=195..530, x=120..840 -> 720x335) so oriented boxes read sharply
    let (cx0, cy0, cw, ch) = (120i32, 195i32, 720usize, 335usize);
    let mut canvas = RgbImage::new(cw as u32, ch as u32);
    let base = dimmed(&photo.rgb, 0.55);
    for y in 0..ch {
        for x in 0..cw {
            canvas.put_pixel(
                x as u32,
                y as u32,
                *base.get_pixel((cx0 + x as i32) as u32, (cy0 + y as i32) as u32),
            );
        }
    }

    let shift = |p: Point2f| Point2f::new(p.x - cx0 as f32, p.y - cy0 as f32);
    for b in &blobs {
        let corners: Vec<Point2f> = b.min_area_rect.corners.iter().map(|&c| shift(c)).collect();
        aa_polyline(&mut canvas, &corners, true, 1.8, CYAN, 0.92);
        let ctr = shift(b.centroid);
        let ax = Vec2f::new(b.orientation.cos(), b.orientation.sin()) * (b.semi_major * 0.9);
        let ay = Vec2f::new(-b.orientation.sin(), b.orientation.cos()) * (b.semi_minor * 0.9);
        aa_line(&mut canvas, ctr - ax, ctr + ax, 1.6, AMBER, 0.92);
        aa_line(&mut canvas, ctr - ay, ctr + ay, 1.4, BLUE, 0.85);
        aa_disc(&mut canvas, ctr, 2.5, GREEN, 0.95);
    }

    let mean_solidity = if blobs.is_empty() {
        0.0
    } else {
        blobs.iter().map(|b| b.solidity).sum::<f32>() / blobs.len() as f32
    };

    draw_pill(
        &mut canvas,
        14,
        14,
        &format!(
            "THRESH + OPEN + CCL + BLOB FEATURES: {} REGIONS",
            blobs.len()
        ),
        2,
        CYAN,
    );
    draw_pill(
        &mut canvas,
        14,
        50,
        &format!("MIN-AREA RECT + AXES | MEAN SOLIDITY {:.2}", mean_solidity),
        2,
        GREEN,
    );

    anyhow::ensure!(!blobs.is_empty() && mean_solidity.is_finite());
    save_asset(&canvas, "showcase-blobs.png")?;

    Ok(TaskBenchmark {
        id: "blobs".into(),
        title: "Thresholding, CCL & Blob Shape Features".into(),
        module: "segment + morph".into(),
        image: "showcase-blobs.png".into(),
        width: w,
        height: h,
        pixel_format: "u8".into(),
        task: "Denoise, binarise bright gold pads and connectors, clean with binary opening, label 8-connected regions, and compute oriented bounding boxes and moments.".into(),
        output_summary: format!("{} segmented regions (mean solidity {:.2})", blobs.len(), mean_solidity),
        median_ms,
        fps,
        source_credit: "Raspberry Pi Pico 2 top view (Wikimedia Commons, CC0-1.0)".into(),
    })
}

/// 7. Coupled Two-Boundary Bead Tracking on a real DamSegment concrete crack (`dam_crack.png`).
pub fn run_bead_tracking() -> Result<TaskBenchmark> {
    let photo = load_source("dam_crack.png")?;
    let (w, h) = (photo.luma.width(), photo.luma.height());

    // Coarse perturbed prior across the main diagonal concrete crack in Medium/M (1).jpg.
    let prior = vec![
        Point2f::new(112.0, 148.0),
        Point2f::new(165.0, 232.0),
        Point2f::new(225.0, 326.0),
        Point2f::new(280.0, 444.0),
        Point2f::new(368.0, 540.0),
        Point2f::new(452.0, 622.0),
    ];

    let mut cfg = BeadConfig {
        polarity: BeadPolarity::Dark,
        min_width: 2.0,
        max_width: 18.0,
        spacing: 3.0,
        ..Default::default()
    };
    cfg.track.max_offset = 18.0;
    cfg.track.threshold = 3.0;
    cfg.measure.threshold = 3.0;
    cfg.measure.max_obliquity_deg = 180.0;

    let mut tracker = BeadTracker::new(cfg)?;
    let (median_ms, fps) = bench_median_ms(2, 12, || {
        tracker.track(&photo.luma, &prior).unwrap().samples.len()
    });
    let tracked = tracker.track(&photo.luma, &prior)?;

    let mut canvas = dimmed(&photo.rgb, 0.78);

    // Prior curve (dashed cyan)
    for win in prior.windows(2) {
        aa_dashed_line(&mut canvas, win[0], win[1], 7.0, 2.0, CYAN, 0.90);
    }

    // Caliper search spans (subtle blue) + wall hits (amber) + rejected stations (rose)
    for (idx, s) in tracked.samples.iter().enumerate() {
        if idx % 3 == 0 {
            let span = 16.0;
            aa_line(
                &mut canvas,
                s.point - s.normal * span,
                s.point + s.normal * span,
                1.0,
                BLUE,
                0.35,
            );
        }
        match &s.hit {
            Ok(hit) => {
                let w1 = s.point + s.normal * hit.pair.first.t;
                let w2 = s.point + s.normal * hit.pair.second.t;
                aa_disc(&mut canvas, w1, 2.1, AMBER, 0.92);
                aa_disc(&mut canvas, w2, 2.1, AMBER, 0.92);
            }
            Err(_) => {
                aa_disc(&mut canvas, s.point, 2.5, ROSE, 0.85);
            }
        }
    }

    // Refined subpixel centreline
    aa_polyline(&mut canvas, &tracked.centerline, false, 2.6, GREEN, 0.95);

    // 2x zoom inset on top-right showing tracked crack walls + centerline
    let annotated = canvas.clone();
    blit_zoom_inset(
        &mut canvas,
        &annotated,
        220,
        335,
        115,
        115,
        w as i32 - 244,
        14,
        2,
        AMBER,
    );

    let mean_w = tracked
        .summary
        .stats
        .as_ref()
        .map_or(0.0, |st| st.width_mean);
    let support_pct = tracked.summary.support * 100.0;
    draw_pill(
        &mut canvas,
        14,
        h as i32 - 78,
        &format!(
            "DAMSEGMENT CRACK | {} STATIONS ({:.0}% SUPPORT)",
            tracked.samples.len(),
            support_pct
        ),
        2,
        CYAN,
    );
    draw_pill(
        &mut canvas,
        14,
        h as i32 - 42,
        &format!("MEAN WIDTH {:.1} PX", mean_w),
        2,
        GREEN,
    );
    draw_pill(
        &mut canvas,
        w as i32 - 240,
        250,
        "2X ZOOM: CRACK WALLS",
        1,
        AMBER,
    );

    anyhow::ensure!(support_pct >= 90. && (2.0..18.0).contains(&mean_w));
    save_asset(&canvas, "showcase-bead.png")?;

    Ok(TaskBenchmark {
        id: "bead".into(),
        title: "Bead & Crack Wall Tracking".into(),
        module: "measure::bead".into(),
        image: "showcase-bead.png".into(),
        width: w,
        height: h,
        pixel_format: "u8".into(),
        task: "Lock onto a real concrete crack from a coarse perturbed prior using opposite-polarity strip calipers and regularised centreline refinement.".into(),
        output_summary: format!("{} stations, {:.0}% support, mean width {:.1} px", tracked.samples.len(), support_pct, mean_w),
        median_ms,
        fps,
        source_credit: "DamSegment Medium M(1) (Mendeley Data, CC-BY-4.0)".into(),
    })
}

/// 8. Masked Subpixel Translation Registration under illumination shift & occlusion (`hpatches_objects_1.png`).
pub fn run_registration() -> Result<TaskBenchmark> {
    let full = load_source("hpatches_objects_1.png")?;
    let (cw, ch) = (480usize, 320usize);
    let (crop_x, crop_y) = (180usize, 180usize);
    let fv = full.luma.as_view();
    let ref_crop = Image::from_fn(cw, ch, |x, y| fv.row(crop_y + y)[crop_x + x]);

    // Warp Frame B by known subpixel translation (true_dx, true_dy), photometric gain+offset,
    // seeded read noise, and a simulated foreground bright occluder inside the exclusion mask.
    let true_dx = 3.40f32;
    let true_dy = -1.80f32;
    let warp_m = Affine2f::from_matrix_unchecked(nalgebra::Matrix3::new(
        1.0,
        0.0,
        crop_x as f32 - true_dx,
        0.0,
        1.0,
        crop_y as f32 - true_dy,
        0.0,
        0.0,
        1.0,
    ));
    let map = Map::affine(cw, ch, &warp_m);
    let warped_base = map.apply_image(&full.luma, Interp::Bilinear, BorderMode::Clamp);

    let excl = Rect2f {
        x: 240.0,
        y: 50.0,
        width: 175.0,
        height: 115.0,
    };
    let mut rng = 0x51F1_C5E7u32;
    let wv = warped_base.as_view();
    let cur_shifted = Image::from_fn(cw, ch, |x, y| {
        let fx = x as f32;
        let fy = y as f32;
        if fx >= excl.x && fx <= excl.x + excl.width && fy >= excl.y && fy <= excl.y + excl.height {
            return 235u8; // Simulated bright foreign occluder / glare patch
        }
        let v = f32::from(wv.row(y)[x]);
        let noise = (xorshift32(&mut rng) - 0.5) * 4.0;
        (0.78 * v + 16.0 + noise).round().clamp(0.0, 255.0) as u8
    });

    let mask = Image::from_fn(cw, ch, |x, y| {
        let fx = x as f32;
        let fy = y as f32;
        if fx >= excl.x && fx <= excl.x + excl.width && fy >= excl.y && fy <= excl.y + excl.height {
            0u8
        } else {
            255u8
        }
    });

    let cfg = TranslationConfig::default();
    let mut est = TranslationEstimator::new();
    let mv = mask.as_view();
    let (median_ms, fps) = bench_median_ms(2, 10, || {
        est.estimate(&ref_crop, &cur_shifted, Some(&mv), Some(&mv), None, &cfg)
            .unwrap()
            .shift
    });
    let res = est.estimate(&ref_crop, &cur_shifted, Some(&mv), Some(&mv), None, &cfg)?;
    let got = res.shift.unwrap_or(Vec2f::new(0.0, 0.0));
    let err = ((got.x - true_dx).powi(2) + (got.y - true_dy).powi(2)).sqrt();
    let score = res.score.unwrap_or(0.0);
    let rms = res.residual_rms.unwrap_or(0.0);

    // 2-panel side-by-side layout (each 480x320) + clean bottom status bar
    let gutter = 10u32;
    let total_w = cw as u32 * 2 + gutter;
    let total_h = ch as u32 + 48;
    let mut canvas = RgbImage::from_pixel(total_w, total_h, BG_DARK);

    let cv = cur_shifted.as_view();
    for y in 0..ch {
        for x in 0..cw {
            let p_ref = *full.rgb.get_pixel((crop_x + x) as u32, (crop_y + y) as u32);
            canvas.put_pixel(x as u32, y as u32, p_ref);

            let v = cv.row(y)[x];
            let mut p2 = Rgb([v, (f32::from(v) * 0.96) as u8, (f32::from(v) * 0.88) as u8]);
            let in_excl = (x as f32) >= excl.x
                && (x as f32) <= excl.x + excl.width
                && (y as f32) >= excl.y
                && (y as f32) <= excl.y + excl.height;
            if in_excl {
                if ((x + y) % 8) < 2 {
                    p2 = Rgb([255, 107, 107]);
                } else {
                    p2 = Rgb([140, 48, 52]);
                }
            }
            canvas.put_pixel(cw as u32 + gutter + x as u32, y as u32, p2);
        }
    }

    let ex_box = [
        Point2f::new(cw as f32 + gutter as f32 + excl.x, excl.y),
        Point2f::new(cw as f32 + gutter as f32 + excl.x + excl.width, excl.y),
        Point2f::new(
            cw as f32 + gutter as f32 + excl.x + excl.width,
            excl.y + excl.height,
        ),
        Point2f::new(cw as f32 + gutter as f32 + excl.x, excl.y + excl.height),
    ];
    aa_polyline(&mut canvas, &ex_box, true, 2.0, ROSE, 0.95);

    draw_pill(&mut canvas, 12, 12, "1. FRAME A (REFERENCE)", 2, WHITE);
    draw_pill(
        &mut canvas,
        (cw as u32 + gutter + 12) as i32,
        12,
        "2. GAIN + NOISE + MASKED OCCLUDER",
        2,
        ROSE,
    );

    let status_ok = matches!(res.status, TranslationStatus::Accepted);
    draw_pill(
        &mut canvas,
        12,
        (ch + 12) as i32,
        &format!(
            "SHIFT=({:+.2},{:+.2}) PX | ERR {:.3} PX | ZNCC {:.2} | GAIN {:.2} | RMS {:.1} DN",
            got.x,
            got.y,
            err,
            score,
            res.gain.unwrap_or(1.0),
            rms,
        ),
        1,
        if status_ok { GREEN } else { AMBER },
    );

    anyhow::ensure!(
        status_ok && err < 0.25,
        "registration failed: {err} px, {:?}",
        res.status
    );
    save_asset(&canvas, "showcase-registration.png")?;

    Ok(TaskBenchmark {
        id: "registration".into(),
        title: "Masked Subpixel Registration".into(),
        module: "corr".into(),
        image: "showcase-registration.png".into(),
        width: cw,
        height: ch,
        pixel_format: "u8".into(),
        task: "Register a tabletop photograph and a simulated second frame across subpixel motion, gain/offset shift, read noise, and a masked-out foreground occluder with regional χ² validation.".into(),
        output_summary: format!("shift ({:+.2}, {:+.2}) px (err {:.3} px, ZNCC {:.2}, {} px support)", got.x, got.y, err, score, res.support),
        median_ms,
        fps,
        source_credit: "HPatches i_objects frame 1 crop (MIT)".into(),
    })
}

/// Deterministic seeded PRNG for optical laser speckle (Invariant 12: no ambient randomness).
fn xorshift32(s: &mut u32) -> f32 {
    let mut x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    (x & 0xFFFF) as f32 / 65535.0
}

/// 9. Stepped Laser-Sheet Extraction over cropped machined metal texture (`bearing.png`).
pub fn run_laser() -> Result<TaskBenchmark> {
    let bearing = load_source("bearing.png")?;
    let (w, h) = (760usize, 320usize);

    // Tile/crop machined brushed steel texture from bearing annulus and darken for realistic laser exposure
    let bv = bearing.luma.as_view();
    let mut rng = 0x9E37_79B9u32;
    let mut data = vec![0u8; w * h];
    let true_y = |x: usize| -> Option<f32> {
        let xf = x as f32;
        if (325..=358).contains(&x) {
            return None; // Steep shadow occlusion drop-out
        }
        if x < 170 {
            Some(172.0 + 4.0 * (xf * 0.015).sin())
        } else if x < 325 {
            // Sloped ramp up onto boss
            let t = (xf - 170.0) / 155.0;
            Some(174.0 - 54.0 * t + 3.0 * (xf * 0.04).sin())
        } else if x < 530 {
            // Flat machined top plateau
            Some(94.0 + 1.5 * (xf * 0.025).cos())
        } else {
            // Cosine groove down to base
            let t = (xf - 530.0) / (w as f32 - 530.0);
            Some(168.0 - 74.0 * (1.0 - t * 1.1).max(0.0).powi(2))
        }
    };

    let mirror = |idx: usize, period: usize| -> usize {
        let p2 = period * 2;
        let m = idx % p2;
        if m < period { m } else { p2 - 1 - m }
    };

    let mut rgb = RgbImage::new(w as u32, h as u32);
    for y in 0..h {
        let brow = bv.row(340 + mirror(y, 180));
        for x in 0..w {
            let tex = f32::from(brow[180 + mirror(x, 160)]) * 0.22;
            let speckle = (xorshift32(&mut rng) - 0.5) * 9.0;
            let stripe = if let Some(cy) = true_y(x) {
                let d = y as f32 - cy;
                let width_mod = 2.05 + 0.35 * ((x as f32) * 0.03).sin();
                215.0
                    * (-(d * d) / (2.0 * width_mod * width_mod)).exp()
                    * (0.86 + 0.28 * xorshift32(&mut rng))
            } else {
                0.0
            };
            let v = (tex + speckle + stripe).round().clamp(0.0, 255.0) as u8;
            data[y * w + x] = v;
            // Tinted camera exposure look: faint green laser scatter over dark brushed steel
            let g_boost = (tex + speckle + stripe * 1.05).round().clamp(0.0, 255.0) as u8;
            let r_ch = (tex + speckle * 0.5 + stripe * 0.22)
                .round()
                .clamp(0.0, 255.0) as u8;
            let b_ch = (tex + speckle * 0.5 + stripe * 0.28)
                .round()
                .clamp(0.0, 255.0) as u8;
            rgb.put_pixel(x as u32, y as u32, Rgb([r_ch, g_boost, b_ch]));
        }
    }

    let img = Image::from_vec(w, h, data)?;
    let cfg = LaserExtractConfig {
        axis: ScanAxis::Cols {
            access: ColAccess::Gather,
        },
        min_score: 32.0,
        min_width: 1.8,
        max_width: 14.0,
        ..Default::default()
    };

    let mut extractor = LaserExtractor::new();
    let (median_ms, fps) = bench_median_ms(3, 20, || {
        extractor
            .extract_line(&img, 0..w, &cfg, None)
            .unwrap()
            .points
            .len()
    });
    let line = extractor.extract_line(&img, 0..w, &cfg, None)?;

    let mut worst = 0.0f32;
    for p in &line.points {
        let expected = true_y(p.x as usize).context("spurious point in laser gap")?;
        worst = worst.max((p.y - expected).abs());
    }
    anyhow::ensure!(
        line.points.len() >= 710 && worst < 1.0,
        "stripe error {worst} px"
    );
    let mut canvas = rgb;
    // Draw extracted points continuously within valid segments
    for win in line.points.windows(2) {
        if (win[1].x - win[0].x).abs() <= 4.0 && (win[1].y - win[0].y).abs() <= 16.0 {
            aa_line(&mut canvas, win[0], win[1], 2.0, GREEN, 0.96);
        }
    }
    // Highlight the occlusion gap
    let gap_pts = [
        Point2f::new(323.0, 72.0),
        Point2f::new(360.0, 72.0),
        Point2f::new(360.0, 202.0),
        Point2f::new(323.0, 202.0),
    ];
    aa_polyline(&mut canvas, &gap_pts, true, 1.5, ROSE, 0.90);

    // 1-D column profile inset at x=240 on top-right
    let (ix0, iy0, iw, ih) = (w as i32 - 220, 14, 206, 108);
    fill_rect_alpha(&mut canvas, ix0, iy0, iw, ih, [8, 14, 28], 0.88);
    let ibox = [
        Point2f::new(ix0 as f32, iy0 as f32),
        Point2f::new((ix0 + iw) as f32, iy0 as f32),
        Point2f::new((ix0 + iw) as f32, (iy0 + ih) as f32),
        Point2f::new(ix0 as f32, (iy0 + ih) as f32),
    ];
    aa_polyline(&mut canvas, &ibox, true, 1.4, CYAN, 0.85);
    let sample_col = 420usize;
    let iv = img.as_view();
    let slice_y0 = 64usize;
    let slice_y1 = 124usize;
    let prof_pts: Vec<Point2f> = (slice_y0..=slice_y1)
        .map(|yy| {
            let t = (yy - slice_y0) as f32 / (slice_y1 - slice_y0) as f32;
            let px = ix0 as f32 + 10.0 + t * (iw as f32 - 20.0);
            let py = iy0 as f32 + ih as f32
                - 10.0
                - (f32::from(iv.row(yy)[sample_col]) / 255.0) * (ih as f32 - 30.0);
            Point2f::new(px, py)
        })
        .collect();
    aa_polyline(&mut canvas, &prof_pts, false, 1.8, AMBER, 0.95);
    aa_cross(
        &mut canvas,
        Point2f::new(sample_col as f32, 94.0),
        6.0,
        1.5,
        CYAN,
    );

    draw_pill(
        &mut canvas,
        ix0 + 8,
        iy0 + 6,
        "COLUMN PROFILE (RISE+FALL)",
        1,
        CYAN,
    );
    draw_pill(
        &mut canvas,
        14,
        14,
        &format!("LASER STRIPE: {} SAMPLES | GAP REJECTED", line.points.len()),
        2,
        GREEN,
    );
    draw_pill(
        &mut canvas,
        14,
        50,
        &format!("SIMULATED STRIPE   {}X{}", w, h),
        2,
        AMBER,
    );

    let _ = blend_px;
    save_asset(&canvas, "showcase-laser.png")?;

    Ok(TaskBenchmark {
        id: "laser".into(),
        title: "Laser Triangulation Stripe Extraction".into(),
        module: "laser".into(),
        image: "showcase-laser.png".into(),
        width: w,
        height: h,
        pixel_format: "u8".into(),
        task: "Extract subpixel opposite-polarity centreline across a simulated stepped laser-sheet height profile on brushed steel texture with speckle and a step occlusion gap.".into(),
        output_summary: format!("{} subpixel points extracted across {} columns", line.points.len(), w),
        median_ms,
        fps,
        source_credit: "Brushed steel texture crop from bearing.png (CC-BY-4.0) + simulated Gaussian stripe".into(),
    })
}
