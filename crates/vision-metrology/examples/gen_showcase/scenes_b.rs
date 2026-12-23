//! Blobs, bead tracking, registration and laser extraction.

use anyhow::{Context, Result};
use image::{Rgb, RgbImage};
use vision_metrology::corr::TranslationStatus;
use vision_metrology::laser::{ColAccess, LaserExtractConfig, LaserExtractor, ScanAxis};
use vision_metrology::measure::BeadPolarity;
use vision_metrology::prelude::*;

use crate::bench::{TaskBenchmark, bench_median_ms};
use crate::draw::{
    AMBER, BACKGROUND, CYAN, Figure, GREEN, HEIGHT, ROSE, WIDTH, gray_to_rgb, grid, save_asset,
};
use crate::photo::load_source;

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

    let mut fig = Figure::new(&photo.rgb, (120, 112), 4.0 / 3.0, 0.6, (WIDTH, HEIGHT));
    for b in &blobs {
        fig.polygon(&b.min_area_rect.corners, 2.2, GREEN);
        let axis = Vec2f::new(b.orientation.cos(), b.orientation.sin()) * b.semi_major;
        fig.line(b.centroid - axis, b.centroid + axis, 2.0, AMBER);
    }

    let mean_solidity = if blobs.is_empty() {
        0.0
    } else {
        blobs.iter().map(|b| b.solidity).sum::<f32>() / blobs.len() as f32
    };

    anyhow::ensure!(!blobs.is_empty() && mean_solidity.is_finite());
    save_asset(&fig.canvas, "showcase-blobs.png")?;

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
    let prior = Curve::open(vec![
        Point2f::new(112.0, 148.0),
        Point2f::new(165.0, 232.0),
        Point2f::new(225.0, 326.0),
        Point2f::new(280.0, 444.0),
        Point2f::new(368.0, 540.0),
        Point2f::new(452.0, 622.0),
    ])?;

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
        tracker
            .track(&photo.luma, &prior, None)
            .unwrap()
            .samples
            .len()
    });
    let tracked = tracker.track(&photo.luma, &prior, None)?;

    let mut fig = Figure::new(&photo.rgb, (110, 270), 3.2, 0.85, (WIDTH, HEIGHT));
    for win in prior.points().windows(2) {
        fig.dashed(win[0], win[1], 10.0, 2.5, CYAN);
    }
    fig.polyline(&tracked.centerline, 3.0, GREEN);
    for s in &tracked.samples {
        match &s.hit {
            Ok(hit) => {
                let (a, b) = (hit.pair.first.p, hit.pair.second.p);
                // The walls lie on either side of the measured midpoint, a width apart.
                let mid = s.point + s.normal * hit.offset;
                let side = |p: Point2f| (p - mid).dot(&s.normal);
                anyhow::ensure!(
                    (side(b) - side(a) - hit.pair.width).abs() < 0.01
                        && (side(a) + side(b)).abs() < 0.01,
                    "walls {a:?} and {b:?} do not enclose {mid:?}"
                );
                fig.dot(a, 3.0, AMBER);
                fig.dot(b, 3.0, AMBER);
            }
            Err(_) => fig.dot(s.point, 3.5, ROSE),
        }
    }

    let mean_w = tracked
        .summary
        .stats
        .as_ref()
        .map_or(0.0, |st| st.width_mean);
    let support_pct = tracked.summary.support * 100.0;
    anyhow::ensure!(support_pct >= 90. && (2.0..18.0).contains(&mean_w));
    save_asset(&fig.canvas, "showcase-bead.png")?;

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

    let accepted = matches!(res.status, TranslationStatus::Accepted);
    let gain = res.gain.context("no gain")?;
    let offset = res.offset.context("no offset")?;

    // What frame B leaves of frame A after the photometric fit, before and after the shift.
    let residual = |dx: f32, dy: f32| {
        let (mut sum, mut n) = (0.0f64, 0usize);
        let shifted = Map::affine(
            cw,
            ch,
            &Affine2f::from_matrix_unchecked(nalgebra::Matrix3::new(
                1.0, 0.0, dx, 0.0, 1.0, dy, 0.0, 0.0, 1.0,
            )),
        )
        .apply_image(&cur_shifted, Interp::Bilinear, BorderMode::Clamp);
        let img = Image::from_fn(cw, ch, |x, y| {
            let fitted = gain * f32::from(shifted.as_view().row(y)[x]) + offset;
            let d = (f32::from(ref_crop.as_view().row(y)[x]) - fitted).abs();
            // Compare pixels that are unmasked in both frames, away from the border.
            let (sx, sy) = (x as f32 + dx, y as f32 + dy);
            let masked = |x: f32, y: f32| {
                (excl.x - 1.0..=excl.x + excl.width + 1.0).contains(&x)
                    && (excl.y - 1.0..=excl.y + excl.height + 1.0).contains(&y)
            };
            if masked(x as f32, y as f32) || masked(sx, sy) {
                return 0;
            }
            if (8..cw - 8).contains(&x) && (8..ch - 8).contains(&y) {
                sum += f64::from(d * d);
                n += 1;
            }
            d.min(255.0) as u8
        });
        (img, (sum / n as f64).sqrt())
    };
    let (before, rms_before) = residual(0.0, 0.0);
    let (after, rms_after) = residual(got.x, got.y);
    anyhow::ensure!(
        accepted && err < 0.25 && rms_after < 0.4 * rms_before,
        "registration: {err} px, {:?}, residual {rms_before} to {rms_after}",
        res.status
    );

    let panel = |img: &Image<u8>, gain: f32, masked: bool| {
        let mut fig = Figure::new(
            &gray_to_rgb(img, gain),
            (0, 0),
            1.0,
            1.0,
            (WIDTH / 2, HEIGHT / 2),
        );
        if masked {
            fig.hatch(excl, ROSE);
        }
        fig
    };
    let canvas = grid([
        &panel(&ref_crop, 1.0, false),
        &panel(&cur_shifted, 1.0, true),
        &panel(&before, 5.0, true),
        &panel(&after, 5.0, true),
    ]);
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

/// 9. A simulated laser stripe over real machined metal (`bearing.png`).
pub fn run_laser() -> Result<TaskBenchmark> {
    let bearing = load_source("bearing.png")?;
    let (w, h) = (760usize, 320usize);

    // The bearing itself, darkened to a laser exposure, carries a simulated stripe.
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

    let mut rgb = RgbImage::new(w as u32, h as u32);
    for y in 0..h {
        let brow = bv.row(560 + y);
        for x in 0..w {
            let tex = f32::from(brow[100 + x]) * 0.22;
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
            // Tinted camera exposure look: a red laser over dark steel
            let bright = (tex + speckle + stripe * 1.05).round().clamp(0.0, 255.0) as u8;
            let faint = (tex + speckle * 0.5 + stripe * 0.22)
                .round()
                .clamp(0.0, 255.0) as u8;
            let faint_blue = (tex + speckle * 0.5 + stripe * 0.28)
                .round()
                .clamp(0.0, 255.0) as u8;
            rgb.put_pixel(x as u32, y as u32, Rgb([bright, faint, faint_blue]));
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
    // The frame with the extracted centreline, above its error against the simulated one.
    let scale = WIDTH as f32 / w as f32;
    let top = (h as f32 * scale).round() as u32;
    let mut fig = Figure::new(&rgb, (0, 0), scale, 1.0, (WIDTH, top));
    let plain = RgbImage::from_pixel(w as u32, h as u32, BACKGROUND);
    let mut plot = Figure::new(&plain, (0, 0), scale, 1.0, (WIDTH, HEIGHT - top));
    let middle = 0.5 * (HEIGHT - top) as f32 / scale;
    let at = |x: f32, error: f32| Point2f::new(x, middle - 100.0 * error);
    for (error, color) in [(-0.5, CYAN), (0.0, GREEN), (0.5, CYAN)] {
        plot.dashed(at(0.0, error), at(w as f32, error), 6.0, 1.5, color);
    }
    for pair in line.points.windows(2) {
        if pair[1].x - pair[0].x < 1.5 {
            fig.line(pair[0], pair[1], 2.4, GREEN);
        }
    }
    let mut sum2 = 0.0;
    for p in &line.points {
        let error = p.y - true_y(p.x as usize).context("point in the gap")?;
        sum2 += error * error;
        plot.dot(at(p.x, error), 1.8, AMBER);
    }
    let rms = (sum2 / line.points.len() as f32).sqrt();
    let gap = |bottom: f32| Rect2f {
        x: 325.0,
        y: 0.0,
        width: 34.0,
        height: bottom,
    };
    fig.hatch(gap(h as f32), ROSE);
    plot.hatch(gap(2.0 * middle), ROSE);
    let mut canvas = RgbImage::from_pixel(WIDTH, HEIGHT, BACKGROUND);
    image::imageops::replace(&mut canvas, &fig.canvas, 0, 0);
    image::imageops::replace(&mut canvas, &plot.canvas, 0, i64::from(top));
    save_asset(&canvas, "showcase-laser.png")?;

    Ok(TaskBenchmark {
        id: "laser".into(),
        title: "Laser Triangulation Stripe Extraction".into(),
        module: "laser".into(),
        image: "showcase-laser.png".into(),
        width: w,
        height: h,
        pixel_format: "u8".into(),
        task: "Extract subpixel opposite-polarity centreline of a simulated laser stripe over a photo of machined steel, with speckle and an occluded gap.".into(),
        output_summary: format!("{} of {w} columns measured, rms error {rms:.2} px, worst {worst:.2} px", line.points.len()),
        median_ms,
        fps,
        source_credit: "FAG 6304 RSR ball bearing (Wikimedia Commons, CC-BY-4.0) with a simulated stripe".into(),
    })
}
