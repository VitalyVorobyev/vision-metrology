//! Blobs, ribbon tracking, registration and laser extraction.

use anyhow::{Context, Result};
use image::{Rgb, RgbImage};
use vision_metrology::Contrast;
use vision_metrology::corr::TranslationStatus;
use vision_metrology::laser::{ColAccess, LaserExtractConfig, LaserExtractor, ScanAxis};
use vision_metrology::measure::RibbonPolarity;
use vision_metrology::prelude::*;

use crate::bench::{Clock, TaskBenchmark};
use crate::claim::{claim, moves};
use crate::draw::{
    AMBER, BACKGROUND, CYAN, Figure, GREEN, HEIGHT, ROSE, WHITE, WIDTH, gray_to_rgb, grid,
    save_asset,
};
use crate::pcb;
use crate::photo::load_source;

/// The holes of the pads of a board as blobs, from size alone (`pico2_pcb.png`).
pub fn run_blobs(clock: &Clock) -> Result<TaskBenchmark> {
    let photo = load_source("pico2_pcb.png")?;
    let pads = pcb::pads();

    // A pad is brighter than what is seen through its hole. The threshold and the limits of the
    // area, a radius of 5.4 to 7.6 px, were chosen on this photo.
    let holes = |threshold: u8| -> Vec<BlobFeatures> {
        let bright = threshold_binary(&photo.luma, threshold);
        let filled = fill_holes(&bright, Some(300), Connectivity::C8);
        let holes = Image::from_fn(bright.width(), bright.height(), |x, y| {
            filled.as_view().row(y)[x] - bright.as_view().row(y)[x]
        });
        let holes = open_binary(&holes, &StructuringElement::Disk(2));
        let mut blobs = blob_features(&label_components(&holes, Connectivity::C8), 90);
        blobs.retain(|b| b.pixel_count <= 180);
        blobs
    };
    let time = clock.time("blobs", 2, 12, || holes(110).len());
    let blobs = holes(110);

    /// The blobs lie many pixels apart, so the nearest pad is the only one within 5 px.
    struct Count {
        owner: Vec<Option<usize>>,
        missed: Vec<Point2f>,
        mean: f32,
        worst: f32,
        offset: Vec2f,
    }
    impl std::fmt::Debug for Count {
        fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            let found = self.owner.iter().flatten().count();
            let (missed, extra) = (self.missed.len(), self.owner.len() - found);
            write!(f, "{found} found, {missed} missed, {extra} extra, ")?;
            write!(f, "{:.2} px off, at most {:.2}, ", self.mean, self.worst)?;
            write!(f, "all to one side by {:.2}", self.offset.norm())
        }
    }
    let count = |blobs: &[BlobFeatures]| {
        let off = |b: &BlobFeatures, i: usize| (b.centroid - pads[i].0).norm();
        let owner = blobs
            .iter()
            .map(|b| (0..pads.len()).find(|&i| off(b, i) <= 5.0));
        let owner: Vec<Option<usize>> = owner.collect();
        let errors = blobs.iter().zip(&owner);
        let errors: Vec<f32> = errors.filter_map(|(b, i)| i.map(|i| off(b, i))).collect();
        let missed = (0..pads.len()).filter(|i| !owner.contains(&Some(*i)));
        let offsets = blobs.iter().zip(&owner);
        let offsets = offsets.filter_map(|(b, i)| i.map(|i| b.centroid - pads[i].0));
        Count {
            missed: missed.map(|i| pads[i].0).collect(),
            offset: offsets.sum::<Vec2f>() / errors.len().max(1) as f32,
            owner,
            mean: errors.iter().sum::<f32>() / errors.len().max(1) as f32,
            worst: errors.iter().copied().fold(0.0, f32::max),
        }
    };
    let result = count(&blobs);
    let found = result.owner.iter().flatten().count();
    let extra = blobs.len() - found;
    let mut wrong = vec![
        ("a threshold of 60", count(&holes(60))),
        ("a threshold of 180", count(&holes(180))),
    ];
    wrong.extend(moves(4.0).map(|(way, by)| {
        let mut moved = blobs.clone();
        moved.iter_mut().for_each(|b| b.centroid += by);
        (way, count(&moved))
    }));
    claim(
        "holes",
        |c: &Count| {
            let found = c.owner.iter().flatten().count();
            found >= 41 && c.owner.len() - found <= 6 && c.mean < 2.0
        },
        &result,
        &wrong,
    )?;

    let scale = 4.0 / 3.0;
    let mut fig = Figure::new(&photo.rgb, (120, 112), scale, 0.6, (WIDTH, HEIGHT));
    for (b, owner) in blobs.iter().zip(&result.owner) {
        let color = if owner.is_some() { GREEN } else { AMBER };
        fig.polygon(&b.min_area_rect.corners, 2.6, color);
    }
    for &p in &result.missed {
        fig.cross(p, 16.0, 5.0, ROSE);
    }
    save_asset(&fig.canvas, "showcase-blobs.png")?;

    Ok(TaskBenchmark {
        id: "blobs".into(),
        title: "Thresholding, CCL & Blob Shape Features".into(),
        module: "segment + morph".into(),
        image: "showcase-blobs.png".into(),
        width: photo.luma.width(),
        height: photo.luma.height(),
        pixel_format: "u8".into(),
        task: "Find the holes of the 43 edge pads as dark regions that something bright encloses, chosen by their area alone. Threshold and area were chosen on this photo.".into(),
        output_summary: format!(
            "{found} of 43 holes and {extra} other regions, centres {:.1} px from the approximate labels on average, which check the place to 4 px. Area does not tell a pad's hole from another hole: use shape matching for that",
            result.mean
        ),
        time,
        source_credit: "Raspberry Pi Pico 2 top view (Wikimedia Commons, CC0-1.0)".into(),
    })
}

/// A crack in concrete, tracked from a coarse prior, against the mask that DamSegment publishes
/// for this image (`dam_crack.png`, `dam_crack_mask.png`).
pub fn run_ribbon_tracking(clock: &Clock) -> Result<TaskBenchmark> {
    let photo = load_source("dam_crack.png")?;
    let mask = load_source("dam_crack_mask.png")?.luma;
    let prior = Curve::open(vec![
        Point2f::new(112.0, 148.0),
        Point2f::new(165.0, 232.0),
        Point2f::new(225.0, 326.0),
        Point2f::new(280.0, 444.0),
        Point2f::new(368.0, 540.0),
        Point2f::new(452.0, 622.0),
    ])?;

    let mut cfg = RibbonConfig {
        polarity: RibbonPolarity::Dark,
        min_width: 2.0,
        max_width: 18.0,
        spacing: 3.0,
        ..Default::default()
    };
    cfg.track.max_offset = 18.0;
    cfg.track.threshold = Contrast::Raw(3.0);
    cfg.measure.threshold = Contrast::Raw(3.0);
    cfg.measure.max_obliquity = std::f32::consts::PI;

    let mut tracker = RibbonTracker::new(cfg)?;
    let time = clock.time("ribbon", 2, 12, || {
        let ribbon = tracker.track(&photo.luma, &prior, None).unwrap();
        ribbon.samples.len()
    });
    let tracked = tracker.track(&photo.luma, &prior, None)?;

    let on = |p: Point2f| {
        let (x, y) = (p.x.round(), p.y.round());
        let inside =
            (0.0..mask.width() as f32).contains(&x) && (0.0..mask.height() as f32).contains(&y);
        inside && mask.as_view().row(y as usize)[x as usize] > 0
    };
    /// Share of a line on the mask, how far from the middle of the mask, px, across the line, and to
    /// which side in the median. The crack runs down the photo: `reach` is the share of the rows
    /// between the ends of the prior that the line passes.
    #[derive(Debug)]
    struct Lock {
        share: f32,
        median: f32,
        p90: f32,
        side: f32,
        reach: f32,
    }
    let (first, last) = (prior.points()[0].y, prior.points()[5].y);
    let lock = |line: &[Point2f]| {
        let mut side: Vec<f32> = line
            .windows(2)
            .map(|pair| {
                let p = nalgebra::center(&pair[0], &pair[1]);
                let along = (pair[1] - pair[0]).normalize();
                let across = Vec2f::new(-along.y, along.x);
                let hits = (-80..=80).map(|k| 0.25 * k as f32);
                let hits: Vec<f32> = hits.filter(|&t| on(p + across * t)).collect();
                // The stretch of the mask next to the line.
                let Some(&near) = hits.iter().min_by(|a, b| a.abs().total_cmp(&b.abs())) else {
                    return f32::INFINITY;
                };
                let end = |step: f32| {
                    let mut t = near;
                    while on(p + across * (t + step)) {
                        t += step;
                    }
                    t
                };
                0.5 * (end(-0.25) + end(0.25))
            })
            .collect();
        let mut off: Vec<f32> = side.iter().map(|s| s.abs()).collect();
        off.sort_by(f32::total_cmp);
        side.sort_by(f32::total_cmp);
        let rows = line.iter().map(|p| p.y.clamp(first, last));
        let (top, bottom) = (
            rows.clone().fold(last, f32::min),
            rows.fold(first, f32::max),
        );
        Lock {
            side: side[side.len() / 2],
            reach: (bottom - top) / (last - first),
            share: line.iter().filter(|p| on(**p)).count() as f32 / line.len() as f32,
            median: off[off.len() / 2],
            p90: off[off.len() * 9 / 10],
        }
    };
    let result = lock(&tracked.centerline);
    let half = &tracked.centerline[..tracked.centerline.len() / 2];
    let mut wrong = vec![
        ("the prior", lock(prior.resample(3.0)?.points())),
        ("half of the track", lock(half)),
    ];
    wrong.extend(moves(4.0).map(|(way, by)| {
        let moved: Vec<Point2f> = tracked.centerline.iter().map(|p| p + by).collect();
        (way, lock(&moved))
    }));
    claim(
        "crack",
        |l: &Lock| {
            l.share >= 0.97 && l.median < 1.5 && l.p90 < 4.0 && l.side.abs() < 1.5 && l.reach > 0.98
        },
        &result,
        &wrong,
    )?;

    // Turned by 90°, so that the whole track fits.
    let turned = image::imageops::rotate270(&photo.rgb);
    let top = photo.rgb.width() as f32 - 1.0;
    let turn = |p: Point2f| Point2f::new(p.y, top - p.x);
    let scale = 1.8;
    let mut fig = Figure::new(&turned, (107, 178), scale, 0.85, (WIDTH, HEIGHT));
    for contour in iso_contours(&mask, 128.0)? {
        let outline: Vec<_> = contour.points.iter().map(|&p| turn(p)).collect();
        fig.polyline(&outline, 1.2, WHITE);
    }
    for pair in prior.points().windows(2) {
        fig.dashed(turn(pair[0]), turn(pair[1]), 8.0, 2.0, CYAN);
    }
    let centre: Vec<_> = tracked.centerline.iter().map(|&p| turn(p)).collect();
    fig.polyline(&centre, 2.4, GREEN);
    // The mask is about twice as wide as the crack, so a wall outside it is not on the crack.
    let (mut walls, mut outside) = (0, 0);
    for s in &tracked.samples {
        let Ok(hit) = &s.hit else {
            fig.dot(turn(s.point), 3.0, ROSE);
            continue;
        };
        for p in [hit.pair.first.p, hit.pair.second.p] {
            walls += 1;
            outside += usize::from(!on(p));
            fig.dot(turn(p), 1.8, if on(p) { AMBER } else { ROSE });
        }
    }
    let nearest = |p: &Point2f| {
        tracked
            .centerline
            .iter()
            .map(|q| (p - q).norm())
            .fold(f32::MAX, f32::min)
    };
    let off = prior.resample(3.0)?;
    let off = off.points().iter().map(nearest).fold(0.0, f32::max);
    println!(
        "  {outside} of {walls} wall points lie outside the mask, the prior is up to {off:.1} px off"
    );
    save_asset(&fig.canvas, "showcase-ribbon.png")?;

    Ok(TaskBenchmark {
        id: "ribbon".into(),
        title: "Ribbon & Crack Wall Tracking".into(),
        module: "measure::ribbon".into(),
        image: "showcase-ribbon.png".into(),
        width: photo.luma.width(),
        height: photo.luma.height(),
        pixel_format: "u8".into(),
        task: "Follow a crack in concrete from a coarse prior, and compare the centreline with the crack mask that the dataset publishes.".into(),
        output_summary: format!(
            "From a prior up to {off:.0} px off: {:.0}% of the centreline on the mask, {:.1} px from its middle in the median and {:.1} px at 90%. {outside} of {walls} wall points lie outside the mask. It is about twice as wide as the crack, so it says nothing about the width, and checks the place to 4 px",
            100.0 * result.share, result.median, result.p90
        ),
        time,
        source_credit: "DamSegment Medium M(1) and its mask (Mendeley Data, CC-BY-4.0)".into(),
    })
}

/// Masked Subpixel Translation Registration under illumination shift & occlusion (`hpatches_objects_1.png`).
pub fn run_registration(clock: &Clock) -> Result<TaskBenchmark> {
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
    let time = clock.time("registration", 2, 10, || {
        est.estimate(&ref_crop, &cur_shifted, Some(mv), Some(mv), None, &cfg)
            .unwrap()
            .shift
    });
    let res = est.estimate(&ref_crop, &cur_shifted, Some(mv), Some(mv), None, &cfg)?;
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
    anyhow::ensure!(accepted, "registration: {:?}", res.status);
    // The error of the shift, px, and what is left of the difference.
    claim(
        "simulated shift",
        |&(err, left): &(f32, f64)| err < 0.15 && left < 0.4,
        &(err, rms_after / rms_before),
        &[("no shift", (true_dx.hypot(true_dy), 1.0))],
    )?;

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
        time,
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

/// A simulated laser stripe over real machined metal (`bearing.png`).
pub fn run_laser(clock: &Clock) -> Result<TaskBenchmark> {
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
    let time = clock.time("laser", 3, 20, || {
        extractor
            .extract_line(&img, 0..w, &cfg, None)
            .unwrap()
            .points()
            .len()
    });
    let points = extractor.extract_line(&img, 0..w, &cfg, None)?.points();

    let (mut worst, mut sum2) = (0.0f32, 0.0f32);
    for p in &points {
        let expected = true_y(p.x as usize).context("spurious point in laser gap")?;
        let error = p.y - expected;
        worst = worst.max(error.abs());
        sum2 += error * error;
    }
    let rms = (sum2 / points.len() as f32).sqrt();
    claim(
        "simulated stripe",
        |&(n, rms, worst): &(usize, f32, f32)| n >= 710 && rms < 0.2 && worst < 1.0,
        &(points.len(), rms, worst),
        &[("0.2 px beside", (points.len(), rms.hypot(0.2), worst + 0.2))],
    )?;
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
    for pair in points.windows(2) {
        if pair[1].x - pair[0].x < 1.5 {
            fig.line(pair[0], pair[1], 2.4, GREEN);
        }
    }
    for p in &points {
        let error = p.y - true_y(p.x as usize).context("point in the gap")?;
        plot.dot(at(p.x, error), 1.8, AMBER);
    }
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
        output_summary: format!("{} of {w} columns measured, rms error {rms:.2} px, worst {worst:.2} px", points.len()),
        time,
        source_credit: "FAG 6304 RSR ball bearing (Wikimedia Commons, CC-BY-4.0) with a simulated stripe".into(),
    })
}
