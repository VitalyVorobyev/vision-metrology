//! Accuracy sweeps for `fit_ellipse`, `LaserExtractor`, `blob_features`, and contour primitive
//! segmentation (C1 / C2).

use std::f32::consts::PI;

use super::{Lcg, Measured, mean_std};
use vision_metrology::Connectivity;
use vision_metrology::contour::{ContourPrimitive, ContourSegmentConfig, segment_polyline};
use vision_metrology::fit::{FitConfig, RansacConfig, RobustLoss, fit_ellipse};
use vision_metrology::laser::{LaserExtractConfig, LaserExtractor, ScanAxis};
use vision_metrology::segment::{blob_features, label_connected_components};
use vision_metrology::{Image, Point2f};

struct EllipseTruth {
    center: Point2f,
    a: f32,
    b: f32,
    angle: f32,
}

/// Analytic ellipse points over `[0, extent_deg]` with radial jitter `noise_px` and
/// `outlier_frac` gross outliers.
fn ellipse_points(
    truth: &EllipseTruth,
    n: usize,
    extent_deg: f32,
    noise_px: f32,
    outlier_frac: f32,
    trial: u64,
) -> Vec<Point2f> {
    let mut rng = Lcg(0x9E37_79B9_7F4A_7C15 ^ trial.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    let (sa, ca) = truth.angle.sin_cos();
    let extent = extent_deg.to_radians();
    let n_outliers = ((n as f32) * outlier_frac).round() as usize;

    (0..n)
        .map(|i| {
            let t = if n > 1 {
                i as f32 / (n - 1) as f32 * extent
            } else {
                0.0
            };
            let lx = truth.a * t.cos();
            let ly = truth.b * t.sin();
            let rx = truth.center.x + lx * ca - ly * sa;
            let ry = truth.center.y + lx * sa + ly * ca;
            if i < n_outliers {
                let off = 8.0 + rng.next_unit() * 7.0;
                let dir = rng.next_unit() * std::f32::consts::TAU;
                Point2f::new(rx + off * dir.cos(), ry + off * dir.sin())
            } else {
                let nx = t.cos() / truth.a;
                let ny = t.sin() / truth.b;
                let norm_len = (nx * nx + ny * ny).sqrt().max(1e-6);
                let ux = (nx * ca - ny * sa) / norm_len;
                let uy = (nx * sa + ny * ca) / norm_len;
                let jitter = rng.signed(noise_px);
                Point2f::new(rx + jitter * ux, ry + jitter * uy)
            }
        })
        .collect()
}

pub(super) fn fit_ellipse_sweep() -> Measured {
    let point_counts = [40usize, 80];
    let extents_deg = [150.0f32, 240.0, 360.0];
    let noises_px = [0.0f32, 0.05, 0.15];
    let outlier_fracs = [0.0f32, 0.10];
    const TRIALS: u64 = 15;

    let truth = EllipseTruth {
        center: Point2f::new(150.0, 120.0),
        a: 55.0,
        b: 24.0,
        angle: 27.0_f32.to_radians(),
    };
    let cfg = FitConfig {
        loss: RobustLoss::Tukey { c: 3.0 },
        ransac: Some(RansacConfig {
            iters: 800,
            inlier_tol: 0.4,
            min_inliers: 18,
            ..RansacConfig::default()
        }),
        ..FitConfig::default()
    };

    let mut cells = Vec::new();
    for &n in &point_counts {
        for &extent in &extents_deg {
            for &noise in &noises_px {
                for &outlier_frac in &outlier_fracs {
                    let trials = if noise > 0.0 || outlier_frac > 0.0 {
                        TRIALS
                    } else {
                        1
                    };
                    let mut a_errs = Vec::with_capacity(trials as usize);
                    let mut b_errs = Vec::with_capacity(trials as usize);
                    let mut center_errs = Vec::with_capacity(trials as usize);
                    for trial in 0..trials {
                        let pts = ellipse_points(
                            &truth,
                            n,
                            extent,
                            noise,
                            outlier_frac,
                            trial + (n as u64) * 97,
                        );
                        let fit = fit_ellipse(&pts, &cfg).unwrap_or_else(|e| {
                            panic!("fit_ellipse failed at n={n} extent={extent} noise={noise} out={outlier_frac}: {e}")
                        });
                        a_errs.push(fit.model.semi_major() - truth.a);
                        b_errs.push(fit.model.semi_minor() - truth.b);
                        let dc = fit.model.center - truth.center;
                        center_errs.push((dc.x * dc.x + dc.y * dc.y).sqrt());
                    }
                    let (a_bias, _) = mean_std(&a_errs);
                    let (b_bias, _) = mean_std(&b_errs);
                    let (_, center_sigma) = mean_std(&center_errs);
                    cells.push((a_bias.abs().max(b_bias.abs()), center_sigma));
                }
            }
        }
    }
    Measured::worst_of(cells.into_iter())
}

pub(super) fn laser_extractor_sweep() -> Measured {
    let widths = [3.0f32, 5.0, 8.0];
    let peaks = [180.0f32, 340.0];
    let tilts_deg = [0.0f32, 15.0, 30.0];
    let noises_lsb = [0.0f32, 2.0, 5.0];
    const TRIALS: u64 = 5;
    let (w, h) = (128usize, 64usize);

    let mut extractor = LaserExtractor::new();
    let mut cfg = LaserExtractConfig {
        axis: ScanAxis::Rows,
        min_width: 1.5,
        max_width: 14.0,
        ..LaserExtractConfig::default()
    };
    cfg.tuning.edge_cfg.sigma = 1.2;

    let mut cells = Vec::new();
    for &width in &widths {
        let sigma_s = width / 2.354_82;
        for &peak in &peaks {
            for &tilt in &tilts_deg {
                let slope = tilt.to_radians().tan();
                for &lsb in &noises_lsb {
                    let trials = if lsb > 0.0 { TRIALS } else { 1 };
                    let mut errs = Vec::new();
                    for trial in 0..trials {
                        let mut rng = Lcg(0xCAFE_BABE_1234_0001 ^ trial.wrapping_mul(0xD6E8_FEB8));
                        let mut data = vec![0u8; w * h];
                        for y in 0..h {
                            let x_true = 64.25 + (y as f32 - 32.0) * slope;
                            for x in 0..w {
                                let d = (x as f32 - x_true) / sigma_s;
                                let val = 20.0 + peak * (-0.5 * d * d).exp() + rng.signed(lsb);
                                data[y * w + x] = val.clamp(0.0, 255.0).round() as u8;
                            }
                        }
                        let img = Image::from_vec(w, h, data).expect("valid");
                        let line = extractor
                            .extract_line(img.as_view(), 8..56, &cfg, None)
                            .expect("extract");
                        let mut n_valid = 0usize;
                        for s in &line.samples {
                            if let Some(stripe) = s.stripe {
                                n_valid += 1;
                                let x_true = 64.25 + (s.scan_i as f32 - 32.0) * slope;
                                errs.push(stripe.center - x_true);
                            }
                        }
                        assert!(
                            n_valid * 10 >= line.samples.len() * 9,
                            "low valid rate ({n_valid}/{}) at w={width} peak={peak} tilt={tilt} lsb={lsb}",
                            line.samples.len()
                        );
                    }
                    cells.push(mean_std(&errs));
                }
            }
        }
    }
    Measured::worst_of(cells.into_iter())
}

pub(super) fn blob_features_sweep() -> Measured {
    let angles_deg = [0.0f32, 17.0, 33.0, 67.0];
    let shifts = [(0.0f32, 0.0f32), (0.25, 0.35), (0.5, 0.5)];
    let (w, h) = (140usize, 140usize);
    let (a_true, b_true) = (42.0f32, 18.0f32);
    let (rw_true, rh_true) = (56.0f32, 22.0f32);

    let mut cells = Vec::new();
    for &angle in &angles_deg {
        let (sa, ca) = angle.to_radians().sin_cos();
        let mut ellipse_errs = Vec::with_capacity(shifts.len() * 2);
        let mut rect_errs = Vec::with_capacity(shifts.len() * 2);
        for &(sx, sy) in &shifts {
            let cx = 70.0 + sx;
            let cy = 70.0 + sy;

            let mut e_data = vec![0u8; w * h];
            let mut r_data = vec![0u8; w * h];
            for y in 0..h {
                for x in 0..w {
                    let dx = x as f32 - cx;
                    let dy = y as f32 - cy;
                    let xr = dx * ca + dy * sa;
                    let yr = -dx * sa + dy * ca;
                    if (xr / a_true).powi(2) + (yr / b_true).powi(2) <= 1.0 {
                        e_data[y * w + x] = 255;
                    }
                    if xr.abs() <= 0.5 * rw_true && yr.abs() <= 0.5 * rh_true {
                        r_data[y * w + x] = 255;
                    }
                }
            }

            let cl_e = label_connected_components(
                Image::from_vec(w, h, e_data).expect("valid").as_view(),
                Connectivity::C8,
            );
            let eb = &blob_features(&cl_e, 1)[0];
            ellipse_errs.push(eb.semi_major - a_true);
            ellipse_errs.push(eb.semi_minor - b_true);

            let cl_r = label_connected_components(
                Image::from_vec(w, h, r_data).expect("valid").as_view(),
                Connectivity::C8,
            );
            let rb = &blob_features(&cl_r, 1)[0];
            rect_errs.push(rb.min_area_rect.width - rw_true);
            rect_errs.push(rb.min_area_rect.height - rh_true);
        }
        cells.push(mean_std(&ellipse_errs));
        cells.push(mean_std(&rect_errs));
    }
    Measured::worst_of(cells.into_iter())
}

fn stadium_points(r: f32, half_len: f32, noise_px: f32, trial: u64) -> Vec<Point2f> {
    let mut rng = Lcg(0x55AA_55AA_1111_2222 ^ trial.wrapping_mul(0x94D0_49BB));
    let mut pts = Vec::with_capacity(160);
    for k in 0..40 {
        let t = k as f32 / 40.0;
        pts.push(Point2f::new(
            100.0 - half_len + 2.0 * half_len * t + rng.signed(noise_px),
            100.0 - r + rng.signed(noise_px),
        ));
    }
    for k in 0..40 {
        let a = -PI * 0.5 + PI * (k as f32 / 40.0);
        pts.push(Point2f::new(
            100.0 + half_len + r * a.cos() + rng.signed(noise_px),
            100.0 + r * a.sin() + rng.signed(noise_px),
        ));
    }
    for k in 0..40 {
        let t = k as f32 / 40.0;
        pts.push(Point2f::new(
            100.0 + half_len - 2.0 * half_len * t + rng.signed(noise_px),
            100.0 + r + rng.signed(noise_px),
        ));
    }
    for k in 0..40 {
        let a = PI * 0.5 + PI * (k as f32 / 40.0);
        pts.push(Point2f::new(
            100.0 - half_len + r * a.cos() + rng.signed(noise_px),
            100.0 + r * a.sin() + rng.signed(noise_px),
        ));
    }
    pts
}

pub(super) fn contour_primitive_sweep() -> Measured {
    let noises_px = [0.0f32, 0.05, 0.15];
    const TRIALS: u64 = 10;
    let r_true = 20.0f32;
    let cfg = ContourSegmentConfig::default();

    let mut cells = Vec::new();
    for &noise in &noises_px {
        let trials = if noise > 0.0 { TRIALS } else { 1 };
        let mut r_errs = Vec::new();
        for trial in 0..trials {
            let pts = stadium_points(r_true, 30.0, noise, trial);
            let prims = segment_polyline(&pts, true, &cfg).unwrap();
            let n_lines = prims
                .iter()
                .filter(|p| matches!(p, ContourPrimitive::Line(_)))
                .count();
            let n_arcs = prims
                .iter()
                .filter(|p| matches!(p, ContourPrimitive::Arc(_)))
                .count();
            assert_eq!((n_lines, n_arcs), (2, 2), "noise={noise} trial={trial}");
            for p in &prims {
                if let ContourPrimitive::Arc(a) = p {
                    r_errs.push(a.circle.radius - r_true);
                }
            }
        }
        cells.push(mean_std(&r_errs));
    }
    Measured::worst_of(cells.into_iter())
}
