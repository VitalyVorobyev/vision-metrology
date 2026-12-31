//! Accuracy regression suite: the accuracy counterpart of the benches.
//!
//! Each row below sweeps a synthetic fixture with a known
//! subpixel/geometric ground truth — antialiased via an analytic Gaussian-CDF
//! edge profile, per the `tests-synthetic-fixtures` skill — across the
//! sweep in each row's fixture, and reports the *worst* bias and
//! standard deviation found anywhere in the grid. Envelopes are pinned at
//! roughly 1.5x the measured worst case (add `-- --nocapture` to the usual
//! `cargo test` invocation to see each row's numbers) — the exact numbers are
//! in each row's comment below, so a regression shows up as a failing
//! assertion instead of a silent drift.
//!
//! Adding an operator is one row in [`ROWS`]: write a `fn() -> Measured` that
//! runs its own sweep and returns the worst-case bias/sigma, add a row with
//! an envelope, done — `accuracy_envelopes_hold` drives every row the same
//! way.
//!
//! Noise is expressed in "LSB" (u8 grayscale steps): a seeded xorshift64*
//! adds uniform noise in `[-lsb, lsb]` to each pixel before quantizing to `u8`.

use vision_metrology::corr::{DisplacementConfig, Refine, displacement};
use vision_metrology::fit::{FitConfig, RansacConfig, RobustLoss, fit_circle};
use vision_metrology::matching::{
    CropSpec, Refinement, ShapeModel, ShapeModelBuilder, ShapeModelConfig, ShapeSearchConfig,
};
use vision_metrology::measure::{
    Caliper, MeasureConfig, MeasureRect, PolaritySelect, ProfileConfig,
};
use vision_metrology::scale::{
    BlobPolarity, MomentScaleConfig, ScaleHint, ScaleInvariantConfig, find_scale_invariant,
};
use vision_metrology::warp::{Interp, Map};
use vision_metrology::{
    BorderMode, Edge1DConfig, Edge1DDetector, Edge2DConfig, Edge2DDetector, EdgePolarity, Image,
    Point2f, Rect2f, SmoothKind, SubpixRefine, Vec2f,
};
use vm_primitives::{Hysteresis, Subpix2D, wrap_angle};

/// The points as the open curve a ribbon tracker takes.
fn open(points: &[Point2f]) -> vision_metrology::curve::Curve {
    vision_metrology::curve::Curve::open(points.to_vec()).expect("an open curve")
}

#[path = "support/shapes.rs"]
mod shapes;
use shapes::{sdf_box, smoothstep};
#[path = "support/thread_counts.rs"]
mod thread_counts;
use thread_counts::ShapeMatcher;

// Strip and caliper rows on CaliperBench's pixel-integrated image model.
#[path = "accuracy/strip.rs"]
mod strip;

// Every sub-pixel edge locator over a fine phase sweep: worst bias and the locking index.
#[path = "accuracy/phase.rs"]
mod phase;

// The ribbon tracker over the same phase sweep.
#[path = "accuracy/ribbon_phase.rs"]
mod ribbon_phase;

// The ribbon fixture: a ribbon along a curve, with continuous truth.
#[path = "../examples/common/ribbon_scene.rs"]
mod ribbon_scene;

// The ribbon fixture's checks, against `strip`'s closed form among others.
#[path = "accuracy/ribbon.rs"]
mod ribbon;

#[path = "accuracy/rig.rs"]
mod rig;

// Template search and the correlation peak on oblique texture.
#[path = "accuracy/corr_find.rs"]
mod corr_find;

// `curve::Curve` against an analytic spiral, in pixels and on a calibrated plane.
#[path = "accuracy/curve.rs"]
mod curve;

// `curve::Curve::offset` against closed-form offsets: a circle, the spiral, an ellipse's
// folds.
#[path = "accuracy/curve_offset.rs"]
mod curve_offset;

// Rigid and similarity pose from point pairs.
#[path = "accuracy/pose.rs"]
mod pose;

// The covariance of line, circle and ellipse fits against their spread.
#[path = "accuracy/uncertainty.rs"]
mod uncertainty;
// The dimensions between fitted features against their spread.
#[path = "accuracy/relate.rs"]
mod relate;
// Ellipse, rectangle and slot objects of a metrology model.
#[path = "accuracy/objects.rs"]
mod objects;
// Wrong verdicts of a tolerance check, and wrong deviations that show no sign of it.
#[path = "accuracy/verdicts.rs"]
mod verdicts;

// Fits in millimetres on a tilted plane against the true shape and their own spread.
#[path = "accuracy/on_plane.rs"]
mod on_plane;

// Coupled pairing's walls on the ribbon fixture's hard cases.
#[path = "accuracy/ribbon_coupled.rs"]
mod ribbon_coupled;

// Measured ribbon ends on straight ribbons with shaped ends, scored by their exact distance.
#[path = "ribbon/end_scene.rs"]
mod end_scene;
#[path = "accuracy/ribbon_cap.rs"]
mod ribbon_cap;

// The edge tracker on the ribbon fixture's one wall: independent against coupled selection.
#[path = "accuracy/edge_track.rs"]
mod edge_track;

// Closed priors: parts with an exact closed outline, and the edge tracker round them.
#[path = "../examples/common/closed_shape.rs"]
mod closed_shape;
#[path = "accuracy/edge_track_closed.rs"]
mod edge_track_closed;

#[cfg(feature = "corr-experimental")]
#[path = "accuracy/similarity.rs"]
mod similarity;
#[path = "accuracy/translation.rs"]
mod translation;

#[path = "accuracy/shapes_and_laser.rs"]
mod shapes_and_laser;

// Drawn polygons with rounded corners, cut into lines and arcs.
#[path = "accuracy/rounded.rs"]
mod rounded;

// Edges near 45° in noise: in one piece, and followed to their faint end.
#[path = "accuracy/connectivity.rs"]
mod connectivity;

// Line segments on blurred edges: position, angle and ends.
#[path = "accuracy/lsd.rs"]
mod lsd;

// Region boundaries and iso-contours against analytic shapes.
#[path = "accuracy/boundaries.rs"]
mod boundaries;

// Laser stripes lifted onto a calibrated light sheet, in millimetres.
#[path = "accuracy/laser_profile.rs"]
mod laser_profile;

// Steps, gaps, bends, ribbons and height maps on the images of a synthetic scanner.
#[path = "accuracy/laser_features.rs"]
mod laser_features;

// ── shared fixtures ──────────────────────────────────────────────────────

/// A tiny seeded xorshift64* — deterministic noise without an external RNG
/// dependency (invariant 12).
struct Lcg(u64);

impl Lcg {
    fn next_unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32) / (1u64 << 24) as f32
    }

    /// Uniform noise in `[-amp, amp]`.
    fn signed(&mut self, amp: f32) -> f32 {
        (self.next_unit() * 2.0 - 1.0) * amp
    }
}

/// Abramowitz & Stegun 7.1.26 (max error 1.5e-7) — plenty for an 8-bit fixture.
fn erf(x: f32) -> f32 {
    let sign = x.signum();
    let x = x.abs();
    let (a1, a2, a3, a4, a5, p): (f32, f32, f32, f32, f32, f32) = (
        0.254_829_6,
        -0.284_496_74,
        1.421_413_7,
        -1.453_152,
        1.061_405_4,
        0.327_591_1,
    );
    let t = 1.0 / (1.0 + p * x);
    let y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * (-x * x).exp();
    sign * y
}

/// Standard normal CDF, used to rasterise a step edge blurred by Gaussian
/// `sigma`: `I(d) = dark + (bright - dark) * gaussian_cdf(d / sigma)`, `d`
/// the signed distance from the true edge. This is the continuous limit of
/// the pillbox/optics blur a real edge shows, so the ground-truth subpixel
/// position is exact regardless of `sigma`.
fn gaussian_cdf(x: f32) -> f32 {
    0.5 * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

const DARK: f32 = 20.0;
const BRIGHT: f32 = 200.0;

fn mean_std(v: &[f32]) -> (f32, f32) {
    let n = v.len() as f32;
    let mean = v.iter().sum::<f32>() / n;
    let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n;
    (mean, var.sqrt())
}

/// Bias and spread of one operator's worst sweep cell, in that operator's own
/// units (pixels for every row here, degrees for the rotation row).
#[derive(Debug, Clone, Copy)]
struct Measured {
    bias: f32,
    sigma: f32,
}

impl Measured {
    fn worst_of(cells: impl Iterator<Item = (f32, f32)>) -> Self {
        let mut bias = 0.0f32;
        let mut sigma = 0.0f32;
        for (b, s) in cells {
            bias = bias.max(b.abs());
            sigma = sigma.max(s);
        }
        Self { bias, sigma }
    }
}

// ── Edge1D ───────────────────────────────────────────────────────────────

/// 64-sample antialiased step at `edge_x`, blurred by `sigma`, `lsb` uniform
/// noise added per sample (seeded by `trial`), quantised to `u8`.
fn edge1d_signal(edge_x: f32, sigma: f32, lsb: f32, trial: u64) -> Vec<u8> {
    let mut rng = Lcg(0x9E37_79B9_7F4A_7C15 ^ trial.wrapping_mul(0x2545_F491));
    (0..64)
        .map(|i| {
            let d = i as f32 - edge_x;
            let v = DARK + (BRIGHT - DARK) * gaussian_cdf(d / sigma) + rng.signed(lsb);
            v.round().clamp(0.0, 255.0) as u8
        })
        .collect()
}

fn edge1d_sweep() -> Measured {
    let sigmas = [0.5f32, 1.0, 2.0, 3.0];
    let noises = [0.0f32, 2.0, 5.0];
    let offsets = [0.0f32, 0.25, 0.5, 0.75];
    const TRIALS_NOISY: u64 = 25;

    let mut det = Edge1DDetector::new();
    let mut cells = Vec::new();

    for &sigma in &sigmas {
        for &lsb in &noises {
            for &offset in &offsets {
                let edge_x = 32.0 + offset;
                let trials = if lsb > 0.0 { TRIALS_NOISY } else { 1 };
                let mut errs = Vec::with_capacity(trials as usize);
                for trial in 0..trials {
                    let signal = edge1d_signal(edge_x, sigma, lsb, trial);
                    let cfg = Edge1DConfig {
                        sigma,
                        refine: SubpixRefine::Parabolic3,
                        ..Edge1DConfig::default()
                    };
                    let peaks = det.detect(&signal, &cfg).expect("a valid config");
                    let peak = peaks
                        .iter()
                        .filter(|p| p.polarity == EdgePolarity::Rising)
                        .max_by(|a, b| a.strength.total_cmp(&b.strength))
                        .unwrap_or_else(|| {
                            panic!("no rising edge at sigma={sigma} lsb={lsb} offset={offset}")
                        });
                    errs.push(peak.x - edge_x);
                }
                cells.push(mean_std(&errs));
            }
        }
    }
    Measured::worst_of(cells.into_iter())
}

// ── Edge2D and Caliper share an antialiased 2-D straight-edge fixture ────

/// `size x size` antialiased straight edge: the true line is
/// `dot(n, p - center) = offset`, `n = (cos(angle), sin(angle))` pointing
/// dark-to-bright, blurred by `sigma`, `lsb` uniform noise per pixel.
fn straight_edge_image(
    size: usize,
    angle: f32,
    offset: f32,
    sigma: f32,
    lsb: f32,
    trial: u64,
) -> (Image<u8>, Vec2f, Point2f) {
    let (cs, sn) = (angle.cos(), angle.sin());
    let n = Vec2f::new(cs, sn);
    let center = Point2f::new(size as f32 / 2.0, size as f32 / 2.0);
    let mut rng = Lcg(0xC2B2_AE3D_27D4_EB4F ^ trial.wrapping_mul(0x9E37_79B9));

    let mut data = vec![0u8; size * size];
    for y in 0..size {
        for x in 0..size {
            let d = n.x * (x as f32 - center.x) + n.y * (y as f32 - center.y) - offset;
            let v = DARK + (BRIGHT - DARK) * gaussian_cdf(d / sigma) + rng.signed(lsb);
            data[y * size + x] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
    (
        Image::from_vec(size, size, data).expect("valid image"),
        n,
        center,
    )
}

const EDGE2D_SIZE: usize = 96;
/// Edgels within this margin of the border are dropped — `BorderMode::Clamp`
/// and NMS both distort the last couple of rows/columns.
const EDGE2D_MARGIN: f32 = 16.0;

fn edge2d_sweep() -> Measured {
    let angles_deg = [0.0f32, 30.0, 45.0, 60.0, 90.0];
    let sigmas = [0.5f32, 1.0, 2.0, 3.0];
    let noises = [0.0f32, 2.0, 5.0];
    const TRIALS_NOISY: u64 = 5;

    let mut det = Edge2DDetector::new();
    let mut cells = Vec::new();

    for &angle_deg in &angles_deg {
        let angle = angle_deg.to_radians();
        for &sigma in &sigmas {
            // `Hysteresis::Auto` derives thresholds from *this frame's* peak
            // response — at a heavy blur + high noise combination the true
            // edge's own peak is weak enough that noise-driven local maxima
            // elsewhere in the (otherwise flat) image cross the low
            // threshold and hysteresis-chain across the whole frame. A real
            // system characterises its scene contrast once and holds the
            // threshold fixed rather than re-deriving it from a noisy frame,
            // so measure the clean peak at this sigma once and reuse it —
            // representative *and* avoids that failure mode.
            let (clean, _, _) = straight_edge_image(EDGE2D_SIZE, angle, 0.0, sigma, 0.0, 0);
            let (_, clean_grads) = det
                .detect_with_gradients(
                    clean.as_view(),
                    &Edge2DConfig {
                        smooth_kind: SmoothKind::None,
                        ..Edge2DConfig::default()
                    },
                )
                .unwrap();
            let clean_peak = clean_grads.mag.iter().copied().fold(0.0f32, f32::max);
            let hysteresis = Hysteresis::Manual {
                low: 0.2 * clean_peak,
                high: 0.4 * clean_peak,
            };

            for &lsb in &noises {
                let trials = if lsb > 0.0 { TRIALS_NOISY } else { 1 };
                let mut errs = Vec::new();
                for trial in 0..trials {
                    let (img, n, center) =
                        straight_edge_image(EDGE2D_SIZE, angle, 0.0, sigma, lsb, trial);
                    let cfg = Edge2DConfig {
                        smooth_kind: SmoothKind::None,
                        hysteresis,
                        subpix: Subpix2D::ParabolicAlongNormal,
                    };
                    let edgels = det.detect(img.as_view(), &cfg).unwrap();
                    let lo = EDGE2D_MARGIN;
                    let hi = EDGE2D_SIZE as f32 - EDGE2D_MARGIN;
                    for e in &edgels {
                        if e.p.x < lo || e.p.x > hi || e.p.y < lo || e.p.y > hi {
                            continue;
                        }
                        let err = n.x * (e.p.x - center.x) + n.y * (e.p.y - center.y);
                        errs.push(err);
                    }
                }
                assert!(
                    !errs.is_empty(),
                    "no interior edgels at angle={angle_deg} sigma={sigma} lsb={lsb}"
                );
                cells.push(mean_std(&errs));
            }
        }
    }
    Measured::worst_of(cells.into_iter())
}

// ── Caliper (measure) ────────────────────────────────────────────────────

fn caliper_sweep() -> Measured {
    let angles_deg = [0.0f32, 30.0, 45.0, 60.0, 90.0];
    let sigmas = [0.5f32, 1.0, 2.0, 3.0];
    let noises = [0.0f32, 2.0, 5.0];
    let half_widths = [1.0f32, 3.0, 6.0, 10.0];
    let offsets = [0.0f32, 0.25, 0.5, 0.75];
    const TRIALS_NOISY: u64 = 15;

    let mut cells = Vec::new();

    for &angle_deg in &angles_deg {
        let angle = angle_deg.to_radians();
        for &sigma in &sigmas {
            for &half_width in &half_widths {
                for &lsb in &noises {
                    let trials = if lsb > 0.0 { TRIALS_NOISY } else { 1 };
                    let mut errs = Vec::with_capacity(trials as usize * offsets.len());
                    for &offset in &offsets {
                        for trial in 0..trials {
                            let (img, _n, center) =
                                straight_edge_image(EDGE2D_SIZE, angle, offset, sigma, lsb, trial);
                            let rect = MeasureRect {
                                center,
                                angle,
                                half_len: 15.0,
                                half_width,
                            };
                            let cfg = MeasureConfig {
                                polarity: PolaritySelect::Rising,
                                profile: ProfileConfig {
                                    sigma,
                                    ..ProfileConfig::default()
                                },
                                ..MeasureConfig::default()
                            };
                            let mut cal = Caliper::rect(rect, cfg).expect("a valid caliper");
                            let edges = cal.measure(img.as_view()).unwrap_or_else(|r| {
                                panic!(
                                    "caliper rejected at angle={angle_deg} sigma={sigma} \
                                     half_width={half_width} lsb={lsb} offset={offset}: {r:?}"
                                )
                            });
                            errs.push(edges[0].t - offset);
                        }
                    }
                    cells.push(mean_std(&errs));
                }
            }
        }
    }
    Measured::worst_of(cells.into_iter())
}

// ── fit_circle ───────────────────────────────────────────────────────────

/// `n` points around a circle of `radius`, covering `extent_deg` degrees
/// starting at 0, jittered radially by `noise_px` and with `outlier_frac`
/// of the points replaced by points well off the circle.
fn circle_points(
    center: Point2f,
    radius: f32,
    extent_deg: f32,
    noise_px: f32,
    outlier_frac: f32,
    trial: u64,
) -> Vec<Point2f> {
    const N: usize = 40;
    let mut rng = Lcg(0x1234_5678_9ABC_DEF0 ^ trial.wrapping_mul(0xA24B_AED4));
    let extent = extent_deg.to_radians();
    let n_outliers = ((N as f32) * outlier_frac).round() as usize;

    (0..N)
        .map(|i| {
            let phi = if N > 1 {
                i as f32 / (N - 1) as f32 * extent
            } else {
                0.0
            };
            if i < n_outliers {
                // Gross outlier: 8-15 px off the circle, not a near-miss.
                let off = 8.0 + rng.next_unit() * 7.0;
                let dir = rng.next_unit() * std::f32::consts::TAU;
                center
                    + Vec2f::new(phi.cos(), phi.sin()) * radius
                    + Vec2f::new(dir.cos(), dir.sin()) * off
            } else {
                let r = radius + rng.signed(noise_px);
                center + Vec2f::new(phi.cos(), phi.sin()) * r
            }
        })
        .collect()
}

fn fit_circle_sweep() -> Measured {
    fit_circle_over(&[30.0, 90.0, 180.0, 360.0])
}

/// The same without the 30 deg arc.
fn fit_circle_ordinary_sweep() -> Measured {
    fit_circle_over(&[90.0, 180.0, 360.0])
}

fn fit_circle_over(extents_deg: &[f32]) -> Measured {
    let noises_px = [0.0f32, 0.05, 0.15];
    let outlier_fracs = [0.0f32, 0.10];
    const TRIALS: u64 = 20;

    let truth = Point2f::new(150.0, 120.0);
    let radius = 60.0f32;
    // RANSAC finds an outlier-free consensus set before the Tukey-weighted
    // geometric refinement polishes it. Without RANSAC, a 30 deg arc with
    // 10% gross outliers among only 40 points corrupts the algebraic (Taubin)
    // initial fit badly enough that Tukey's own annealing (which starts from
    // *that* fit's residuals) down-weights every point — a real degenerate
    // case, not a test artifact.
    //
    // A 30 deg arc is nearly a straight chord, and near-collinear points are
    // famously ill-posed for circle fitting: circles of very different
    // radius/centre can all pass within a small tolerance of most of the
    // same near-straight point cloud, so RANSAC's own consensus metric
    // becomes ambiguous — a tighter `inlier_tol` (0.3 px, tuned to this
    // sweep's noise scale rather than the 1.0 px generic default) and a
    // higher `min_inliers` bar cut most of that down, but not all of it: a
    // couple of trials at extent=30 deg + 10% outliers still land a
    // catastrophically wrong consensus (multi-pixel radius error). That is
    // this operator's genuine worst case, not a bug, and it is exactly why
    // `min_inliers` exists — see the envelope note on the row below.
    let cfg = FitConfig {
        loss: RobustLoss::Tukey { c: 3.0 },
        ransac: Some(RansacConfig {
            iters: 1000,
            inlier_tol: 0.3,
            min_inliers: 20,
            ..RansacConfig::default()
        }),
        ..FitConfig::default()
    };

    let mut cells = Vec::new();
    for &extent in extents_deg {
        for &noise in &noises_px {
            for &outlier_frac in &outlier_fracs {
                let trials = if noise > 0.0 || outlier_frac > 0.0 {
                    TRIALS
                } else {
                    1
                };
                let mut radius_errs = Vec::with_capacity(trials as usize);
                let mut center_errs = Vec::with_capacity(trials as usize);
                for trial in 0..trials {
                    let pts = circle_points(truth, radius, extent, noise, outlier_frac, trial);
                    let fit = fit_circle(&pts, &cfg).unwrap_or_else(|e| {
                        panic!("fit_circle failed at extent={extent} noise={noise} outlier_frac={outlier_frac}: {e}")
                    });
                    radius_errs.push(fit.model.radius - radius);
                    let dc = fit.model.center - truth;
                    center_errs.push((dc.x * dc.x + dc.y * dc.y).sqrt());
                }
                let (radius_bias, _) = mean_std(&radius_errs);
                let (_, center_sigma) = mean_std(&center_errs);
                cells.push((radius_bias, center_sigma));
            }
        }
    }
    Measured::worst_of(cells.into_iter())
}

// ── ShapeMatcher: a synthetic L-shape (mirrors tests/shape_matching.rs's ──
// SDF + smoothstep renderer, kept local rather than shared across the two
// separate test binaries — see that file for the fuller shape zoo). ───────

const SM_SIZE: usize = 320;

/// An L-shape: asymmetric, with straight edges and corners, so both
/// translation and rotation are well constrained.
fn sdf_l_shape(p: (f32, f32)) -> f32 {
    let a = sdf_box((p.0, p.1 + 25.0), (35.0, 10.0));
    let b = sdf_box((p.0 + 25.0, p.1), (10.0, 35.0));
    a.min(b)
}

/// `l_shape_at` at an explicit true `scale`: the L-shape's SDF is evaluated
/// in *model* units (`(mx, my) / scale`), then the returned distance is
/// scaled back up by `scale` before the antialiasing smoothstep. That keeps
/// the rendered edge's blur width at a fixed ~1 image pixel regardless of
/// `scale` — matching a camera's own blur, which does not shrink just
/// because the part in view got smaller — rather than the edge sharpening
/// or softening as an artifact of the fixture.
fn l_shape_at_scaled(cx: f32, cy: f32, angle: f32, scale: f32) -> Image<u8> {
    let (sn, cs) = angle.sin_cos();
    let mut data = vec![0u8; SM_SIZE * SM_SIZE];
    for y in 0..SM_SIZE {
        for x in 0..SM_SIZE {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let mx = (cs * dx + sn * dy) / scale;
            let my = (-sn * dx + cs * dy) / scale;
            let d_image = sdf_l_shape((mx, my)) * scale;
            let t = smoothstep(-1.0, 1.0, -d_image);
            data[y * SM_SIZE + x] = (DARK + (BRIGHT - DARK) * t).round().clamp(0.0, 255.0) as u8;
        }
    }
    Image::from_vec(SM_SIZE, SM_SIZE, data).expect("valid image")
}

fn l_shape_at(cx: f32, cy: f32, angle: f32) -> Image<u8> {
    l_shape_at_scaled(cx, cy, angle, 1.0)
}

fn l_shape_roi() -> Rect2f {
    Rect2f {
        x: 90.0,
        y: 90.0,
        width: 140.0,
        height: 140.0,
    }
}

fn build_l_shape_model() -> ShapeModel {
    let reference = l_shape_at(160.0, 160.0, 0.0);
    ShapeModelBuilder::new()
        .build(
            reference.as_view(),
            l_shape_roi(),
            &ShapeModelConfig::default(),
        )
        .expect("L-shape model builds")
}

/// Where the model's reference point (the point-cloud centroid, offset `o`
/// from the shape's own origin at `(160, 160)`) lands under pose `(cx, cy,
/// angle)` — mirrors `tests/shape_matching.rs`'s `expected_position`.
fn expected_position(model: &ShapeModel, cx: f32, cy: f32, angle: f32) -> Point2f {
    let o = Vec2f::new(model.origin().x - 160.0, model.origin().y - 160.0);
    let (sn, cs) = angle.sin_cos();
    Point2f::new(cx + (cs * o.x - sn * o.y), cy + (sn * o.x + cs * o.y))
}

fn find_one(scene: &Image<u8>, model: &ShapeModel, cfg: &ShapeSearchConfig) -> Point2f {
    ShapeMatcher::new()
        .find(scene.as_view(), model, cfg)
        .expect("a valid config")
        .into_iter()
        .next()
        .expect("model must be found in its own synthetic scene")
        .position
}

fn shape_matcher_translation_sweep() -> Measured {
    let model = build_l_shape_model();
    let cfg = ShapeSearchConfig {
        refinement: Refinement::LeastSquares,
        ..Default::default()
    };
    let base = (160.0f32, 160.0f32);
    let steps = [0.0f32, 0.25, 0.5, 0.75, 1.0];

    let mut errs = Vec::with_capacity(steps.len());
    for &dx in &steps {
        let (cx, cy) = (base.0 + dx, base.1);
        let scene = l_shape_at(cx, cy, 0.0);
        let position = find_one(&scene, &model, &cfg);
        let want = expected_position(&model, cx, cy, 0.0);
        errs.push(position.x - want.x);
    }
    let (bias, sigma) = mean_std(&errs);
    Measured { bias, sigma }
}

fn shape_matcher_rotation_sweep() -> Measured {
    let model = build_l_shape_model();
    let cfg = ShapeSearchConfig {
        refinement: Refinement::LeastSquares,
        ..Default::default()
    };

    let mut errs_deg = Vec::new();
    for deg in (0..360).step_by(30) {
        let angle = (deg as f32).to_radians();
        let scene = l_shape_at(160.0, 160.0, angle);
        let m = ShapeMatcher::new()
            .find(scene.as_view(), &model, &cfg)
            .expect("a valid config")
            .into_iter()
            .next()
            .unwrap_or_else(|| panic!("not found at {deg} deg"));
        let err = wrap_angle(m.angle() - wrap_angle(angle)).to_degrees();
        errs_deg.push(err);
    }
    let (bias, sigma) = mean_std(&errs_deg);
    Measured { bias, sigma }
}

// ── ShapeMatcher: scale sweep ──────────────────────────────────────────────
//
// The matcher's scale search is a discrete scan. The working hypothesis is
// that it degrades well before the edges of a wide `scale_range`, and this
// sweep exists to measure that honestly rather than assume it. It deliberately does not touch any matching code —
// only measures it.
//
// The model is taught at scale 1.0 with `scale_range = (0.45, 2.1)`; scenes
// are rendered at 12 true scales geometrically spaced over [0.5, 2.0], each
// at 3 rotations. Per scale: found-rate (across the 3 rotations), and — only
// over the sub-range where the *pinned baseline* found every trial — scale
// bias/sigma and position bias/sigma.
//
// **Measured result (2026-08-20)**: on this clean, noise-free, clutter-free
// synthetic fixture, found-rate is 100% at *every* one of the 12 scales —
// the hypothesis that this operator degrades badly away from 1.0 does not
// hold here, given a model whose own `scale_range` was taught wide enough to
// match what is searched. Scale bias stays under 0.15% and position bias
// under 0.03 px across the whole 0.5-2.0x range; see the full per-scale
// table in `BASELINE_FOUND_RATE`'s and the two envelope rows' comments. This
// does not contradict the canend field data (which is noisy and
// cluttered) or its degradation hypothesis for a model taught at the
// *default* `scale_range = (1.0, 1.0)` — it isolates one variable: given a
// correctly-configured model, the discrete scan itself is not the bottleneck
// on a clean scene.

/// 12 scales geometrically spaced over `[lo, hi]` inclusive.
fn geometric_scales(lo: f32, hi: f32, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let t = i as f32 / (n - 1) as f32;
            lo * (hi / lo).powf(t)
        })
        .collect()
}

/// [`expected_position`], generalised to a nonzero true scale.
fn expected_position_scaled(
    model: &ShapeModel,
    cx: f32,
    cy: f32,
    angle: f32,
    scale: f32,
) -> Point2f {
    let o = Vec2f::new(model.origin().x - 160.0, model.origin().y - 160.0);
    let (sn, cs) = angle.sin_cos();
    Point2f::new(
        cx + scale * (cs * o.x - sn * o.y),
        cy + scale * (sn * o.x + cs * o.y),
    )
}

fn build_l_shape_model_scale_range() -> ShapeModel {
    let reference = l_shape_at_scaled(160.0, 160.0, 0.0, 1.0);
    ShapeModelBuilder::new()
        .build(
            reference.as_view(),
            l_shape_roi(),
            &ShapeModelConfig {
                scale_range: (0.45, 2.1),
                ..ShapeModelConfig::default()
            },
        )
        .expect("scale-range L-shape model builds")
}

const N_SCALES: usize = 12;
const SCALE_ROTATIONS_DEG: [f32; 3] = [0.0, 120.0, 240.0];

/// Found-rate baseline, pinned from the 2026-08-20 measurement below. A run
/// that finds the model in *fewer* trials than this at any scale is a
/// regression — the found set must not shrink. Measured full table (12
/// scales, geometrically spaced 0.5..2.0, 3 rotations {0, 120, 240} deg
/// each; `cargo test -p vision-metrology --all-features --test accuracy --
/// --nocapture`, ~130s):
///
/// | scale  | found | scale bias | scale sigma | pos bias (px) | pos sigma (px) |
/// |-------:|:-----:|-----------:|-------------:|---------------:|-----------------:|
/// | 0.5000 | 3/3   | -0.0014    | 0.0000       | 0.0218          | 0.0012            |
/// | 0.5672 | 3/3   | -0.0014    | 0.0003       | 0.0151          | 0.0023            |
/// | 0.6433 | 3/3   | -0.0007    | 0.0001       | 0.0070          | 0.0039            |
/// | 0.7297 | 3/3   | -0.0006    | 0.0001       | 0.0083          | 0.0010            |
/// | 0.8278 | 3/3   | -0.0002    | 0.0002       | 0.0063          | 0.0028            |
/// | 0.9389 | 3/3   |  0.0000    | 0.0002       | 0.0020          | 0.0006            |
/// | 1.0650 | 3/3   |  0.0005    | 0.0002       | 0.0050          | 0.0014            |
/// | 1.2081 | 3/3   |  0.0006    | 0.0001       | 0.0053          | 0.0036            |
/// | 1.3704 | 3/3   |  0.0005    | 0.0001       | 0.0097          | 0.0001            |
/// | 1.5544 | 3/3   |  0.0007    | 0.0001       | 0.0058          | 0.0039            |
/// | 1.7632 | 3/3   |  0.0006    | 0.0002       | 0.0105          | 0.0002            |
/// | 2.0000 | 3/3   |  0.0006    | 0.0003       | 0.0131          | 0.0003            |
///
/// Re-measured 2026-10-16, after edgels stopped snapping to pixel centres
/// (issue #99): still 3/3 at every scale. The worst position bias drops to
/// 0.0191 px; the worst scale cell is now 1.3704 (bias 0.0017, sigma 0.0012).
///
/// Found every trial at every scale — see the module-level comment above
/// for why that does not contradict the field-data hypothesis. The
/// offset-collapse at `scale < 1` this table's own worst cells hint at
/// (`0.5000`'s pos sigma is the row's largest) was investigated as a fix
/// and **deliberately left unfixed**: every dedup
/// design tried was measured either too expensive (+35% on
/// `shape_find_1280x1024_scale_0p8_1p25`) or, once cheap enough, a real
/// correctness regression worse than the inflation it aimed to fix (up to
/// 0.46 px position error from a search/report scoring mismatch) — see
/// `matching::score::score_pose`'s own doc and the scale-invariance ADR in
/// `docs/dev/adr/` for the full account of what was tried and why each was rejected.
const BASELINE_FOUND_RATE: [f32; N_SCALES] = [1.0; N_SCALES];

struct ScaleCell {
    scale_stat: (f32, f32),
    pos_stat: (f32, f32),
}

/// Runs the full scale x rotation grid once, asserting the found-rate
/// regression guard as a side effect, and returns per-scale bias/sigma for
/// both the recovered scale and the recovered position.
fn scale_sweep_cells() -> Vec<ScaleCell> {
    let model = build_l_shape_model_scale_range();
    let cfg = ShapeSearchConfig {
        refinement: Refinement::LeastSquares,
        ..Default::default()
    };
    let scales = geometric_scales(0.5, 2.0, N_SCALES);

    scales
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let mut scale_errs = Vec::with_capacity(SCALE_ROTATIONS_DEG.len());
            let mut pos_errs = Vec::with_capacity(SCALE_ROTATIONS_DEG.len());
            let mut found = 0usize;
            for &rot_deg in &SCALE_ROTATIONS_DEG {
                let angle = rot_deg.to_radians();
                let scene = l_shape_at_scaled(160.0, 160.0, angle, s);
                if let Some(m) = ShapeMatcher::new()
                    .find(scene.as_view(), &model, &cfg)
                    .expect("a valid config")
                    .into_iter()
                    .next()
                {
                    found += 1;
                    scale_errs.push(m.scale() - s);
                    let want = expected_position_scaled(&model, 160.0, 160.0, angle, s);
                    let d = m.position - want;
                    pos_errs.push((d.x * d.x + d.y * d.y).sqrt());
                }
            }
            let found_rate = found as f32 / SCALE_ROTATIONS_DEG.len() as f32;
            let scale_stat = if scale_errs.is_empty() {
                (0.0, 0.0)
            } else {
                mean_std(&scale_errs)
            };
            let pos_stat = if pos_errs.is_empty() {
                (0.0, 0.0)
            } else {
                mean_std(&pos_errs)
            };
            eprintln!(
                "scale_sweep: scale={s:.4} found={found}/{} found_rate={found_rate:.2} \
                 scale_bias={:.4} scale_sigma={:.4} pos_bias={:.4} pos_sigma={:.4}",
                SCALE_ROTATIONS_DEG.len(),
                scale_stat.0,
                scale_stat.1,
                pos_stat.0,
                pos_stat.1
            );
            assert!(
                found_rate + 1e-6 >= BASELINE_FOUND_RATE[i],
                "scale sweep regression at scale idx {i} (s={s:.4}): found_rate {found_rate:.2} \
                 dropped below the pinned baseline {:.2} — the found set must not shrink",
                BASELINE_FOUND_RATE[i]
            );
            ScaleCell {
                scale_stat,
                pos_stat,
            }
        })
        .collect()
}

/// Scale bias/sigma, gated only over the scales the pinned baseline found
/// at every rotation — see the module-level comment on why the rest of the
/// grid is measured and recorded, not gated.
fn shape_matcher_scale_bias_sweep() -> Measured {
    let cells = scale_sweep_cells();
    Measured::worst_of(
        cells
            .iter()
            .zip(BASELINE_FOUND_RATE)
            .filter(|(_, baseline)| *baseline >= 1.0)
            .map(|(c, _)| c.scale_stat),
    )
}

/// Position bias/sigma (pixels), same gating as [`shape_matcher_scale_bias_sweep`].
fn shape_matcher_scale_position_sweep() -> Measured {
    let cells = scale_sweep_cells();
    Measured::worst_of(
        cells
            .iter()
            .zip(BASELINE_FOUND_RATE)
            .filter(|(_, baseline)| *baseline >= 1.0)
            .map(|(c, _)| c.pos_stat),
    )
}

// ── estimate-then-verify (`vision_metrology::scale`) ──────────────────────
//
// The scan rows above measure a *wide* discrete scale scan against a model
// deliberately taught with a wide `scale_range = (0.45, 2.1)` — necessary
// for that scan to find anything at all away from 1.0. Estimate-then-verify
// addresses the other half of the problem: (a) search *cost*
// across a wide range is linear in how wide it is, and (b) a model taught
// with the *default*, narrow `scale_range = (1, 1)` cannot be found by a
// scan at all away from 1.0, however wide the search config asks for — the
// model's own range clamps it (see `intersect` in `matching::matcher`).
// `find_scale_invariant` (moments hint) is run over the identical 12-scale
// x 3-rotation grid, on a model taught with the *default* `scale_range`,
// so this is an apples-to-apples comparison against `BASELINE_FOUND_RATE`
// with the harder starting point (b) describes.

fn estimate_verify_roi() -> Rect2f {
    // Generous relative to `l_shape_roi()`: must bound the object at every
    // scale up to 2.0x, not just 1.0x, since `estimate_scale_moments`
    // segments whatever `SM_SIZE`x`SM_SIZE` canvas region it is given.
    Rect2f {
        x: 60.0,
        y: 60.0,
        width: 200.0,
        height: 200.0,
    }
}

fn estimate_verify_cfg() -> ScaleInvariantConfig {
    ScaleInvariantConfig {
        moments: MomentScaleConfig {
            polarity: BlobPolarity::BrightOnDark,
            ..Default::default()
        },
        search: ShapeSearchConfig {
            refinement: Refinement::LeastSquares,
            ..Default::default()
        },
        ..Default::default()
    }
}

/// Same grid as [`scale_sweep_cells`], but the model is taught with the
/// *default* `scale_range = (1, 1)` (motivation (b) above) and every scale
/// is recovered via `find_scale_invariant`'s moments hint rather than a
/// scan. Asserts the found-rate regression guard exactly like
/// `scale_sweep_cells` — same [`BASELINE_FOUND_RATE`] array: the found-rate
/// must be >= the existing scan's.
fn estimate_verify_sweep_cells() -> Vec<ScaleCell> {
    let model = build_l_shape_model(); // default scale_range (1.0, 1.0)
    let cfg = estimate_verify_cfg();
    let roi = estimate_verify_roi();
    let scales = geometric_scales(0.5, 2.0, N_SCALES);

    scales
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let mut scale_errs = Vec::with_capacity(SCALE_ROTATIONS_DEG.len());
            let mut pos_errs = Vec::with_capacity(SCALE_ROTATIONS_DEG.len());
            let mut found = 0usize;
            for &rot_deg in &SCALE_ROTATIONS_DEG {
                let angle = rot_deg.to_radians();
                let scene = l_shape_at_scaled(160.0, 160.0, angle, s);
                if let Some(m) =
                    find_scale_invariant(&model, scene.as_view(), ScaleHint::Roi(roi), &cfg)
                        .ok()
                        .and_then(|v| v.into_iter().next())
                {
                    found += 1;
                    scale_errs.push(m.scale() - s);
                    let want = expected_position_scaled(&model, 160.0, 160.0, angle, s);
                    let d = m.position - want;
                    pos_errs.push((d.x * d.x + d.y * d.y).sqrt());
                }
            }
            let found_rate = found as f32 / SCALE_ROTATIONS_DEG.len() as f32;
            let scale_stat = if scale_errs.is_empty() {
                (0.0, 0.0)
            } else {
                mean_std(&scale_errs)
            };
            let pos_stat = if pos_errs.is_empty() {
                (0.0, 0.0)
            } else {
                mean_std(&pos_errs)
            };
            eprintln!(
                "estimate_verify: scale={s:.4} found={found}/{} found_rate={found_rate:.2} \
                 scale_bias={:.4} scale_sigma={:.4} pos_bias={:.4} pos_sigma={:.4}",
                SCALE_ROTATIONS_DEG.len(),
                scale_stat.0,
                scale_stat.1,
                pos_stat.0,
                pos_stat.1
            );
            assert!(
                found_rate + 1e-6 >= BASELINE_FOUND_RATE[i],
                "estimate-then-verify regression at scale idx {i} (s={s:.4}): found_rate \
                 {found_rate:.2} dropped below the scan baseline {:.2} — the found-rate must \
                 stay >= the existing scan row",
                BASELINE_FOUND_RATE[i]
            );
            ScaleCell {
                scale_stat,
                pos_stat,
            }
        })
        .collect()
}

fn estimate_verify_scale_bias_sweep() -> Measured {
    Measured::worst_of(estimate_verify_sweep_cells().iter().map(|c| c.scale_stat))
}

fn estimate_verify_position_sweep() -> Measured {
    Measured::worst_of(estimate_verify_sweep_cells().iter().map(|c| c.pos_stat))
}

/// Cost comparison: the wide discrete scan
/// (baseline model, `scale_range` unrestricted — the full model range is
/// searched) vs. estimate-then-verify (default-taught model,
/// `find_scale_invariant`), timed on the identical scene. Not a strict
/// gate on absolute numbers (wall-clock varies by machine) — the assertion
/// is the qualitative claim estimate-then-verify rests on: it is not
/// slower than a wide scan, and doesn't scale up with how wide a range
/// *would* have needed to be scanned. Numbers are recorded regardless, same
/// discipline as every other row in this suite. Measured 2026-08-20 (M4
/// Pro, one scene at true scale 1.6, 5 trials each): wide scan 1622 ms,
/// estimate+verify 745 ms — **2.18x**. The gap is a lower bound on the
/// real saving: the scan's cost is roughly linear in the number of
/// scale steps swept (`scale_range` width / `scale_step`), so a wider
/// `scale_range` widens the scan further while estimate+verify's cost stays
/// fixed (one estimate + one narrow-band search, regardless of how far the
/// true scale turns out to be from 1.0).
#[test]
fn scale_estimate_vs_scan_cost() {
    let scan_model = build_l_shape_model_scale_range();
    let narrow_model = build_l_shape_model();
    let scene = l_shape_at_scaled(160.0, 160.0, 0.3, 1.6);
    let roi = estimate_verify_roi();
    let ev_cfg = estimate_verify_cfg();
    let scan_cfg = ShapeSearchConfig {
        refinement: Refinement::LeastSquares,
        ..Default::default()
    };

    // Warm up (pyramid/scratch-buffer allocation should not count).
    let _ = vision_metrology::matching::ShapeMatcher::new()
        .find(scene.as_view(), &scan_model, &scan_cfg)
        .expect("a valid config");
    let _ = find_scale_invariant(&narrow_model, scene.as_view(), ScaleHint::Roi(roi), &ev_cfg);

    const TRIALS: u32 = 5;
    let t0 = std::time::Instant::now();
    for _ in 0..TRIALS {
        let mut matcher = vision_metrology::matching::ShapeMatcher::new();
        let m = matcher
            .find(scene.as_view(), &scan_model, &scan_cfg)
            .expect("a valid config");
        assert!(!m.is_empty(), "wide scan must find the scene object");
    }
    let scan_time = t0.elapsed() / TRIALS;

    let t1 = std::time::Instant::now();
    for _ in 0..TRIALS {
        let m = find_scale_invariant(&narrow_model, scene.as_view(), ScaleHint::Roi(roi), &ev_cfg)
            .expect("estimate-then-verify succeeds");
        assert!(
            !m.is_empty(),
            "estimate-then-verify must find the scene object"
        );
    }
    let estimate_verify_time = t1.elapsed() / TRIALS;

    eprintln!(
        "scale_estimate_vs_scan_cost: wide_scan={:.3}ms estimate_verify={:.3}ms ratio={:.2}x",
        scan_time.as_secs_f64() * 1e3,
        estimate_verify_time.as_secs_f64() * 1e3,
        scan_time.as_secs_f64() / estimate_verify_time.as_secs_f64().max(1e-9)
    );
    assert!(
        estimate_verify_time <= scan_time,
        "estimate-then-verify ({:.3}ms) should not be slower than the wide scan it replaces \
         ({:.3}ms)",
        estimate_verify_time.as_secs_f64() * 1e3,
        scan_time.as_secs_f64() * 1e3
    );
}

// ── ShapeMatch::model_frame_map repeatability ─────────────────────────────
//
// The number that decides anomaly-pipeline viability: rectify the same
// object, found independently at K slightly different subpixel poses, and
// measure how consistent the resulting canonical crop is. If a taught model
// and identical scene, re-photographed with only sub-pixel jitter in
// position/rotation/scale, cannot rectify to (near-)identical crops, no
// anomaly model trained on those crops can tell object variation from
// rectification noise.
//
// `bias`/`sigma` here are **intensity units** (8-bit grayscale), not pixels:
// per destination pixel, across the K crops, `sigma` is the standard
// deviation and `bias` (against a direct model-frame render of the taught
// reference image, sampled with an identity pose — no search involved) is
// the mean absolute difference. Both are averaged only over pixels every one
// of the K crops *and* the reference agree are valid (`apply_with_mask`'s
// mask, intersected) — the whole point of the mask is to keep border-fill
// pixels out of exactly this kind of measurement.

const RECTIFY_K: usize = 12;

/// A `1x`-resolution crop of the L-shape's own ROI — model-frame coordinates
/// already line up with `l_shape_roi()` since the reference image *is* the
/// model frame.
fn rectify_crop_spec() -> CropSpec {
    CropSpec::new(l_shape_roi(), 1.0)
}

/// Ground truth: the model-frame rect sampled directly out of the taught
/// reference image via an identity `dst -> src` map — no matcher, no search,
/// just the pixels the model was built from.
fn rectify_reference_crop(spec: &CropSpec) -> (Vec<f32>, Vec<u8>) {
    let reference = l_shape_at(160.0, 160.0, 0.0);
    let (w, h) = spec.output_size().expect("a valid spec");
    let (rx, ry) = (spec.rect.x, spec.rect.y);
    let map = Map::from_fn(w, h, move |x, y| (rx + x, ry + y));
    let mut dst = vec![0u8; w * h];
    let mut mask = vec![0u8; w * h];
    map.apply_with_mask(
        reference.as_view(),
        &mut dst,
        &mut mask,
        Interp::Bilinear,
        BorderMode::Constant(0u8),
    )
    .expect("reference crop resamples");
    (dst.iter().map(|&v| v as f32).collect(), mask)
}

fn rectify_repeatability_sweep() -> Measured {
    let model = build_l_shape_model();
    let spec = rectify_crop_spec();
    let (w, h) = spec.output_size().expect("a valid spec");
    let n = w * h;

    let (reference, ref_mask) = rectify_reference_crop(&spec);

    let cfg = ShapeSearchConfig {
        refinement: Refinement::LeastSquares,
        ..Default::default()
    };

    // Deterministic seed distinct from every other sweep's.
    let mut rng = Lcg(0x51F0_C1A5_9B2E_77AA);
    let mut crops: Vec<Vec<f32>> = Vec::with_capacity(RECTIFY_K);
    let mut valid_all = ref_mask;

    for _ in 0..RECTIFY_K {
        // Subpixel jitter: +-0.5 px translation, +-1 deg rotation, +-1% scale.
        let cx = 160.0 + rng.signed(0.5);
        let cy = 160.0 + rng.signed(0.5);
        let angle = rng.signed(1.0f32.to_radians());
        let scale = 1.0 + rng.signed(0.01);
        let scene = l_shape_at_scaled(cx, cy, angle, scale);

        let m = ShapeMatcher::new()
            .find(scene.as_view(), &model, &cfg)
            .expect("a valid config")
            .into_iter()
            .next()
            .expect("model must be found under subpixel jitter");

        let map = m.model_frame_map(&spec).expect("a valid spec");
        let mut dst = vec![0u8; n];
        let mut mask = vec![0u8; n];
        map.apply_with_mask(
            scene.as_view(),
            &mut dst,
            &mut mask,
            Interp::Bilinear,
            BorderMode::Constant(0u8),
        )
        .expect("crop resamples");

        for i in 0..n {
            if mask[i] == 0 {
                valid_all[i] = 0;
            }
        }
        crops.push(dst.iter().map(|&v| v as f32).collect());
    }

    let mut sigma_sum = 0.0f32;
    let mut diff_sum = 0.0f32;
    let mut count = 0usize;
    for i in 0..n {
        if valid_all[i] == 0 {
            continue;
        }
        let vals: [f32; RECTIFY_K] = std::array::from_fn(|k| crops[k][i]);
        let mean = vals.iter().sum::<f32>() / RECTIFY_K as f32;
        let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / RECTIFY_K as f32;
        sigma_sum += var.sqrt();
        diff_sum += (mean - reference[i]).abs();
        count += 1;
    }
    assert!(
        count > 0,
        "no pixel is valid across every rectified crop and the reference"
    );
    Measured {
        bias: diff_sum / count as f32,
        sigma: sigma_sum / count as f32,
    }
}

// ── corr::displacement (correlation peak vs +Lucas-Kanade) ────────────────
//
// `corr::displacement` is a ZNCC search and then either the peak of a quadratic
// surface through the scores (`Refine::None`), or inverse-compositional
// Lucas-Kanade from that peak (`Refine::LucasKanade`). On this texture, which has
// no direction, the two are equally good; `accuracy/corr_find.rs` has the
// texture on which they are not.
// The fixture is a value-noise texture evaluated *continuously*, not
// rendered once and shifted (which would itself alias), so
// `curr(x, y) = texture(x - dx, y - dy)` makes every fractional-pixel
// ground truth exact.

/// Deterministic integer-hash noise in `[0, 1)` — same construction as
/// `tests/corr.rs::hash01`; duplicated here since integration test binaries
/// do not share code.
fn corr_hash01(ix: i32, iy: i32) -> f32 {
    let mut h = (ix as i64)
        .wrapping_mul(374_761_393)
        .wrapping_add((iy as i64).wrapping_mul(668_265_263));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    ((h & 0xFFFF) as f32) / 65535.0
}

/// Smooth, aperiodic value noise (bilinear-interpolated, Hermite-eased
/// integer-grid hash) at grid spacing `cell` — evaluable at any real
/// `(x, y)`, which is what makes a fractional shift exact rather than an
/// artifact of discrete resampling.
fn corr_value_noise(x: f32, y: f32, cell: f32) -> f32 {
    let gx = x / cell;
    let gy = y / cell;
    let x0 = gx.floor() as i32;
    let y0 = gy.floor() as i32;
    let fx = gx - x0 as f32;
    let fy = gy - y0 as f32;
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);
    let a = corr_hash01(x0, y0) * (1.0 - sx) + corr_hash01(x0 + 1, y0) * sx;
    let b = corr_hash01(x0, y0 + 1) * (1.0 - sx) + corr_hash01(x0 + 1, y0 + 1) * sx;
    a * (1.0 - sy) + b * sy
}

fn corr_texture(x: f32, y: f32) -> f32 {
    128.0 + 90.0 * (corr_value_noise(x, y, 9.0) - 0.5) + 40.0 * (corr_value_noise(x, y, 2.5) - 0.5)
}

const CORR_IMG: usize = 96;

fn corr_window() -> Rect2f {
    Rect2f {
        x: 16.0,
        y: 16.0,
        width: 64.0,
        height: 64.0,
    }
}

/// Renders a `CORR_IMG x CORR_IMG` frame of `corr_texture` shifted by
/// `(dx, dy)` — the content moves by `+shift`, so `displacement` should
/// report exactly `shift` relative to the unshifted frame — with `lsb`
/// uniform noise added per pixel before quantizing.
fn corr_frame(dx: f32, dy: f32, lsb: f32, trial: u64) -> Image<u8> {
    let mut rng = Lcg(0x2545_F491_4F6C_DD1D ^ trial.wrapping_mul(0x9E37_79B9));
    let mut data = vec![0u8; CORR_IMG * CORR_IMG];
    for y in 0..CORR_IMG {
        for x in 0..CORR_IMG {
            let v = corr_texture(x as f32 - dx, y as f32 - dy) + rng.signed(lsb);
            data[y * CORR_IMG + x] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
    Image::from_vec(CORR_IMG, CORR_IMG, data).expect("valid image")
}

/// Sweeps a 10x10 grid of `(dx, dy)` in `0.0..=0.9` px (both axes) at two
/// noise levels, `refine` fixed, and returns the worst
/// cell's bias/sigma — `x` and `y` errors pooled into the same cell, same
/// treatment `edge2d_sweep` gives its edgel errors.
fn displacement_sweep(refine: Refine) -> Measured {
    let offsets = [0.0f32, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
    let noises = [0.0f32, 3.0];
    const TRIALS_NOISY: u64 = 3;

    let cfg = DisplacementConfig {
        window: corr_window(),
        search: (4, 4),
        refine,
        min_score: None,
    };

    let mut cells = Vec::new();
    for &dx in &offsets {
        for &dy in &offsets {
            for &lsb in &noises {
                let trials = if lsb > 0.0 { TRIALS_NOISY } else { 1 };
                let mut errs = Vec::with_capacity(2 * trials as usize);
                for trial in 0..trials {
                    let prev = corr_frame(0.0, 0.0, lsb, 2 * trial);
                    let curr = corr_frame(dx, dy, lsb, 2 * trial + 1);
                    let d =
                        displacement(prev.as_view(), curr.as_view(), &cfg).unwrap_or_else(|e| {
                            panic!("displacement failed at dx={dx} dy={dy} lsb={lsb}: {e}")
                        });
                    let shift = d.shift.expect("a textured window");
                    errs.push(shift.x - dx);
                    errs.push(shift.y - dy);
                }
                cells.push(mean_std(&errs));
            }
        }
    }
    Measured::worst_of(cells.into_iter())
}

fn displacement_quadratic_sweep() -> Measured {
    displacement_sweep(Refine::None)
}

fn displacement_lk_sweep() -> Measured {
    displacement_sweep(Refine::LucasKanade { iters: 3 })
}

// ── the table ────────────────────────────────────────────────────────────

struct Row {
    name: &'static str,
    measure: fn() -> Measured,
    /// Bound on `|bias|`, same units as `measure`'s output.
    bias_envelope: f32,
    /// Bound on `sigma`, same units as `measure`'s output.
    sigma_envelope: f32,
}

/// Envelopes measured 2026-08-20 (`cargo test -p vision-metrology --test
/// accuracy --all-features -- --nocapture`; the four scale rows re-measured
/// 2026-10-16, after issue #99, and the `edge2d` rows 2026-12-26), pinned at ~1.5x the worst cell
/// observed across each sweep — except `fit_circle`, whose worst cell is a
/// known-hard near-degenerate case (see `fit_circle_sweep`'s comment) and
/// whose envelope is intentionally looser than 1.5x:
///
/// | Row                                 | measured \|bias\| | measured sigma | envelope bias | envelope sigma |
/// |--------------------------------------|-------------------:|----------------:|---------------:|-----------------:|
/// | edge1d_position (px)                 | 0.042               | 0.095            | 0.07            | 0.15              |
/// | edge2d_position (px)                 | 0.100               | 1.596            | 0.15            | 2.40              |
/// | edge2d_extra_edges_at_45_deg (count) | 0                   | 0                | 0.1             | 0.1               |
/// | edge2d_lost_faint_end (percent)      | 1.25                | 1.37             | 1.9             | 2.1               |
/// | caliper_rect_position (px)           | 0.026               | 0.062            | 0.05            | 0.12              |
/// | fit_circle_radius_and_centre (px)    | 0.400               | 1.038            | 0.50            | 1.75              |
/// | fit_circle_ordinary (px, 2026-12-24) | 0.0332              | 0.1349           | 0.05            | 0.21              |
/// | lsd_ends_ordinary (px, 2026-12-24)   | 1.5892              | 1.0331           | 2.4             | 1.55              |
/// | shape_matcher_translation (px)       | 0.003               | 0.011            | 0.02            | 0.03              |
/// | shape_matcher_rotation (deg)         | 0.000               | 0.001            | 0.05            | 0.05              |
/// | shape_matcher_hidden_part (px)       | 0.022               | 0.009            | 0.034           | 0.014             |
/// | shape_matcher_hidden_part_interpolate (px) | 0.024         | 0.016            | 0.036           | 0.024             |
/// | shape_matcher_scale_bias (frac.)     | 0.0013              | 0.0002           | 0.003           | 0.001             |
/// | shape_matcher_scale_position (px)    | 0.0191              | 0.0048           | 0.04            | 0.01              |
/// | estimate_verify_scale_bias (frac.)   | 0.0013              | 0.0002           | 0.003           | 0.001             |
/// | estimate_verify_position (px)        | 0.0191              | 0.0048           | 0.04            | 0.01              |
/// | rectify_repeatability (8-bit units)  | 0.8775              | 1.6883           | 1.30            | 2.50              |
/// | displacement_quadratic (px)          | 0.0059              | 0.0077           | 0.01            | 0.012             |
/// | corr_find (px)                       | 0.0107              | 0.0046           | 0.016           | 0.007             |
/// | corr_find_turned (px)                | 0.0115              | 0.0059           | 0.017           | 0.009             |
/// | corr_find_turned_angle (deg)         | 0.0060              | 0.0041           | 0.009           | 0.006             |
/// | displacement_quadratic_oblique (px)  | 0.2376              | 0.1013           | 0.36            | 0.15              |
/// | displacement_lk (px, 2026-12-23)     | 0.0059              | 0.0088           | 0.01            | 0.014             |
/// | rig_pose_translation (mm, 2026-10-16) | 0.0002              | 0.0016           | 0.0004          | 0.0025            |
/// | rig_pose_rotation (deg, 2026-10-16)  | 0.0003              | 0.0029           | 0.0005          | 0.0045            |
/// | rig_scale_ratio (%, 2026-12-24)      | 0.2435              | 1.4712           | 0.37            | 2.2               |
/// | fit_rigid_rotation (deg, 2026-12-02) | 0.0042              | 0.0633           | 0.0065          | 0.095             |
/// | fit_rigid_translation (2026-12-02)   | 0.0044              | 0.0424           | 0.0066          | 0.064             |
/// | fit_similarity_rotation (deg, 2026-12-02) | 0.0077         | 0.0670           | 0.012           | 0.10              |
/// | fit_similarity_scale (relative, 2026-12-02) | 0.0001       | 0.0011           | 0.0003          | 0.0017            |
///
/// The strip and caliper rows (`accuracy/strip.rs`, measured 2026-10-03) run on
/// CaliperBench's pixel-integrated image model, the strips with CaliperBench's textbook
/// settings. Their worst cells are all PSF σ 2.5 px with 5 DN of noise, where the
/// textbook smoothing (σ of one 0.5 px sample) leaves the gradient peak of a broad edge
/// to the noise; the level methods average it out:
///
/// | Row                                 | measured \|bias\| | measured sigma | envelope bias | envelope sigma |
/// |--------------------------------------|-------------------:|----------------:|---------------:|-----------------:|
/// | strip_step_parabolic (px)            | 0.176               | 0.805            | 0.27            | 1.2               |
/// | strip_step_gaussian (px)             | 0.176               | 0.805            | 0.27            | 1.2               |
/// | strip_step_midpoint (px)             | 0.032               | 0.175            | 0.05            | 0.27              |
/// | strip_step_half_contrast (px)        | 0.045               | 0.170            | 0.07            | 0.26              |
/// | strip_bar_center (px)                | 0.191               | 0.735            | 0.29            | 1.1               |
/// | strip_bar_width_w10 (px)             | 0.071               | 0.120            | 0.11            | 0.18              |
/// | strip_bar_width_w2_w3 (px)           | 3.379               | 0.224            | 5.1             | 0.34              |
/// | strip_oblique_15deg (px)             | 0.083               | 0.659            | 0.13            | 1.0               |
/// | strip_oblique_30deg (px)             | 0.168               | 0.801            | 0.26            | 1.2               |
/// | caliper_rect_pixel_integrated (px)   | 0.067               | 0.304            | 0.10            | 0.46              |
/// | caliper_arc_radial_position (px)     | 0.074               | 0.229            | 0.11            | 0.35              |
///
/// The ribbon tracker rows (`accuracy/ribbon.rs`, measured 2026-10-06) track the ribbon
/// fixture's line, arc and sine with ribbons 8, 30 and 60 px wide, blurred by σ 0.8 or
/// 1.5 px, under 0, 2 or 5 DN of noise, from a prior 2 px off and bent by a further 1 px.
/// Every worst cell is σ 1.5 px at 5 DN; noise-free, every bias is under 0.011 px and
/// every spread under 0.016 px:
///
/// | Row                                 | measured \|bias\| | measured sigma | envelope bias | envelope sigma |
/// |--------------------------------------|-------------------:|----------------:|---------------:|-----------------:|
/// | ribbon_center_normal (px)              | 0.0113              | 0.0869           | 0.017           | 0.13              |
/// | ribbon_width (px)                      | 0.0214              | 0.1697           | 0.032           | 0.25              |
/// | ribbon_track_curve (px)                | 0.0120              | 0.0487           | 0.018           | 0.073             |
///
/// The coupled rows (`accuracy/ribbon.rs` with `RibbonPairing::Coupled`, and
/// `accuracy/ribbon_coupled.rs`, measured 2026-10-16) run the same sweep with coupled
/// pairing, then a light ribbon 8 px wide at 60 DN contrast under 2 DN, from a prior 2 px
/// off, with each final wall's signed error pooled over a line, an arc and a sine. The
/// walls snap to the caliper's edges, so the sweep's rows match per-station pairing's. A
/// stripe 2 px outside a wall and a highlight inside the ribbon merge with it in the
/// derivative, which no choice between edges undoes:
///
/// | Row                                 | measured \|bias\| | measured sigma | envelope bias | envelope sigma |
/// |--------------------------------------|-------------------:|----------------:|---------------:|-----------------:|
/// | ribbon_coupled_center_normal (px)      | 0.0113              | 0.0868           | 0.017           | 0.13              |
/// | ribbon_coupled_width (px)              | 0.0214              | 0.1697           | 0.032           | 0.25              |
/// | ribbon_coupled_track_curve (px)        | 0.0120              | 0.0487           | 0.018           | 0.073             |
/// | ribbon_coupled_walls (px)              | 0.0025              | 0.0578           | 0.004           | 0.087             |
/// | ribbon_coupled_walls_continuous (px)   | 0.0041              | 0.0674           | 0.0062          | 0.10              |
/// | ribbon_coupled_varying_width (px)      | 0.0055              | 0.0609           | 0.0083          | 0.091             |
/// | ribbon_coupled_distractor_2px (px)     | 0.4557              | 0.0513           | 0.68            | 0.077             |
/// | ribbon_coupled_gap (px)                | 0.0028              | 0.0579           | 0.0042          | 0.087             |
/// | ribbon_coupled_highlight (px)          | 0.1730              | 0.2142           | 0.26            | 0.32              |
///
/// The ribbon-end rows (`accuracy/ribbon_cap.rs`, measured 2026-12-03) score every rim point
/// by its exact signed distance from the end fixture's outline: a ribbon 20 px wide, axis at
/// 0°, 17° and 108°, two phases, clean and under 5 DN. The square and skewed ends' spread
/// is their blurred corners. Each row also bounds every pooled point's distance, and the
/// clipped row the run of points without evidence, inside `accuracy/ribbon_cap.rs`:
///
/// | Row                                 | measured \|bias\| | measured sigma | envelope bias | envelope sigma |
/// |--------------------------------------|-------------------:|----------------:|---------------:|-----------------:|
/// | ribbon_cap_round (px)                  | 0.0403              | 0.0587           | 0.061           | 0.089             |
/// | ribbon_cap_square (px)                 | 0.0518              | 0.2625           | 0.078           | 0.40              |
/// | ribbon_cap_skew (px)                   | 0.0723              | 0.3160           | 0.11            | 0.48              |
/// | ribbon_cap_clipped (px)                | 0.0418              | 0.0642           | 0.063           | 0.097             |
/// | ribbon_cap_distractor (px)             | 0.0498              | 0.2618           | 0.075           | 0.40              |
/// | ribbon_ends_tracked (px)               | 0.0505              | 0.2218           | 0.076           | 0.34              |
///
/// Rows 5-6 are the scale sweep: 12 true scales geometrically spaced 0.5..2.0x, 3 rotations each,
/// model taught at scale 1.0 with `scale_range = (0.45, 2.1)`. Every scale
/// found every rotation (100% found-rate — see `BASELINE_FOUND_RATE`'s full
/// per-scale table, which is also the found-rate regression guard), so
/// unlike every other row here the envelope covers the *entire* swept range,
/// not just a well-behaved sub-range.
///
/// The next row is `ShapeMatch::model_frame_map`
/// repeatability, in 8-bit grayscale intensity units (not pixels — see the
/// module comment above `RECTIFY_K`). This is the number that decides
/// anomaly-pipeline viability — under 1% of full 8-bit range (bias 0.88/255,
/// sigma 1.69/255) for sub-pixel pose jitter, which is small enough that a
/// downstream anomaly model's own noise floor should dominate over
/// rectification noise.
///
/// The `displacement` rows report the *worst* of 200 cells (10x10 sub-pixel offsets x 2
/// noise levels), with and without Lucas-Kanade. The `corr_find` rows and
/// `displacement_quadratic_oblique` are on texture that is fine across a slanted direction and
/// coarse along it. There the correlation peak is a long slanted ridge, and the surface through
/// the scores finds the place along it much less well than Lucas-Kanade does.
///
/// `edge2d_position` and `fit_circle_radius_and_centre` are the two rows
/// whose worst cell is a genuinely hard corner of the sweep, not a loose
/// envelope for its own sake: `edge2d`'s worst cell is blur sigma=3 combined
/// with 5 LSB noise at 45°, where the true edge's own gradient peak is weak
/// enough that per-pixel noise competes with it (see `edge2d_sweep`'s comment
/// on why `Hysteresis::Auto` cannot be used here at all — it would be *worse*,
/// not better). Its sigma is the noise edgels chained to the line (a quarter
/// of that cell's edgels lie more than 1.5 px off it); the edgels within
/// 1.5 px have a sigma of 0.69 px and no bias. Every other cell is under
/// 0.35 px, and with sub-pixel refinement fitting the pre-suppression
/// magnitude the 30° and 45° cells up to blur sigma=1 are under 0.05 px; `fit_circle`'s worst cell is a 30 deg arc (nearly a straight
/// chord) with 10% gross outliers, where RANSAC's own consensus metric
/// becomes ambiguous among near-collinear points.
const ROWS: &[Row] = &[
    // px: the worst of the centre, both lengths and the angle at the end of the part.
    Row {
        name: "metrology_ellipse",
        measure: objects::ellipse,
        bias_envelope: 0.04,
        sigma_envelope: 0.075,
    },
    Row {
        name: "metrology_rectangle",
        measure: objects::rect,
        bias_envelope: 0.03,
        sigma_envelope: 0.048,
    },
    Row {
        name: "metrology_slot",
        measure: objects::slot,
        bias_envelope: 0.018,
        sigma_envelope: 0.073,
    },
    Row {
        name: "translation_masked",
        measure: translation::sweep,
        bias_envelope: 0.14,
        sigma_envelope: 0.016,
    },
    Row {
        // mm per step, the worse of tx and ty.
        name: "rig_pose_translation",
        measure: rig::translation,
        bias_envelope: 0.0004,
        sigma_envelope: 0.0025,
    },
    Row {
        // Degrees per step.
        name: "rig_pose_rotation",
        measure: rig::rotation,
        bias_envelope: 0.0005,
        sigma_envelope: 0.0045,
    },
    Row {
        // Percent of the path length.
        name: "rig_scale_ratio",
        measure: rig::scale,
        bias_envelope: 0.37,
        sigma_envelope: 2.2,
    },
    Row {
        // px: vertex arc length minus the true arc length.
        name: "curve_arc_length",
        measure: curve::arc_length,
        bias_envelope: 0.033,
        sigma_envelope: 0.014,
    },
    Row {
        // px: `at(s)` to the true point at arc length `s`.
        name: "curve_position",
        measure: curve::position,
        bias_envelope: 0.038,
        sigma_envelope: 0.0098,
    },
    Row {
        // degrees, at the window 2h.
        name: "curve_normal_angle",
        measure: curve::normal_angle,
        bias_envelope: 0.0081,
        sigma_envelope: 0.0045,
    },
    Row {
        // fraction of the true curvature, at the window 2h.
        name: "curve_curvature",
        measure: curve::curvature,
        bias_envelope: 0.00012,
        sigma_envelope: 0.0015,
    },
    Row {
        // µm: a pixel curve mapped onto a calibrated plane.
        name: "curve_plane_position",
        measure: curve::plane_position,
        bias_envelope: 0.035,
        sigma_envelope: 0.016,
    },
    Row {
        // degrees, in the plane.
        name: "curve_plane_normal_angle",
        measure: curve::plane_normal_angle,
        bias_envelope: 0.0081,
        sigma_envelope: 0.0045,
    },
    Row {
        // fraction of the true curvature, in the plane.
        name: "curve_plane_curvature",
        measure: curve::plane_curvature,
        bias_envelope: 0.00012,
        sigma_envelope: 0.0023,
    },
    Row {
        // px: offset of a circle, distance from the centre minus r − d.
        name: "curve_offset_circle",
        measure: curve_offset::circle,
        bias_envelope: 0.023,
        sigma_envelope: 0.0125,
    },
    Row {
        // px: offset of the spiral, distance from the true spiral minus |d|.
        name: "curve_offset_spiral",
        measure: curve_offset::spiral,
        bias_envelope: 0.015,
        sigma_envelope: 0.0092,
    },
    Row {
        // µm: offset of a circle mapped onto a calibrated plane.
        name: "curve_offset_plane_circle",
        measure: curve_offset::plane_circle,
        bias_envelope: 4.3,
        sigma_envelope: 2.2,
    },
    Row {
        // µm: offset of the spiral mapped onto a calibrated plane.
        name: "curve_offset_plane_spiral",
        measure: curve_offset::plane_spiral,
        bias_envelope: 3.7,
        sigma_envelope: 2.2,
    },
    Row {
        // px of arc length: each end of a fold's stretch on an ellipse, positive outwards.
        name: "curve_offset_fold_extent",
        measure: curve_offset::fold_extent,
        bias_envelope: 0.22,
        sigma_envelope: 0.74,
    },
    Row {
        // Degrees.
        name: "fit_rigid_rotation",
        measure: pose::rigid_rotation,
        bias_envelope: 0.0065,
        sigma_envelope: 0.095,
    },
    Row {
        // The support centroid's mapped position, the worse of x and y.
        name: "fit_rigid_translation",
        measure: pose::rigid_translation,
        bias_envelope: 0.0066,
        sigma_envelope: 0.064,
    },
    Row {
        // Degrees.
        name: "fit_similarity_rotation",
        measure: pose::similarity_rotation,
        bias_envelope: 0.012,
        sigma_envelope: 0.10,
    },
    Row {
        // Relative.
        name: "fit_similarity_scale",
        measure: pose::similarity_scale,
        bias_envelope: 0.0003,
        sigma_envelope: 0.0017,
    },
    Row {
        name: "translation_masked_clean",
        measure: translation::clean,
        bias_envelope: 0.002,
        sigma_envelope: 0.000001,
    },
    Row {
        name: "edge1d_position",
        measure: edge1d_sweep,
        bias_envelope: 0.07,
        sigma_envelope: 0.15,
    },
    Row {
        name: "edge2d_position",
        measure: edge2d_sweep,
        bias_envelope: 0.15,
        sigma_envelope: 2.40,
    },
    Row {
        // A count: one edge too many in one image of a cell is over it.
        name: "edge2d_extra_edges_at_45_deg",
        measure: connectivity::extra_edges,
        bias_envelope: 0.1,
        sigma_envelope: 0.1,
    },
    Row {
        // Percent of the length of a side.
        name: "edge2d_lost_faint_end",
        measure: connectivity::lost_faint_end,
        bias_envelope: 1.9,
        sigma_envelope: 2.1,
    },
    Row {
        name: "caliper_rect_position",
        measure: caliper_sweep,
        bias_envelope: 0.05,
        sigma_envelope: 0.12,
    },
    Row {
        name: "fit_circle_radius_and_centre",
        measure: fit_circle_sweep,
        // Loose relative to the other rows: the worst cell in this grid is
        // extent=30 deg combined with 10% outliers, a near-degenerate arc
        // where RANSAC's own consensus metric is ambiguous (see the comment
        // on `fit_circle_sweep`). `fit_circle_ordinary` holds the longer arcs.
        bias_envelope: 0.50,
        sigma_envelope: 1.75,
    },
    Row {
        // Arcs of 90 deg and more of the sweep above, which its 30 deg arc hides. Worst at 90 deg
        // with 0.15 px of noise. Measured: |bias| 0.0332, sigma 0.1349. ~1.5x, rounded.
        name: "fit_circle_ordinary",
        measure: fit_circle_ordinary_sweep,
        bias_envelope: 0.05,
        sigma_envelope: 0.21,
    },
    Row {
        name: "shape_matcher_translation",
        measure: shape_matcher_translation_sweep,
        bias_envelope: 0.02,
        sigma_envelope: 0.03,
    },
    Row {
        name: "shape_matcher_rotation",
        measure: shape_matcher_rotation_sweep,
        bias_envelope: 0.05,
        sigma_envelope: 0.05,
    },
    Row {
        // Distance to the true position (px) with up to 20 px of an arm covered, or a side
        // up to 5 px outside the frame. Measured: 0.0222/0.0092.
        name: "shape_matcher_hidden_part",
        measure: occlusion::hidden_part_least_squares,
        bias_envelope: 0.034,
        sigma_envelope: 0.014,
    },
    Row {
        // The same scenes with the default refinement. Measured: 0.0243/0.0157.
        name: "shape_matcher_hidden_part_interpolate",
        measure: occlusion::hidden_part_interpolate,
        bias_envelope: 0.036,
        sigma_envelope: 0.024,
    },
    Row {
        // Worst measured |bias|/sigma over the full 0.5-2.0x sweep (all 12
        // scales found every trial — see `BASELINE_FOUND_RATE`'s table):
        // |bias| 0.0013 at 0.57x, sigma at most 0.0002. The offset-collapse at scale < 1
        // this row's own worst cells reflect was investigated as a fix
        // and deliberately left unfixed after
        // every design tried measured worse than the status quo — see
        // `BASELINE_FOUND_RATE`'s doc comment and `score_pose`'s own.
        // ~2x the bias, rounded; the sigma envelope of the estimate-verify row.
        name: "shape_matcher_scale_bias",
        measure: shape_matcher_scale_bias_sweep,
        bias_envelope: 0.003,
        sigma_envelope: 0.001,
    },
    Row {
        // Same sweep, position (px): |bias| 0.0191, sigma 0.0048.
        name: "shape_matcher_scale_position",
        measure: shape_matcher_scale_position_sweep,
        bias_envelope: 0.04,
        sigma_envelope: 0.01,
    },
    Row {
        // Estimate-then-verify on a model taught with the
        // *default* scale_range (motivation (b) — see the module comment
        // above `estimate_verify_sweep_cells`). Measured: |bias| 0.0013,
        // sigma 0.0002 — the scan row above's numbers at 11 of the 12
        // scales (not at 1.37x, the scan's outlier): estimate-then-verify
        // always searches near the resampled model's own scale ~1.0.
        name: "estimate_verify_scale_bias",
        measure: estimate_verify_scale_bias_sweep,
        bias_envelope: 0.003,
        sigma_envelope: 0.001,
    },
    Row {
        // Same sweep, position (px): |bias| 0.0191, sigma 0.0048 — the
        // same as the scan's position row.
        name: "estimate_verify_position",
        measure: estimate_verify_position_sweep,
        bias_envelope: 0.04,
        sigma_envelope: 0.01,
    },
    Row {
        // Intensity units (8-bit grayscale), see
        // the module comment above `RECTIFY_K` for what bias/sigma mean here
        // and why. Measured 2026-08-20: bias 0.8775, sigma 1.6883. ~1.5x,
        // rounded.
        name: "rectify_repeatability",
        measure: rectify_repeatability_sweep,
        bias_envelope: 1.3,
        sigma_envelope: 2.5,
    },
    Row {
        // Measured: |bias| 0.0059, sigma 0.0077. ~1.5x, rounded.
        name: "displacement_quadratic",
        measure: displacement_quadratic_sweep,
        bias_envelope: 0.01,
        sigma_envelope: 0.012,
    },
    Row {
        // Same sweep, `Refine::LucasKanade` on. Measured: |bias| 0.0059, sigma 0.0088. ~1.5x,
        // rounded.
        name: "displacement_lk",
        measure: displacement_lk_sweep,
        bias_envelope: 0.01,
        sigma_envelope: 0.014,
    },
    Row {
        // Oblique texture at 8 phases (`accuracy/corr_find.rs`). Measured: |bias| 0.0107, sigma
        // 0.0046. ~1.5x, rounded.
        name: "corr_find",
        measure: corr_find::upright,
        bias_envelope: 0.016,
        sigma_envelope: 0.007,
    },
    Row {
        // The same, turned by three angles. Measured: |bias| 0.0115, sigma 0.0059. ~1.5x, rounded.
        name: "corr_find_turned",
        measure: corr_find::turned,
        bias_envelope: 0.017,
        sigma_envelope: 0.009,
    },
    Row {
        // Degrees. Measured: |bias| 0.0060, sigma 0.0041. ~1.5x, rounded.
        name: "corr_find_turned_angle",
        measure: corr_find::turned_angle,
        bias_envelope: 0.009,
        sigma_envelope: 0.006,
    },
    Row {
        // Measured: |bias| 0.2376, sigma 0.1013. ~1.5x, rounded.
        name: "displacement_quadratic_oblique",
        measure: corr_find::displacement_peak,
        bias_envelope: 0.36,
        sigma_envelope: 0.15,
    },
    Row {
        // Measured: |bias| 0.176, sigma 0.805. ~1.5x, rounded.
        name: "strip_step_parabolic",
        measure: strip::step_parabolic_sweep,
        bias_envelope: 0.27,
        sigma_envelope: 1.2,
    },
    Row {
        // Edges at 0..90 deg, blur sigma 0.5..2, up to 5 LSB noise, full and half resolution.
        // Measured: |bias| 0.0450, sigma 0.0302. ~1.5x, rounded.
        name: "lsd_position",
        measure: lsd::position,
        bias_envelope: 0.07,
        sigma_envelope: 0.046,
    },
    Row {
        // The same sweep, in degrees. Measured: |bias| 0.0515, sigma 0.0327. ~1.5x, rounded.
        name: "lsd_angle",
        measure: lsd::angle,
        bias_envelope: 0.08,
        sigma_envelope: 0.05,
    },
    Row {
        // Half resolution only. Worst at sigma 2 with 5 LSB noise, where one side in 30 splits.
        // Measured: |bias| 2.7319, sigma 4.1180. ~1.5x, rounded.
        name: "lsd_ends",
        measure: lsd::ends,
        bias_envelope: 4.1,
        sigma_envelope: 6.2,
    },
    Row {
        // The sweep above without its cells of sigma 2 with 5 LSB noise, where sides split. Worst at
        // 7 deg and sigma 1. Measured: |bias| 1.5892, sigma 1.0331. ~1.5x, rounded.
        name: "lsd_ends_ordinary",
        measure: lsd::ends_ordinary,
        bias_envelope: 2.4,
        sigma_envelope: 1.55,
    },
    Row {
        // Worst cell: 150 deg arc with 10% gross outliers (40 points); above 240 deg it is
        // inside ~0.05 px. Measured: |bias| 0.1555, sigma 0.4420. ~1.5x, rounded.
        name: "fit_ellipse",
        measure: shapes_and_laser::fit_ellipse_sweep,
        bias_envelope: 0.24,
        sigma_envelope: 0.67,
    },
    Row {
        // Synthetic bright Gaussian laser stripe across widths 3..8 px, unsaturated/saturated
        // peaks (180/340), tilts 0..30 deg, and up to 5 LSB noise. Measured: |bias| 0.0433,
        // sigma 0.1149. ~1.5x, rounded.
        name: "laser_extractor",
        measure: shapes_and_laser::laser_extractor_sweep,
        bias_envelope: 0.065,
        sigma_envelope: 0.18,
    },
    Row {
        // mm, the extractor and the lift end to end (`accuracy/laser_profile.rs`). Measured:
        // |bias| 0.0004, sigma 0.0117. ~1.5x, rounded.
        name: "laser_profile_plane",
        measure: laser_profile::plane,
        bias_envelope: 0.0006,
        sigma_envelope: 0.018,
    },
    Row {
        // mm, clean scan lines away from the riser. Measured: |bias| 0.0007, sigma 0.0103.
        // ~1.5x, rounded.
        name: "laser_profile_step",
        measure: laser_profile::step,
        bias_envelope: 0.001,
        sigma_envelope: 0.016,
    },
    Row {
        // mm. Measured: |bias| 0.0023, sigma 0.0159. ~1.5x, rounded.
        name: "laser_profile_cylinder",
        measure: laser_profile::cylinder,
        bias_envelope: 0.0035,
        sigma_envelope: 0.024,
    },
    Row {
        // `mm_per_px` against a finite difference, relative. Measured: |bias| 2.1e-8,
        // sigma 3.1e-8. Held at 1e-6, the f32 undistortion's resolution, not 1.5x, so a
        // platform's rounding cannot fail it.
        name: "laser_profile_conditioning",
        measure: laser_profile::conditioning,
        bias_envelope: 0.000001,
        sigma_envelope: 0.000001,
    },
    Row {
        // Pixelated rotated ellipse axes + rotated rectangle MinAreaRect dimensions across
        // angles 0..67 deg and subpixel centers. Measured: |bias| 0.9666, sigma 0.4714. ~1.5x.
        name: "blob_features",
        measure: shapes_and_laser::blob_features_sweep,
        bias_envelope: 1.45,
        sigma_envelope: 0.71,
    },
    Row {
        // C1-smooth noisy stadium contour primitive segmentation (arc radius err at R=20 px).
        // Measured: |bias| 0.0148, sigma 0.0301. ~1.5x, rounded.
        name: "contour_primitive_radius",
        measure: shapes_and_laser::contour_primitive_sweep,
        bias_envelope: 0.025,
        sigma_envelope: 0.046,
    },
    Row {
        // Wrong or missing pieces per polygon, noise up to 2 DN. Measured: none of 600, and one
        // is above the envelope.
        name: "contour_rounded_polygon_pieces",
        measure: rounded::wrong_pieces,
        bias_envelope: 0.05,
        sigma_envelope: 0.05,
    },
    Row {
        // At 5 DN, the corners of 45° with a radius of 12 px are the worst. Measured: |bias|
        // 1.200, sigma 0.980. ~1.5x, rounded.
        name: "contour_rounded_polygon_pieces_noise_5",
        measure: rounded::wrong_pieces_noisy,
        bias_envelope: 1.8,
        sigma_envelope: 1.5,
    },
    Row {
        // Measured: |bias| 0.176, sigma 0.805. ~1.5x, rounded.
        name: "strip_step_gaussian",
        measure: strip::step_gaussian_sweep,
        bias_envelope: 0.27,
        sigma_envelope: 1.2,
    },
    Row {
        // Measured: |bias| 0.032, sigma 0.175. ~1.5x, rounded.
        name: "strip_step_midpoint",
        measure: strip::step_midpoint_sweep,
        bias_envelope: 0.05,
        sigma_envelope: 0.27,
    },
    Row {
        // Measured: |bias| 0.045, sigma 0.170. ~1.5x, rounded.
        name: "strip_step_half_contrast",
        measure: strip::step_half_contrast_sweep,
        bias_envelope: 0.07,
        sigma_envelope: 0.26,
    },
    Row {
        // Measured: |bias| 0.191, sigma 0.735. ~1.5x, rounded.
        name: "strip_bar_center",
        measure: strip::bar_center_sweep,
        bias_envelope: 0.29,
        sigma_envelope: 1.1,
    },
    Row {
        // Noise-free. Measured: |bias| 0.071, sigma 0.120. ~1.5x, rounded.
        name: "strip_bar_width_w10",
        measure: strip::bar_width_w10_sweep,
        bias_envelope: 0.11,
        sigma_envelope: 0.18,
    },
    Row {
        // Noise-free, and loose on purpose: a bar this narrow under a
        // 2.5 px PSF reads 3.4 px too wide, its two gradient peaks pushed apart.
        // Measured: |bias| 3.379, sigma 0.224. ~1.5x, rounded.
        name: "strip_bar_width_w2_w3",
        measure: strip::bar_width_w2_w3_sweep,
        bias_envelope: 5.1,
        sigma_envelope: 0.34,
    },
    Row {
        // Measured: |bias| 0.083, sigma 0.659. ~1.5x, rounded.
        name: "strip_oblique_15deg",
        measure: strip::oblique_15_sweep,
        bias_envelope: 0.13,
        sigma_envelope: 1.0,
    },
    Row {
        // Measured: |bias| 0.168, sigma 0.801. ~1.5x, rounded.
        name: "strip_oblique_30deg",
        measure: strip::oblique_30_sweep,
        bias_envelope: 0.26,
        sigma_envelope: 1.2,
    },
    Row {
        // Measured: |bias| 0.067, sigma 0.304. ~1.5x, rounded.
        name: "caliper_rect_pixel_integrated",
        measure: strip::rect_pixel_integrated_sweep,
        bias_envelope: 0.10,
        sigma_envelope: 0.46,
    },
    Row {
        // Measured: |bias| 0.074, sigma 0.229. ~1.5x, rounded.
        name: "caliper_arc_radial_position",
        measure: strip::arc_radial_sweep,
        bias_envelope: 0.11,
        sigma_envelope: 0.35,
    },
    Row {
        // Measured: |bias| 0.0113, sigma 0.0869. ~1.5x, rounded.
        name: "ribbon_center_normal",
        measure: ribbon::ribbon_center_normal_sweep,
        bias_envelope: 0.017,
        sigma_envelope: 0.13,
    },
    Row {
        // Measured: |bias| 0.0214, sigma 0.1697. ~1.5x, rounded.
        name: "ribbon_width",
        measure: ribbon::ribbon_width_sweep,
        bias_envelope: 0.032,
        sigma_envelope: 0.25,
    },
    Row {
        // Measured: |bias| 0.0120, sigma 0.0487. ~1.5x, rounded.
        name: "ribbon_track_curve",
        measure: ribbon::ribbon_track_curve_sweep,
        bias_envelope: 0.018,
        sigma_envelope: 0.073,
    },
    Row {
        // Measured: |bias| 0.0113, sigma 0.0868. ~1.5x, rounded.
        name: "ribbon_coupled_center_normal",
        measure: ribbon::ribbon_coupled_center_normal_sweep,
        bias_envelope: 0.017,
        sigma_envelope: 0.13,
    },
    Row {
        // Measured: |bias| 0.0214, sigma 0.1697. ~1.5x, rounded.
        name: "ribbon_coupled_width",
        measure: ribbon::ribbon_coupled_width_sweep,
        bias_envelope: 0.032,
        sigma_envelope: 0.25,
    },
    Row {
        // Measured: |bias| 0.0120, sigma 0.0487. ~1.5x, rounded.
        name: "ribbon_coupled_track_curve",
        measure: ribbon::ribbon_coupled_track_curve_sweep,
        bias_envelope: 0.018,
        sigma_envelope: 0.073,
    },
    Row {
        // Measured: |bias| 0.0025, sigma 0.0578. ~1.5x, rounded.
        name: "ribbon_coupled_walls",
        measure: ribbon_coupled::walls,
        bias_envelope: 0.004,
        sigma_envelope: 0.087,
    },
    Row {
        // Measured: |bias| 0.0041, sigma 0.0674. ~1.5x, rounded.
        name: "ribbon_coupled_walls_continuous",
        measure: ribbon_coupled::walls_continuous,
        bias_envelope: 0.0062,
        sigma_envelope: 0.10,
    },
    Row {
        // Measured: |bias| 0.0055, sigma 0.0609. ~1.5x, rounded.
        name: "ribbon_coupled_varying_width",
        measure: ribbon_coupled::varying_width,
        bias_envelope: 0.0083,
        sigma_envelope: 0.091,
    },
    Row {
        // Measured: |bias| 0.4557, sigma 0.0513. ~1.5x, rounded.
        name: "ribbon_coupled_distractor_2px",
        measure: ribbon_coupled::distractor_2px,
        bias_envelope: 0.68,
        sigma_envelope: 0.077,
    },
    Row {
        // Measured: |bias| 0.0028, sigma 0.0579. ~1.5x, rounded.
        name: "ribbon_coupled_gap",
        measure: ribbon_coupled::gap,
        bias_envelope: 0.0042,
        sigma_envelope: 0.087,
    },
    Row {
        // Measured: |bias| 0.1730, sigma 0.2142. ~1.5x, rounded.
        name: "ribbon_coupled_highlight",
        measure: ribbon_coupled::highlight,
        bias_envelope: 0.26,
        sigma_envelope: 0.32,
    },
    Row {
        // Measured: |bias| 0.0403, sigma 0.0587. ~1.5x, rounded.
        name: "ribbon_cap_round",
        measure: ribbon_cap::round,
        bias_envelope: 0.061,
        sigma_envelope: 0.089,
    },
    Row {
        // Measured: |bias| 0.0518, sigma 0.2625. ~1.5x, rounded.
        name: "ribbon_cap_square",
        measure: ribbon_cap::square,
        bias_envelope: 0.078,
        sigma_envelope: 0.4,
    },
    Row {
        // Measured: |bias| 0.0723, sigma 0.3160. ~1.5x, rounded.
        name: "ribbon_cap_skew",
        measure: ribbon_cap::skew,
        bias_envelope: 0.11,
        sigma_envelope: 0.48,
    },
    Row {
        // Measured: |bias| 0.0418, sigma 0.0642. ~1.5x, rounded.
        name: "ribbon_cap_clipped",
        measure: ribbon_cap::clipped,
        bias_envelope: 0.063,
        sigma_envelope: 0.097,
    },
    Row {
        // Measured: |bias| 0.0498, sigma 0.2618. ~1.5x, rounded.
        name: "ribbon_cap_distractor",
        measure: ribbon_cap::distractor,
        bias_envelope: 0.075,
        sigma_envelope: 0.4,
    },
    Row {
        // Measured: |bias| 0.0505, sigma 0.2218. ~1.5x, rounded.
        name: "ribbon_ends_tracked",
        measure: ribbon_cap::tracked,
        bias_envelope: 0.076,
        sigma_envelope: 0.34,
    },
    Row {
        // Measured: |bias| 0.1065, sigma 0.3139. ~1.5x, rounded.
        name: "boundary_circle_distance",
        measure: boundaries::circle_distance,
        bias_envelope: 0.16,
        sigma_envelope: 0.47,
    },
    Row {
        // Measured: |bias| 0.2106, sigma 0.4588. ~1.5x, rounded.
        name: "boundary_polygon_distance",
        measure: boundaries::polygon_distance,
        bias_envelope: 0.32,
        sigma_envelope: 0.69,
    },
    Row {
        // Exact: the count of sweep cells with the wrong loops, parents or clipped flags.
        name: "boundary_topology",
        measure: boundaries::topology,
        bias_envelope: 0.0,
        sigma_envelope: 0.0,
    },
    Row {
        // Exact: the worst |loop area - pixel count| of a component.
        name: "boundary_area",
        measure: boundaries::area,
        bias_envelope: 0.0,
        sigma_envelope: 0.0,
    },
    Row {
        // Measured: |bias| 0.0251, sigma 0.0260. ~1.5x, rounded.
        name: "iso_contour_disc_distance",
        measure: boundaries::iso_disc_distance,
        bias_envelope: 0.038,
        sigma_envelope: 0.039,
    },
    Row {
        // Measured: |bias| 0.0014, sigma 0.0136. ~1.5x, rounded.
        name: "profile_step",
        measure: laser_features::step_height,
        bias_envelope: 0.0021,
        sigma_envelope: 0.021,
    },
    Row {
        // Measured: |bias| 0.0411, sigma 0.0571. ~1.5x, rounded.
        name: "profile_gap",
        measure: laser_features::gap,
        bias_envelope: 0.062,
        sigma_envelope: 0.086,
    },
    Row {
        // Measured: |bias| 0.0017, sigma 0.0076. ~1.5x, rounded.
        name: "profile_flush",
        measure: laser_features::flush,
        bias_envelope: 0.0026,
        sigma_envelope: 0.012,
    },
    Row {
        // Measured: |bias| 0.0004, sigma 0.0014. ~1.5x, rounded.
        name: "profile_bend_angle",
        measure: laser_features::bend_angle,
        bias_envelope: 0.0006,
        sigma_envelope: 0.0021,
    },
    Row {
        // Measured: |bias| 0.0007, sigma 0.0292. ~1.5x, rounded. The bias is the mean of the noise, so its
        // envelope is a tenth of sigma or more.
        name: "profile_bend_radius",
        measure: laser_features::bend_radius,
        bias_envelope: 0.003,
        sigma_envelope: 0.044,
    },
    Row {
        // Measured: |bias| 0.0076, sigma 0.0217. ~1.5x, rounded.
        name: "profile_ribbon_section",
        measure: laser_features::ribbon_section,
        bias_envelope: 0.012,
        sigma_envelope: 0.033,
    },
    Row {
        // Measured: |bias| 0.0004, sigma 0.0068. ~1.5x, rounded. The bias is the mean of the noise, so its
        // envelope is a tenth of sigma or more.
        name: "profile_ribbon_crown",
        measure: laser_features::ribbon_crown,
        bias_envelope: 0.001,
        sigma_envelope: 0.01,
    },
    Row {
        // Measured: |bias| 0.0131, sigma 0.0190. ~1.5x, rounded.
        name: "height_map_volume",
        measure: laser_features::dome_volume,
        bias_envelope: 0.02,
        sigma_envelope: 0.029,
    },
    Row {
        // Measured: |bias| 0.0000, sigma 0.0006. ~1.5x, rounded. The bias is the mean of the noise, so its
        // envelope is a tenth of sigma or more.
        name: "height_map_step",
        measure: laser_features::pad_height,
        bias_envelope: 0.0005,
        sigma_envelope: 0.001,
    },
];

/// The experimental `corr::SimilarityEstimator` (feature `corr-experimental`).
#[cfg(feature = "corr-experimental")]
const EXPERIMENTAL_ROWS: &[Row] = &[
    Row {
        name: "masked_similarity_clean_corner",
        measure: similarity::clean,
        bias_envelope: 0.005,
        sigma_envelope: 0.000001,
    },
    Row {
        name: "masked_similarity_noisy_corner",
        measure: similarity::point,
        bias_envelope: 0.035,
        sigma_envelope: 0.035,
    },
    Row {
        name: "masked_similarity_angle_radians",
        measure: similarity::angle,
        bias_envelope: 0.00018,
        sigma_envelope: 0.00022,
    },
    Row {
        name: "masked_similarity_log_scale",
        measure: similarity::log_scale,
        bias_envelope: 0.00032,
        sigma_envelope: 0.00026,
    },
];
#[cfg(not(feature = "corr-experimental"))]
const EXPERIMENTAL_ROWS: &[Row] = &[];

#[test]
fn accuracy_envelopes_hold() {
    for row in ROWS.iter().chain(EXPERIMENTAL_ROWS) {
        let m = (row.measure)();
        eprintln!(
            "{}: bias={:.4} sigma={:.4} (envelope {:.4}/{:.4})",
            row.name, m.bias, m.sigma, row.bias_envelope, row.sigma_envelope
        );
        assert!(
            m.bias.abs() <= row.bias_envelope,
            "{}: |bias| {:.4} exceeds envelope {:.4}",
            row.name,
            m.bias.abs(),
            row.bias_envelope
        );
        assert!(
            m.sigma <= row.sigma_envelope,
            "{}: sigma {:.4} exceeds envelope {:.4}",
            row.name,
            m.sigma,
            row.sigma_envelope
        );
    }
}

#[path = "accuracy/occlusion.rs"]
mod occlusion;
#[path = "accuracy/pose_limits.rs"]
mod pose_limits;
