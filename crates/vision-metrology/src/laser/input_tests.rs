//! The laser extractor on inputs it does not choose: steps, gaps, reflections, noise,
//! non-finite pixels and extreme settings, the same through every access mode.

use std::num::NonZeroUsize;

use vm_primitives::{BorderMode, Derivative1D, Edge1DConfig, Image, ImageView, Pixel};

use crate::Error;
use crate::laser::{
    CenterSmoothing, CoarseMethod, ColAccess, LaserExtractConfig, LaserExtractTuning,
    LaserExtractor, LaserSample, LaserStripe, ScanAxis,
};

const W: usize = 200;
const H: usize = 120;

/// Standard normal noise from a fixed seed (splitmix64 and Box-Muller).
pub(super) struct Noise(pub(super) u64);

impl Noise {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    pub(super) fn normal(&mut self) -> f64 {
        (-2.0 * (1.0 - self.uniform()).ln()).sqrt()
            * (2.0 * std::f64::consts::PI * self.uniform()).cos()
    }
}

/// A Gaussian stripe profile of σ 1.5 px.
fn stripe(x: usize, center: f64, peak: f64) -> f64 {
    peak * (-0.5 * ((x as f64 - center) / 1.5).powi(2)).exp()
}

/// A `W` x `H` scene of `value(x, y)` over a background of 20, with noise of σ 1.
fn scene(seed: u64, value: impl Fn(usize, usize) -> f64) -> Image<f32> {
    noisy_scene(seed, 1.0, value)
}

fn noisy_scene(seed: u64, sigma: f64, value: impl Fn(usize, usize) -> f64) -> Image<f32> {
    let mut noise = Noise(seed);
    Image::from_fn(W, H, |x, y| {
        (20.0 + value(x, y) + sigma * noise.normal()) as f32
    })
}

fn map<P: Pixel>(img: &Image<f32>, gain: f32) -> Image<P> {
    Image::from_fn(W, H, |x, y| P::from_f32_sat(img.data()[y * W + x] * gain))
}

/// The samples of rows, gathered columns, gathered columns of a padded buffer and
/// transposed columns. `img` has one stripe position per row.
fn every_mode<P: Pixel>(img: &Image<P>, cfg: &LaserExtractConfig) -> [Vec<LaserSample>; 4] {
    let (w, h) = (img.width(), img.height());
    let columns = Image::from_fn(h, w, |x, y| img.data()[x * w + y]);
    let stride = h + 3;
    let mut padded = vec![P::from_f32_sat(255.0); stride * w];
    for (y, row) in padded.chunks_mut(stride).enumerate() {
        row[..h].copy_from_slice(columns.as_view().row(y));
    }
    let padded = ImageView::from_slice(h, w, stride, &padded).expect("a padded view");

    let mut extractor = LaserExtractor::new();
    let mut run = |view: ImageView<'_, P>, axis, transposed: Option<&ImageView<'_, P>>| {
        let cfg = LaserExtractConfig {
            axis,
            ..cfg.clone()
        };
        extractor
            .extract_line(view, 0..h, &cfg, transposed)
            .expect("a valid config")
            .samples
    };
    let gather = ScanAxis::Cols {
        access: ColAccess::Gather,
    };
    let transposed = ScanAxis::Cols {
        access: ColAccess::Transposed,
    };
    [
        run(img.as_view(), ScanAxis::Rows, None),
        run(columns.as_view(), gather, None),
        run(padded, gather, None),
        run(columns.as_view(), transposed, Some(&img.as_view())),
    ]
}

/// The samples every access mode agrees on, bit for bit.
fn extract<P: Pixel>(img: &Image<P>, cfg: &LaserExtractConfig) -> Vec<LaserSample> {
    let [rows, others @ ..] = every_mode(img, cfg);
    let bits = |s: &LaserSample| {
        let bits = |s: LaserStripe| numbers(&s).map(f32::to_bits);
        (s.scan_i, s.stripe.map(bits))
    };
    for (mode, other) in others.iter().enumerate() {
        for (a, b) in rows.iter().zip(other) {
            assert_eq!(bits(a), bits(b), "rows against column mode {mode}");
        }
    }
    rows
}

fn numbers(s: &LaserStripe) -> [f32; 5] {
    [s.center, s.width, s.score, s.left, s.right]
}

/// Lines whose sample is within 1 px of `truth`, and lines with a valid one that is not.
pub(super) fn right_and_wrong(
    samples: &[LaserSample],
    truth: impl Fn(usize) -> f64,
) -> (usize, usize) {
    let found = samples.iter().filter_map(|s| Some((s.scan_i, s.stripe?)));
    let right = found
        .clone()
        .filter(|&(y, s)| (f64::from(s.center) - truth(y)).abs() < 1.0)
        .count();
    (right, found.count() - right)
}

/// The samples of a scene in 8-bit grey levels as `u8`, as `u16` with 200 levels to each
/// of them, and as `f32` from 0 to about 1, all with the same settings.
fn extract_as_every_type(img: &Image<f32>) -> [Vec<LaserSample>; 3] {
    extract_with_lead(img, LaserExtractConfig::default().tuning.min_lead)
}

fn extract_with_lead(img: &Image<f32>, min_lead: f32) -> [Vec<LaserSample>; 3] {
    let mut cfg = LaserExtractConfig::default();
    cfg.tuning.min_lead = min_lead;
    [
        extract(&map::<u8>(img, 1.0), &cfg),
        extract(&map::<u16>(img, 200.0), &cfg),
        extract(&map::<f32>(img, 1.0 / 255.0), &cfg),
    ]
}

/// A faint stripe is found on every pixel type with the same settings. Noise alone gives a
/// stripe on many lines by default, and on few with a `min_lead` of 3.
#[test]
fn the_settings_suit_every_pixel_type() {
    for (sigma, contrast) in [(1.0, 10.0), (3.0, 30.0), (0.0, 5.0)] {
        for seed in 1..6 {
            let img = noisy_scene(seed, sigma, |x, _| stripe(x, 60.0, contrast));
            let empty = noisy_scene(seed, sigma, |_, _| 0.0);
            for min_lead in [0.0, 3.0] {
                for (kind, samples) in extract_with_lead(&img, min_lead).iter().enumerate() {
                    let (right, wrong) = right_and_wrong(samples, |_| 60.0);
                    let case = format!("type {kind}, noise {sigma}, lead {min_lead}");
                    assert!(right >= H - 1 && wrong == 0, "{case}: {right}, {wrong}");
                }
                for (kind, samples) in extract_with_lead(&empty, min_lead).iter().enumerate() {
                    let found = samples.iter().filter(|s| s.stripe.is_some()).count();
                    let case = format!("type {kind}, noise {sigma}, lead {min_lead}");
                    if min_lead > 0.0 {
                        assert!(found <= 5, "{case}: {found} of {H}");
                    } else if sigma > 0.0 {
                        assert!(found > H / 3, "{case}: {found} of {H}");
                    }
                }
            }
        }
    }
}

/// A scale of the intensity changes no centre: the gate and the penalty follow it.
#[test]
fn a_gain_changes_nothing() {
    let img = scene(3, |x, y| {
        stripe(x, 60.0 + 0.3 * y as f64, 8.0) + stripe(x, 130.0, 20.0)
    });
    let cfg = LaserExtractConfig::default();
    let centers = |gain: f32| {
        let samples = extract(&map::<f32>(&img, gain), &cfg);
        samples
            .iter()
            .map(|s| s.stripe.map(|s| s.center.to_bits()))
            .collect::<Vec<_>>()
    };
    for gain in [2f32.powi(-20), 0.125, 1024.0] {
        assert_eq!(centers(gain), centers(1.0), "gain {gain}");
    }
}

/// A brighter reflection near the stripe does not take its place, though the search window
/// holds both.
#[test]
fn a_brighter_reflection_nearby_is_ignored() {
    for away in [15.0, 20.0, 28.0, -15.0, -28.0] {
        for slope in [0.0, 0.5] {
            let truth = |y: usize| 70.0 + slope * y as f64;
            let img = scene(4, |x, y| {
                let reflection = if y > 5 { 100.0 } else { 0.0 };
                stripe(x, truth(y), 50.0) + stripe(x, truth(y) + away, reflection)
            });
            for samples in extract_as_every_type(&img) {
                let got = right_and_wrong(&samples, truth);
                assert_eq!(got, (H, 0), "{away} px away, slope {slope}");
            }
        }
    }
}

/// A stripe that moves further than `max_jump_px` from line to line is followed by its
/// slope, and a step beyond it is not.
#[test]
fn a_steep_stripe_is_followed() {
    for (from, slope, h) in [(20.0, 12.0, 14), (180.0, -12.0, 14), (20.0, 25.0, 7)] {
        let truth = |y: usize| from + slope * y as f64;
        let img = scene(6, |x, y| {
            if y < h {
                stripe(x, truth(y), 60.0)
            } else {
                0.0
            }
        });
        for samples in extract_as_every_type(&img) {
            assert_eq!(right_and_wrong(&samples[..h], truth), (h, 0), "{slope}");
        }
    }
    let truth = |y: usize| if y < 60 { 60.0 } else { 80.0 };
    let img = scene(6, |x, y| stripe(x, truth(y), 60.0));
    let samples = extract(&img, &LaserExtractConfig::default());
    let gap: Vec<usize> = samples
        .iter()
        .filter(|s| s.stripe.is_none())
        .map(|s| s.scan_i)
        .collect();
    assert_eq!(gap, (60..66).collect::<Vec<_>>());
    assert_eq!(right_and_wrong(&samples, truth), (H - 6, 0));
}

/// A step that carries the stripe out of the search window: the noise left in the window
/// is not the stripe, and the search starts afresh after `max_gap_scans` lines.
#[test]
fn the_stripe_is_found_again_after_a_step() {
    for (sigma, contrast) in [
        (0.0, 10.0),
        (0.0, 200.0),
        (1.0, 10.0),
        (1.0, 50.0),
        (1.0, 200.0),
        (10.0, 100.0),
        (10.0, 150.0),
    ] {
        for (seed, to) in [(1, 100.0), (2, 120.0), (3, 160.0), (4, 20.0)] {
            let truth = |y: usize| if y < 60 { 60.0 } else { to };
            let img = noisy_scene(seed, sigma, |x, y| stripe(x, truth(y), contrast));
            for samples in extract_as_every_type(&img) {
                let (right, wrong) = right_and_wrong(&samples, truth);
                // The wait is 6 lines, and a rare pair of noise can begin it anew.
                assert!(
                    right >= H - 14 && wrong <= 3,
                    "noise {sigma}, contrast {contrast}, to {to}: {right} right, {wrong} wrong"
                );
            }
        }
    }
}

/// A reflection outside the search window does not end the track of a stripe that stands
/// out from the noise, however bright it is up to 30 times the stripe.
#[test]
fn a_brighter_reflection_far_away_is_ignored() {
    for (sigma, contrast, times) in [
        (0.0, 7.0, 30.0),
        (0.0, 50.0, 4.0),
        (1.0, 15.0, 9.0),
        (1.0, 10.0, 20.0),
        (1.0, 80.0, 2.5),
        (10.0, 80.0, 2.5),
    ] {
        for (seed, at) in [(1, 105.0), (2, 130.0), (3, 180.0)] {
            let img = noisy_scene(seed, sigma, |x, y| {
                let reflection = if y > 30 { contrast * times } else { 0.0 };
                stripe(x, 60.0, contrast) + stripe(x, at, reflection)
            });
            for samples in extract_as_every_type(&img) {
                let (right, wrong) = right_and_wrong(&samples, |_| 60.0);
                assert!(
                    right >= H - 4 && wrong <= 3,
                    "noise {sigma}, contrast {contrast} x{times} at {at}: {right} right, \
                     {wrong} wrong"
                );
            }
        }
    }
}

/// A stretch where the stripe is dim beside a bright reflection is followed as well.
#[test]
fn a_dim_stretch_beside_a_reflection_is_followed() {
    for (sigma, contrast, dimmed) in [
        (0.0, 50.0, 10.0),
        (1.0, 50.0, 10.0),
        (1.0, 150.0, 30.0),
        (10.0, 150.0, 80.0),
    ] {
        for seed in 1..4 {
            let img = noisy_scene(seed, sigma, |x, y| {
                let peak = if (60..90).contains(&y) {
                    dimmed
                } else {
                    contrast
                };
                let reflection = if y >= 30 { 200.0 } else { 0.0 };
                stripe(x, 60.0, peak) + stripe(x, 140.0, reflection)
            });
            for samples in extract_as_every_type(&img) {
                let (right, wrong) = right_and_wrong(&samples, |_| 60.0);
                assert!(
                    right >= H - 4 && wrong <= 3,
                    "noise {sigma}, {contrast} dimmed to {dimmed}: {right} right, {wrong} wrong"
                );
            }
        }
    }
}

/// The same after an empty stretch in which noise was followed, and when the scan begins
/// on lines without a stripe.
#[test]
fn the_stripe_is_found_again_after_an_empty_stretch() {
    for (first, then) in [(Some(40.0), 140.0), (None, 140.0)] {
        for seed in 0..10 {
            let img = scene(seed, |x, y| match y {
                0..40 => first.map_or(0.0, |c| stripe(x, c, 200.0)),
                40..60 => 0.0,
                _ => stripe(x, then, 200.0),
            });
            let samples = extract(&map::<u8>(&img, 1.0), &LaserExtractConfig::default());
            let (right, _) = right_and_wrong(&samples[60..], |_| then);
            assert!(right >= 54, "seed {seed}: {right} of 60 lines are right");
        }
    }
}

/// `max_jump_px` beyond `roi_half_width` follows a step without losing a line.
#[test]
fn a_long_allowed_jump_follows_a_step() {
    let truth = |y: usize| if y < 60 { 60.0 } else { 120.0 };
    let img = scene(1, |x, y| stripe(x, truth(y), 200.0));
    for max_jump_px in [100.0, f32::INFINITY] {
        let cfg = LaserExtractConfig {
            tuning: LaserExtractTuning {
                max_jump_px,
                ..Default::default()
            },
            ..Default::default()
        };
        let (right, wrong) = right_and_wrong(&extract(&img, &cfg), truth);
        assert!(
            right >= 118 && wrong <= 1,
            "{right} right and {wrong} wrong"
        );
    }
}

/// A wide bright area is not a stripe, and a faint stripe far from it is still followed.
#[test]
fn a_wide_glare_does_not_end_the_track() {
    let img = scene(5, |x, y| {
        let glare = if y > 30 && x >= 120 { 200.0 } else { 0.0 };
        stripe(x, 50.0, 40.0) + glare
    });
    let samples = extract(&map::<u8>(&img, 1.0), &LaserExtractConfig::default());
    assert_eq!(right_and_wrong(&samples, |_| 50.0), (H, 0));
}

fn smoothed(half_window: usize) -> LaserExtractConfig {
    LaserExtractConfig {
        tuning: LaserExtractTuning {
            smoothing: CenterSmoothing::Median { half_window },
            ..Default::default()
        },
        ..Default::default()
    }
}

/// The running median keeps a sloping stripe where it is, at the ends of a run too.
#[test]
fn the_median_does_not_shift_the_ends_of_a_run() {
    for slope in [0.8f64, -0.8] {
        let truth = |y: usize| 100.0 + slope * (y as f64 - 60.0);
        // Two runs, and a third of a single line.
        let gap = |y: usize| (50..60).contains(&y) || y == 118;
        let img = Image::from_fn(W, H, |x, y| {
            let peak = if gap(y) { 0.0 } else { 200.0 };
            (20.0 + stripe(x, truth(y), peak)) as f32
        });
        for half_window in [1, 5, 1000, usize::MAX] {
            let samples = extract(&img, &smoothed(half_window));
            assert_eq!(
                samples.iter().filter(|s| s.stripe.is_some()).count(),
                H - 11
            );
            for s in &samples {
                let Some(stripe) = s.stripe else { continue };
                let err = f64::from(stripe.center) - truth(s.scan_i);
                assert!(
                    err.abs() < 0.03,
                    "slope {slope}, half window {half_window}, line {}: {err}",
                    s.scan_i
                );
            }
        }
    }
}

/// It still removes a single outlier inside a run.
#[test]
fn the_median_removes_an_outlier() {
    let img = Image::from_fn(W, H, |x, y| {
        let center = if y == 40 { 66.0 } else { 60.0 };
        (20.0 + stripe(x, center, 200.0)) as f32
    });
    let raw = extract(&img, &LaserExtractConfig::default());
    assert!((raw[40].stripe.expect("found").center - 66.0).abs() < 0.03);
    let samples = extract(&img, &smoothed(2));
    assert_eq!(right_and_wrong(&samples, |_| 60.0), (H, 0));
}

/// A smoothing no kernel can be built for is an error, not a panic.
#[test]
fn an_unusable_edge_config_is_an_error() {
    let img = Image::new_fill(8, 8, 0u8);
    let central = |r| Derivative1D::SmoothThenCentral {
        radius: NonZeroUsize::new(r).expect("nonzero"),
    };
    let default = LaserExtractTuning::default().edge_cfg;
    let mut bad: Vec<Edge1DConfig> = [
        0.0,
        -0.0,
        -1.2,
        1e-30,
        1e30,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ]
    .map(|sigma| Edge1DConfig {
        sigma,
        ..default.clone()
    })
    .to_vec();
    bad.push(Edge1DConfig {
        derivative: central(usize::MAX),
        ..default.clone()
    });
    for edge_cfg in bad {
        for axis in [
            ScanAxis::Rows,
            ScanAxis::Cols {
                access: ColAccess::Gather,
            },
        ] {
            let mut cfg = LaserExtractConfig {
                axis,
                ..Default::default()
            };
            cfg.tuning.edge_cfg = edge_cfg.clone();
            let got = LaserExtractor::new().extract_line(&img, 0..8, &cfg, None);
            assert!(matches!(got, Err(Error::InvalidConfig(_))), "{edge_cfg:?}");
        }
    }
}

/// A setting that no stripe can be judged by is an error.
#[test]
fn an_unusable_setting_is_an_error() {
    type Set = fn(&mut LaserExtractConfig, f32);
    let settings: [(&str, Set, bool, bool); 6] = [
        // name, setter, whether it may be negative, whether it may be infinite
        ("min_score", |c, v| c.min_score = v, true, true),
        ("min_width", |c, v| c.min_width = v, false, true),
        ("max_width", |c, v| c.max_width = v, false, true),
        ("max_jump_px", |c, v| c.tuning.max_jump_px = v, false, true),
        (
            "prior_weight",
            |c, v| c.tuning.prior_weight = v,
            false,
            false,
        ),
        ("min_lead", |c, v| c.tuning.min_lead = v, false, false),
    ];
    let img = scene(13, |x, _| stripe(x, 60.0, 200.0));
    for (name, set, negative, infinite) in settings {
        for (value, allowed) in [
            (f32::NAN, false),
            (-1.0, negative),
            (f32::NEG_INFINITY, negative),
            (f32::INFINITY, infinite),
            (-0.0, true),
            (0.0, true),
            (f32::MAX, true),
        ] {
            let mut cfg = LaserExtractConfig::default();
            set(&mut cfg, value);
            match LaserExtractor::new().extract_line(&img, 0..H, &cfg, None) {
                Ok(line) => {
                    assert!(allowed, "{name} = {value} is accepted");
                    let finite = |s: LaserStripe| s.score.is_finite() && s.center.is_finite();
                    assert!(line.samples.iter().all(|s| s.stripe.is_none_or(finite)));
                }
                Err(e) => {
                    assert!(!allowed, "{name} = {value}: {e}");
                    assert!(matches!(e, Error::InvalidConfig(_)));
                }
            }
        }
    }
}

/// Window sizes at their largest mean "the whole line".
#[test]
fn unlimited_window_sizes_search_the_whole_line() {
    let img = scene(7, |x, y| stripe(x, 60.0 + 0.3 * y as f64, 200.0));
    let cfg = LaserExtractConfig {
        tuning: LaserExtractTuning {
            coarse: CoarseMethod::CenterOfMass {
                half_width: usize::MAX,
                threshold_frac: 0.5,
            },
            roi_half_width: usize::MAX,
            max_gap_scans: usize::MAX,
            ..Default::default()
        },
        ..Default::default()
    };
    let (right, wrong) = right_and_wrong(&extract(&img, &cfg), |y| 60.0 + 0.3 * y as f64);
    assert_eq!((right, wrong), (H, 0));
}

/// Pixels that are not finite, or overflow, cost at most the lines they are on, and never
/// give a valid sample without a number.
#[test]
fn non_finite_pixels_stay_on_their_own_lines() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
        for at in [0usize, 57, 60, 63, 150, W - 1] {
            let clean = scene(9, |x, _| stripe(x, 60.0, 200.0));
            let hit = |y: usize| y == 0 || (30..34).contains(&y);
            // A scan that begins on such a pixel may first have to lose it.
            let excused = |y: usize| y < 7 || hit(y);
            let img = Image::from_fn(W, H, |x, y| {
                if x == at && hit(y) {
                    bad
                } else {
                    clean.data()[y * W + x]
                }
            });
            for border in [BorderMode::Clamp, BorderMode::Constant(0.0)] {
                let mut cfg = smoothed(3);
                cfg.tuning.edge_cfg.border = border;
                for s in extract(&img, &cfg) {
                    let right = s.stripe.is_some_and(|s| (s.center - 60.0).abs() < 0.2);
                    assert!(right || excused(s.scan_i), "{bad} at {at}: {s:?}");
                    let finite = |s: LaserStripe| numbers(&s).iter().all(|v| v.is_finite());
                    assert!(s.stripe.is_none_or(finite), "{bad} at {at}: {s:?}");
                }
            }
        }
    }
}

/// A border column of NaN, as an undistorted image has, does not hide the stripe.
#[test]
fn a_nan_border_does_not_hide_the_stripe() {
    let clean = scene(11, |x, _| stripe(x, 60.0, 200.0));
    let img = Image::from_fn(W, H, |x, y| {
        if (2..W - 2).contains(&x) {
            clean.data()[y * W + x]
        } else {
            f32::NAN
        }
    });
    let samples = extract(&img, &LaserExtractConfig::default());
    assert_eq!(right_and_wrong(&samples, |_| 60.0), (H, 0));
}
