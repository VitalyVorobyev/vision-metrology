//! The laser extractor on inputs it does not choose: steps, gaps, reflections, noise,
//! non-finite pixels and extreme settings, the same through every access mode.

use std::num::NonZeroUsize;

use vm_primitives::{BorderMode, Derivative1D, DoGKernel1D, Edge1DConfig, Image, ImageView, Pixel};

use crate::Error;
use crate::laser::{
    CenterSmoothing, CoarseMethod, ColAccess, LaserExtractConfig, LaserExtractTuning,
    LaserExtractor, LaserSample, ScanAxis,
};

const W: usize = 200;
const H: usize = 120;

/// Standard normal noise from a fixed seed (splitmix64 and Box-Muller).
struct Noise(u64);

impl Noise {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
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
    let mut noise = Noise(seed);
    Image::from_fn(W, H, |x, y| (20.0 + value(x, y) + noise.normal()) as f32)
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
        let v = [s.center, s.width, s.score, s.left, s.right];
        (s.scan_i, s.valid, v.map(f32::to_bits))
    };
    for (mode, other) in others.iter().enumerate() {
        for (a, b) in rows.iter().zip(other) {
            assert_eq!(bits(a), bits(b), "rows against column mode {mode}");
        }
    }
    rows
}

/// Lines whose sample is within 1 px of `truth`, and lines with a valid one that is not.
fn right_and_wrong(samples: &[LaserSample], truth: impl Fn(usize) -> f64) -> (usize, usize) {
    let valid = samples.iter().filter(|s| s.valid);
    let right = valid
        .clone()
        .filter(|s| (f64::from(s.center) - truth(s.scan_i)).abs() < 1.0)
        .count();
    (right, valid.count() - right)
}

/// A step that carries the stripe out of the search window: the noise left in the window is
/// not the stripe, and the search starts afresh after `max_gap_scans` lines.
#[test]
fn the_stripe_is_found_again_after_a_step() {
    let truth = |y: usize| if y < 60 { 60.0 } else { 120.0 };
    for seed in 0..10 {
        let img = scene(seed, |x, y| stripe(x, truth(y), 200.0));
        let cfg = LaserExtractConfig::default();
        let u8s = extract(&map::<u8>(&img, 1.0), &cfg);
        // `prior_weight` is in intensity units.
        let mut wide = cfg.clone();
        wide.tuning.prior_weight *= 200.0;
        let u16s = extract(&map::<u16>(&img, 200.0), &wide);
        for samples in [u8s, extract(&img, &cfg), u16s] {
            let (right, wrong) = right_and_wrong(&samples[60..], truth);
            assert!(
                right >= 54 && wrong <= 1,
                "seed {seed}: {right} right and {wrong} wrong of 60"
            );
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

/// A brighter reflection outside the search window does not end the track.
#[test]
fn a_brighter_reflection_far_away_is_ignored() {
    let img = scene(3, |x, y| {
        let reflection = if y > 30 { stripe(x, 120.0, 210.0) } else { 0.0 };
        stripe(x, 50.0, 80.0) + reflection
    });
    let samples = extract(&map::<u8>(&img, 1.0), &LaserExtractConfig::default());
    assert_eq!(right_and_wrong(&samples, |_| 50.0), (H, 0));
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
            assert_eq!(samples.iter().filter(|s| s.valid).count(), H - 11);
            for s in samples.iter().filter(|s| s.valid) {
                let err = f64::from(s.center) - truth(s.scan_i);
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
    assert!((raw[40].center - 66.0).abs() < 0.03);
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
                    let right = s.valid && (s.center - 60.0).abs() < 0.2;
                    assert!(right || excused(s.scan_i), "{bad} at {at}: {s:?}");
                    let numbers = [s.center, s.width, s.score, s.left, s.right];
                    let finite = numbers.iter().all(|v| v.is_finite());
                    assert!(finite || !s.valid, "{bad} at {at}: {s:?}");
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

/// A derivative of Gaussian responds with at most half the range of its input, at any σ:
/// the positive coefficients are what it can gain from it. The scan relies on this to
/// skip the search of a whole line.
#[test]
fn the_derivative_response_is_at_most_half_the_range() {
    for i in 1..2000 {
        let sigma = i as f32 * 0.01;
        let kernel = DoGKernel1D::new(sigma);
        let gain: f32 = kernel.dg().iter().filter(|v| **v > 0.0).sum();
        assert!(gain < 0.49, "σ {sigma}: {gain}");
    }
}
