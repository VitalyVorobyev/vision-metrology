//! The laser extractor on inputs it does not choose: steps, gaps, reflections, noise,
//! non-finite pixels and extreme settings, the same through every access mode.

use std::num::NonZeroUsize;

use vm_primitives::{BorderMode, Derivative1D, Edge1DConfig, Image, ImageView, Pixel};

use crate::Error;
use crate::laser::{
    CenterSmoothing, ColAccess, LaserExtractConfig, LaserExtractTuning, LaserExtractor,
    LaserSample, LaserStripe, ScanAxis,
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
pub(super) fn extract<P: Pixel>(img: &Image<P>, cfg: &LaserExtractConfig) -> Vec<LaserSample> {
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
    let cfg = LaserExtractConfig::default();
    [
        extract(&map::<u8>(img, 1.0), &cfg),
        extract(&map::<u16>(img, 200.0), &cfg),
        extract(&map::<f32>(img, 1.0 / 255.0), &cfg),
    ]
}

fn extract_default(img: &Image<f32>) -> Vec<LaserSample> {
    extract(img, &LaserExtractConfig::default())
}

/// A faint stripe is found on every pixel type with the same settings, and noise alone gives none.
#[test]
fn the_settings_suit_every_pixel_type() {
    for (sigma, contrast) in [(1.0, 10.0), (3.0, 30.0), (0.0, 5.0)] {
        for seed in 1..6 {
            let img = noisy_scene(seed, sigma, |x, _| stripe(x, 60.0, contrast));
            for (kind, samples) in extract_as_every_type(&img).iter().enumerate() {
                let (right, wrong) = right_and_wrong(samples, |_| 60.0);
                let case = format!("type {kind}, noise {sigma}");
                assert!(right >= H - 1 && wrong == 0, "{case}: {right}, {wrong}");
            }
            let empty = noisy_scene(seed, sigma, |_, _| 0.0);
            for samples in extract_as_every_type(&empty) {
                assert!(samples.iter().all(|s| s.stripe.is_none()), "noise {sigma}");
            }
        }
    }
}

/// A piece of the stripe counts from `min_lines` lines on, through gaps of `max_gap_lines`. After a
/// longer one a new piece begins. A scan of few lines asks for half of them, and so does a piece that
/// the first or the last line of a scan cuts off.
#[test]
fn a_piece_counts_from_its_shortest_length_on() {
    let found = |lit: &dyn Fn(usize) -> bool, lines: usize, cfg: &LaserExtractConfig| {
        let img = noisy_scene(
            4,
            0.0,
            |x, y| if lit(y) { stripe(x, 60.0, 60.0) } else { 0.0 },
        );
        let line = LaserExtractor::new().extract_line(&img, 0..lines, cfg, None);
        let samples = line.expect("a valid config").samples;
        let (right, wrong) = right_and_wrong(&samples, |_| 60.0);
        assert_eq!(wrong, 0);
        right
    };
    let cfg = |min_lines, max_gap_lines| {
        let mut cfg = LaserExtractConfig::default();
        (cfg.min_lines, cfg.tuning.max_gap_lines) = (min_lines, max_gap_lines);
        cfg
    };
    for (min_lines, length, right) in [
        (12, 11, 0),
        (12, 12, 12),
        (30, 29, 0),
        (30, 30, 30),
        (1, 1, 1),
    ] {
        let piece = |y: usize| (40..40 + length).contains(&y);
        assert_eq!(
            found(&piece, H, &cfg(min_lines, 5)),
            right,
            "{min_lines}, {length}"
        );
    }
    // Two pieces of 10 lines, 5 lines apart.
    let pair = |y: usize| (40..50).contains(&y) || (55..65).contains(&y);
    for (max_gap_lines, right) in [(5, 20), (4, 0), (usize::MAX, 20)] {
        assert_eq!(
            found(&pair, H, &cfg(12, max_gap_lines)),
            right,
            "{max_gap_lines}"
        );
    }
    let cut: [(&dyn Fn(usize) -> bool, usize); 4] = [
        (&|y| y < 6, 6),
        (&|y| y < 5, 0),
        (&|y| y >= H - 6, 6),
        (&|y| y >= H - 5 || (30..60).contains(&y), 30),
    ];
    for (i, (lit, right)) in cut.into_iter().enumerate() {
        assert_eq!(found(lit, H, &cfg(12, 5)), right, "cut off {i}");
    }
    for (lines, lit, right) in [(16, 8, 8), (16, 7, 0), (1, 1, 1)] {
        assert_eq!(
            found(&|y| y < lit, lines, &cfg(12, 5)),
            right,
            "{lines}, {lit}"
        );
    }
}

/// A steep stripe is followed by its slope, and one that jumps loses no line.
#[test]
fn a_steep_stripe_and_a_step_are_followed() {
    for (from, slope, h) in [(20.0, 12.0, 14), (180.0, -12.0, 14)] {
        let truth = |y: usize| from + slope * y as f64;
        let lit = |y: usize| if y < h { 60.0 } else { 0.0 };
        let img = scene(6, |x, y| stripe(x, truth(y), lit(y)));
        for samples in extract_as_every_type(&img) {
            assert_eq!(right_and_wrong(&samples, truth), (h, 0), "{slope}");
        }
    }
    let truth = |y: usize| 20.0 + 25.0 * y as f64;
    let img = Image::from_fn(520, 20, |x, y| (20.0 + stripe(x, truth(y), 60.0)) as f32);
    let samples = extract(&img, &LaserExtractConfig::default());
    assert_eq!(right_and_wrong(&samples, truth), (20, 0));

    for step in [1.5, 5.0, 20.0, 120.0] {
        let truth = |y: usize| if y < 60 { 60.0 } else { 60.0 + step };
        let img = scene(6, |x, y| stripe(x, truth(y), 60.0));
        let samples = extract(&img, &LaserExtractConfig::default());
        assert_eq!(right_and_wrong(&samples, truth), (H, 0), "{step}");
    }
}

/// A stripe that comes back after a gap may run the other way, so its old slope is forgotten.
#[test]
fn the_slope_is_not_kept_over_a_gap() {
    let truth = |y: usize| match y {
        0..14 => 20.0 + 12.0 * y as f64,
        _ => 180.0 - 12.0 * (y as f64 - 24.0),
    };
    let lit = |y: usize| y < 14 || (24..38).contains(&y);
    let img = noisy_scene(1, 0.0, |x, y| {
        if lit(y) {
            stripe(x, truth(y), 60.0)
        } else {
            0.0
        }
    });
    for samples in extract_as_every_type(&img) {
        assert_eq!(right_and_wrong(&samples, truth), (28, 0));
    }
}

/// A step at any noise and contrast.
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
                assert!(
                    right >= H - 1 && wrong <= 1,
                    "noise {sigma}, contrast {contrast}, to {to}: {right} right, {wrong} wrong"
                );
            }
        }
    }
}

/// A glare on a few lines does not take the place of the stripe, however bright it is.
#[test]
fn a_short_glare_is_ignored() {
    for (sigma, contrast, times) in [
        (0.0, 7.0, 30.0),
        (0.0, 50.0, 4.0),
        (1.0, 15.0, 9.0),
        (1.0, 10.0, 20.0),
        (10.0, 80.0, 2.5),
    ] {
        for (seed, at) in [(1, 105.0), (2, 130.0), (3, 180.0)] {
            let img = noisy_scene(seed, sigma, |x, y| {
                let glare = if (50..60).contains(&y) {
                    contrast * times
                } else {
                    0.0
                };
                stripe(x, 60.0, contrast) + stripe(x, at, glare)
            });
            for samples in extract_as_every_type(&img) {
                let (right, wrong) = right_and_wrong(&samples, |_| 60.0);
                let case = format!("noise {sigma}, contrast {contrast} x{times} at {at}");
                assert!(
                    right >= H - 4 && wrong <= 3,
                    "{case}: {right} right, {wrong} wrong"
                );
            }
        }
    }
}

/// Over a long stretch the brighter light is taken for the stripe, from either end, and every line has
/// one of the two. Noise decides on which of a few lines the path changes over.
#[test]
fn the_brighter_of_two_lights_wins_over_a_long_stretch() {
    for at in [69.0, 76.0, 88.0, 140.0] {
        for reversed in [false, true] {
            let comes = |y: usize| if reversed { y < H - 30 } else { y >= 30 };
            let truth = |y: usize| if comes(y) { at } else { 60.0 };
            let img = scene(1, |x, y| {
                let other = if comes(y) { 60.0 } else { 0.0 };
                stripe(x, 60.0, 20.0) + stripe(x, at, other)
            });
            let (right, wrong) = right_and_wrong(&extract_default(&img), truth);
            assert!(
                right + wrong == H && wrong <= 5,
                "{at}, {reversed}: {right}, {wrong}"
            );
        }
    }
}

/// A reflection of the whole length that is fainter than the stripe does not take its place, when the
/// stripe is dark on a few lines, one by one or together, or has a step.
#[test]
fn a_fainter_reflection_of_the_whole_stripe_is_ignored() {
    for share in [0.1, 0.3, 0.6] {
        for (dark, apart, step) in [
            (1, 1, 0.0),
            (3, 30, 0.0),
            (6, 1, 0.0),
            (8, 1, 0.0),
            (0, 1, 20.0),
            (0, 1, 1.5),
            (0, 1, 6.0),
        ] {
            let truth = |y: usize| 60.0 + if y < 20 { 0.0 } else { step };
            let is_dark = |y: usize| (0..dark).any(|i| y == 50 + i * apart);
            for (seed, sigma) in [(1, 0.0), (2, 1.0), (3, 1.0)] {
                let img = noisy_scene(seed, sigma, |x, y| {
                    let peak = if is_dark(y) { 0.0 } else { 100.0 };
                    stripe(x, truth(y), peak) + stripe(x, 140.0, 100.0 * share)
                });
                let (right, wrong) = right_and_wrong(&extract_default(&img), truth);
                let case = format!("{share}, {dark} dark, step {step}: {right}, {wrong}");
                assert!(right >= H - dark && wrong <= dark, "{case}");
            }
        }
    }
}

/// Grooves and ribs keep their lines, also beside a straight reflection, and so does a wide stripe.
#[test]
fn a_stripe_with_kinks_and_a_wide_one_are_followed() {
    let groove = |flank: usize| move |y: usize| 60.0 + (y % (2 * flank)).abs_diff(flank) as f64;
    let rib = |y: usize| if y / 10 % 2 == 0 { 60.0 } else { 65.0 };
    let shapes: [&dyn Fn(usize) -> f64; 4] = [&groove(5), &groove(6), &groove(8), &rib];
    for (i, truth) in shapes.into_iter().enumerate() {
        for (seed, other) in [(1, 0.0), (2, 10.0), (3, 60.0)] {
            let img = scene(seed, |x, y| {
                stripe(x, truth(y), 100.0) + stripe(x, 160.0, other)
            });
            let (right, wrong) = right_and_wrong(&extract_default(&img), truth);
            assert!(
                right >= H - 1 && wrong <= 1,
                "{i}, {other}: {right}, {wrong}"
            );
        }
    }
    let cfg = LaserExtractConfig {
        max_width: 60.0,
        ..Default::default()
    };
    let wide = |x: usize| 100.0 * (-0.5 * ((x as f64 - 100.0) / 12.0).powi(2)).exp();
    for seed in 1..4 {
        let samples = extract(&noisy_scene(seed, 2.0, |x, _| wide(x)), &cfg);
        let near = |s: &LaserSample| s.stripe.is_some_and(|s| (s.center - 100.0).abs() < 4.0);
        let right = samples.iter().filter(|s| near(s)).count();
        assert!(right >= H - 2, "{right}");
    }
}

/// A tight curve is followed: a sine with a slope of up to 6.4 px a line, which changes by up to 2 px.
#[test]
fn a_tight_curve_is_followed() {
    let truth = |y: usize| 100.0 + 20.3 * (0.314 * y as f64).sin();
    for seed in 1..4 {
        let img = scene(seed, |x, y| stripe(x, truth(y), 100.0));
        let (right, wrong) = right_and_wrong(&extract_default(&img), truth);
        assert!(
            10 * right >= 9 * H && wrong <= 2,
            "{right} right, {wrong} wrong"
        );
    }
}

/// The edges are those that keep the width of the stripe, where a glow has others as strong about the
/// same centre. A line on which the stripe is dim and wide is passed over, and keeps its sample.
#[test]
fn a_line_with_another_width_does_not_mislead() {
    let bar = |x: usize, half: usize| f64::from(u8::from(x.abs_diff(60) <= half));
    let img = scene(3, |x, y| {
        let glow = if (50..58).contains(&y) { 62.0 } else { 0.0 };
        60.0 * bar(x, 2) + glow * bar(x, 8)
    });
    for s in extract_default(&img) {
        let width = s.stripe.expect("a stripe on every line").width;
        assert!((width - 5.0).abs() < 1.0, "line {}: {width}", s.scan_i);
    }

    let img = scene(3, |x, y| {
        let (peak, sigma) = if y == 60 { (70.0, 4.0) } else { (100.0, 1.5) };
        peak * (-0.5 * ((x as f64 - 60.0) / sigma).powi(2)).exp()
    });
    assert_eq!(right_and_wrong(&extract_default(&img), |_| 60.0), (H, 0));
}

/// A short stretch where the stripe is dimmer than a reflection is followed as well.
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
                let is_dim = (60..70).contains(&y);
                let peak = if is_dim { dimmed } else { contrast };
                stripe(x, 60.0, peak) + stripe(x, 140.0, 0.8 * contrast)
            });
            for samples in extract_as_every_type(&img) {
                let (right, wrong) = right_and_wrong(&samples, |_| 60.0);
                let case = format!("noise {sigma}, {contrast} dimmed to {dimmed}");
                assert!(
                    right >= H - 4 && wrong <= 3,
                    "{case}: {right} right, {wrong} wrong"
                );
            }
        }
    }
}

/// The width is that between the steepest places of a Gaussian of 1.5 px, convolved with the
/// kernel's 1.2 px, to a tenth of it.
#[test]
fn the_width_is_that_between_the_edges() {
    let cfg = LaserExtractConfig::default();
    let samples = extract(&scene(1, |x, _| stripe(x, 60.0, 200.0)), &cfg);
    let width = 2.0 * 1.5f32.hypot(cfg.tuning.edge_cfg.sigma);
    assert_eq!(right_and_wrong(&samples, |_| 60.0), (H, 0));
    for s in samples.iter().filter_map(|s| s.stripe) {
        let off = (s.width / width - 1.0).abs();
        assert!(off < 0.1, "{}, not {width}", s.width);
    }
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

/// It removes a single small outlier inside a run. A large one is no part of the stripe.
#[test]
fn the_median_removes_an_outlier() {
    for (off, found) in [(1.5, true), (6.0, false)] {
        let img = Image::from_fn(W, H, |x, y| {
            let center = if y == 40 { 60.0 + off } else { 60.0 };
            (20.0 + stripe(x, center, 200.0)) as f32
        });
        let raw = extract(&img, &LaserExtractConfig::default())[40].stripe;
        assert_eq!(raw.is_some(), found, "{off}");
        assert!(raw.is_none_or(|s| (f64::from(s.center) - 60.0 - off).abs() < 0.03));
        let samples = extract(&img, &smoothed(2));
        assert_eq!(
            right_and_wrong(&samples, |_| 60.0),
            (H - usize::from(!found), 0)
        );
    }
}

/// A smoothing no kernel can be built for is an error, not a panic.
#[test]
fn an_unusable_edge_config_is_an_error() {
    let img = Image::new_fill(8, 8, 0u8);
    let mut configs = [0.0, -1.2, 1e-30, 1e30, f32::NAN, f32::INFINITY].map(|sigma| {
        let mut cfg = LaserExtractConfig::default();
        cfg.tuning.edge_cfg.sigma = sigma;
        cfg
    });
    configs[0].tuning.edge_cfg = Edge1DConfig {
        derivative: Derivative1D::SmoothThenCentral {
            radius: NonZeroUsize::MAX,
        },
        ..LaserExtractTuning::default().edge_cfg
    };
    for cfg in configs {
        let got = LaserExtractor::new().extract_line(&img, 0..8, &cfg, None);
        let edge_cfg = &cfg.tuning.edge_cfg;
        assert!(matches!(got, Err(Error::InvalidConfig(_))), "{edge_cfg:?}");
    }
}

/// A setting that no stripe can be judged by is an error.
#[test]
fn an_unusable_setting_is_an_error() {
    type Set = fn(&mut LaserExtractConfig, f32);
    let settings: [(&str, Set, bool, bool); 3] = [
        // name, setter, whether it may be negative, whether it may be infinite
        ("min_score", |c, v| c.min_score = v, true, true),
        ("min_width", |c, v| c.min_width = v, false, true),
        ("max_width", |c, v| c.max_width = v, false, true),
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

/// Pixels that are not finite, or overflow, cost at most the lines they are on, and never
/// give a valid sample without a number.
#[test]
fn non_finite_pixels_stay_on_their_own_lines() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
        for at in [0usize, 57, 60, 63, 150, W - 1] {
            let clean = scene(9, |x, _| stripe(x, 60.0, 200.0));
            let hit = |y: usize| y == 0 || (30..34).contains(&y);
            // A piece that begins on such a pixel may first have to lose it.
            let excused = |y: usize| y < 2 || hit(y);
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

/// Bright pixels before the stripe begins cost no line of it.
#[test]
fn a_hot_pixel_does_not_lose_the_stripe() {
    let cfg = LaserExtractConfig::default();
    for value in [2, 40, 255] {
        for hot_lines in [1, 5] {
            let img = Image::from_fn(W, H, |x, y| match x {
                150 if y < hot_lines => value,
                60..62 if y >= 20 => 50u8,
                _ => 0,
            });
            let got = right_and_wrong(&extract(&img, &cfg), |_| 60.5);
            assert_eq!(got, (H - 20, 0), "{hot_lines} of {value}");
        }
    }
}

/// A regular texture is no stripe, though its bars go on from line to line.
#[test]
fn a_texture_is_no_stripe() {
    for seed in 1..4 {
        let img = noisy_scene(seed, 1.5, |x, y| {
            let phase = (x as f64 + 0.3 * y as f64) / 10.0;
            10.0 * (2.0 * std::f64::consts::PI * phase).sin()
        });
        let samples = extract_default(&img);
        let found = samples.iter().filter(|s| s.stripe.is_some()).count();
        assert!(found <= 2, "image {seed}: {found}");
    }
}

/// Read from its last line to its first, an image gives the same stripe.
#[test]
fn the_order_of_the_lines_does_not_matter() {
    let truth = |y: usize| 60.0 + 8.0 * (y as f64 / 15.0).sin();
    let lit = |y: usize| if y % 4 == 3 { 0.0 } else { 40.0 };
    let down = scene(8, |x, y| stripe(x, truth(y), lit(y)));
    let up = Image::from_fn(W, H, |x, y| down.data()[(H - 1 - y) * W + x]);
    let cfg = LaserExtractConfig::default();
    let (down, up) = (extract(&down, &cfg), extract(&up, &cfg));
    // On a dark line noise that lies on the course can count.
    for (y, (a, b)) in down.iter().zip(up.iter().rev()).enumerate() {
        let off = |s: LaserStripe| (f64::from(s.center) - truth(y)).abs();
        assert!(
            y % 4 == 3 || a.stripe.is_some_and(|s| off(s) < 0.2),
            "{a:?}"
        );
        assert!(y % 4 == 3 || a.stripe == b.stripe, "{a:?}, {b:?}");
    }
}
