//! What the default settings take for a stripe, and what not: brightness steps, slopes,
//! clipped backgrounds and short lines, with noise, on every pixel type.

use vm_primitives::{Image, Pixel};

use super::input_tests::{Noise, right_and_wrong};
use crate::laser::{LaserExtractConfig, LaserExtractor, LaserSample};

/// Lines per scene. One false in 100 is the limit for each scene, so a scene needs many.
const LINES: usize = 1000;

/// No stripe.
fn nowhere(_: usize) -> f64 {
    f64::NEG_INFINITY
}

/// 1 inside `[c - w/2, c + w/2]`, blurred as by a lens.
fn bar(x: usize, c: f64, w: f64) -> f64 {
    edge(x, c - 0.5 * w) - edge(x, c + 0.5 * w)
}

/// 0 left of `at` and 1 right of it.
fn edge(x: usize, at: f64) -> f64 {
    1.0 / (1.0 + (-(x as f64 - at) / 0.4).exp())
}

/// Right and wrong lines, in percent, of `value` with noise of σ 2 grey levels: as `u8`, as
/// `u16` with 200 levels to each of them, and as `f32`. All are clipped at 0.
fn percent(
    width: usize,
    value: impl Fn(usize, usize) -> f64,
    truth: impl Fn(usize) -> f64,
) -> [(f64, f64); 3] {
    let mut noise = Noise(11);
    let img = Image::from_fn(width, LINES, |x, y| {
        (value(x, y) + 2.0 * noise.normal()).max(0.0) as f32
    });
    let of = |samples: Vec<LaserSample>| {
        let (right, wrong) = right_and_wrong(&samples, &truth);
        let share = 100.0 / LINES as f64;
        (right as f64 * share, wrong as f64 * share)
    };
    [
        of(extract::<u8>(&img, 1.0)),
        of(extract::<u16>(&img, 200.0)),
        of(extract::<f32>(&img, 1.0 / 255.0)),
    ]
}

fn extract<P: Pixel>(img: &Image<f32>, gain: f32) -> Vec<LaserSample> {
    let w = img.width();
    let img: Image<P> = Image::from_fn(w, img.height(), |x, y| {
        P::from_f32_sat(img.data()[y * w + x] * gain)
    });
    LaserExtractor::new()
        .extract_line(
            img.as_view(),
            0..img.height(),
            &LaserExtractConfig::default(),
            None,
        )
        .expect("a valid config")
        .samples
}

/// One side of a brightness step and a peak of noise are not a stripe.
#[test]
fn a_brightness_step_is_not_a_stripe() {
    for step in [10.0, 40.0, 160.0] {
        for sign in [1.0, -1.0] {
            let value = |x, _| 100.0 + sign * step * (edge(x, 94.2) - 0.5);
            for (_, wrong) in percent(200, value, nowhere) {
                assert!(wrong <= 1.0, "step {step}, sign {sign}: {wrong} %");
            }
        }
    }
}

/// The stripe is found although a stronger step lies on the same lines.
#[test]
fn a_step_beside_the_stripe_does_not_replace_it() {
    let value = |x, _| 40.0 + 80.0 * (1.0 - edge(x, 60.2)) + 40.0 * bar(x, 150.3, 3.5);
    for (right, wrong) in percent(200, value, |_| 150.3) {
        assert!(right > 99.0 && wrong <= 0.2, "{right} right, {wrong} wrong");
    }
}

/// Where the stripe runs over a step there are gaps, not wrong centres.
#[test]
fn a_stripe_across_a_step_has_no_wrong_centres() {
    for slope in [1.0, 0.1] {
        // Back and forth, across the step at 100.
        let truth = move |y: usize| {
            let t = (y as f64 * slope) % 160.0;
            60.0 + if t < 80.0 { t } else { 160.0 - t }
        };
        let value = |x, y| 40.0 + 80.0 * (1.0 - edge(x, 100.2)) + 40.0 * bar(x, truth(y), 3.5);
        for (right, wrong) in percent(200, value, truth) {
            assert!(right > 80.0, "slope {slope}: {right} % right");
            assert!(wrong <= 1.0, "slope {slope}: {wrong} % wrong");
        }
    }
}

/// A slanted background neither makes a stripe nor hides one.
#[test]
fn a_slanted_background_changes_nothing() {
    for slant in [0.2, 0.5, 1.0] {
        let background = |x: usize| 20.0 + slant * x as f64;
        for (_, wrong) in percent(200, |x, _| background(x), nowhere) {
            assert!(wrong <= 1.0, "slant {slant}: {wrong} %");
        }
        let value = |x, _| background(x) + 16.0 * bar(x, 100.3, 3.5);
        for (right, wrong) in percent(200, value, |_| 100.3) {
            assert!(
                right > 98.0 && wrong <= 0.2,
                "slant {slant}: {right} {wrong}"
            );
        }
    }
}

/// The noise is known where most of it is clipped to black, and a stripe is found there.
#[test]
fn a_background_clipped_to_black_has_no_stripe() {
    for mean in [0.0, -2.0, -4.0, -6.0, -8.0] {
        for (_, wrong) in percent(640, |_, _| mean, nowhere) {
            assert!(wrong <= 1.0, "mean {mean}: {wrong} %");
        }
        let value = |x, _| mean + 20.0 * bar(x, 300.3, 3.5);
        for (right, wrong) in percent(640, value, |_| 300.3) {
            assert!(right > 95.0 && wrong <= 0.2, "mean {mean}: {right} {wrong}");
        }
    }
}

/// A stripe one pixel wide on clean black is not taken for a pixel of noise.
#[test]
fn a_stripe_of_one_pixel_is_found_on_black() {
    let img = Image::from_fn(200, 50, |x, _| if x == 80 { 90.0f32 } else { 0.0 });
    let samples = [
        extract::<u8>(&img, 1.0),
        extract::<u16>(&img, 200.0),
        extract::<f32>(&img, 1.0),
    ];
    for s in samples {
        assert_eq!(right_and_wrong(&s, |_| 80.0), (50, 0));
    }
}

/// Lines with few pixels beside the pair share what the lines before them say of the noise.
#[test]
fn short_lines_have_no_stripe_of_noise() {
    for width in [20, 24, 32, 40, 64] {
        for (_, wrong) in percent(width, |_, _| 40.0, nowhere) {
            assert!(wrong <= 1.0, "{width} px: {wrong} %");
        }
        let c = 0.5 * width as f64;
        let value = |x, _| 40.0 + 20.0 * bar(x, c, 3.5);
        for (right, wrong) in percent(width, value, |_| c) {
            assert!(right > 95.0 && wrong <= 0.2, "{width} px: {right} {wrong}");
        }
    }
}
