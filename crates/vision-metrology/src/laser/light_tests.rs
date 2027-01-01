//! The laser extractor where a line has more than one light: reflections, glares and hot pixels.

use vm_primitives::Image;

use super::input_tests::{
    H, Noise, W, extract_as_every_type, extract_default, noisy_scene, right_and_wrong, scene,
    stripe,
};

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
                stripe(x, 60.0, peak) + stripe(x, 110.0, 0.8 * contrast)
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

/// A stripe that is dark on some lines is followed on all others beside a fainter reflection that
/// runs along with it, wherever the dark lines are and from whichever end the scan is read. Its first
/// lines after them may be lost.
#[test]
fn a_stripe_that_begins_late_is_followed() {
    for slope in [0.4, 5.0] {
        // The stripe is as much wider.
        let sigma = 1.5 * f64::max(slope / 4.0, 1.0);
        let bump = |x: usize, at: f64| (-0.5 * ((x as f64 - at) / sigma).powi(2)).exp();
        for dark in [0..20, 50..80, H - 20..H] {
            for (share, reversed) in [(0.2, false), (0.4, true), (0.6, false), (0.6, true)] {
                for (seed, noise) in [(1, 0.0), (2, 1.0)] {
                    let line = |y: usize| if reversed { H - 1 - y } else { y };
                    let truth = |y: usize| 50.0 + slope * line(y) as f64;
                    let mut normal = Noise(seed);
                    let img: Image<f32> = Image::from_fn(W + 5 * H, H, |x, y| {
                        let is_dark = dark.contains(&line(y));
                        let peak = if is_dark { 0.0 } else { 100.0 };
                        let other = 100.0 * share * bump(x, truth(y) + 90.0);
                        let light = peak * bump(x, truth(y)) + other;
                        (20.0 + light + noise * normal.normal()) as f32
                    });
                    let (right, _) = right_and_wrong(&extract_default(&img), truth);
                    let case = format!("slope {slope}, dark {dark:?}, {share}, {reversed}");
                    assert!(right + dark.len() >= H - 3, "{case}: {right} right");
                }
            }
        }
    }
}

/// With a dark line after every two, the stripe is never there three times in a row. It still counts.
#[test]
fn a_stripe_with_every_third_line_dark_is_followed() {
    for seed in 1..4 {
        let img = scene(seed, |x, y| {
            let peak = if y % 3 == 2 { 0.0 } else { 100.0 };
            stripe(x, 60.0, peak) + stripe(x, 140.0, 30.0)
        });
        let (right, _) = right_and_wrong(&extract_default(&img), |_| 60.0);
        assert!(right >= H * 2 / 3 - 2, "image {seed}: {right}");
    }
}

/// A hot pixel on every line, twelve times as bright as the stripe, does not hide it.
#[test]
fn a_hot_pixel_on_every_line_does_not_hide_the_stripe() {
    for seed in 1..4 {
        let mut place = Noise(seed + 10);
        let hot: Vec<usize> = (0..H)
            .map(|_| (40.0 * place.normal()).abs() as usize)
            .collect();
        let img = noisy_scene(seed, 2.5, |x, y| {
            let pixel = if x == 100 + hot[y] % 100 { 235.0 } else { 0.0 };
            stripe(x, 60.0, 20.0) + pixel
        });
        let (right, wrong) = right_and_wrong(&extract_default(&img), |_| 60.0);
        assert!(
            right >= H - 12 && wrong <= 3,
            "{right} right, {wrong} wrong"
        );
    }
}

/// A bright spot of two lines is no light to compare a stripe with, so the last line keeps its stripe.
#[test]
fn a_spot_of_two_lines_does_not_count_as_light() {
    let img = noisy_scene(1, 0.0, |x, y| {
        let is_spot = y >= H - 2 && (110..112).contains(&x);
        stripe(x, 60.0, 50.0) + if is_spot { 235.0 } else { 0.0 }
    });
    assert_eq!(right_and_wrong(&extract_default(&img), |_| 60.0), (H, 0));
}

/// The line on which a stripe steps aside shows both of its sides as one wide light. It has no centre.
#[test]
fn the_line_of_a_step_stays_empty() {
    let bump = |x: usize, at: f64| 50.0 * (-0.5 * (x as f64 - at).powi(2)).exp();
    let img: Image<f32> = Image::from_fn(W, H, |x, y| {
        let before = if y <= 60 { 60.0 } else { 63.0 };
        let after = if y < 60 { 60.0 } else { 63.0 };
        (20.0 + bump(x, before) + bump(x, after)) as f32
    });
    let samples = extract_default(&img);
    let empty: Vec<usize> = (0..H).filter(|&y| samples[y].stripe.is_none()).collect();
    assert_eq!(empty, [60]);
}
