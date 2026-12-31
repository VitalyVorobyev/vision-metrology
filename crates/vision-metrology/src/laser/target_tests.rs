//! A lit target in view, whose edges look like a stripe on lines without one.
//!
//! Every scene is read in rows and in gathered columns, which must agree.

use vm_primitives::{Image, Pixel};

use super::input_tests::{Noise, extract, right_and_wrong};
use crate::laser::LaserExtractConfig;

const LINES: usize = 720;
const LINE_LEN: usize = 540;

/// The settings of a calibration: edges of 4 grey levels and more.
fn config() -> LaserExtractConfig {
    let mut cfg = LaserExtractConfig::default();
    cfg.tuning.edge_cfg.pos_thresh = 4.0;
    cfg.tuning.edge_cfg.neg_thresh = 4.0;
    cfg
}

/// The coordinates of a target turned by 0.12 rad.
fn turned(x: f64, y: f64) -> (f64, f64) {
    let (sin, cos) = 0.12f64.sin_cos();
    (cos * x + sin * y, cos * y - sin * x)
}

/// A chessboard of 45 px, from 0 to 1.
fn chessboard(x: f64, y: f64) -> f64 {
    let (u, v) = turned(x, y);
    let sum = (u / 45.0).floor() + (v / 45.0).floor();
    f64::from(sum.rem_euclid(2.0) == 0.0)
}

/// Dark rings from radius `inner` to `outer`, 45 px apart on a hexagonal grid, from 0 to 1.
fn rings(inner: f64, outer: f64) -> impl Fn(f64, f64) -> f64 {
    move |x, y| {
        let (u, v) = turned(x, y);
        let row_step = 45.0 * 0.75f64.sqrt();
        let nearest = (v / row_step).round();
        let radius = [-1.0, 0.0, 1.0].map(|d| {
            let row = nearest + d;
            let u = u - 22.5 * row.rem_euclid(2.0);
            (u - (u / 45.0).round() * 45.0).hypot(v - row * row_step)
        });
        let radius = radius.into_iter().fold(f64::INFINITY, f64::min);
        f64::from(!(inner..=outer).contains(&radius))
    }
}

/// Where the stripe is on line `x`.
fn center(x: usize) -> f64 {
    let x = x as f64;
    250.0 + 0.06 * (x - 360.0) + 6.0 * (x / 90.0).sin()
}

/// A target between the grey levels `dark` and `light`, averaged over each pixel, with noise of
/// 1 grey level and a stripe of `contrast` on the lines `lit`. One line per image row.
fn scene(
    target: impl Fn(f64, f64) -> f64,
    (dark, light): (f64, f64),
    contrast: f64,
    lit: impl Fn(usize) -> bool,
) -> Image<u8> {
    let mut noise = Noise(1);
    let offsets = [-0.375, -0.125, 0.125, 0.375];
    Image::from_fn(LINE_LEN, LINES, |y, x| {
        let at = |dx: f64| offsets.map(|dy| target(x as f64 + dx, y as f64 + dy));
        let cover = offsets
            .map(|dx| at(dx).iter().sum::<f64>())
            .iter()
            .sum::<f64>()
            / 16.0;
        let stripe = if lit(x) {
            contrast * (-0.5 * ((y as f64 - center(x)) / 1.5).powi(2)).exp()
        } else {
            0.0
        };
        u8::from_f32_sat((dark + (light - dark) * cover + stripe + noise.normal()) as f32)
    })
}

/// The settings of a calibration, and the defaults.
fn configs() -> [LaserExtractConfig; 2] {
    [config(), LaserExtractConfig::default()]
}

/// A target gives no more false stripes than release 0.4.2 reported on its columns, the last number
/// of each case, and the stripe beside it is still found.
#[test]
fn a_lit_target_gives_few_stripes() {
    let sharp = Image::from_fn(LINE_LEN, LINES, |y, x| {
        if chessboard(x as f64, y as f64) == 1.0 {
            40u8
        } else {
            9
        }
    });
    let half = |x: usize| (180..540).contains(&x);
    let ringed = |inner, outer| scene(rings(inner, outer), (9.0, 40.0), 60.0, half);
    for (name, img, lit, most) in [
        ("a sharp chessboard", sharp, 0..0, 8),
        ("rings", ringed(10.0, 18.0), 180..540, 12),
        ("thin rings", ringed(15.3, 18.0), 180..540, 12),
        ("wide rings", ringed(10.0, 22.0), 180..540, 12),
    ] {
        for cfg in configs() {
            let samples = extract(&img, &cfg);
            let (lit, dark): (Vec<_>, Vec<_>) =
                samples.iter().partition(|s| lit.contains(&s.scan_i));
            let (right, _) = right_and_wrong(&lit, center);
            let found = dark.iter().filter(|s| s.stripe.is_some()).count();
            assert!(found <= most, "{name}: {found} false lines");
            assert!(right * 100 >= lit.len() * 98, "{name}: {right} right");
        }
    }
}

/// A stripe that is not the brightest thing on its line is found: on a lit chessboard, where the
/// edges of the squares hide it on some lines, and beside a brighter area.
#[test]
fn a_stripe_beside_something_brighter_is_found() {
    let lit = scene(chessboard, (30.0, 120.0), 60.0, |_| true);
    let beside = scene(|_, y| f64::from(y >= 400.0), (20.0, 160.0), 100.0, |_| true);
    // Without thresholds, texture beside a hidden stripe is taken for it more often.
    for (name, img, least, most_wrong) in [
        ("lit chessboard", lit, 85, [7, 14]),
        ("brighter area", beside, 100, [0, 0]),
    ] {
        for (cfg, most_wrong) in configs().iter().zip(most_wrong) {
            let (right, wrong) = right_and_wrong(&extract(&img, cfg), center);
            assert!(right * 100 >= LINES * least, "{name}: {right} right");
            assert!(wrong * 100 <= LINES * most_wrong, "{name}: {wrong} wrong");
        }
    }
}
