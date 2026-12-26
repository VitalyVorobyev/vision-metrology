//! A visible calibration target on lines with and without a stripe, with the stripe searched for
//! on the whole line and near its brightest spot. Every scene is scanned by rows and by gathered
//! columns, which must agree.

use vm_primitives::{Image, Pixel};

use super::input_tests::{Noise, extract, right_and_wrong};
use crate::laser::{CoarseMethod, LaserExtractConfig};

const LINES: usize = 720;
const LINE_LEN: usize = 540;

/// The settings of a calibration: edges of 4 grey levels and more.
fn config() -> LaserExtractConfig {
    let mut cfg = LaserExtractConfig::default();
    cfg.tuning.edge_cfg.pos_thresh = 4.0;
    cfg.tuning.edge_cfg.neg_thresh = 4.0;
    cfg
}

fn near_brightest(search_half_width: usize) -> CoarseMethod {
    CoarseMethod::NearBrightest { search_half_width }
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

/// Near the brightest spot a target gives no more false stripes than release 0.4.2 reported on
/// its columns, the last number of each case, and the stripe beside it is still found.
#[test]
fn near_the_brightest_spot_a_target_gives_few_stripes() {
    let mut cfg = config();
    cfg.tuning.coarse = near_brightest(8);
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
        ("a sharp chessboard", sharp, 0..0, 18),
        ("rings", ringed(10.0, 18.0), 180..540, 20),
        ("thin rings", ringed(15.3, 18.0), 180..540, 30),
        ("wide rings", ringed(10.0, 22.0), 180..540, 126),
    ] {
        let samples = extract(&img, &cfg);
        let (lit, dark): (Vec<_>, Vec<_>) = samples.iter().partition(|s| lit.contains(&s.scan_i));
        let (right, _) = right_and_wrong(&lit, center);
        let found = dark.iter().filter(|s| s.stripe.is_some()).count();
        assert!(found <= most, "{name}: {found} false lines");
        assert!(right * 100 >= lit.len() * 95, "{name}: {right} right");
    }
}

/// The whole line is searched for a stripe that is not the brightest thing on it: on the dark
/// squares of a lit chessboard, and beside a brighter area. Near the brightest spot it is lost.
#[test]
fn a_stripe_beside_something_brighter_needs_the_whole_line() {
    let lit = scene(chessboard, (30.0, 120.0), 60.0, |_| true);
    let beside = scene(|_, y| f64::from(y >= 400.0), (20.0, 160.0), 100.0, |_| true);
    for (name, img, whole, near) in [
        ("lit chessboard", lit, 85..=100, 40..=60),
        ("brighter area", beside, 100..=100, 0..=0),
    ] {
        let mut cfg = config();
        for (coarse, right) in [(cfg.tuning.coarse, whole), (near_brightest(8), near)] {
            cfg.tuning.coarse = coarse;
            let (found, wrong) = right_and_wrong(&extract(&img, &cfg), center);
            let found = found * 100 / LINES;
            assert!(right.contains(&found), "{name}, {coarse:?}: {found}% right");
            assert!(
                wrong * 100 <= LINES * 7,
                "{name}, {coarse:?}: {wrong} wrong"
            );
        }
    }
}

/// The half width is the distance from the brightest spot to the centre of the stripe, in a
/// fresh search and while the stripe is followed.
#[test]
fn a_stripe_counts_up_to_the_half_width_from_the_brightest_spot() {
    // The stripe is centred on 62, and the brightest spot, that of the wide area, on 82.
    let img = |first_bright: usize| {
        Image::from_fn(200, 60, |x, y| match x {
            60..65 => 60u8,
            78..95 if y >= first_bright => 100,
            _ => 10,
        })
    };
    for (min_lead, half_width, first_bright, found) in [
        (0.0, 21, 0, 60),
        (0.0, 19, 0, 0),
        (0.0, 19, 30, 30),
        (3.0, 21, 0, 60),
        (3.0, 19, 0, 0),
    ] {
        let mut cfg = LaserExtractConfig::default();
        cfg.tuning.min_lead = min_lead;
        cfg.tuning.coarse = near_brightest(half_width);
        let got = right_and_wrong(&extract(&img(first_bright), &cfg), |_| 62.0);
        assert_eq!(got, (found, 0), "{min_lead}, {half_width}, {first_bright}");
    }

    // A pair of stronger edges that is not as bright, 14 px further, does not hide the stripe.
    let dimmer = Image::from_fn(200, 60, |x, _| match x {
        60..65 => 100u8,
        0..70 => 60,
        74..79 => 70,
        _ => 10,
    });
    let mut cfg = LaserExtractConfig::default();
    for (coarse, found) in [(cfg.tuning.coarse, 0), (near_brightest(8), 60)] {
        cfg.tuning.coarse = coarse;
        let (right, _) = right_and_wrong(&extract(&dimmer, &cfg), |_| 62.0);
        assert_eq!(right, found, "{coarse:?}");
    }

    // Pairs made of noise count there as well, and do not lead away from the spot, that of a
    // glow too wide for a stripe.
    let mut noise = Noise(5);
    let glow = Image::from_fn(200, 400, |x, _| {
        let level = 20.0 + 60.0 * (-0.5 * ((x as f64 - 82.0) / 8.0).powi(2)).exp();
        u8::from_f32_sat((level + 3.0 * noise.normal()) as f32)
    });
    cfg.tuning.coarse = near_brightest(4);
    cfg.tuning.max_jump_px = 30.0;
    let samples = extract(&glow, &cfg);
    let found = samples.iter().filter_map(|s| s.stripe);
    let furthest = found.map(|s| (s.center - 82.0).abs()).fold(0.0, f32::max);
    assert!((1.0..6.0).contains(&furthest), "{furthest} px away");
}
