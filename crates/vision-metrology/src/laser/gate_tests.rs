//! When a stripe among other light counts, and that other lines do not matter.

use vm_primitives::Image;

use super::input_tests::{Noise, right_and_wrong};
use crate::laser::{LaserExtractConfig, LaserExtractor, LaserSample};

fn extract(img: &Image<u8>) -> Vec<LaserSample> {
    let mut cfg = LaserExtractConfig::default();
    cfg.tuning.min_lead = 3.0;
    let line = LaserExtractor::new().extract_line(img, 0..img.height(), &cfg, None);
    line.expect("a valid config").samples
}

/// 50 grey levels at 60 and 61 from line `from`, on clean black.
fn stripe_from(from: usize, x: usize, y: usize) -> u8 {
    if y >= from && (60..62).contains(&x) {
        50
    } else {
        0
    }
}

/// A stripe is lost among as many comparable ones as noise would make, and not before: on
/// 640 px that is 12 besides it, 40 px apart, one of them brighter.
#[test]
fn a_stripe_is_lost_among_many() {
    for (others, found) in [(0, 20), (5, 20), (11, 20), (12, 0)] {
        let img = Image::from_fn(640, 20, |x, _| {
            let nth = x / 40;
            match x % 40 {
                20..24 if nth == 3 => 100u8,
                20..24 if (4..=others + 3).contains(&nth) => 80,
                _ => 10,
            }
        });
        let got = right_and_wrong(&extract(&img), |_| 141.5);
        assert_eq!(got, (found, 0), "{others} others");
    }
}

/// Bright pixels before the stripe begins cost no line of it.
#[test]
fn a_hot_pixel_does_not_lose_the_stripe() {
    for value in [2, 40, 255] {
        for hot_lines in [1, 5] {
            let img = Image::from_fn(200, 1000, |x, y| match (x, y) {
                (150, y) if y < hot_lines => value,
                _ => stripe_from(20, x, y),
            });
            let got = right_and_wrong(&extract(&img)[20..], |_| 60.5);
            assert_eq!(got, (980, 0), "{hot_lines} of {value}");
        }
    }
}

/// The order of the lines changes nothing for a stripe that stands still.
#[test]
fn a_line_does_not_depend_on_the_order_of_the_others() {
    const LINES: usize = 16;
    let mut rng = Noise(8);
    let grey: Vec<f64> = (0..200 * LINES).map(|_| 2.0 * rng.normal()).collect();
    let value = |x: usize, y: usize| {
        // Every fourth line has no stripe.
        let stripe = if (60..64).contains(&x) && y % 4 != 3 {
            40.0
        } else {
            0.0
        };
        (stripe + grey[y * 200 + x]).round().max(0.0) as u8
    };
    let down = extract(&Image::from_fn(200, LINES, value));
    let up = extract(&Image::from_fn(200, LINES, |x, y| value(x, LINES - 1 - y)));
    assert_eq!(right_and_wrong(&down, |_| 61.5), (12, 0));
    for (a, b) in down.iter().zip(up.iter().rev()) {
        let edges = |s: &LaserSample| s.valid.then_some((s.left, s.right));
        assert_eq!(edges(a), edges(b));
    }
}
