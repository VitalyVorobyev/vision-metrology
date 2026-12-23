//! The gate's figures against the detector and against known noise, and the pairs that must
//! not depend on other lines.

use std::num::NonZeroUsize;

use vm_primitives::{Derivative1D, Edge1DConfig, Edge1DDetector, Image};

use super::gate::Kernel;
use super::input_tests::{Noise as Rng, right_and_wrong};
use super::noise::Noise;
use super::scan::Rows;
use crate::laser::{LaserExtractConfig, LaserExtractor, LaserSample};

/// The gains are those of the detector's own response, at any σ: the largest response to a
/// unit range, reached by a step, and the root sum of squares of an impulse's.
#[test]
fn the_gains_match_the_detector() {
    let central = |r| Derivative1D::SmoothThenCentral {
        radius: NonZeroUsize::new(r).expect("nonzero"),
    };
    for sigma in [0.3f32, 0.7, 1.2, 4.0] {
        for derivative in [Derivative1D::DerivativeOfGaussian, central(1), central(5)] {
            let cfg = Edge1DConfig {
                sigma,
                derivative,
                ..Edge1DConfig::default()
            };
            let mut kernel = Kernel::default();
            kernel.set(&cfg);

            let mut det = Edge1DDetector::new();
            let impulse: Vec<f32> = (0..101).map(|i| f32::from(i == 50)).collect();
            let _ = det.detect_in_ref(&impulse, &cfg);
            let r = det.response();
            let swing: f32 = r.iter().map(|v| v.max(0.0)).sum();
            let noise = r.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((kernel.swing - swing).abs() < 1e-5, "{cfg:?}");
            assert!((kernel.noise_gain - noise).abs() < 1e-5, "{cfg:?}");
            let reach = r.iter().rposition(|v| v.abs() > 0.0).expect("a response") - 50;
            assert!(kernel.reach >= reach, "{cfg:?}");
        }
    }
}

/// Noise of a known deviation clipped at black, where most lines show none of it.
#[test]
fn the_noise_that_clipping_hides_is_found() {
    let cfg = LaserExtractConfig::default();
    let mut kernel = Kernel::default();
    kernel.set(&cfg.tuning.edge_cfg);
    let hidden = |img: &Image<f32>| {
        let mut noise = Noise::default();
        let view = img.as_view();
        noise.prepare(
            &mut Edge1DDetector::new(),
            &mut Rows(&view),
            0..16,
            &kernel,
            &cfg,
        );
        noise.floor / kernel.noise_gain
    };
    for (mean, sigma) in [(-1.0, 3.0), (-1.5, 0.01), (-2.0, 3.0), (-2.5, 100.0)] {
        for white in [None, Some(255.0)] {
            let mut rng = Rng(5);
            let img = Image::from_fn(2000, 16, |_, _| {
                let v = (sigma * (mean + rng.normal())).max(0.0);
                white.map_or(v, |white| white - v) as f32
            });
            // Within a third: it has to hold back noise, not to measure it.
            let found = f64::from(hidden(&img)) / sigma;
            let case = format!("mean {mean}, deviation {sigma}, white {white:?}");
            assert!((0.75..1.35).contains(&found), "{case}: {found} times");
        }
    }
    // Without lit pixels there is nothing to hold back.
    assert_eq!(hidden(&Image::new_fill(2000, 16, 0.0)), 0.0);
}

fn extract(img: &Image<u8>) -> Vec<LaserSample> {
    let cfg = LaserExtractConfig::default();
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

/// Hot pixels before the stripe begins cost no line of it, and are no stripe themselves.
#[test]
fn a_hot_pixel_does_not_lose_the_stripe() {
    for value in [2, 40, 255] {
        for hot_lines in [1, 5] {
            let img = Image::from_fn(200, 1000, |x, y| match (x, y) {
                (150, y) if y < hot_lines => value,
                _ => stripe_from(10, x, y),
            });
            let got = right_and_wrong(&extract(&img), |_| 60.5);
            assert_eq!(got, (990, 0), "{hot_lines} of {value}");
        }
    }
}

/// The order of the lines changes nothing for a stripe that stands still.
#[test]
fn a_line_does_not_depend_on_the_order_of_the_others() {
    const LINES: usize = 16;
    let mut rng = Rng(8);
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
