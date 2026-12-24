//! With thresholds of 0, `Edge1DDetector` reports the edges of a signal and none of the
//! rounding that its derivative leaves on flat stretches.

use std::num::NonZeroUsize;

use vm_primitives::{BorderMode, Derivative1D, Edge1DConfig, Edge1DDetector, EdgePolarity};

fn configs() -> Vec<Edge1DConfig> {
    let mut out = Vec::new();
    for sigma in [0.5f32, 0.8, 1.2, 3.0, 12.0] {
        let radius = NonZeroUsize::new((3.0 * sigma).ceil() as usize).expect("nonzero");
        for derivative in [
            Derivative1D::DerivativeOfGaussian,
            Derivative1D::SmoothThenCentral { radius },
        ] {
            for border in [BorderMode::Clamp, BorderMode::Reflect101] {
                out.push(Edge1DConfig {
                    sigma,
                    derivative,
                    border,
                    ..Edge1DConfig::default()
                });
            }
        }
    }
    out
}

/// A step from `lo` to `hi` between samples `at − 1` and `at`.
fn step(len: usize, at: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..len).map(|i| if i < at { lo } else { hi }).collect()
}

/// At σ 1.2 the step from 20 to 200 had 4 edges, 3 of them of a strength of 1e-7 to 2e-6.
#[test]
fn a_clean_step_has_one_edge() {
    let mut det = Edge1DDetector::new();
    for cfg in configs() {
        for (lo, hi) in [(0.1f32, 0.9f32), (0.9, 0.1), (0.3, 0.301), (-0.7, 0.2)] {
            for scale in [1e-3f32, 1.0, 255.0, 65_535.0, 1e15] {
                for at in [80usize, 100, 4000] {
                    let sig = step(at + 90, at, lo * scale, hi * scale);
                    let peaks = det.detect(&sig, &cfg).expect("a valid config");
                    let what = format!("{cfg:?}, {lo} to {hi} times {scale:e} at {at}");
                    assert_eq!(peaks.len(), 1, "{what}: {peaks:?}");
                    let want = if hi > lo {
                        EdgePolarity::Rising
                    } else {
                        EdgePolarity::Falling
                    };
                    assert_eq!(peaks[0].polarity, want, "{what}");
                    assert!((peaks[0].x - (at as f32 - 0.5)).abs() < 0.01, "{what}");
                }
            }
        }
    }
}

/// An edge of 12 `f32` steps of its own level is still found, within σ, beside a bright area and
/// beside one huge sample too: only the values under the kernel count.
#[test]
fn a_faint_edge_is_kept() {
    let mut det = Edge1DDetector::new();
    for cfg in configs() {
        for level in [1.0f32, 200.0, 60_000.0] {
            let faint = level * (1.0 + 12.0 * f32::EPSILON);
            let alone = step(200, 100, level, faint);
            let mut beside = alone.clone();
            beside.extend(vec![1e6 * level; 100]);
            beside[199] = f32::MAX / 1e6;
            for sig in [alone, beside] {
                let peaks = det.detect(&sig, &cfg).expect("a valid config");
                assert!(
                    peaks.iter().any(|p| (p.x - 99.5).abs() < 1.0 + cfg.sigma),
                    "{cfg:?} at {level}: {peaks:?}"
                );
            }
        }
    }
}

/// The value outside a constant border is under the kernel too, near the ends only.
#[test]
fn a_constant_border_counts_as_a_value() {
    let mut det = Edge1DDetector::new();
    let cfg = Edge1DConfig {
        border: BorderMode::Constant(0.7),
        ..Edge1DConfig::default()
    };
    assert_eq!(
        det.detect(&[0.7f32; 50], &cfg).expect("a valid config"),
        vec![]
    );
    assert_eq!(
        det.detect(&step(50, 25, 0.7, 0.2), &cfg)
            .expect("a valid config")
            .len(),
        1
    );
}
