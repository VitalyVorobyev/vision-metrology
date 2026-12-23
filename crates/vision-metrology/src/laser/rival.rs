//! Whether the pair found while following is still the stripe, judged by the rest of its
//! scan line.
//!
//! The search window always holds some pair, so once the stripe has left it the pair is made
//! of noise. A stronger pair elsewhere on the line is then the stripe; beside a pair that
//! stands out from the noise it is a reflection.

use std::ops::Range;

use vm_primitives::{BorderMode, Derivative1D, DoGKernel1D, Edge1DConfig, Edge1DDetector, Pixel};

use super::pairing::best_pair;
use super::scan::ScanLines;
use super::types::LaserExtractConfig;

/// How many times as strong as the followed pair another must be to put it in question.
///
/// A stripe that has moved away is much stronger than the noise it leaves behind, so
/// nothing is lost below this, and pairs of noise, which differ by less, do not end the
/// track of a faint stripe.
const RIVAL_RATIO: f32 = 2.0;

/// Below this many standard deviations of the response a pair may be noise.
///
/// Its strength is the sum of two extremes of the response. With the default settings the
/// best pair in a window of pure noise reaches 4 in the median and 6.3 in one line of 100.
const NOISE_SIGMAS: f32 = 6.0;

/// How many times as strong another pair must be to end the track of one that stands out
/// from the noise.
///
/// Weak structure that is not noise, such as faint texture on a clean image, would
/// otherwise hold the track for ever. Real reflections are rarely this much stronger.
const OVERWHELMING_RATIO: f32 = 32.0;

/// Standard deviation of the rounding to an integer, `1 / √12` grey levels. A line of an
/// integer image is never quieter, though most of its response may be zero.
const ROUNDING_NOISE: f32 = 0.288_675;

/// The normal distribution's median and upper quartile of `|z|`. The larger estimate is
/// taken: where more than half of a line is clipped or rounded flat its median is zero.
const MEDIAN_ABS: f32 = 0.6745;
const UPPER_QUARTILE_ABS: f32 = 1.1503;

/// The comparison of a followed pair with its scan line, and its reusable buffer.
#[derive(Debug, Clone, Default)]
pub(super) struct RivalCheck {
    /// The smoothing and derivative that `swing` and `noise_gain` are for.
    kernel: Option<(u32, Derivative1D)>,
    /// Largest response to values that span a range of 1.
    swing: f32,
    /// Standard deviation of the response to noise of standard deviation 1.
    noise_gain: f32,
    magnitudes: Vec<f32>,
}

impl RivalCheck {
    /// Prepare for the kernel of `cfg`.
    pub(super) fn set_kernel(&mut self, cfg: &Edge1DConfig) {
        let kernel = Some((cfg.sigma.to_bits(), cfg.derivative));
        if self.kernel == kernel {
            return;
        }
        // The coefficients right of the centre; those left of it are their negatives.
        let half: Vec<f32> = match cfg.derivative {
            Derivative1D::SmoothThenCentral { radius } => {
                let r = radius.get();
                let k = DoGKernel1D::with_radius(cfg.sigma, r);
                let g = |i: usize| k.g().get(r + i).copied().unwrap_or(0.0);
                (1..=r + 1).map(|i| 0.5 * (g(i - 1) - g(i + 1))).collect()
            }
            _ => {
                let k = DoGKernel1D::new(cfg.sigma);
                k.dg()[k.radius() + 1..].iter().map(|c| c.abs()).collect()
            }
        };
        self.swing = half.iter().sum();
        self.noise_gain = (2.0 * half.iter().map(|c| c * c).sum::<f32>()).sqrt();
        self.kernel = kernel;
    }

    /// Whether to give up a pair of `strength` found in `window` of scan line `scan_i`,
    /// because of a pair whose centre is outside it.
    pub(super) fn gives_up<P: Pixel>(
        &mut self,
        detector: &mut Edge1DDetector,
        lines: &mut impl ScanLines<P>,
        scan_i: usize,
        window: Range<usize>,
        strength: f32,
        cfg: &LaserExtractConfig,
    ) -> bool {
        let edge_cfg = &cfg.tuning.edge_cfg;
        // No pair is stronger than two of the largest responses the values on the line can
        // give. This settles most lines without searching them.
        if let Some((lo, hi)) = lines.extremes(scan_i) {
            let (mut lo, mut hi) = (lo.to_f32(), hi.to_f32());
            if let BorderMode::Constant(c) = edge_cfg.border {
                (lo, hi) = (lo.min(c), hi.max(c));
            }
            if 2.0 * self.swing * (hi - lo) <= RIVAL_RATIO * strength {
                return false;
            }
        }

        let line = lines.segment(scan_i, 0, lines.len());
        let peaks = detector.detect_in_ref(line, edge_cfg);
        let rival = best_pair(peaks, 0, cfg, |center, strength| {
            let outside = center < window.start as f32 || center >= window.end as f32;
            outside.then_some(strength)
        })
        .map_or(0.0, |pair| pair.strength);

        rival > OVERWHELMING_RATIO * strength
            || rival > RIVAL_RATIO * strength
                && strength < NOISE_SIGMAS * self.noise::<P>(detector.response())
    }

    /// Standard deviation of the noise in the response of one scan line.
    fn noise<P: Pixel>(&mut self, response: &[f32]) -> f32 {
        // Only `f32` is readable in place as `f32`; the other pixel types are integers.
        let integer = P::as_f32_slice(&[]).is_none();
        let floor = if integer {
            ROUNDING_NOISE * self.noise_gain
        } else {
            0.0
        };

        let v = &mut self.magnitudes;
        v.clear();
        v.extend(response.iter().map(|r| r.abs()).filter(|r| r.is_finite()));
        if v.is_empty() {
            return floor;
        }
        let last = v.len() - 1;
        let (below, &mut quartile, _) =
            v.select_nth_unstable_by(last * 3 / 4, |a, b| a.total_cmp(b));
        let median = if below.len() > last / 2 {
            *below
                .select_nth_unstable_by(last / 2, |a, b| a.total_cmp(b))
                .1
        } else {
            quartile
        };
        floor
            .max(median / MEDIAN_ABS)
            .max(quartile / UPPER_QUARTILE_ABS)
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::*;

    /// The gains are those of the detector's own response, at any σ: the largest response
    /// to a unit range, reached by a step, and the root sum of squares of an impulse's.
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
                let mut check = RivalCheck::default();
                check.set_kernel(&cfg);

                let mut det = Edge1DDetector::new();
                let impulse: Vec<f32> = (0..101).map(|i| f32::from(i == 50)).collect();
                let _ = det.detect_in_ref(&impulse, &cfg);
                let r = det.response();
                let swing: f32 = r.iter().map(|v| v.max(0.0)).sum();
                let noise = r.iter().map(|v| v * v).sum::<f32>().sqrt();
                assert!((check.swing - swing).abs() < 1e-5, "{cfg:?}");
                assert!((check.noise_gain - noise).abs() < 1e-5, "{cfg:?}");
            }
        }
    }

    /// The quantiles recover the deviation of a normal sample, half of it flat or not, and
    /// integer lines have the rounding noise at least.
    #[test]
    fn the_noise_of_a_line_is_estimated() {
        let mut check = RivalCheck::default();
        check.set_kernel(&Edge1DConfig::default());
        // Normal quantiles for |z| at 1/8, 3/8, 5/8 and 7/8, scaled to a deviation of 3.
        let line = |flat: usize| {
            let z = [0.1573, 0.4888, 0.8871, 1.5341].map(|z: f32| 3.0 * z);
            let mut v: Vec<f32> = z.iter().cycle().take(400).copied().collect();
            v.extend(vec![0.0; flat]);
            v.push(f32::NAN);
            v.push(f32::INFINITY);
            v
        };
        let estimate = check.noise::<f32>(&line(0));
        assert!((2.0..4.0).contains(&estimate), "{estimate}");
        assert!(check.noise::<f32>(&line(400)) > 1.0);
        assert_eq!(check.noise::<f32>(&[0.0; 50]), 0.0);
        assert_eq!(check.noise::<f32>(&[]), 0.0);
        let floor = check.noise::<u8>(&[0.0; 50]);
        assert!((floor - ROUNDING_NOISE * check.noise_gain).abs() < 1e-7);
        assert_eq!(check.noise::<u16>(&[]), floor);
    }
}
