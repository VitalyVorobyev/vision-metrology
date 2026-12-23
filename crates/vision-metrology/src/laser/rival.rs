//! Whether the pair found on a scan line is the stripe, judged by the rest of the line.
//!
//! Some pair is always found, if only one made of noise, so a pair must stand out from the
//! noise of its line, and with both of its edges: the edge of a bright area and a peak of
//! noise make a pair as well. While a stripe is followed, a much stronger pair elsewhere puts
//! it in question too: beside a pair that may be noise it is the stripe, and beside one that
//! stands out it is a reflection.

use std::ops::Range;

use vm_primitives::{BorderMode, Derivative1D, DoGKernel1D, Edge1DConfig, Edge1DDetector, Pixel};

use super::noise::{LineNoise, ROUNDING_NOISE, is_integer};
use super::pairing::{Expected, Pair, best_pair};
use super::scan::ScanLines;
use super::types::LaserExtractConfig;

/// How many times as strong as the followed pair another must be to put it in question.
///
/// A stripe that has moved away is much stronger than the noise it leaves behind, so
/// nothing is lost below this, and pairs of noise, which differ by less, do not end the
/// track of a faint stripe.
const RIVAL_RATIO: f32 = 2.0;

/// Below this many standard deviations of the response a pair beside a stronger one may be
/// noise, whatever the noise gate lets pass.
///
/// With the default settings the best pair in a window of pure noise reaches 4 in the median
/// and 6.3 in one line of 100.
const NOISE_SIGMAS: f32 = 6.0;

/// How many times as strong another pair must be to end the track of one that stands out
/// from the noise.
///
/// Weak structure that is not noise, such as faint texture on a clean image, would
/// otherwise hold the track for ever. Real reflections are rarely this much stronger.
const OVERWHELMING_RATIO: f32 = 32.0;

/// How far above the noise gate a pair must be by its own window to pass without a search of
/// the whole line. The noise of a short window is uncertain by about a third, and clipping
/// can halve it.
const CLEAR_RATIO: f32 = 2.5;

/// `√(π/2)`: standard deviation of a normal distribution over its mean magnitude.
const DEVIATION_PER_MEAN_ABS: f32 = 1.253_314;

/// With fewer samples beside the pair than this there is no estimate of the noise.
const MIN_NOISE_SAMPLES: usize = 16;

/// The least that the weaker edge of a pair may be, over half of the gate on their sum.
///
/// Beside a brightness step one real edge is there for the taking, and noise has only the
/// other to supply. At 0.7 such pairs pass on 1.8 % of the lines, at 0.85 on 0.6 %.
const WEAKER_EDGE_SHARE: f32 = 0.85;

/// How many times as strong as the other one edge of a pair may be.
///
/// A stripe that runs into a brightness step shares an edge with it, and the pair's centre
/// is then up to 2 px off the stripe's.
const MAX_EDGE_RATIO: f32 = 1.7;

/// The comparison of a pair with its scan line, and its reusable buffer.
#[derive(Debug, Clone, Default)]
pub(super) struct LineCheck {
    /// The smoothing and derivative that `swing` and `noise_gain` are for.
    kernel: Option<(u32, Derivative1D)>,
    /// Largest response to values that span a range of 1.
    swing: f32,
    /// Standard deviation of the response to noise of standard deviation 1.
    noise_gain: f32,
    /// How far a value reaches in the response.
    reach: usize,
    noise: LineNoise,
}

impl LineCheck {
    /// Prepare for the kernel of `cfg`.
    pub(super) fn set_kernel(&mut self, cfg: &Edge1DConfig) {
        self.noise.reset();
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
        self.reach = half.len();
        self.swing = half.iter().sum();
        self.noise_gain = (2.0 * half.iter().map(|c| c * c).sum::<f32>()).sqrt();
        self.kernel = kernel;
    }

    /// Whether `pair` stands out from the noise of its scan line `line`, all of which
    /// `detector` has just searched.
    pub(super) fn stands_out<P: Pixel>(
        &mut self,
        detector: &Edge1DDetector,
        line: &[P],
        pair: &Pair,
        cfg: &LaserExtractConfig,
    ) -> bool {
        let gate = cfg.tuning.noise_gate;
        gate == 0.0 || self.passes(detector.response(), line, pair, gate)
    }

    /// Whether both edges of `pair` stand out from the noise in the `response` of `line`,
    /// above the slope of the background, and are about equally strong.
    fn passes<P: Pixel>(&mut self, response: &[f32], line: &[P], pair: &Pair, gate: f32) -> bool {
        let own = self.own(response.len(), 0, pair);
        let (slope, noise) = self.noise.measure(line, response, own, self.noise_gain);
        let (rise, fall) = (pair.rise - slope, pair.fall + slope);
        let (weaker, stronger) = (rise.min(fall), rise.max(fall));
        rise + fall >= gate * noise
            && 2.0 * weaker >= WEAKER_EDGE_SHARE * gate * noise
            && stronger <= MAX_EDGE_RATIO * weaker
    }

    /// Whether to keep following the stripe with `pair`, which `detector` has just found in
    /// the window that begins at `offset` of scan line `scan_i`.
    pub(super) fn keeps<P: Pixel>(
        &mut self,
        detector: &mut Edge1DDetector,
        lines: &mut impl ScanLines<P>,
        (scan_i, offset): (usize, usize),
        pair: &Pair,
        expected: Expected,
        cfg: &LaserExtractConfig,
    ) -> bool {
        // Most lines are settled without searching all of them.
        let gate = cfg.tuning.noise_gate;
        let by_window = self.quick_noise::<P>(detector.response(), offset, pair);
        let clear = pair.rise.max(pair.fall) <= MAX_EDGE_RATIO * pair.rise.min(pair.fall)
            && pair.strength >= CLEAR_RATIO * gate.max(NOISE_SIGMAS) * by_window;
        if (clear || gate == 0.0) && self.no_rival_possible(lines, scan_i, pair, cfg) {
            self.noise.lone = None;
            return true;
        }

        let line = lines.segment(scan_i, 0, lines.len());
        let peaks = detector.detect_in_ref(line, &cfg.tuning.edge_cfg);
        let rival = best_pair(peaks, 0, cfg, |center, strength| {
            (!expected.allows(center)).then_some(strength)
        })
        .map_or(0.0, |pair| pair.strength);
        if rival > OVERWHELMING_RATIO * pair.strength {
            return false;
        }
        let gate = if rival > RIVAL_RATIO * pair.strength {
            gate.max(NOISE_SIGMAS)
        } else {
            gate
        };
        // A lone pixel that this line continues is not noise.
        let doubt = self.noise.lone.take();
        let keep = clear || gate == 0.0 || self.passes(detector.response(), line, pair, gate);
        self.noise.lone = if keep { None } else { doubt };
        keep
    }

    /// Whether the values on the line rule out a pair more than `RIVAL_RATIO` times as
    /// strong: none is stronger than two of the largest responses they can give.
    fn no_rival_possible<P: Pixel>(
        &self,
        lines: &mut impl ScanLines<P>,
        scan_i: usize,
        pair: &Pair,
        cfg: &LaserExtractConfig,
    ) -> bool {
        let Some((lo, hi)) = lines.extremes(scan_i) else {
            return false;
        };
        let (mut lo, mut hi) = (lo.to_f32(), hi.to_f32());
        if let BorderMode::Constant(c) = cfg.tuning.edge_cfg.border {
            (lo, hi) = (lo.min(c), hi.max(c));
        }
        2.0 * self.swing * (hi - lo) <= RIVAL_RATIO * pair.strength
    }

    /// The part of a response that begins at `offset` of the line which `pair` shapes.
    fn own(&self, len: usize, offset: usize, pair: &Pair) -> Range<usize> {
        let first = (pair.left.floor() as usize).saturating_sub(offset + self.reach);
        let last = (pair.right.ceil() as usize + self.reach + 1).saturating_sub(offset);
        first.min(len)..last.clamp(first.min(len), len)
    }

    /// Standard deviation of the response to the rounding of an integer image.
    fn rounding<P: Pixel>(&self) -> f32 {
        if is_integer::<P>() {
            ROUNDING_NOISE * self.noise_gain
        } else {
            0.0
        }
    }

    /// A rough standard deviation of the noise, from the mean magnitude of the response
    /// beside `pair` in its window. Structure there makes it too large; infinite when the
    /// window has too few samples.
    fn quick_noise<P: Pixel>(&self, response: &[f32], offset: usize, pair: &Pair) -> f32 {
        let own = self.own(response.len(), offset, pair);
        let (before, after) = (&response[..own.start], &response[own.end..]);
        let n = before.len() + after.len();
        if n < MIN_NOISE_SAMPLES {
            return f32::INFINITY;
        }
        let sum = |v: &[f32]| v.iter().map(|r| r.abs()).sum::<f32>();
        let mean = (sum(before) + sum(after)) / n as f32;
        // A NaN fails the comparison with it.
        self.rounding::<P>() + DEVIATION_PER_MEAN_ABS * mean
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
                let mut check = LineCheck::default();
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

    /// The quick estimate is on the scale of the response's deviation, and unknown beside a
    /// pair that fills the window.
    #[test]
    fn the_quick_estimate_needs_samples_beside_the_pair() {
        let mut check = LineCheck::default();
        check.set_kernel(&Edge1DConfig::default());
        let pair = Pair {
            left: 200.0,
            right: 230.0,
            center: 215.0,
            strength: 1.0,
            score: 1.0,
            rise: 0.5,
            fall: 0.5,
        };
        let mut line: Vec<f32> = (0..400)
            .map(|i| if i % 2 == 0 { 3.0 } else { -3.0 })
            .collect();
        line[200..=230].fill(1e6);
        let quick = check.quick_noise::<f32>(&line[150..300], 150, &pair);
        assert!(
            (quick - 3.0 * DEVIATION_PER_MEAN_ABS).abs() < 1e-5,
            "{quick}"
        );
        let alone = check.quick_noise::<f32>(&line[195..235], 195, &pair);
        assert_eq!(alone, f32::INFINITY);
    }
}
