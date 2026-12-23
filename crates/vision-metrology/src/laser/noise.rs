//! The noise beside a pair of edges, as the edge detector's response shows it.
//!
//! It is estimated from the line itself, on each side of the pair, next to it. Two things
//! cannot be seen there and come from the scanned lines together, in whatever order they
//! are: the noise of a background clipped to one value, and that of very short lines.

use std::ops::Range;

use vm_primitives::{Edge1DDetector, Pixel};

use super::gate::Kernel;
use super::pairing::best_pair;
use super::scan::ScanLines;
use super::types::LaserExtractConfig;

/// What an integer image may hide, in standard deviations: the rounding, `1 / √12` grey levels,
/// and as much noise again, of which only a pixel here and there shows.
const ROUNDING_NOISE: f32 = 0.4;

/// `√(π/2)`: standard deviation of a normal distribution over its mean magnitude.
const DEVIATION_PER_MEAN_ABS: f32 = 1.253_314;

/// Samples per block, and blocks per side. The median over the blocks passes over an edge or
/// a hot pixel beside the pair.
pub(super) const BLOCK: usize = 16;
const BLOCKS: usize = 4;

/// How many samples of a response beside a pair show its noise.
pub(super) const SIDE: usize = BLOCK * BLOCKS;

/// Lines shorter than this may have less than a block beside a pair.
const SHORT_LINE: usize = 64;

/// How many scan lines, evenly spread, the common estimates are taken from.
const SAMPLED_LINES: usize = 16;

/// The least share of pixels in flat surroundings that makes a background clipped, and of
/// lit ones among them that hides noise: with fewer, two side by side are rare enough.
const FLAT_SHARE: f32 = 0.005;
const LIT_SHARE: f32 = 0.003;
const MIN_LIT: u32 = 8;

/// Standard deviations of the response, as far as they are the same for all the scan lines.
#[derive(Debug, Clone, Default)]
pub(super) struct Noise {
    /// What no line shows by itself: the rounding of integers, or the noise that clipping to
    /// black or white hides.
    pub(super) floor: f32,
    /// The noise of short lines, all taken together; 0 when they are long enough.
    short: f32,
    samples: Vec<f32>,
}

impl Noise {
    /// Look at the lines of `range` for what a single one does not show.
    pub(super) fn prepare<P: Pixel>(
        &mut self,
        detector: &mut Edge1DDetector,
        lines: &mut impl ScanLines<P>,
        range: Range<usize>,
        kernel: &Kernel,
        cfg: &LaserExtractConfig,
    ) {
        let step = range.len().div_ceil(SAMPLED_LINES).max(1);
        let sampled = range.step_by(step);
        // Only `f32` is readable in place as `f32`; the other pixel types are integers.
        let integer = P::as_f32_slice(&[]).is_none();
        let rounding = if integer { ROUNDING_NOISE } else { 0.0 };
        self.floor = kernel.noise_gain * rounding.max(self.clipped(lines, sampled.clone()));

        self.samples.clear();
        if lines.len() < SHORT_LINE {
            for scan_i in sampled {
                let line = lines.segment(scan_i, 0, lines.len());
                let peaks = detector.detect_in_ref(line, &cfg.tuning.edge_cfg);
                let pair = best_pair(peaks, 0, cfg, |p| Some(p.strength), |_| true);
                let own = pair.map_or(0..0, |p| kernel.shaped_by(&p, 0, line.len()));
                let r = detector.response();
                let beside = r[..own.start].iter().chain(&r[own.end..]);
                self.samples.extend(beside.filter(|r| r.is_finite()));
            }
        }
        self.short = deviation(&self.samples).unwrap_or(0.0);
    }

    /// Standard deviation of the noise of a background that is mostly clipped to one value;
    /// 0 where there is none.
    ///
    /// Such a line is flat at its lowest or highest value but for a few lit pixels. How many
    /// there are, and how many exceed their median height, are two quantiles of a normal
    /// distribution, and they give its deviation. Only a pixel between four equal ones counts,
    /// so a stripe does not.
    fn clipped<P: Pixel>(
        &mut self,
        lines: &mut impl ScanLines<P>,
        sampled: impl Iterator<Item = usize> + Clone,
    ) -> f32 {
        // On black, then on white.
        let (mut pixels, mut flat, mut lit) = (0, [0u32; 2], [0u32; 2]);
        for scan_i in sampled.clone() {
            let Some((lo, hi)) = lines.extremes(scan_i) else {
                continue;
            };
            let line = lines.segment(scan_i, 0, lines.len());
            pixels += line.len();
            for w in line.windows(5) {
                // `&` and not `&&`: this vectorises.
                let around = (w[0] == w[1]) & (w[1] == w[3]) & (w[3] == w[4]);
                let on = [around & (w[1] == lo), around & (w[1] == hi)];
                flat[0] += u32::from(on[0]);
                flat[1] += u32::from(on[1]);
                lit[0] += u32::from(on[0] & (w[2] > lo));
                lit[1] += u32::from(on[1] & (w[2] < hi));
            }
        }

        let mut deviation = 0.0f32;
        for (i, sign) in [1.0, -1.0].into_iter().enumerate() {
            let flat = flat[i] as f32;
            let share = lit[i] as f32 / flat;
            if flat < FLAT_SHARE * pixels as f32 || lit[i] < MIN_LIT || share < LIT_SHARE {
                continue;
            }
            self.samples.clear();
            for scan_i in sampled.clone() {
                let Some((lo, hi)) = lines.extremes(scan_i) else {
                    continue;
                };
                let base = if i == 0 { lo } else { hi };
                let windows = lines.segment(scan_i, 0, lines.len()).windows(5);
                // The rarer condition first.
                let lit = windows.filter(|w| {
                    w[2] != base && [w[0], w[1], w[3], w[4]].iter().all(|&v| v == base)
                });
                let heights = lit.map(|w| sign * (w[2].to_f32() - base.to_f32()));
                self.samples.extend(heights.filter(|&h| h > 0.0));
            }
            let mid = self.samples.len() / 2;
            let median = *self.samples.select_nth_unstable_by(mid, f32::total_cmp).1;
            let above = self.samples.iter().filter(|&&h| h > median).count() as f32 / flat;
            // Lit pixels of one height are rounded up, or saturated: they show no quantile.
            if above == 0.0 {
                continue;
            }
            deviation = deviation.max(median / (upper_quantile(above) - upper_quantile(share)));
        }
        deviation
    }

    /// The noise on one side of a pair, whose response comes in blocks of [`BLOCK`] samples
    /// counted from the pair outwards. A `side` without a whole block is no quieter than the
    /// `other` one is next to the pair.
    pub(super) fn beside<'a>(
        &self,
        mut side: impl Iterator<Item = &'a [f32]> + Clone,
        mut other: impl Iterator<Item = &'a [f32]>,
    ) -> f32 {
        let mut v = [0.0; BLOCKS];
        let mut n = 0;
        for noise in side.clone().take(BLOCKS).filter_map(deviation) {
            v[n] = noise;
            n += 1;
        }
        v[..n].sort_unstable_by(f32::total_cmp);
        let median = 0.5 * (v[n.saturating_sub(1) / 2] + v[n / 2 % BLOCKS]);
        let short = side.next().is_none_or(|b| b.len() < BLOCK);
        let opposite = other.next().filter(|_| short).and_then(deviation);
        let known = self.floor.max(self.short);
        median.max(opposite.unwrap_or(0.0)).max(known)
    }
}

/// Standard deviation of a normal response, from half a block or more of finite samples.
pub(super) fn deviation(response: &[f32]) -> Option<f32> {
    let mean = response.iter().map(|r| r.abs()).sum::<f32>() / response.len() as f32;
    (response.len() >= BLOCK / 2 && mean.is_finite()).then_some(DEVIATION_PER_MEAN_ABS * mean)
}

/// `z` with `P(Z > z) = p` for a standard normal `Z`, to 0.17 for `p` from 1e-4 to 0.9999
/// (Tukey's lambda distribution).
fn upper_quantile(p: f32) -> f32 {
    4.91 * ((1.0 - p).powf(0.14) - p.powf(0.14))
}
