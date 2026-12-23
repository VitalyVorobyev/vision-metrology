//! Whether a pair of edges is a stripe, judged by its scan line.
//!
//! Some pair is always found, if only one made of noise, so each edge of a pair must stand out
//! from the noise on its own side. While a stripe is followed the pair may be fainter, because
//! only a few places come into question, unless a much stronger pair elsewhere on the line puts
//! it in doubt.

use std::ops::Range;

use vm_primitives::{
    BorderMode, Derivative1D, DoGKernel1D, Edge1DConfig, Edge1DDetector, EdgePeak, Pixel,
};

use super::coarse::coarse_center_in_range;
use super::noise::{BLOCK, Noise, SIDE, deviation};
use super::pairing::{Expected, Pair, best_pair};
use super::scan::ScanLines;
use super::types::LaserExtractConfig;

/// The share of the noise gate that an edge must reach where the stripe is expected.
const FOLLOWED_SHARE: f32 = 0.6;

/// The share of the noise gate that the two edges of a followed pair must reach in the mean
/// where a stronger pair puts it in question. Noise in the few places in question rarely does.
const SURE_SHARE: f32 = 0.75;

/// How many times `prior_weight` a pair loses per pixel when no pair is clear. An edge as faint
/// as the noise says little about its own place, and the brightness of the line says more.
const UNCLEAR_PRIOR: f32 = 8.0;

/// How many times as strong as the followed pair another must be to put it in question.
const RIVAL_RATIO: f32 = 2.0;

/// How many times as strong another pair must be to end the track in any case.
///
/// Weak structure that is not noise, such as faint texture on a clean image, would otherwise
/// hold the track for ever. Real reflections are rarely this much stronger.
const OVERWHELMING_RATIO: f32 = 32.0;

/// How bright the brighter neighbour of a pair's brightest pixel must be, over that pixel,
/// both above the background. A hot pixel has none; a stripe 2 px wide has 0.7.
const NEIGHBOUR_SHARE: f32 = 0.3;

/// What the smoothing and derivative of the edge detector make of steps and noise.
#[derive(Debug, Clone, Default)]
pub(super) struct Kernel {
    of: Option<(u32, Derivative1D)>,
    /// Largest response to values that span a range of 1.
    pub(super) swing: f32,
    /// Standard deviation of the response to noise of standard deviation 1.
    pub(super) noise_gain: f32,
    /// How far a value reaches in the response.
    pub(super) reach: usize,
}

impl Kernel {
    pub(super) fn set(&mut self, cfg: &Edge1DConfig) {
        let of = Some((cfg.sigma.to_bits(), cfg.derivative));
        if self.of == of {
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
        self.of = of;
    }

    /// The part of a response of `len` samples, beginning at `offset` of the line, that `pair`
    /// shapes.
    pub(super) fn shaped_by(&self, pair: &Pair, offset: usize, len: usize) -> Range<usize> {
        let first = (pair.left.floor() as usize).saturating_sub(offset + self.reach);
        let last = (pair.right.ceil() as usize + self.reach + 1).saturating_sub(offset);
        first.min(len)..last.clamp(first.min(len), len)
    }
}

/// The noise gate for the lines of one extraction, and its reusable buffers.
#[derive(Debug, Clone, Default)]
pub(super) struct Gate {
    kernel: Kernel,
    noise: Noise,
    peaks: Vec<EdgePeak>,
}

impl Gate {
    /// Prepare for the scan lines of `range`.
    pub(super) fn prepare<P: Pixel>(
        &mut self,
        detector: &mut Edge1DDetector,
        lines: &mut impl ScanLines<P>,
        range: Range<usize>,
        cfg: &LaserExtractConfig,
    ) {
        self.kernel.set(&cfg.tuning.edge_cfg);
        if cfg.tuning.noise_gate > 0.0 {
            self.noise
                .prepare(detector, lines, range, &self.kernel, cfg);
        }
    }

    /// The best stripe anywhere on `line`, scored by the distance from `spot`.
    pub(super) fn find<P: Pixel>(
        &mut self,
        detector: &mut Edge1DDetector,
        line: &[P],
        spot: f32,
        cfg: &LaserExtractConfig,
    ) -> Option<Pair> {
        self.search(detector, line, cfg);
        let anywhere = Expected {
            lo: spot,
            hi: spot,
            reach: f32::INFINITY,
        };
        best_pair(
            &self.peaks,
            0,
            cfg,
            anywhere.score(cfg.tuning.prior_weight),
            |p| self.stands_out(detector.response(), line, 0, p, Need::Whole, cfg),
        )
    }

    /// The best stripe where one is `expected` on scan line `scan_i`, searched for in `window`.
    pub(super) fn follow<P: Pixel>(
        &mut self,
        detector: &mut Edge1DDetector,
        lines: &mut impl ScanLines<P>,
        scan_i: usize,
        window: Range<usize>,
        expected: Expected,
        cfg: &LaserExtractConfig,
    ) -> Option<Pair> {
        let extremes = lines.extremes(scan_i)?;
        let score = expected.score(cfg.tuning.prior_weight);
        // The window shows enough of the noise to judge most stripes.
        let segment = lines.segment(scan_i, window.start, window.end);
        let peaks = detector.detect_in_ref(segment, &cfg.tuning.edge_cfg);
        let pair = best_pair(peaks, window.start, cfg, &score, |_| true)?;
        let clear = self.is_clear(detector.response(), segment, window.start, &pair, cfg);
        let (found, sure) = if clear {
            (pair, true)
        } else {
            let start = window.start.saturating_sub(SIDE);
            let end = window.end.saturating_add(SIDE).min(lines.len());
            let segment = lines.segment(scan_i, start, end);
            self.search(detector, segment, cfg);
            let judge =
                |p: &Pair, need| self.stands_out(detector.response(), segment, start, p, need, cfg);
            let (lo, hi) = (window.start - start, window.end - start);
            let spot = coarse_center_in_range(segment, &cfg.tuning.coarse, lo, hi)? + start as f32;
            let bright = Expected {
                lo: spot,
                hi: spot,
                reach: f32::INFINITY,
            }
            .score(UNCLEAR_PRIOR * cfg.tuning.prior_weight);
            let near = |p: &Pair| expected.allows(p.center).then(|| bright(p)).flatten();
            let found = best_pair(&self.peaks, start, cfg, near, |p| judge(p, Need::Followed))?;
            let sure = judge(&found, Need::Sure);
            (found, sure)
        };

        // A much stronger pair elsewhere on the line is the stripe, unless this one is sure.
        let ratio = if sure {
            OVERWHELMING_RATIO
        } else {
            RIVAL_RATIO
        };
        let least = ratio * found.strength;
        if self.strongest_possible(extremes, cfg) <= least {
            return Some(found);
        }
        let line = lines.segment(scan_i, 0, lines.len());
        self.search(detector, line, cfg);
        let elsewhere =
            |p: &Pair| (p.strength > least && !expected.allows(p.center)).then_some(p.strength);
        let rival = best_pair(&self.peaks, 0, cfg, elsewhere, |p| {
            self.stands_out(detector.response(), line, 0, p, Need::Whole, cfg)
        });
        rival.is_none().then_some(found)
    }

    /// Detect the edges of `samples`. They are copied, to be read beside the response.
    fn search<P: Pixel>(
        &mut self,
        detector: &mut Edge1DDetector,
        samples: &[P],
        cfg: &LaserExtractConfig,
    ) {
        let peaks = detector.detect_in_ref(samples, &cfg.tuning.edge_cfg);
        self.peaks.clear();
        self.peaks.extend_from_slice(peaks);
    }

    /// Whether both edges of `pair` stand out from the noise in the `response` of `samples`,
    /// which begin at `offset` of the line, and it is more than one hot pixel.
    fn stands_out<P: Pixel>(
        &self,
        response: &[f32],
        samples: &[P],
        offset: usize,
        pair: &Pair,
        need: Need,
        cfg: &LaserExtractConfig,
    ) -> bool {
        let gate = cfg.tuning.noise_gate;
        if gate == 0.0 {
            return true;
        }
        // Most pairs are noise, and fail the first or the second question.
        let (rise, fall) = (pair.rise / gate, pair.fall / gate);
        if rise.min(fall) < FOLLOWED_SHARE * self.noise.floor || is_one_pixel(samples, offset, pair)
        {
            return false;
        }
        let own = self.kernel.shaped_by(pair, offset, response.len());
        let left = response[..own.start].rchunks(BLOCK);
        let right = response[own.end..].chunks(BLOCK);
        let before = self.noise.beside(left.clone(), right.clone());
        let after = self.noise.beside(right, left);
        match need {
            // Near the border of a noisy area one side shows less noise than the pair has, so
            // both edges are held against the noisier side.
            Need::Whole => rise.min(fall) >= before.max(after),
            Need::Followed => rise >= FOLLOWED_SHARE * before && fall >= FOLLOWED_SHARE * after,
            Need::Sure => rise * after + fall * before >= 2.0 * SURE_SHARE * before * after,
        }
    }

    /// Whether both edges of `pair` pass the whole gate by the few samples beside it in its
    /// own window, which begins at `offset`.
    fn is_clear<P: Pixel>(
        &self,
        response: &[f32],
        window: &[P],
        offset: usize,
        pair: &Pair,
        cfg: &LaserExtractConfig,
    ) -> bool {
        let gate = cfg.tuning.noise_gate;
        if gate == 0.0 {
            return true;
        }
        let own = self.kernel.shaped_by(pair, offset, response.len());
        let clear = |edge: f32, beside: &[f32]| {
            deviation(beside).is_some_and(|noise| edge >= gate * noise.max(self.noise.floor))
        };
        clear(pair.rise, &response[..own.start])
            && clear(pair.fall, &response[own.end..])
            && !is_one_pixel(window, offset, pair)
    }

    /// The strength that no pair on a line with these `extremes` exceeds: that of two of the
    /// largest responses they can give. Infinite where one of them is not a number.
    fn strongest_possible<P: Pixel>(&self, extremes: (P, P), cfg: &LaserExtractConfig) -> f32 {
        let (mut lo, mut hi) = (extremes.0.to_f32(), extremes.1.to_f32());
        if let BorderMode::Constant(c) = cfg.tuning.edge_cfg.border {
            (lo, hi) = (lo.min(c), hi.max(c));
        }
        let strongest = 2.0 * self.kernel.swing * (hi - lo);
        if strongest.is_nan() {
            f32::INFINITY
        } else {
            strongest
        }
    }
}

/// How much of the noise gate a pair must reach.
#[derive(Debug, Clone, Copy)]
enum Need {
    /// All of it with each edge: nothing else speaks for the pair.
    Whole,
    /// [`FOLLOWED_SHARE`] with each edge: the pair is where a stripe is expected.
    Followed,
    /// [`SURE_SHARE`] in the mean of a followed pair's edges, although there is a stronger
    /// pair elsewhere.
    Sure,
}

/// Whether `pair`, on a line of which `samples` begin at `offset`, is one bright pixel.
fn is_one_pixel<P: Pixel>(samples: &[P], offset: usize, pair: &Pair) -> bool {
    let last = samples.len() - 1;
    let at = |i: usize| samples[i.min(last)].to_f32();
    let (left, right) = (
        pair.left.max(0.0) as usize - offset,
        pair.right.ceil() as usize - offset,
    );
    let peak = (left..=right.min(last)).fold(left, |m, i| if at(i) > at(m) { i } else { m });
    let background = 0.5 * (at(left.saturating_sub(2)) + at(right + 2));
    let neighbour = at(peak.saturating_sub(1)).max(at(peak + 1));
    neighbour - background < NEIGHBOUR_SHARE * (at(peak) - background)
}
