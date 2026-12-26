//! Whether a pair of edges is a stripe, judged by the other pairs on its scan line.
//!
//! Some pair is always found, if only one made of noise. Noise makes many of nearly the same
//! strength; a stripe has few rivals, its reflections. So a pair counts unless too many others
//! come near its strength. Nothing here measures the noise, and a line with fewer pairs than
//! that lets its best one pass.
//!
//! `min_lead` asks this of every stripe. At 0 it is asked only of a followed pair that a much
//! stronger one elsewhere puts in doubt.

use std::ops::Range;

use vm_primitives::{BorderMode, Edge1DDetector, EdgePeak, Pixel};

use super::coarse::{coarse_center_in_range, roi_bounds};
use super::pairing::{Expected, Pair, best_pair, count_pairs};
use super::scan::ScanLines;
use super::types::{CoarseMethod, LaserExtractConfig};

/// How far from a pair its near rivals are, in pixels. A pair needs its lead over them and over
/// the whole line: noise beside a bright area is stronger than elsewhere.
const NEAR: f32 = 32.0;

/// The share of the lead that is enough where the stripe is expected.
const FOLLOWED_SHARE: f32 = 0.6;

/// How many times the lead over its near rivals makes [`FOLLOWED_SHARE`] enough on the whole
/// line, so that noise far away does not hide a stripe.
const ALONE: f32 = 2.0;

/// A pair is about the strongest possible if the values on its line are apart by less than this
/// many times its strength.
const STRONGEST: f32 = 2.4;

/// How many times as strong as the followed pair another must be to put it in question. It then
/// needs [`DOUBTED_LEAD`], or the noise that a stripe leaves behind would hold the track.
const RIVAL_RATIO: f32 = 2.0;
const DOUBTED_LEAD: f32 = 3.0;

/// How many times as strong another pair must be to end the track in any case. Weak structure
/// on a clean image would otherwise hold it for ever. Real reflections are rarely this much
/// stronger.
const OVERWHELMING_RATIO: f32 = 32.0;

/// How many times `prior_weight` a pair loses per pixel when no pair is clear. An edge as faint
/// as the noise says little about its own place, and the brightness of the line says more.
const UNCLEAR_PRIOR: f32 = 8.0;

/// How many rivals side by side make a pair one of many, on `len` pixels: more than the
/// reflections to be expected there.
fn many(len: usize) -> usize {
    1 + (len / 32).min(1 + len / 64)
}

/// The edges found on a line of `len` samples, or on the part of it from `offset` on.
struct Found<'a> {
    peaks: &'a [EdgePeak],
    offset: usize,
    len: usize,
    cfg: &'a LaserExtractConfig,
}

impl<'a> Found<'a> {
    fn new(peaks: &'a [EdgePeak], offset: usize, len: usize, cfg: &'a LaserExtractConfig) -> Self {
        Self {
            peaks,
            offset,
            len,
            cfg,
        }
    }

    /// Whether `pair` is less than `lead` times as strong as many others within `reach`.
    fn is_one_of_many(&self, pair: &Pair, reach: f32, lead: f32) -> bool {
        if lead == 0.0 {
            return false;
        }
        let (lo, hi) = (pair.center - reach, pair.center + reach);
        let near = lo.max(0.0)..hi.min(self.len as f32);
        let many = many((near.end - near.start).round() as usize);
        let rival = |p: &Pair| {
            lead * p.strength > pair.strength && near.contains(&p.center) && p.is_apart(pair)
        };
        count_pairs(self.peaks, self.offset, self.cfg, rival, many) == many
    }

    /// Whether a pair near `pair`, of those `allowed`, is stronger. If that one was refused,
    /// `pair` is its reflection, and a gap is better than a wrong centre.
    fn has_stronger_near(&self, pair: &Pair, allowed: &Expected) -> bool {
        let stronger = |p: &Pair| {
            p.strength > pair.strength
                && (p.center - pair.center).abs() <= NEAR
                && p.is_apart(pair)
                && allowed.allows(p.center)
        };
        count_pairs(self.peaks, self.offset, self.cfg, stronger, 1) > 0
    }

    fn leads(&self, pair: &Pair, reach: f32, lead: f32) -> bool {
        !self.is_one_of_many(pair, reach, lead)
    }

    /// Whether `pair` leads near rivals that are enough to tell.
    fn is_clear(&self, pair: &Pair, lead: f32) -> bool {
        self.leads(pair, NEAR, lead) && self.is_one_of_many(pair, NEAR, f32::INFINITY)
    }
}

/// Where a stripe may be on a scan line of which `segment`, from `offset` on, is searched:
/// near its brightest spot, or with most methods anywhere. `None` for an empty segment.
fn allowed<P: Pixel>(segment: &[P], offset: usize, coarse: &CoarseMethod) -> Option<Expected> {
    let CoarseMethod::NearBrightest { search_half_width } = *coarse else {
        return Some(Expected::at(0.0));
    };
    let spot = coarse_center_in_range(segment, coarse, 0, segment.len())?;
    Some(Expected {
        reach: search_half_width as f32,
        ..Expected::at(spot + offset as f32)
    })
}

/// The part of a line of `len` samples that holds the edges of every pair `allowed`, and what
/// their detection reads.
fn part(allowed: &Expected, cfg: &LaserExtractConfig, len: usize) -> Range<usize> {
    let half = allowed.reach + cfg.max_width + 5.0 * cfg.tuning.edge_cfg.sigma;
    let (lo, hi) = roi_bounds(allowed.lo, half.ceil() as usize, len);
    lo..hi
}

/// The strongest stripe on `line`, where one is allowed.
pub(super) fn find<P: Pixel>(
    detector: &mut Edge1DDetector,
    line: &[P],
    cfg: &LaserExtractConfig,
) -> Option<Pair> {
    let (all, lead) = (f32::INFINITY, cfg.tuning.min_lead);
    let allowed = allowed(line, 0, &cfg.tuning.coarse)?;
    // A lead is over the pairs of the whole line.
    let part = if lead == 0.0 {
        part(&allowed, cfg, line.len())
    } else {
        0..line.len()
    };
    let offset = part.start;
    let peaks = detector.detect_validated(&line[part], &cfg.tuning.edge_cfg);
    let found = Found::new(peaks, offset, line.len(), cfg);
    let mut weaker_than = f32::INFINITY;
    loop {
        let strength =
            |p: &Pair| (p.strength < weaker_than && allowed.allows(p.center)).then_some(p.strength);
        let pair = best_pair(peaks, offset, cfg, strength, |_| true)?;
        // Of a pair with many rivals, the weaker ones have them too.
        if !found.leads(&pair, all, FOLLOWED_SHARE * lead) {
            return None;
        }
        let stands_out = found.leads(&pair, all, lead) && found.leads(&pair, NEAR, lead)
            || found.is_clear(&pair, ALONE * lead);
        if stands_out && !found.has_stronger_near(&pair, &allowed) {
            return Some(pair);
        }
        weaker_than = pair.strength;
    }
}

/// The best stripe where one is `expected` on scan line `scan_i`, searched for in `window`.
pub(super) fn follow<P: Pixel>(
    detector: &mut Edge1DDetector,
    lines: &mut impl ScanLines<P>,
    scan_i: usize,
    window: Range<usize>,
    expected: Expected,
    cfg: &LaserExtractConfig,
) -> Option<Pair> {
    let (offset, len) = (window.start, lines.len());
    let lead = cfg.tuning.min_lead;
    let span = value_range(lines.extremes(scan_i)?, &cfg.tuning.edge_cfg.border);
    let segment = lines.segment(scan_i, window.start, window.end);
    let allowed = allowed(segment, offset, &cfg.tuning.coarse)?;
    let peaks = detector.detect_validated(segment, &cfg.tuning.edge_cfg);
    let score = expected.score(cfg.tuning.prior_weight);
    let near = |p: &Pair| allowed.allows(p.center).then(|| score(p)).flatten();
    let mut pair = best_pair(peaks, offset, cfg, near, |_| true)?;
    // The window is enough for most lines.
    let found = Found::new(peaks, offset, len, cfg);
    let clear = STRONGEST * pair.strength >= span || found.is_clear(&pair, lead.max(DOUBTED_LEAD));
    if clear && OVERWHELMING_RATIO * pair.strength >= 2.0 * span {
        return Some(pair);
    }

    let spot = coarse_center_in_range(segment, &cfg.tuning.coarse, 0, segment.len())?;
    let line = lines.segment(scan_i, 0, len);
    let peaks = detector.detect_validated(line, &cfg.tuning.edge_cfg);
    let elsewhere = |p: &Pair| (!expected.allows(p.center)).then_some(p.strength);
    let rival = best_pair(peaks, 0, cfg, elsewhere, |_| true).map_or(0.0, |p| p.strength);
    if !clear {
        let spot = Expected::at(spot + offset as f32);
        let bright = spot.score(UNCLEAR_PRIOR * cfg.tuning.prior_weight);
        let near = |p: &Pair| {
            let there = expected.allows(p.center) && allowed.allows(p.center);
            there.then(|| bright(p)).flatten()
        };
        let found = Found::new(peaks, 0, len, cfg);
        pair = best_pair(peaks, 0, cfg, near, |p| {
            let doubted = rival > RIVAL_RATIO * p.strength;
            let some = FOLLOWED_SHARE * lead;
            let needed = if doubted {
                lead.max(DOUBTED_LEAD)
            } else {
                some
            };
            found.leads(p, NEAR, some) && found.leads(p, f32::INFINITY, needed)
        })?;
    }
    (rival <= OVERWHELMING_RATIO * pair.strength).then_some(pair)
}

/// How far apart the values on a line with these `extremes` are, its border included. No edge
/// is stronger. NaN where one of them is.
fn value_range<P: Pixel>(extremes: (P, P), border: &BorderMode<f32>) -> f32 {
    let (mut lo, mut hi) = (extremes.0.to_f32(), extremes.1.to_f32());
    if let BorderMode::Constant(c) = *border {
        (lo, hi) = (lo.min(c), hi.max(c));
    }
    hi - lo
}
