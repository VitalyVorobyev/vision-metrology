//! Bright-on-dark edge pairs: which one is the best, and where one is expected.

use vm_primitives::{EdgePeak, EdgePolarity};

use super::types::{LaserExtractConfig, LaserSample};

/// Where a stripe is expected on a scan line, and how far from there it may be.
#[derive(Debug, Clone, Copy)]
pub(super) struct Expected {
    /// The expected centres, from `lo` to `hi`, on the scan line.
    pub lo: f32,
    pub hi: f32,
    /// Largest distance of a pair's centre from them; infinite in a fresh search.
    pub reach: f32,
}

impl Expected {
    /// Distance of `center` from the expected ones, in pixels.
    fn distance(&self, center: f32) -> f32 {
        (self.lo - center).max(center - self.hi).max(0.0)
    }

    pub(super) fn allows(&self, center: f32) -> bool {
        self.distance(center) <= self.reach
    }

    /// The score of a pair that is near enough: its strength, less for lying further away.
    pub(super) fn score(self, cfg: &LaserExtractConfig) -> impl Fn(&Pair) -> Option<f32> {
        let k = cfg.tuning.prior_weight;
        move |p| {
            self.allows(p.center)
                .then(|| p.strength / (1.0 + k * self.distance(p.center)))
        }
    }
}

/// A rising and a falling edge, in scan-line coordinates.
#[derive(Debug, Clone, Copy)]
pub(super) struct Pair {
    pub left: f32,
    pub right: f32,
    pub center: f32,
    /// Strengths of the two edges.
    pub rise: f32,
    pub fall: f32,
    /// Twice the strength of the weaker edge.
    pub strength: f32,
    pub score: f32,
}

impl Pair {
    pub(super) fn sample(&self, scan_i: usize) -> LaserSample {
        LaserSample {
            scan_i,
            center: self.center,
            width: self.right - self.left,
            score: self.score,
            left: self.left,
            right: self.right,
            valid: true,
        }
    }
}

/// The pair with the highest `score` among those of accepted width and score that
/// `is_stripe`. A pair scored `None` does not count. `peaks` are positions from `offset` on.
pub(super) fn best_pair(
    peaks: &[EdgePeak],
    offset: usize,
    cfg: &LaserExtractConfig,
    score: impl Fn(&Pair) -> Option<f32>,
    is_stripe: impl Fn(&Pair) -> bool,
) -> Option<Pair> {
    let offset = offset as f32;
    let mut best: Option<Pair> = None;

    for (i, l) in peaks.iter().enumerate() {
        if l.polarity != EdgePolarity::Rising {
            continue;
        }
        // Peaks of opposite polarity come in scan order, so the falling edges right of `l`
        // follow it, each further than the one before.
        for r in peaks[i + 1..]
            .iter()
            .filter(|p| p.polarity == EdgePolarity::Falling)
        {
            let (left, right) = (l.x + offset, r.x + offset);
            let width = right - left;
            if width > cfg.max_width {
                break;
            }
            if right <= left || width < cfg.min_width {
                continue;
            }

            let mut pair = Pair {
                left,
                right,
                center: 0.5 * (left + right),
                rise: l.strength,
                fall: r.strength,
                strength: 2.0 * l.strength.min(r.strength),
                score: 0.0,
            };
            let Some(score) = score(&pair) else { continue };
            pair.score = score;
            // `is_stripe` is the expensive question, so it comes last.
            if score >= cfg.min_score
                && score.is_finite()
                && best.as_ref().is_none_or(|b| score > b.score)
                && is_stripe(&pair)
            {
                best = Some(pair);
            }
        }
    }

    best
}
