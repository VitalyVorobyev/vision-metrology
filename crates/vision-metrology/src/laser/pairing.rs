//! Bright-on-dark edge pairs: which one is the best, and where one is expected.

use vm_primitives::{EdgePeak, EdgePolarity};

use super::types::{LaserExtractConfig, LaserStripe};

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
    /// At `center`, and any distance from it.
    pub(super) fn at(center: f32) -> Self {
        Self {
            lo: center,
            hi: center,
            reach: f32::INFINITY,
        }
    }

    /// Distance of `center` from the expected ones, in pixels.
    fn distance(&self, center: f32) -> f32 {
        (self.lo - center).max(center - self.hi).max(0.0)
    }

    pub(super) fn allows(&self, center: f32) -> bool {
        self.distance(center) <= self.reach
    }

    /// The score of a pair that is near enough: its strength, less by `weight` per pixel for
    /// lying further away.
    pub(super) fn score(self, weight: f32) -> impl Fn(&Pair) -> Option<f32> {
        move |p| {
            self.allows(p.center)
                .then(|| p.strength / (1.0 + weight * self.distance(p.center)))
        }
    }
}

/// A rising and a falling edge, in scan-line coordinates.
#[derive(Debug, Clone, Copy)]
pub(super) struct Pair {
    pub left: f32,
    pub right: f32,
    pub center: f32,
    /// Twice the strength of the weaker edge.
    pub strength: f32,
    pub score: f32,
}

impl Pair {
    /// Whether the two pairs share no part of the line.
    pub(super) fn is_apart(&self, other: &Self) -> bool {
        self.right < other.left || self.left > other.right
    }

    pub(super) fn stripe(&self) -> LaserStripe {
        LaserStripe {
            center: self.center,
            width: self.right - self.left,
            score: self.score,
            left: self.left,
            right: self.right,
        }
    }
}

/// The pairs of accepted width that begin with each rising edge, the narrowest first. `peaks`
/// are positions from `offset` on.
fn pairs<'a>(
    peaks: &'a [EdgePeak],
    offset: usize,
    cfg: &'a LaserExtractConfig,
) -> impl Iterator<Item = Pair> + 'a {
    let offset = offset as f32;
    let rising = |(_, p): &(usize, &EdgePeak)| p.polarity == EdgePolarity::Rising;
    peaks
        .iter()
        .enumerate()
        .filter(rising)
        .flat_map(move |(i, l)| {
            // Peaks of opposite polarity come in scan order, so the falling edges right of `l`
            // follow it, each further than the one before.
            peaks[i + 1..]
                .iter()
                .filter(|r| r.polarity == EdgePolarity::Falling)
                .map(move |r| Pair {
                    left: l.x + offset,
                    right: r.x + offset,
                    center: 0.5 * ((l.x + offset) + (r.x + offset)),
                    strength: 2.0 * l.strength.min(r.strength),
                    score: 0.0,
                })
                .take_while(|p| p.right - p.left <= cfg.max_width)
                .filter(|p| p.right > p.left && p.right - p.left >= cfg.min_width)
        })
}

/// The pair with the highest `score` among those of accepted score that `is_stripe`. A pair
/// scored `None` does not count.
pub(super) fn best_pair(
    peaks: &[EdgePeak],
    offset: usize,
    cfg: &LaserExtractConfig,
    score: impl Fn(&Pair) -> Option<f32>,
    is_stripe: impl Fn(&Pair) -> bool,
) -> Option<Pair> {
    let mut best: Option<Pair> = None;
    for mut pair in pairs(peaks, offset, cfg) {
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
    best
}

/// How many pairs that `counts`, side by side, there are; stops at `most`.
pub(super) fn count_pairs(
    peaks: &[EdgePeak],
    offset: usize,
    cfg: &LaserExtractConfig,
    counts: impl Fn(&Pair) -> bool,
    most: usize,
) -> usize {
    let mut free = f32::NEG_INFINITY;
    pairs(peaks, offset, cfg)
        .filter(|p| {
            let beside = counts(p) && p.left > free;
            if beside {
                free = p.right;
            }
            beside
        })
        .take(most)
        .count()
}
