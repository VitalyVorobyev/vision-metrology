//! Bright-on-dark edge-pair selection, with a penalty for distance from the
//! predicted centre.

use vm_primitives::{Edge1DDetector, EdgePeak, EdgePolarity, Pixel};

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
    /// Strengths of the two edges.
    pub rise: f32,
    pub fall: f32,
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

/// Detect the edges of `segment`, which begins at `offset` on its scan line, and pick the
/// best stripe where one is expected.
pub(super) fn detect_pair<P: Pixel>(
    detector: &mut Edge1DDetector,
    segment: &[P],
    offset: usize,
    expected: Expected,
    cfg: &LaserExtractConfig,
) -> Option<Pair> {
    let peaks = detector.detect_in_ref(segment, &cfg.tuning.edge_cfg);
    let k = cfg.tuning.prior_weight;
    best_pair(peaks, offset, cfg, |center, strength| {
        expected
            .allows(center)
            .then(|| strength / (1.0 + k * expected.distance(center)))
    })
    .filter(|pair| pair.score >= cfg.min_score && pair.score.is_finite())
}

/// The bright pair of accepted width with the highest `score(center, strength)`; a pair
/// scored `None` does not count.
pub(super) fn best_pair(
    peaks: &[EdgePeak],
    offset: usize,
    cfg: &LaserExtractConfig,
    score: impl Fn(f32, f32) -> Option<f32>,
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

            let center = 0.5 * (left + right);
            let strength = 2.0 * l.strength.min(r.strength);
            let Some(score) = score(center, strength) else {
                continue;
            };
            if best.as_ref().is_none_or(|b| score > b.score) {
                best = Some(Pair {
                    left,
                    right,
                    center,
                    strength,
                    score,
                    rise: l.strength,
                    fall: r.strength,
                });
            }
        }
    }

    best
}
