//! Bright-on-dark edge-pair selection, with a penalty for distance from the
//! predicted centre, and the test of a followed pair against the rest of its line.

use std::ops::Range;

use vm_primitives::{BorderMode, Edge1DDetector, EdgePeak, EdgePolarity, Pixel};

use super::scan::ScanLines;
use super::types::{LaserExtractConfig, LaserSample};

/// How many times as strong a pair elsewhere on the line must be to end the track of the
/// followed one.
///
/// A pair made of noise is far weaker than a stripe, and a reflection is rarely this much
/// stronger than one.
const RIVAL_RATIO: f32 = 8.0;

/// The part of a scan line that is searched, and what is expected in it.
pub(super) struct Window {
    /// Position of the window's first sample on the scan line.
    pub offset: usize,
    /// Expected centre, on the scan line.
    pub predicted: f32,
    /// Whether the stripe is being followed, which limits its jump.
    pub tracking: bool,
}

/// A rising and a falling edge, in scan-line coordinates.
struct Pair {
    left: f32,
    right: f32,
    center: f32,
    /// Sum of the two edge strengths.
    strength: f32,
    score: f32,
}

/// Detect edge peaks in `segment` and pick the best stripe pair, with its strength: the
/// score before the distance penalty.
pub(super) fn detect_pair<P: Pixel>(
    detector: &mut Edge1DDetector,
    segment: &[P],
    window: Window,
    cfg: &LaserExtractConfig,
    scan_i: usize,
) -> Option<(LaserSample, f32)> {
    let peaks = detector.detect_in_ref(segment, &cfg.tuning.edge_cfg);
    let pair = best_pair(peaks, window.offset, cfg, |center, strength| {
        Some(strength - cfg.tuning.prior_weight * (center - window.predicted).abs())
    })?;

    if pair.score < cfg.min_score {
        return None;
    }
    if window.tracking && (pair.center - window.predicted).abs() > cfg.tuning.max_jump_px {
        return None;
    }

    let sample = LaserSample {
        scan_i,
        center: pair.center,
        width: pair.right - pair.left,
        score: pair.score,
        left: pair.left,
        right: pair.right,
        valid: true,
    };
    Some((sample, pair.strength))
}

/// Whether scan line `scan_i` has, outside `window`, a pair more than [`RIVAL_RATIO`]
/// times as strong as `strength`.
pub(super) fn rivalled<P: Pixel>(
    detector: &mut Edge1DDetector,
    lines: &mut impl ScanLines<P>,
    scan_i: usize,
    window: Range<usize>,
    strength: f32,
    cfg: &LaserExtractConfig,
) -> bool {
    let limit = RIVAL_RATIO * strength;
    // Both derivative operators respond with at most half the range of the values they
    // read, at any σ, so no pair is stronger than the range of the line. This settles
    // most lines without searching them.
    if let Some((lo, hi)) = lines.extremes(scan_i) {
        let (mut lo, mut hi) = (lo.to_f32(), hi.to_f32());
        if let BorderMode::Constant(c) = cfg.tuning.edge_cfg.border {
            (lo, hi) = (lo.min(c), hi.max(c));
        }
        if hi - lo <= limit {
            return false;
        }
    }

    let n = lines.len();
    let peaks = detector.detect_in_ref(lines.segment(scan_i, 0, n), &cfg.tuning.edge_cfg);
    best_pair(peaks, 0, cfg, |center, strength| {
        let outside = center < window.start as f32 || center >= window.end as f32;
        outside.then_some(strength)
    })
    .is_some_and(|rival| rival.score > limit)
}

/// The bright pair of accepted width with the highest `score(center, strength)`; a pair
/// scored `None` does not count.
fn best_pair(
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
            let strength = l.strength + r.strength;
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
                });
            }
        }
    }

    best
}
