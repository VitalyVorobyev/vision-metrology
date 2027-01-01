//! Bright-on-dark edge pairs.

use vm_primitives::{EdgePeak, EdgePolarity};

use super::types::{LaserExtractConfig, LaserStripe};

/// A rising and a falling edge, in scan-line coordinates.
#[derive(Debug, Clone, Copy)]
pub(super) struct Pair {
    pub left: f32,
    pub right: f32,
    pub center: f32,
    /// Twice the strength of the weaker edge.
    pub strength: f32,
}

impl Pair {
    pub(super) fn width(&self) -> f32 {
        self.right - self.left
    }

    pub(super) fn stripe(&self) -> LaserStripe {
        LaserStripe::new(self.center, self.left, self.right, self.strength)
    }
}

/// The pairs of accepted width that begin with each rising edge, the narrowest first.
pub(super) fn pairs<'a>(
    peaks: &'a [EdgePeak],
    cfg: &'a LaserExtractConfig,
) -> impl Iterator<Item = Pair> + 'a {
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
                    left: l.x,
                    right: r.x,
                    center: 0.5 * (l.x + r.x),
                    strength: 2.0 * l.strength.min(r.strength),
                })
                .take_while(|p| p.width() <= cfg.max_width)
                .filter(|p| p.right > p.left && p.width() >= cfg.min_width)
        })
}
