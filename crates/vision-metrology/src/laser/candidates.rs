//! The candidates for the stripe on one scan line.

use vm_primitives::EdgePeak;

use super::pairing::{Pair, pairs};
use super::types::LaserExtractConfig;

/// The strongest pairs of a line that are looked at. Noise makes more, and a stripe that is still
/// visible in it is stronger than most of them.
const MOST: usize = 32;

/// Fill `out` with the strongest pairs of the edges `peaks` that `cfg` accepts, sorted by centre.
pub(super) fn candidates(peaks: &[EdgePeak], cfg: &LaserExtractConfig, out: &mut Vec<Pair>) {
    let accepted = |p: &Pair| p.strength >= cfg.min_score && p.strength.is_finite();
    out.clear();
    out.extend(pairs(peaks, cfg).filter(accepted));
    // No two pairs of a line have both edges in common, so the order is total.
    let place = |a: &Pair, b: &Pair| {
        let center = a.center.total_cmp(&b.center);
        center.then(a.left.total_cmp(&b.left))
    };
    if out.len() > MOST {
        out.select_nth_unstable_by(MOST - 1, |a, b| {
            let stronger = b.strength.total_cmp(&a.strength);
            stronger.then_with(|| place(a, b))
        });
        out.truncate(MOST);
    }
    out.sort_unstable_by(place);
}
