//! Coarse stripe-centre estimation used to seed the precise DoG search.

use super::types::CoarseMethod;
use vm_primitives::Pixel;

/// Estimate the coarse stripe centre inside `[lo, hi)` of a scan line.
///
/// One generic entry point over every pixel type.
// Invariant 19.
pub(super) fn coarse_center_in_range<P: Pixel>(
    line: &[P],
    coarse: &CoarseMethod,
    start: usize,
    end: usize,
) -> Option<f32> {
    if start >= end || end > line.len() {
        return None;
    }

    let (max_idx, max_v) = argmax(&line[start..end]).map(|(i, v)| (start + i, v.to_f32()))?;
    match *coarse {
        CoarseMethod::Max => Some(max_idx as f32),
        CoarseMethod::CenterOfMass {
            half_width,
            threshold_frac,
        } => {
            let thr = threshold_frac.max(0.0) * max_v;
            let w0 = max_idx.saturating_sub(half_width).max(start);
            let w1 = max_idx
                .saturating_add(half_width)
                .saturating_add(1)
                .min(end);
            let mut sum_w = 0.0f32;
            let mut sum_xw = 0.0f32;
            for (i, &v) in line.iter().enumerate().take(w1).skip(w0) {
                let vf = v.to_f32();
                if vf >= thr {
                    sum_w += vf;
                    sum_xw += (i as f32) * vf;
                }
            }
            // An infinite pixel has no centroid.
            let centroid = sum_xw / sum_w;
            if sum_w <= f32::EPSILON || !centroid.is_finite() {
                Some(max_idx as f32)
            } else {
                Some(centroid)
            }
        }
    }
}

fn argmax<P: Pixel>(line: &[P]) -> Option<(usize, P)> {
    let mut it = line.iter().copied().enumerate();
    let mut best = it.next()?;
    for (i, v) in it {
        // Nothing compares greater than a NaN that comes first.
        if v > best.1 || best.1.to_f32().is_nan() {
            best = (i, v);
        }
    }
    Some(best)
}

#[inline]
pub(super) fn roi_bounds(center: f32, half_width: usize, len: usize) -> (usize, usize) {
    if len == 0 {
        return (0, 0);
    }
    // The cast sends a centre before the line, or one that is not a number, to 0.
    let c = (center.round() as usize).min(len);
    let end = c.saturating_add(half_width).saturating_add(1).min(len);
    (c.saturating_sub(half_width), end)
}
