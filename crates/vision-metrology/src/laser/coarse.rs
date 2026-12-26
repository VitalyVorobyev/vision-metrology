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
    let (half_width, threshold_frac) = match *coarse {
        CoarseMethod::Max => return Some(max_idx as f32),
        CoarseMethod::CenterOfMass {
            half_width,
            threshold_frac,
        } => (half_width, threshold_frac),
        CoarseMethod::NearBrightest { .. } => (8, 0.5),
    };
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

/// The first of the largest values. The value comes first and then its place, which the
/// compiler can vectorise.
fn argmax<P: Pixel>(line: &[P]) -> Option<(usize, P)> {
    let first = *line.first()?;
    // Nothing compares greater than a NaN that comes first.
    let max = line.iter().fold(first, |max, &v| {
        if v > max || max.to_f32().is_nan() {
            v
        } else {
            max
        }
    });
    let at = line.iter().position(|&v| v == max);
    Some((at.unwrap_or(line.len() - 1), max))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_centroid_is_that_of_the_bright_pixels_near_the_maximum() {
        let line = [9.0f32, 0.0, 4.0, 12.0, 20.0, 16.0, 0.0, 0.0, 15.0, 20.0];
        let of = |half_width, threshold_frac, start| {
            let method = CoarseMethod::CenterOfMass {
                half_width,
                threshold_frac,
            };
            coarse_center_in_range(&line, &method, start, 9).unwrap()
        };
        // 12, 20 and 16 at 3, 4 and 5; then with the 4 at 2, with the 15 at 8, and without the 12.
        assert_eq!(of(2, 0.5, 0), 196.0 / 48.0);
        assert_eq!(of(2, 0.0, 0), 204.0 / 52.0);
        assert_eq!(of(4, 0.5, 0), 316.0 / 63.0);
        assert_eq!(of(2, 0.5, 4), 160.0 / 36.0);
        // Without a centroid, and without the method, it is the first brightest pixel.
        let com = CoarseMethod::CenterOfMass {
            half_width: 2,
            threshold_frac: 0.5,
        };
        for (line, method) in [
            (vec![0.0; 9], &com),
            (vec![f32::INFINITY, 1.0, 2.0], &com),
            (vec![3.0, 1.0, 3.0], &CoarseMethod::Max),
        ] {
            assert_eq!(
                coarse_center_in_range(&line, method, 0, line.len()),
                Some(0.0)
            );
        }
    }
}
