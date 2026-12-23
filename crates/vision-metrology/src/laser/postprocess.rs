//! Sample post-processing shared by every scan mode.

use vm_primitives::Point2f;

use super::types::{LaserSample, ScanAxis};

pub(super) fn build_points(samples: &[LaserSample], axis: ScanAxis) -> Vec<Point2f> {
    let point = |s: &LaserSample| {
        let center = s.stripe?.center;
        Some(match axis {
            ScanAxis::Rows => Point2f::new(center, s.scan_i as f32),
            ScanAxis::Cols { .. } => Point2f::new(s.scan_i as f32, center),
        })
    };
    samples.iter().filter_map(point).collect()
}

/// Running-median smoothing over each contiguous run of samples with a stripe.
///
/// The window is `2 · half_window + 1` samples, symmetric about each sample, so near the
/// ends of the run it shrinks: a window clipped on one side only would shift a sloping
/// stripe towards its other side. Reads the original centres out of `orig` so the filter
/// is not fed its own output.
pub(super) fn smooth_valid_centers(samples: &mut [LaserSample], half_window: usize) {
    if half_window == 0 {
        return;
    }

    let mut window: Vec<f32> = Vec::new();
    let mut orig: Vec<f32> = Vec::new();
    for run in samples.chunk_by_mut(|a, b| a.stripe.is_some() == b.stripe.is_some()) {
        orig.clear();
        orig.extend(run.iter().filter_map(|s| s.stripe).map(|s| s.center));
        let stripes = run.iter_mut().filter_map(|s| s.stripe.as_mut());
        for (j, stripe) in stripes.enumerate() {
            let half = half_window.min(j).min(orig.len() - 1 - j);
            window.clear();
            window.extend_from_slice(&orig[j - half..=j + half]);
            window.sort_by(|a, b| a.partial_cmp(b).expect("finite compare"));
            stripe.center = window[half];
        }
    }
}
