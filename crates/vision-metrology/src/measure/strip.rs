//! What the bead and edge trackers share: their strips' geometry and the saturating gain.

use std::num::NonZeroUsize;

use vm_primitives::Point2f;

use super::MeasureStrip;
use crate::curve::stations::V2;

/// The most samples, along times across, one strip may average.
const MAX_SAMPLES: f64 = (1u64 << 22) as f64;

/// The strip geometry of one stage: every strip has the same length and counts.
#[derive(Debug, Clone, Copy)]
pub(super) struct StripSpec {
    half_len: f64,
    half_width: f32,
    pub samples: NonZeroUsize,
    across: NonZeroUsize,
}

impl StripSpec {
    /// Strips that extend at least `reach` to each side, rounded up so that the length is a
    /// whole number of steps, with about one line per pixel across.
    pub fn new(reach: f64, step: f64, half_width: f32) -> Self {
        let steps = (2.0 * reach / step).ceil();
        // The cast saturates, so an absurd config cannot overflow the counts.
        let count = |v: f64| NonZeroUsize::new(v as usize).unwrap_or(NonZeroUsize::MIN);
        Self {
            half_len: 0.5 * steps * step,
            half_width,
            samples: count(steps + 1.0),
            across: count((2.0 * f64::from(half_width)).floor() + 1.0),
        }
    }

    /// Whether one strip would average more than 2^22 samples.
    pub fn is_too_dense(&self) -> bool {
        self.samples.get() as f64 * self.across.get() as f64 > MAX_SAMPLES
    }

    /// The strip through `point`, scanning along `normal` from `−n` to `+n`.
    pub fn place(&self, [x, y]: V2, [nx, ny]: V2) -> MeasureStrip {
        let h = self.half_len;
        MeasureStrip {
            start: Point2f::new((x - h * nx) as f32, (y - h * ny) as f32),
            end: Point2f::new((x + h * nx) as f32, (y + h * ny) as f32),
            half_width: self.half_width,
            samples: Some(self.samples),
            across: Some(self.across),
        }
    }
}

/// A strip to create a tracker's caliper on; every station replaces it.
pub(super) fn placeholder_strip() -> MeasureStrip {
    MeasureStrip {
        start: Point2f::origin(),
        end: Point2f::new(1.0, 0.0),
        half_width: 0.0,
        samples: None,
        across: None,
    }
}

/// `g / s` saturated into `(−1, 1)`: 0.5 at `g = s`.
#[inline]
pub(super) fn sat(g: f32, s: f32) -> f32 {
    let x = g / s;
    x / (1.0 + x.abs())
}
