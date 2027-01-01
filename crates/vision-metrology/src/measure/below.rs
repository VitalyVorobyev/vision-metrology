//! A threshold that no edge in the pixels read could pass.

use super::Caliper;

/// The diagnosis of a measurement without an edge: the values that were read differ by less than
/// the threshold, so no edge in them could pass.
///
/// Either there is nothing to see in the window, or the threshold is for another image: 5 grey
/// levels of an image of 0 to 255 are out of reach in one of 0 to 1. For that, state the
/// `full_scale` in [`Contrast::GrayLevels`](crate::Contrast::GrayLevels). [`Display`] says the
/// same with the numbers.
///
/// [`Display`]: core::fmt::Display
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct BelowThreshold {
    /// Largest value less smallest of the averaged profile, in pixel values. Of several
    /// profiles, the largest difference within one.
    pub range: f32,
    /// The threshold on this image, in pixel values.
    pub threshold: f32,
}

impl core::fmt::Display for BelowThreshold {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let Self { range, threshold } = self;
        write!(
            f,
            "no edge can pass: the values read differ by {range:.3} at most, and the threshold is \
             {threshold:.3}. A threshold in grey levels is for an image of 0 to 255, unless its \
             full_scale says otherwise"
        )
    }
}

impl BelowThreshold {
    /// For a profile without an edge. `None` for one without a value too.
    pub(super) fn of(profile: impl Iterator<Item = f32>, threshold: f32) -> Option<Self> {
        let (lo, hi) = profile.fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v), hi.max(v))
        });
        let range = hi - lo;
        (range >= 0.0 && range < threshold).then_some(Self { range, threshold })
    }
}

/// Whether this holds for every one of several calipers.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct AllBelow {
    worst: Option<BelowThreshold>,
    /// A caliper read more than its threshold.
    above: bool,
}

impl AllBelow {
    /// Add the last measurement of `cal`; one that read nothing, as under a mask, says nothing.
    /// After the first one with an edge this costs nothing.
    pub(super) fn add(&mut self, cal: &Caliper) {
        if self.above {
            return;
        }
        match cal.below_threshold() {
            Some(b) if self.worst.is_none_or(|w| b.range > w.range) => self.worst = Some(b),
            Some(_) => {}
            None => self.above = cal.read_any(),
        }
    }

    pub(super) fn get(self) -> Option<BelowThreshold> {
        self.worst.filter(|_| !self.above)
    }
}
