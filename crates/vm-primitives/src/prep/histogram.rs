//! Histograms, percentiles, and the contrast stretch between two of them.

use crate::raster::{AsImageView, Error, Image, ImageView, Pixel};

use super::arith::map_levels;
use super::{check_same_size, for_each_masked};

/// The bins of a [`histogram`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum HistogramBins {
    /// For `u8` and `u16` images: this many grey levels to a bin, from 0 to the largest value
    /// of the type. `Levels(1)` counts every value apart; `Levels(16)` gives a `u16` image
    /// 4096 bins.
    Levels(u32),
    /// `count` equal bins from `min` to `max`, for any pixel type. A bin holds its lower end
    /// and not its upper one, except the last, which holds both.
    Range {
        /// The lower end of the first bin.
        min: f32,
        /// The upper end of the last bin.
        max: f32,
        /// The number of bins.
        count: usize,
    },
}

/// How many pixels have which value, from [`histogram`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Histogram {
    /// Pixels in each bin.
    pub counts: Vec<u64>,
    /// Pixels under the first bin.
    pub below: u64,
    /// Pixels over the last bin.
    pub above: u64,
    /// The middle of the first bin, and the step from one bin to the next.
    first: f64,
    step: f64,
}

/// Count the pixels of an image in bins, all of them or those that `mask` selects.
///
/// # Errors
/// - [`Error::InvalidConfig`] for bins of no width, a range that is not finite or does not
///   ascend, and for [`HistogramBins::Levels`] on an `f32` image.
/// - [`Error::SizeMismatch`] when the mask has another size.
/// - [`Error::Degenerate`] when a counted pixel is NaN.
///
/// # Example
/// ```
/// use vm_primitives::Image;
/// use vm_primitives::prep::{HistogramBins, histogram};
///
/// let img = Image::from_vec(5, 1, vec![10u8, 10, 20, 30, 250])?;
/// let h = histogram(&img, HistogramBins::Levels(1), None)?;
/// assert_eq!(h.counts[10], 2);
/// assert_eq!(h.percentile(50.0)?, Some(20.0));
/// # Ok::<(), vm_primitives::Error>(())
/// ```
pub fn histogram<P: Pixel>(
    img: impl AsImageView<Pixel = P>,
    bins: HistogramBins,
    mask: Option<&ImageView<'_, u8>>,
) -> Result<Histogram, Error> {
    let img = img.as_view();
    if let Some(m) = mask {
        check_same_size(&img, m)?;
    }
    match bins {
        HistogramBins::Levels(width) => count_levels(&img, width, mask),
        HistogramBins::Range { min, max, count } => count_range(&img, [min, max], count, mask),
    }
}

fn count_levels<P: Pixel>(
    img: &ImageView<'_, P>,
    width: u32,
    mask: Option<&ImageView<'_, u8>>,
) -> Result<Histogram, Error> {
    let Some(levels) = P::LEVELS else {
        return Err(Error::InvalidConfig(
            "an f32 image has no grey levels: give the histogram a range",
        ));
    };
    if width == 0 {
        return Err(Error::InvalidConfig(
            "a histogram bin must hold at least one grey level",
        ));
    }
    let mut each = vec![0u64; levels];
    for_each_masked(img, mask, |v| each[v.level()] += 1);
    let counts = if width == 1 {
        each
    } else {
        each.chunks(width as usize)
            .map(|c| c.iter().sum())
            .collect()
    };
    Ok(Histogram {
        counts,
        below: 0,
        above: 0,
        first: f64::from(width - 1) / 2.0,
        step: f64::from(width),
    })
}

fn count_range<P: Pixel>(
    img: &ImageView<'_, P>,
    [min, max]: [f32; 2],
    count: usize,
    mask: Option<&ImageView<'_, u8>>,
) -> Result<Histogram, Error> {
    if !(min.is_finite() && max.is_finite() && min < max && count > 0) {
        return Err(Error::InvalidConfig(
            "a histogram range must ascend and have at least one bin",
        ));
    }
    let (low, span) = (f64::from(min), f64::from(max) - f64::from(min));
    let scale = count as f64 / span;
    let (mut counts, mut below, mut above, mut nan) = (vec![0u64; count], 0, 0, false);
    for_each_masked(img, mask, |v| {
        let v = v.to_f32();
        if v < min {
            below += 1;
        } else if v > max {
            above += 1;
        } else if v.is_nan() {
            nan = true;
        } else {
            let bin = ((f64::from(v) - low) * scale) as usize;
            counts[bin.min(count - 1)] += 1;
        }
    });
    if nan {
        return Err(Error::Degenerate("a counted pixel is NaN"));
    }
    let step = span / count as f64;
    Ok(Histogram {
        counts,
        below,
        above,
        first: low + step / 2.0,
        step,
    })
}

impl Histogram {
    /// The number of pixels counted, those outside the bins included.
    pub fn total(&self) -> u64 {
        self.counts.iter().sum::<u64>() + self.below + self.above
    }

    /// The value that stands for a bin: the middle of what it holds. For
    /// [`HistogramBins::Levels`]`(1)` that is the grey level itself.
    pub fn value(&self, bin: usize) -> f32 {
        (self.first + bin as f64 * self.step) as f32
    }

    /// The smallest value that at least `percent` % of the pixels do not exceed, for `percent`
    /// from 0 (the smallest) to 100 (the largest). `percent` counts as the decimal that you write:
    /// 99.9 leaves out the largest of 1000 values.
    ///
    /// It is a value of the image and never lies between two, as the median of an even number
    /// of values often does. It is exact for [`HistogramBins::Levels`]`(1)`, and otherwise
    /// known to half a bin. `None` when no pixel was counted, or when the value lies outside
    /// the bins.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] when `percent` is not between 0 and 100.
    pub fn percentile(&self, percent: f32) -> Result<Option<f32>, Error> {
        let total = self.total();
        let rank = rank(percent, total)?;
        if total == 0 || rank <= self.below {
            return Ok(None);
        }
        let mut seen = self.below;
        for (bin, &n) in self.counts.iter().enumerate() {
            seen += n;
            if seen >= rank {
                return Ok(Some(self.value(bin)));
            }
        }
        Ok(None)
    }
}

/// How many of `total` ordered values reach `percent` %: from 1 to `total`.
fn rank(percent: f32, total: u64) -> Result<u64, Error> {
    if !(0.0..=100.0).contains(&percent) {
        return Err(Error::InvalidConfig("a percentile must be from 0 to 100"));
    }
    // The shortest decimal that reads back as this `f32` is the one that the caller wrote: the
    // stored 99.9 is 99.9000015, which would reach one rank too far. The rest is exact.
    let decimal = percent.abs().to_string();
    let (whole, fraction) = decimal.split_once('.').unwrap_or((&decimal, ""));
    let digits: u128 = format!("{whole}{fraction}").parse().expect("only digits");
    // Without a unit, the percentage is so small that no `total` lifts it over the first rank.
    let unit = 10u128.checked_pow(fraction.len() as u32 + 2);
    let rank = unit.map_or(0, |unit| (digits * u128::from(total)).div_ceil(unit));
    Ok((rank as u64).max(1))
}

/// The selected pixels in a form that gives exact percentiles and sums: how often each grey
/// level occurs, or the values themselves in `f32`.
pub(super) enum Values {
    Levels(Histogram),
    Each(Vec<f32>),
}

impl Values {
    /// # Errors
    /// [`Error::InsufficientData`] without a pixel, [`Error::Degenerate`] for a NaN one.
    pub(super) fn of<P: Pixel>(
        img: &ImageView<'_, P>,
        mask: Option<&ImageView<'_, u8>>,
    ) -> Result<Self, Error> {
        let values = if P::LEVELS.is_some() {
            Self::Levels(count_levels(img, 1, mask)?)
        } else {
            let mut each = Vec::with_capacity(img.width() * img.height());
            for_each_masked(img, mask, |v| each.push(v.to_f32()));
            if each.iter().any(|v| v.is_nan()) {
                return Err(Error::Degenerate("a counted pixel is NaN"));
            }
            Self::Each(each)
        };
        if values.count() == 0 {
            return Err(Error::InsufficientData { need: 1, got: 0 });
        }
        Ok(values)
    }

    pub(super) fn count(&self) -> u64 {
        match self {
            Self::Levels(h) => h.total(),
            Self::Each(v) => v.len() as u64,
        }
    }

    /// Call `f` with every value and how often it occurs.
    pub(super) fn for_each(&self, mut f: impl FnMut(f32, u64)) {
        match self {
            Self::Levels(h) => h
                .counts
                .iter()
                .enumerate()
                .for_each(|(v, &n)| f(v as f32, n)),
            Self::Each(values) => values.iter().for_each(|&v| f(v, 1)),
        }
    }

    /// The percentile that [`Histogram::percentile`] defines, exact. It may reorder the values.
    pub(super) fn percentile(&mut self, percent: f32) -> Result<f32, Error> {
        let rank = rank(percent, self.count())? as usize;
        Ok(match self {
            Self::Levels(h) => h.percentile(percent)?.expect("a value was counted"),
            Self::Each(v) => *v.select_nth_unstable_by(rank - 1, f32::total_cmp).1,
        })
    }
}

/// An 8-bit image that runs from 0 to 255 between two percentiles of `img`.
///
/// Values at and below the lower percentile become 0, those at and above the upper one 255,
/// and those between are spread evenly. A few bright reflections or dead pixels then do not
/// take the range from everything else: 1 and 99 are usual. Use it to bring a 12-bit or `f32`
/// image to the operators that take 8 bits, or to look at it. As the two levels change from
/// image to image, a fixed threshold no longer means the same afterwards; use
/// [`linear_map`](super::linear_map) with fixed numbers for that.
///
/// Only the pixels that `mask` selects choose the two levels, and every pixel is mapped. Where
/// the two levels are equal, the pixels above them become 255 and the others 0.
///
/// # Errors
/// - [`Error::InvalidConfig`] unless `0 ≤ low_percent < high_percent ≤ 100`.
/// - [`Error::SizeMismatch`] when the mask has another size.
/// - [`Error::InsufficientData`] when the mask selects no pixel.
/// - [`Error::Degenerate`] when a selected pixel is NaN, or a level is infinite.
///
/// # Example
/// ```
/// use vm_primitives::Image;
/// use vm_primitives::prep::stretch_contrast;
///
/// // A faint 12-bit ramp from 1000 to 1199, with one hot pixel.
/// let mut img = Image::from_fn(200, 10, |x, _| 1000 + x as u16);
/// img.data_mut()[7] = 4095;
/// let out = stretch_contrast(&img, 1.0, 99.0, None)?;
/// assert_eq!((out.data()[0], out.data()[100], out.data()[199]), (0, 128, 255));
/// # Ok::<(), vm_primitives::Error>(())
/// ```
pub fn stretch_contrast<P: Pixel>(
    img: impl AsImageView<Pixel = P>,
    low_percent: f32,
    high_percent: f32,
    mask: Option<&ImageView<'_, u8>>,
) -> Result<Image<u8>, Error> {
    let img = img.as_view();
    let ascending = 0.0 <= low_percent && low_percent < high_percent && high_percent <= 100.0;
    if !ascending {
        return Err(Error::InvalidConfig(
            "the percentiles must ascend and lie between 0 and 100",
        ));
    }
    if let Some(m) = mask {
        check_same_size(&img, m)?;
    }
    if img.width() * img.height() == 0 {
        return Ok(Image::zeros(img.width(), img.height()));
    }
    let mut values = Values::of(&img, mask)?;
    let low = values.percentile(low_percent)?;
    let high = values.percentile(high_percent)?;
    if !(low.is_finite() && high.is_finite()) {
        return Err(Error::Degenerate("a percentile of the image is infinite"));
    }
    let (low, high) = (f64::from(low), f64::from(high));
    Ok(map_levels(&img, |v| {
        if v <= low {
            0.0
        } else if v >= high {
            255.0
        } else {
            (v - low) * 255.0 / (high - low)
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The definition, on a sorted copy.
    fn by_sorting(values: &[f32], percent: f32) -> f32 {
        let mut v = values.to_vec();
        v.sort_by(f32::total_cmp);
        let share = |i: usize| (i + 1) as f64 * 100.0 / v.len() as f64;
        let first = (0..v.len()).find(|&i| share(i) >= f64::from(percent));
        v[first.unwrap_or(v.len() - 1)]
    }

    #[test]
    fn percentiles_are_those_of_the_sorted_values() {
        let img = Image::from_fn(37, 11, |x, y| ((x * 7919 + y * 104_729) % 251) as u16 * 200);
        let mask = Image::from_fn(37, 11, |x, y| u8::from((x + y) % 3 > 0));
        for mask in [None, Some(&mask.as_view())] {
            let (mut kept, wide) = (Vec::new(), img.to_f32());
            for_each_masked(&wide.as_view(), mask, |v| kept.push(v));
            let h = histogram(&img, HistogramBins::Levels(1), mask).unwrap();
            assert_eq!(h.total() as usize, kept.len());
            for p in [0.0, 0.1, 1.0, 25.0, 50.0, 75.0, 99.9, 100.0] {
                let want = by_sorting(&kept, p);
                assert_eq!(h.percentile(p).unwrap(), Some(want), "{p} %");
                let mut exact = Values::of(&img.as_view(), mask).unwrap();
                let mut float = Values::of(&wide.as_view(), mask).unwrap();
                assert_eq!(exact.percentile(p), Ok(want), "{p} %");
                assert_eq!(float.percentile(p), Ok(want), "{p} %, f32");
            }
        }
    }

    /// A percentage counts as the decimal that the caller wrote, not as the `f32` beside it.
    #[test]
    fn a_decimal_percentage_takes_its_exact_rank() {
        for (percent, total, want) in [
            (99.9, 1000, 999),
            (99.9, 10_000, 9990),
            (99.9, 1001, 1000),
            (99.9, 3_000_000_000, 2_997_000_000),
            (0.1, 1000, 1),
            (0.1, 1001, 2),
            (0.1, 10_000, 10),
            (0.1, 20_000_000, 20_000),
            (33.3, 1000, 333),
            (33.3, 1001, 334),
            (33.3, 10_000, 3330),
            (0.07, 10_000, 7),
            (99.99, 10_000, 9999),
            (99.9999, 1_000_000, 999_999),
            (50.0, 1000, 500),
            (50.0, 1001, 501),
            (50.0, 1, 1),
            (100.0, 1000, 1000),
            (100.0, 1, 1),
            (100.0, u64::MAX, u64::MAX),
            (0.0, 1000, 1),
            (-0.0, 1000, 1),
            (f32::MIN_POSITIVE, 1000, 1),
            (f32::from_bits(1), u64::MAX, 1),
        ] {
            assert_eq!(rank(percent, total), Ok(want), "{percent} % of {total}");
        }
        // Every tenth, hundredth and thousandth of a percent, against integers.
        for (parts, total) in [
            (10u64, 1000u64),
            (100, 10_000),
            (1000, 100_000),
            (1000, 777),
        ] {
            for k in 0..=100 * parts {
                let percent = (k as f64 / parts as f64) as f32;
                let want = (k * total).div_ceil(100 * parts).max(1);
                assert_eq!(rank(percent, total), Ok(want), "{percent} % of {total}");
            }
        }
    }

    /// The next `f32` over a percentage that ends at a rank is a larger percentage.
    #[test]
    fn a_percentage_just_over_a_rank_takes_the_next() {
        for (percent, total, at) in [
            (50.0f32, 1000, 500),
            (99.9, 1000, 999),
            (33.3, 1000, 333),
            (0.1, 1000, 1),
            (25.0, 4, 1),
        ] {
            assert_eq!(rank(percent, total), Ok(at), "{percent} %");
            assert_eq!(
                rank(percent.next_up(), total),
                Ok(at + 1),
                "over {percent} %"
            );
            assert_eq!(
                rank(percent.next_down(), total),
                Ok(at),
                "under {percent} %"
            );
        }
    }

    /// Both ways to a percentile, from levels and from the values themselves.
    #[test]
    fn the_last_thousandth_is_left_out() {
        let img = Image::from_fn(100, 10, |x, y| (y * 100 + x) as u16);
        let h = histogram(&img, HistogramBins::Levels(1), None).unwrap();
        assert_eq!(h.percentile(99.9), Ok(Some(998.0)));
        let mut float = Values::of(&img.to_f32().as_view(), None).unwrap();
        assert_eq!(float.percentile(99.9), Ok(998.0));
    }

    /// Whatever the bins, each pixel is in one and the bin's value is within half a bin of it.
    #[test]
    fn a_bin_stands_for_its_values() {
        for v in [0u16, 1, 15, 16, 4095, 65535] {
            let img = Image::new_fill(2, 3, v);
            for width in [1u32, 16, 1000] {
                let h = histogram(&img, HistogramBins::Levels(width), None).unwrap();
                assert_eq!(h.counts.len(), 65536usize.div_ceil(width as usize));
                let bin = h.counts.iter().position(|&n| n == 6).expect("one bin");
                assert!((h.value(bin) - f32::from(v)).abs() <= width as f32 / 2.0);
            }
        }
    }

    #[test]
    fn a_range_holds_its_ends_and_counts_the_rest() {
        let inf = f32::INFINITY;
        let img = Image::from_vec(8, 1, vec![-1.0f32, 0.0, 0.25, 0.5, 1.0, 1.1, inf, -inf]);
        let bins = HistogramBins::Range {
            min: 0.0,
            max: 1.0,
            count: 4,
        };
        let h = histogram(img.unwrap(), bins, None).unwrap();
        assert_eq!((h.below, &h.counts[..], h.above), (2, &[1, 1, 1, 1][..], 2));
        assert_eq!((h.value(0), h.value(3)), (0.125, 0.875));
        // The two at each end lie outside the bins, so their values are not known.
        let at = |p| h.percentile(p).unwrap();
        assert_eq!((at(25.0), at(26.0), at(75.0), at(76.0)), {
            (None, Some(0.125), Some(0.875), None)
        });
    }

    #[test]
    fn no_pixel_has_no_percentile() {
        let empty = Image::<u8>::zeros(0, 5);
        let h = histogram(&empty, HistogramBins::Levels(1), None).unwrap();
        assert_eq!((h.total(), h.percentile(50.0)), (0, Ok(None)));
        assert_eq!(stretch_contrast(&empty, 1.0, 99.0, None).unwrap(), empty);
        let (img, none) = (Image::new_fill(3, 3, 9u8), Image::<u8>::zeros(3, 3));
        assert_eq!(
            stretch_contrast(&img, 1.0, 99.0, Some(&none.as_view())),
            Err(Error::InsufficientData { need: 1, got: 0 })
        );
    }

    #[test]
    fn a_flat_image_and_a_flat_middle_are_mapped() {
        let flat = Image::new_fill(4, 4, 90.0f32);
        let out = stretch_contrast(&flat, 1.0, 99.0, None).unwrap();
        assert!(out.data().iter().all(|&v| v == 0));
        // 98 % of the pixels are equal: both levels are that value.
        let mut img = Image::new_fill(100, 1, 50u8);
        (img.data_mut()[3], img.data_mut()[4]) = (10, 60);
        let out = stretch_contrast(&img, 5.0, 95.0, None).unwrap();
        assert_eq!((out.data()[0], out.data()[3], out.data()[4]), (0, 0, 255));
    }

    #[test]
    fn bad_input_is_refused() {
        let img = Image::from_vec(2, 1, vec![1.0f32, f32::NAN]).unwrap();
        let range = |min, max, count| HistogramBins::Range { min, max, count };
        for bins in [
            HistogramBins::Levels(1),
            range(0.0, 0.0, 4),
            range(1.0, 0.0, 4),
            range(0.0, f32::INFINITY, 4),
            range(f32::NAN, 1.0, 4),
            range(0.0, 1.0, 0),
        ] {
            let got = histogram(&img, bins, None);
            assert!(matches!(got, Err(Error::InvalidConfig(_))), "{bins:?}");
        }
        assert!(histogram(Image::<u8>::zeros(1, 1), HistogramBins::Levels(0), None).is_err());
        let h = histogram(&img, range(0.0, 1.0, 4), None);
        assert!(matches!(h, Err(Error::Degenerate(_))));
        for (low, high) in [(-1.0, 50.0), (50.0, 50.0), (0.0, 101.0), (f32::NAN, 9.0)] {
            let got = stretch_contrast(&img, low, high, None);
            assert!(matches!(got, Err(Error::InvalidConfig(_))));
        }
        let got = stretch_contrast(&img, 0.0, 100.0, None);
        assert!(matches!(got, Err(Error::Degenerate(_))));
        // The mask leaves the NaN out.
        let mask = Image::from_vec(2, 1, vec![1u8, 0]).unwrap();
        assert!(stretch_contrast(&img, 0.0, 100.0, Some(&mask.as_view())).is_ok());
    }
}
