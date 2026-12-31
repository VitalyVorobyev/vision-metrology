//! The unit of an edge threshold.

use vm_primitives::{AsImageView, ImageView, Pixel};

/// An edge threshold, and the unit it is in.
///
/// The operators compare it with their own response to an edge: the caliper, the trackers and
/// the ribbon caps with the derivative of a profile, in pixel values per sample or per pixel;
/// the matcher with the Scharr gradient, which answers a step of height `h` with `16·h`.
///
/// The response grows with the pixel values, so a number that suits an 8-bit image is far too
/// low for the same scene in 16 bits and out of reach in an image of 0 to 1.
/// [`GrayLevels`](Self::GrayLevels) and [`FractionOfRange`](Self::FractionOfRange) mean the
/// same contrast in all of them. [`Raw`](Self::Raw) is the plain number.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Contrast {
    /// A response in the operator's own unit, on the image's pixel values. Nothing is measured
    /// from the image. It has to be chosen again for another pixel type.
    Raw(f32),
    /// Grey levels of an 8-bit image, 255 of which are the image's full scale. The matcher
    /// takes 16 times as much, for the gain of its gradient.
    ///
    /// The full scale is
    /// - 255 for `u8`, so the number is used as it is;
    /// - for `u16` the largest value of 8, 10, 12, 14 or 16 bits, the smallest of them that
    ///   holds every pixel of the image: 4095 for a 12-bit camera;
    /// - for `f32` 1 when no finite pixel exceeds 2 in magnitude, else 255.
    ///
    /// The step from one full scale to the next follows the brightest pixel. Where that is not
    /// steady, as in a dark 12-bit image that sometimes stays below 1024, use `Raw`.
    ///
    /// Costs a pass over a `u16` or `f32` image per call, which ends early at a pixel that
    /// decides it.
    GrayLevels(f32),
    /// A fraction of the image's own range, `max − min` over its finite pixels. The matcher
    /// takes 16 times as much, the response of the Scharr operator to a step across the range;
    /// its default binomial pre-smooth lowers the response to three quarters of that, and
    /// optical blur lowers it further.
    ///
    /// No value suits every part and light. For a search, 0.0025 is `Raw(10.0)` on full-range
    /// `u8`, and values up to about 0.04 work on most images. For a model, choose it for each
    /// setup by looking at the points it keeps, and check the poses it finds on other images.
    ///
    /// Costs a pass over the image per call.
    FractionOfRange(f32),
}

impl Default for Contrast {
    /// `Raw(0.0)`: everything the edge detector produced.
    fn default() -> Self {
        Contrast::Raw(0.0)
    }
}

/// Scharr's response to an ideal unit-amplitude step: `3 + 10 + 3` on each side.
#[cfg(feature = "matching")]
const SCHARR_FULL_STEP_GAIN: f32 = 16.0;

impl Contrast {
    /// The number the matcher compares its Scharr gradient with, on `img`.
    ///
    /// It previews exactly the points a model build keeps:
    /// [`ShapeModelBuilder::build`](crate::matching::ShapeModelBuilder::build) measures the
    /// crop of its region, not the whole frame, so pass the same crop.
    ///
    /// A setting of NaN, which no search or model accepts, comes back as NaN.
    #[cfg(feature = "matching")]
    pub fn resolve_for<P: Pixel>(self, img: impl AsImageView<Pixel = P>) -> f32 {
        let img = img.as_view();
        match self {
            Contrast::Raw(v) => v,
            Contrast::GrayLevels(v) => v * SCHARR_FULL_STEP_GAIN * gray_level(&img, None),
            Contrast::FractionOfRange(f) => {
                fraction_of(f * SCHARR_FULL_STEP_GAIN, dynamic_range(&img, None))
            }
        }
    }

    /// The number a caliper or a tracker compares its profile's derivative with, on `img`: in
    /// pixel values, per sample or per pixel as the setting says.
    ///
    /// To measure one `u16` or `f32` image with many calls, resolve once and pass
    /// [`Raw`](Self::Raw) of the result.
    #[cfg(feature = "measure")]
    pub fn resolve_slope_for<P: Pixel>(self, img: impl AsImageView<Pixel = P>) -> f32 {
        ImageScale::default().slope(self, &img.as_view(), None)
    }

    /// The number, in whichever unit.
    pub(crate) fn value(self) -> f32 {
        match self {
            Contrast::Raw(v) | Contrast::GrayLevels(v) | Contrast::FractionOfRange(v) => v,
        }
    }

    /// The setting times `factor`, in the same unit.
    #[cfg(feature = "measure")]
    pub(crate) fn scaled(self, factor: f32) -> Self {
        match self {
            Contrast::Raw(v) => Contrast::Raw(v * factor),
            Contrast::GrayLevels(v) => Contrast::GrayLevels(v * factor),
            Contrast::FractionOfRange(v) => Contrast::FractionOfRange(v * factor),
        }
    }
}

/// What one image makes of the settings of one call, measured at most once each.
#[cfg(feature = "measure")]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ImageScale {
    gray_level: Option<f32>,
    range: Option<f32>,
}

#[cfg(feature = "measure")]
impl ImageScale {
    /// [`Contrast::resolve_slope_for`] on the pixels where `mask` is not 0.
    pub(crate) fn slope<P: Pixel>(
        &mut self,
        setting: Contrast,
        img: &ImageView<'_, P>,
        mask: Option<ImageView<'_, u8>>,
    ) -> f32 {
        match setting {
            Contrast::Raw(v) => v,
            Contrast::GrayLevels(v) => {
                v * *self.gray_level.get_or_insert_with(|| gray_level(img, mask))
            }
            Contrast::FractionOfRange(f) => fraction_of(
                f,
                *self.range.get_or_insert_with(|| dynamic_range(img, mask)),
            ),
        }
    }

    /// [`slope`](Self::slope) of a scale that evidence is divided by. An image without a range
    /// has no edge whose evidence it could scale, so any positive scale serves there.
    pub(crate) fn saturation<P: Pixel>(
        &mut self,
        setting: Contrast,
        img: &ImageView<'_, P>,
        mask: Option<ImageView<'_, u8>>,
    ) -> Contrast {
        let s = self.slope(setting, img, mask);
        Contrast::Raw(if s.is_finite() && s > 0.0 { s } else { 1.0 })
    }
}

/// `f · range`. An infinite fraction of no range, or none of an infinite one, is no floor.
fn fraction_of(f: f32, range: f32) -> f32 {
    let floor = f * range;
    if floor.is_nan() && !f.is_nan() {
        0.0
    } else {
        floor
    }
}

/// Calls `see` with the finite pixels of `img` where `mask` is not 0, a row at a time, until
/// it returns `false`. A mask of another size than the image hides nothing: the operator that
/// got it refuses it.
fn rows_of<P: Pixel>(
    img: &ImageView<'_, P>,
    mask: Option<ImageView<'_, u8>>,
    mut see: impl FnMut(&mut dyn Iterator<Item = f32>) -> bool,
) {
    let mask = mask.filter(|m| (m.width(), m.height()) == (img.width(), img.height()));
    for y in 0..img.height() {
        // An infinity is no pixel value; `min` and `max` drop a NaN by themselves.
        let values = img.row(y).iter().map(|v| v.to_f32());
        let finite = |v: &f32| v.abs() != f32::INFINITY;
        let more = match mask {
            None => see(&mut values.filter(finite)),
            Some(m) => {
                let kept = values.zip(m.row(y)).filter(|&(_, &m)| m != 0);
                see(&mut kept.map(|(v, _)| v).filter(finite))
            }
        };
        if !more {
            return;
        }
    }
}

/// One grey level of an 8-bit image in the values of `img`: see [`Contrast::GrayLevels`].
fn gray_level<P: Pixel>(img: &ImageView<'_, P>, mask: Option<ImageView<'_, u8>>) -> f32 {
    use core::any::TypeId;
    // Each full scale, and the largest value it holds.
    let scales: &[(f32, f32)] = if TypeId::of::<P>() == TypeId::of::<u8>() {
        return 1.0;
    } else if TypeId::of::<P>() == TypeId::of::<u16>() {
        &[
            (255.0, 255.0),
            (1023.0, 1023.0),
            (4095.0, 4095.0),
            (16383.0, 16383.0),
            (65535.0, f32::INFINITY),
        ]
    } else {
        &[(1.0, 2.0), (255.0, f32::INFINITY)]
    };
    let last = scales.len() - 1;
    let (mut top, mut k) = (0.0_f32, 0);
    rows_of(img, mask, |row| {
        top = row.fold(top, |top, v| top.max(v.abs()));
        while k < last && top > scales[k].1 {
            k += 1;
        }
        k < last
    });
    scales[k].0 / 255.0
}

/// `max − min` over the finite pixels, in pixel values.
fn dynamic_range<P: Pixel>(img: &ImageView<'_, P>, mask: Option<ImageView<'_, u8>>) -> f32 {
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    rows_of(img, mask, |row| {
        for v in row {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        true
    });
    if hi > lo { hi - lo } else { 0.0 }
}

#[cfg(all(test, feature = "matching", feature = "measure"))]
mod tests {
    use super::{Contrast, ImageScale};
    use vm_primitives::{AsImageView, Image, ImageView, Pixel};

    fn column<P: Pixel>(values: &[P]) -> Image<P> {
        Image::from_vec(1, values.len(), values.to_vec()).expect("valid image")
    }

    /// What 5 grey levels are, for each pixel type and brightness, and what the matcher makes
    /// of them.
    #[test]
    fn grey_levels_follow_the_full_scale() {
        fn check<P: Pixel>(values: &[P], full: f32) {
            let five = Contrast::GrayLevels(5.0);
            let want = 5.0 * (full / 255.0);
            assert_eq!(five.resolve_slope_for(column(values)), want, "{values:?}");
            assert_eq!(five.resolve_for(column(values)), 16.0 * want, "{values:?}");
        }
        check(&[0_u8, 3], 255.0);
        check::<u8>(&[], 255.0);
        for (top, full) in [
            (255_u16, 255.0),
            (256, 1023.0),
            (1024, 4095.0),
            (4096, 16383.0),
        ] {
            check(&[0, top, 1], full);
        }
        check(&[16_384_u16, 0], 65535.0);
        check(&[0.0_f32, 1.0, -0.2, 1.9], 1.0);
        check(&[f32::NAN, 0.5, f32::INFINITY], 1.0);
        check(&[f32::NAN, 0.5, -30.0], 255.0);
    }

    /// The same fraction is the same contrast in both depths; a flat image has no range.
    #[test]
    fn a_fraction_scales_with_the_image() {
        let tenth = Contrast::FractionOfRange(0.1);
        assert_eq!(tenth.resolve_for(column(&[0_u8, 200])), 0.1 * 16.0 * 200.0);
        assert_eq!(
            tenth.resolve_for(column(&[0_u16, 51_400])),
            0.1 * 16.0 * 51_400.0
        );
        assert_eq!(tenth.resolve_slope_for(column(&[0_u8, 200])), 0.1 * 200.0);
        let flat = column(&[128_u8; 4]);
        for (f, want) in [(0.5, 0.0), (f32::INFINITY, 0.0)] {
            assert_eq!(Contrast::FractionOfRange(f).resolve_for(&flat), want);
        }
        assert!(
            Contrast::FractionOfRange(f32::NAN)
                .resolve_for(&flat)
                .is_nan()
        );
        assert_eq!(
            Contrast::Raw(10.0).resolve_for(column(&[0_u16, 51_400])),
            10.0
        );
    }

    /// What a mask hides, and what lies between the rows of a strided view, does not count.
    #[test]
    fn hidden_pixels_do_not_count() {
        let data = [0.1_f32, 0.9, 1e6, 0.2, 700.0, 1e6];
        let view = ImageView::from_slice(2, 2, 3, &data).expect("a strided view");
        let mask = [1_u8, 1, 1, 0];
        let mask = ImageView::from_slice(2, 2, 2, &mask).expect("a mask");
        for (setting, all, seen) in [
            (Contrast::GrayLevels(255.0), 255.0, 1.0),
            (Contrast::FractionOfRange(1.0), 699.9, 0.8),
        ] {
            let of = |mask| ImageScale::default().slope(setting, &view.as_view(), mask);
            assert!((of(None) - all).abs() < 1e-3 && (of(Some(mask)) - seen).abs() < 1e-6);
        }
    }
}
