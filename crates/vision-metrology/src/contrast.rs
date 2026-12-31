//! The unit of an edge threshold.

use vm_primitives::{AsImageView, Error, ImageView, Pixel};

/// An edge threshold, and the unit it is in.
///
/// The operators compare it with their own response to an edge: the caliper, the trackers and
/// the ribbon caps with the derivative of a profile, in pixel values per sample or per pixel;
/// the matcher with the Scharr gradient, which answers a step of height `h` with `16·h`.
///
/// The response grows with the pixel values, so a number that suits an 8-bit image is far too
/// low for the same scene in 16 bits and out of reach in an image of 0 to 1.
/// [`GrayLevels`](Self::GrayLevels) takes the full scale of the image for that.
/// [`Raw`](Self::Raw) is the plain number, and [`FractionOfRange`](Self::FractionOfRange) is
/// measured on each image.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Contrast {
    /// A response in the operator's own unit, on the image's pixel values. Nothing is measured
    /// from the image. It has to be chosen again for another pixel type.
    Raw(f32),
    /// Grey levels of an 8-bit image: `levels · full_scale / 255` in pixel values. The matcher
    /// takes 16 times as much, for the gain of its gradient.
    ///
    /// State the full scale that the camera or the conversion delivers, not the brightest pixel
    /// of an image: 255 for 8 bits, 1023 for 10, 4095 for 12, 65535 for 16, and 1 for an image
    /// of 0 to 1. The same `levels` are then the same contrast in all of them. Nothing is
    /// measured from the image. [`gray_levels`](Self::gray_levels) is the form for 255.
    GrayLevels {
        /// The contrast, of 255 levels.
        levels: f32,
        /// The pixel value of full white: finite and positive.
        full_scale: f32,
    },
    /// A fraction of the image's own range, `max − min` over its finite pixels. The matcher
    /// takes 16 times as much, the response of the Scharr operator to a step across the range;
    /// its default binomial pre-smooth lowers the response to three quarters of that, and
    /// optical blur lowers it further.
    ///
    /// No value suits every part and light. For a search, 0.0025 is `Raw(10.0)` on full-range
    /// `u8`, and values up to about 0.04 work on most images. For a model, choose it for each
    /// setup by looking at the points it keeps, and check the poses it finds on other images.
    ///
    /// One hot or bright pixel anywhere in the image raises it, for the calipers and trackers
    /// too, and edges are lost far from that pixel.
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
    /// [`GrayLevels`](Self::GrayLevels) for a full scale of 255.
    pub const fn gray_levels(levels: f32) -> Self {
        Self::GrayLevels {
            levels,
            full_scale: 255.0,
        }
    }

    /// The number the matcher compares its Scharr gradient with, on `img`.
    ///
    /// It previews exactly the points a model build keeps:
    /// [`ShapeModelBuilder::build`](crate::matching::ShapeModelBuilder::build) measures the
    /// crop of its region, not the whole frame, so pass the same crop.
    ///
    /// A setting of NaN, which no search or model accepts, comes back as NaN.
    #[cfg(feature = "matching")]
    pub fn resolve_for<P: Pixel>(self, img: impl AsImageView<Pixel = P>) -> f32 {
        match self {
            Contrast::Raw(v) => v,
            Contrast::GrayLevels { .. } => self.value() * SCHARR_FULL_STEP_GAIN,
            Contrast::FractionOfRange(f) => fraction_of(
                f * SCHARR_FULL_STEP_GAIN,
                dynamic_range(&img.as_view(), None),
            ),
        }
    }

    /// The number a caliper or a tracker compares its profile's derivative with, on `img`: in
    /// pixel values, per sample or per pixel as the setting says.
    ///
    /// To measure one image with many calls and [`FractionOfRange`](Self::FractionOfRange),
    /// resolve once and pass [`Raw`](Self::Raw) of the result.
    #[cfg(feature = "measure")]
    pub fn resolve_slope_for<P: Pixel>(self, img: impl AsImageView<Pixel = P>) -> f32 {
        ImageScale::default().slope(self, &img.as_view(), None)
    }

    /// The number: in pixel values, or the fraction. NaN for a full scale that is none, so
    /// that every check of a threshold refuses it.
    pub(crate) fn value(self) -> f32 {
        match self {
            Contrast::Raw(v) | Contrast::FractionOfRange(v) => v,
            Contrast::GrayLevels { levels, full_scale } => {
                if full_scale.is_finite() && full_scale > 0.0 {
                    levels * (full_scale / 255.0)
                } else {
                    f32::NAN
                }
            }
        }
    }

    /// [`value`](Self::value) for the check of a setting, with an error that names a full scale
    /// that is none.
    pub(crate) fn checked_value(self) -> Result<f32, Error> {
        match self {
            Contrast::GrayLevels { full_scale, .. }
                if !(full_scale.is_finite() && full_scale > 0.0) =>
            {
                Err(Error::InvalidConfig(
                    "the full_scale of a threshold in grey levels must be finite and positive",
                ))
            }
            _ => Ok(self.value()),
        }
    }

    /// The setting times `factor`, in the same unit.
    #[cfg(feature = "measure")]
    pub(crate) fn scaled(self, factor: f32) -> Self {
        match self {
            Contrast::Raw(v) => Contrast::Raw(v * factor),
            Contrast::GrayLevels { levels, full_scale } => Contrast::GrayLevels {
                levels: levels * factor,
                full_scale,
            },
            Contrast::FractionOfRange(v) => Contrast::FractionOfRange(v * factor),
        }
    }
}

/// What one image makes of the settings of one call: its range, measured at most once.
#[cfg(feature = "measure")]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ImageScale {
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
            Contrast::Raw(_) | Contrast::GrayLevels { .. } => setting.value(),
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

/// `max − min` over the finite pixels of `img` where `mask` is not 0, in pixel values. A mask of
/// another size than the image hides nothing: the operator that got it refuses it.
fn dynamic_range<P: Pixel>(img: &ImageView<'_, P>, mask: Option<ImageView<'_, u8>>) -> f32 {
    let mask = mask.filter(|m| (m.width(), m.height()) == (img.width(), img.height()));
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    let mut see = |v: f32| {
        // An infinity is no pixel value; `min` and `max` drop a NaN by themselves.
        if v.abs() != f32::INFINITY {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    };
    for y in 0..img.height() {
        let values = img.row(y).iter().map(|v| v.to_f32());
        match mask {
            None => values.for_each(&mut see),
            Some(m) => {
                let kept = values.zip(m.row(y)).filter(|&(_, &m)| m != 0);
                kept.for_each(|(v, _)| see(v));
            }
        }
    }
    if hi > lo { hi - lo } else { 0.0 }
}

#[cfg(all(test, feature = "matching", feature = "measure"))]
mod tests {
    use super::{Contrast, ImageScale};
    use vm_primitives::{AsImageView, Image, ImageView, Pixel};

    fn column<P: Pixel>(values: &[P]) -> Image<P> {
        Image::from_vec(1, values.len(), values.to_vec()).expect("valid image")
    }

    /// 5 grey levels on each full scale, whatever the image holds, and what the matcher makes of
    /// them. A full scale that is none makes a threshold that every check refuses.
    #[test]
    fn grey_levels_follow_the_stated_full_scale() {
        let hot = column(&[0_u16, 65_535]);
        for (full_scale, want) in [
            (255.0_f32, 5.0_f32),
            (1023.0, 20.058_823),
            (4095.0, 80.294_12),
            (65_535.0, 1285.0),
            (1.0, 5.0 / 255.0),
        ] {
            let five = Contrast::GrayLevels {
                levels: 5.0,
                full_scale,
            };
            let got = five.resolve_slope_for(&hot);
            assert!((got / want - 1.0).abs() < 1e-6, "{full_scale}: {got}");
            assert_eq!(five.resolve_for(&hot), 16.0 * got);
        }
        assert_eq!(Contrast::gray_levels(5.0).resolve_slope_for(&hot), 5.0);
        for full_scale in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let none = Contrast::GrayLevels {
                levels: 5.0,
                full_scale,
            };
            assert!(none.value().is_nan(), "{full_scale}");
            let why = none.checked_value().expect_err("no full scale").to_string();
            assert!(why.contains("full_scale"), "{why}");
        }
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
        let range = Contrast::FractionOfRange(1.0);
        let of = |mask| ImageScale::default().slope(range, &view.as_view(), mask);
        assert!((of(None) - 699.9).abs() < 1e-3 && (of(Some(mask)) - 0.8).abs() < 1e-6);
    }
}
