use vm_primitives::{AsImageView, Error, Image, ImageView, Pixel};

use super::light::{self, LightFit};
use super::{ReferenceModel, check_input, is_integer};

/// By how much a pixel must deviate from the reference to be marked: by more than **both** values.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Limit {
    /// Smallest deviation in grey levels of the image. Default: 0.
    ///
    /// Set it to a difference that would not matter anywhere on the part, about 10 for an 8-bit
    /// image. It keeps pixels quiet that happened to vary very little over the good images.
    pub absolute: f32,
    /// Smallest deviation as a multiple of the pixel's spread over the good images. Default: 5.
    pub relative: f32,
}

impl Default for Limit {
    fn default() -> Self {
        Self {
            absolute: 0.0,
            relative: 5.0,
        }
    }
}

/// Settings of a [`SurfaceInspector`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct InspectConfig {
    /// Limit for pixels brighter than the reference. `None` does not look for them.
    pub bright: Option<Limit>,
    /// Limit for pixels darker than the reference. `None` does not look for them.
    pub dark: Option<Limit>,
    /// How far, in pixels along `x` and `y`, the part may lie from the place it was learned at. Default: 0,
    /// at most 4.
    ///
    /// A pixel then deviates only by what lies outside the range of the reference within that
    /// distance, so an edge that is a little off raises nothing. A defect on an edge is seen
    /// less well. Leave it at 0 when the good images already lie as far off as the inspected ones will: the
    /// spread then allows for it.
    pub shift_tolerance: f32,
    /// Fit a gain and an offset to each image before the comparison, for light that changes from image
    /// to image. Default: false.
    ///
    /// Pixels that disagree, such as those of a defect, are left out of the fit. It fails when they
    /// are the larger part of the region, and it hides a change of the whole surface.
    pub fit_light: bool,
    /// Pixels learned from fewer images are not judged. Default: 3, at least 2.
    pub min_images: u32,
}

impl Default for InspectConfig {
    fn default() -> Self {
        Self {
            bright: Some(Limit::default()),
            dark: Some(Limit::default()),
            shift_tolerance: 0.0,
            fit_light: false,
            min_images: 3,
        }
    }
}

impl InspectConfig {
    /// # Errors
    /// [`Error::InvalidConfig`] for a limit that is negative or not finite, a `shift_tolerance`
    /// outside 0 to 4, or `min_images` below 2.
    pub fn validate(&self) -> Result<(), Error> {
        for limit in [self.bright, self.dark].into_iter().flatten() {
            let ok = |v: f32| v.is_finite() && v >= 0.0;
            if !(ok(limit.absolute) && ok(limit.relative)) {
                return Err(Error::InvalidConfig(
                    "the limits of an inspection must be finite and not negative",
                ));
            }
        }
        if !(0.0..=4.0).contains(&self.shift_tolerance) {
            return Err(Error::InvalidConfig("shift_tolerance must be 0 to 4 px"));
        }
        if self.min_images < 2 {
            return Err(Error::InvalidConfig(
                "min_images must be at least 2: one image has no spread",
            ));
        }
        Ok(())
    }
}

/// What a [`SurfaceInspector`] found in one image. All images have the size of the reference.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Inspection {
    /// Difference to the reference in its grey levels, positive where the image is brighter. With a
    /// [`shift_tolerance`](InspectConfig::shift_tolerance), the difference to the nearest value of
    /// the reference within that distance. 0 where a pixel was not judged.
    pub deviation: Image<f32>,
    /// 255 where the image is brighter than the limit allows, 0 elsewhere.
    pub bright: Image<u8>,
    /// 255 where the image is darker than the limit allows, 0 elsewhere.
    pub dark: Image<u8>,
    /// Number of pixels judged. Compare it with the size of your part: a pixel outside the mask, or
    /// one that too few good images covered, is never marked.
    pub judged: usize,
    /// The light that was taken out, with [`fit_light`](InspectConfig::fit_light).
    pub light: Option<LightFit>,
}

impl Inspection {
    /// [`bright`](Self::bright) and [`dark`](Self::dark) together: a scratch is often both.
    pub fn mask(&self) -> Image<u8> {
        let (w, h) = (self.bright.width(), self.bright.height());
        let either = self.bright.data().iter().zip(self.dark.data());
        Image::from_vec(w, h, either.map(|(b, d)| b | d).collect()).expect("same size")
    }
}

/// Compares images with a [`ReferenceModel`] and marks what deviates.
///
/// Build it once from the model and reuse it: the limits per pixel are worked out in advance.
#[derive(Debug, Clone)]
pub struct SurfaceInspector {
    width: usize,
    height: usize,
    config: InspectConfig,
    /// 255 where the reference knows enough to judge.
    judged: Image<u8>,
    /// Mean of the reference, 0 where it does not judge.
    mean: Vec<f32>,
    /// Range of the reference within the shift tolerance, and beyond it by the limits. Infinite where
    /// it does not judge.
    range: Vec<[f32; 2]>,
    limits: Vec<[f32; 2]>,
    light: light::Scratch,
}

impl SurfaceInspector {
    /// Prepares the comparison with `reference`.
    ///
    /// # Errors
    /// - [`Error::InvalidConfig`] when `config` fails [`InspectConfig::validate`].
    /// - [`Error::InsufficientData`] when no pixel was learned from
    ///   [`min_images`](InspectConfig::min_images) images.
    pub fn new(reference: &ReferenceModel, config: &InspectConfig) -> Result<Self, Error> {
        config.validate()?;
        let (w, h) = (reference.width(), reference.height());
        let known = |i: usize| reference.count[i] >= config.min_images;
        let judged = Image::from_fn(w, h, |x, y| 255 * u8::from(known(y * w + x)));
        if judged.data().iter().all(|&v| v == 0) {
            return Err(Error::InsufficientData {
                need: config.min_images as usize,
                got: reference.count.iter().copied().max().unwrap_or(0) as usize,
            });
        }
        let reach = |limit: Option<Limit>, s: f64| match limit {
            Some(l) => f64::from(l.absolute).max(f64::from(l.relative) * s),
            None => f64::INFINITY,
        };
        let mut range = vec![[f32::NEG_INFINITY, f32::INFINITY]; w * h];
        let mut limits = range.clone();
        for i in (0..w * h).filter(|&i| known(i)) {
            let s = reference.spread_at(i).expect("two images or more");
            let [lo, hi] = near(reference, &known, i, f64::from(config.shift_tolerance));
            range[i] = [lo as f32, hi as f32];
            limits[i] = [
                (lo - reach(config.dark, s)) as f32,
                (hi + reach(config.bright, s)) as f32,
            ];
        }
        let mean = |i: usize| {
            if known(i) {
                reference.mean[i] as f32
            } else {
                0.0
            }
        };
        Ok(Self {
            width: w,
            height: h,
            config: config.clone(),
            judged,
            mean: (0..w * h).map(mean).collect(),
            range,
            limits,
            light: light::Scratch::default(),
        })
    }

    /// The settings it was built with.
    pub fn config(&self) -> &InspectConfig {
        &self.config
    }

    /// 255 where the reference can judge a pixel, 0 where it saw too few images.
    pub fn region(&self) -> &Image<u8> {
        &self.judged
    }

    /// Compares `image` with the reference. With a `mask`, only pixels where it is not 0 are
    /// judged.
    ///
    /// The image must show the part where the good images showed it. A part without a defect gives
    /// empty masks, not an error.
    ///
    /// # Errors
    /// - [`Error::SizeMismatch`] when the image or the mask has another size than the reference.
    /// - [`Error::Degenerate`] for a NaN or infinite pixel that the mask does not leave out. With
    ///   [`fit_light`](InspectConfig::fit_light), also when no light turns the reference into the
    ///   image, and [`Error::InsufficientData`] for fewer than 8 pixels to fit it to.
    pub fn inspect<V: AsImageView>(
        &mut self,
        image: V,
        mask: Option<ImageView<'_, u8>>,
    ) -> Result<Inspection, Error>
    where
        V::Pixel: Pixel,
    {
        let image = image.as_view();
        let (w, h) = (self.width, self.height);
        check_input(&image, mask.as_ref(), (w, h))?;
        let light = if self.config.fit_light {
            Some(light::fit(
                &image,
                mask.as_ref(),
                &self.mean,
                self.judged.data(),
                &mut self.light,
            )?)
        } else {
            None
        };
        let mut out = Inspection {
            deviation: Image::zeros(w, h),
            bright: Image::zeros(w, h),
            dark: Image::zeros(w, h),
            judged: 0,
            light,
        };
        // Back to the light of the reference: `(v − offset) / gain`.
        let (a, b) = light.map_or((1.0, 0.0), |l| {
            let inverse = 1.0 / f64::from(l.gain);
            (inverse as f32, (-f64::from(l.offset) * inverse) as f32)
        });
        // Good images that round to one value have no spread, so an integer image is given that of its own rounding.
        let floor = if is_integer::<V::Pixel>() {
            ROUNDING * a
        } else {
            0.0
        };
        let floors = [self.config.dark, self.config.bright]
            .map(|limit| limit.map_or(0.0, |l| l.relative * floor));
        for y in 0..h {
            let at = y * w..(y + 1) * w;
            let rows = Rows {
                floors,
                range: &self.range[at.clone()],
                limits: &self.limits[at.clone()],
                deviation: &mut out.deviation.data_mut()[at.clone()],
                bright: &mut out.bright.data_mut()[at.clone()],
                dark: &mut out.dark.data_mut()[at.clone()],
            };
            let judged = &self.judged.data()[at];
            out.judged += match mask {
                None => judged.iter().filter(|&&j| j != 0).count(),
                Some(m) => (judged.iter().zip(m.row(y)))
                    .filter(|&(&j, &m)| j != 0 && m != 0)
                    .count(),
            };
            match mask {
                None => rows.compare(image.row(y).iter().map(|v| (a * v.to_f32() + b, true))),
                Some(m) => rows.compare(
                    (image.row(y).iter().zip(m.row(y))).map(|(v, &m)| (a * v.to_f32() + b, m != 0)),
                ),
            }
        }
        Ok(out)
    }
}

/// Standard deviation of the rounding to whole grey levels, 1/√12.
const ROUNDING: f32 = 0.288_675_13;

struct Rows<'a> {
    /// Smallest distance of the dark and the bright limit from the range.
    floors: [f32; 2],
    range: &'a [[f32; 2]],
    limits: &'a [[f32; 2]],
    deviation: &'a mut [f32],
    bright: &'a mut [u8],
    dark: &'a mut [u8],
}

impl Rows<'_> {
    #[inline(always)]
    fn compare(self, values: impl Iterator<Item = (f32, bool)>) {
        let reference = self.range.iter().zip(self.limits);
        let marks = self.bright.iter_mut().zip(self.dark);
        let out = self.deviation.iter_mut().zip(marks);
        for (((v, on), (&[lo, hi], &[dark, bright])), (d, (b, k))) in values.zip(reference).zip(out)
        {
            // An unjudged pixel has infinite limits, so nothing here marks it.
            let near = if v < lo { lo } else { v };
            let near = if near > hi { hi } else { near };
            *d = if on { v - near } else { 0.0 };
            *b = if on && v > bright && v > hi + self.floors[1] {
                255
            } else {
                0
            };
            *k = if on && v < dark && v < lo - self.floors[0] {
                255
            } else {
                0
            };
        }
    }
}

/// Smallest and largest value of the reference mean, interpolated bilinearly, within `t` pixels of
/// pixel `i` along `x` and `y`. Pixels that the reference does not know take no part.
fn near(reference: &ReferenceModel, known: &impl Fn(usize) -> bool, i: usize, t: f64) -> [f64; 2] {
    let mean = &reference.mean;
    if t == 0.0 {
        return [mean[i]; 2];
    }
    let (w, h) = (reference.width as isize, reference.height as isize);
    let (x, y) = (i as isize % w, i as isize / w);
    // Between pixel centres the interpolated image is bilinear, so its extremes over the square
    // lie at whole pixels and at the ends.
    let whole = t.floor() as isize;
    let offsets = || {
        (-whole..=whole)
            .map(|k| k as f64)
            .chain([-t, t])
            .map(|d| (d.floor() as isize, d - d.floor()))
    };
    let value = |x: isize, y: isize| -> Option<f64> {
        let j = (y.clamp(0, h - 1) * w + x.clamp(0, w - 1)) as usize;
        known(j).then(|| mean[j])
    };
    let mut out = [mean[i]; 2];
    for (dy, fy) in offsets() {
        for (dx, fx) in offsets() {
            let (mut sum, mut all) = (0.0, true);
            for (ox, oy, weight) in [
                (0, 0, (1.0 - fx) * (1.0 - fy)),
                (1, 0, fx * (1.0 - fy)),
                (0, 1, (1.0 - fx) * fy),
                (1, 1, fx * fy),
            ] {
                if weight > 0.0 {
                    match value(x + dx + ox, y + dy + oy) {
                        Some(v) => sum += weight * v,
                        None => all = false,
                    }
                }
            }
            if all {
                out = [out[0].min(sum), out[1].max(sum)];
            }
        }
    }
    out
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
