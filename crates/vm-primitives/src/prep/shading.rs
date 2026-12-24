//! Removing uneven lighting: one gain per pixel, and a dark level where it is known.

use nalgebra::{DMatrix, DVector};

use crate::filter::gaussian_with_border;
use crate::raster::{AsImageView, BorderMode, Error, Image, ImageView, Pixel};

use super::check_same_size;

/// What [`ShadingCorrection::from_image`] takes for the lighting in an image.
///
/// Start with [`Plane`](Self::Plane): a part that no mask hides bends a quadric far more.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum ShadingModel {
    /// The image under a Gaussian of standard deviation `sigma` pixels. It follows lighting of
    /// any shape, and also any part that is not much smaller than `sigma`, which then fades:
    /// take `sigma` at least as large as the largest part, or mask the parts out. Nearer to the
    /// border than about `sigma` it knows only one side of a pixel, and is less exact there.
    Gaussian {
        /// Standard deviation in pixels.
        sigma: f32,
    },
    /// A plane fitted to the grey values by least squares: lighting that falls off to one side.
    /// It leaves lighting that is brightest in the middle as it is.
    Plane,
    /// A quadratic surface fitted by least squares: also lighting that is brightest in the
    /// middle. The parts have to be masked out: a bright one in the middle looks the same.
    Quadric,
}

impl ShadingModel {
    /// A surface fitted to all pixels at once, which may fall below them.
    fn is_fitted(self) -> bool {
        matches!(self, Self::Plane | Self::Quadric)
    }
}

/// A correction for uneven lighting: made once, then applied to every frame.
///
/// Every pixel becomes `(pixel − dark) · gain`, with `gain = level / (flat − dark)` and
/// `level` the mean of `flat − dark`. **What is kept is the mean level:** an evenly bright
/// surface comes out at [`level`](Self::level) everywhere.
///
/// The gain is at most `max_gain`. Where the flat image is darker than `level / max_gain`, such
/// as in a corner that the lens does not light, a larger one would show noise as if it were
/// content. Such pixels are corrected only in part, and [`limited`](Self::limited) counts them.
///
/// # Example
/// ```
/// use vm_primitives::Image;
/// use vm_primitives::prep::ShadingCorrection;
///
/// // The light falls off to the right. A part with a reflectance of one half covers the lower rows.
/// let light = |x: usize| 200.0 - x as f32;
/// let flat = Image::from_fn(100, 20, |x, _| light(x) as u8);
/// let img = Image::from_fn(100, 20, |x, y| {
///     (light(x) * if y < 10 { 1.0 } else { 0.5 }) as u8
/// });
/// let correction = ShadingCorrection::from_flat(&flat, None, 4.0)?;
/// let even = correction.apply(&img)?;
/// assert_eq!(correction.level(), 150.5);
/// assert!((0..100).all(|x| even.data()[x].abs_diff(150) <= 1));
/// assert!((0..100).all(|x| even.data()[1500 + x].abs_diff(75) <= 1));
/// # Ok::<(), vm_primitives::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ShadingCorrection {
    gain: Image<f32>,
    dark: Option<Image<f32>>,
    level: f32,
    limited: usize,
}

impl ShadingCorrection {
    /// A correction from an image of an even surface, `flat`, and one with the light off or
    /// the lens covered, `dark`.
    ///
    /// Average several frames of each: their noise goes into every corrected image. Without
    /// `dark`, the camera's black level is taken as 0; if it is not, dark parts are corrected
    /// too strongly.
    ///
    /// # Errors
    /// - [`Error::InvalidConfig`] when `max_gain` is not finite or is under 1.
    /// - [`Error::SizeMismatch`] when the two images differ in size.
    /// - [`Error::Degenerate`] when a pixel is not finite, or `flat` is on average no brighter
    ///   than `dark`.
    /// - [`Error::InsufficientData`] for an image without pixels.
    pub fn from_flat<P: Pixel>(
        flat: impl AsImageView<Pixel = P>,
        dark: Option<&ImageView<'_, P>>,
        max_gain: f32,
    ) -> Result<Self, Error> {
        check_max_gain(max_gain)?;
        let mut light = widen(&flat.as_view());
        let dark = match dark {
            None => None,
            Some(d) => {
                check_same_size(&flat.as_view(), d)?;
                let d = widen(d);
                for (l, d) in light.data_mut().iter_mut().zip(d.data()) {
                    *l -= d;
                }
                Some(d)
            }
        };
        check_finite(&light)?;
        Self::from_light(light, dark, max_gain)
    }

    /// A correction estimated from the image itself, for when no image of an even surface can
    /// be taken.
    ///
    /// **Mask the parts out.** Only the pixels that `mask` selects are used, and every one of
    /// them is taken for evenly bright background: a part among them counts as lighting, and
    /// the correction then makes the background less even than it was. It is meant for a
    /// background that fills most of the image. Without a mask only small parts, spread over
    /// the image, do little harm.
    ///
    /// The black level is taken as 0. Where the Gaussian reaches no selected pixel nothing is
    /// known, and the gain is 1.
    ///
    /// # Errors
    /// - [`Error::InvalidConfig`] when `max_gain` is not finite or is under 1, or `sigma` is
    ///   not finite and positive.
    /// - [`Error::SizeMismatch`] when the mask has another size.
    /// - [`Error::InsufficientData`] when no pixel is selected.
    /// - [`Error::Degenerate`] when a selected pixel is not finite, when the background is on
    ///   average not above 0, when a fitted plane or quadric is not above 0 in the whole image,
    ///   which is the sign of a part that the mask does not hide, and when too few pixels are
    ///   selected for a Gaussian of this width.
    pub fn from_image<P: Pixel>(
        img: impl AsImageView<Pixel = P>,
        model: ShadingModel,
        mask: Option<&ImageView<'_, u8>>,
        max_gain: f32,
    ) -> Result<Self, Error> {
        check_max_gain(max_gain)?;
        let img = img.as_view();
        if let Some(m) = mask {
            check_same_size(&img, m)?;
        }
        // 1 for a selected pixel; the others are left out and may hold anything.
        let weight = Image::from_fn(img.width(), img.height(), |x, y| {
            f32::from(mask.is_none_or(|m| m.row(y)[x] > 0))
        });
        let mut light = widen(&img);
        for (l, &w) in light.data_mut().iter_mut().zip(weight.data()) {
            if w == 0.0 {
                *l = 0.0;
            }
        }
        check_finite(&light)?;
        if !weight.data().contains(&1.0) {
            return Err(Error::InsufficientData { need: 1, got: 0 });
        }
        let light = match model {
            ShadingModel::Gaussian { sigma } => smooth_selected(&light, &weight, sigma)?,
            ShadingModel::Plane => fit_surface(&light, &weight, 3)?,
            ShadingModel::Quadric => fit_surface(&light, &weight, 6)?,
        };
        // A NaN of the Gaussian is a pixel without light known, and no failure.
        if model.is_fitted() && light.data().iter().any(|&l| l <= 0.0) {
            return Err(Error::Degenerate(
                "the fitted lighting is not above 0 in the whole image: leave the parts out with the mask",
            ));
        }
        Self::from_light(light, None, max_gain)
    }

    /// `light` is `flat − dark`, or the estimated background, NaN where it is not known.
    fn from_light(
        mut light: Image<f32>,
        dark: Option<Image<f32>>,
        max_gain: f32,
    ) -> Result<Self, Error> {
        let known = light.data().iter().filter(|v| !v.is_nan());
        let (sum, n) = known.fold((0.0f64, 0usize), |(s, n), &v| (s + f64::from(v), n + 1));
        if n == 0 {
            return Err(Error::InsufficientData { need: 1, got: 0 });
        }
        let level = sum / n as f64;
        if !(level > 0.0 && level.is_finite()) {
            return Err(Error::Degenerate(
                "the lighting must be finite and on average above 0",
            ));
        }
        let mut limited = 0;
        for l in light.data_mut() {
            let gain = if l.is_nan() {
                1.0
            } else {
                (level / f64::from(l.max(0.0))) as f32
            };
            limited += usize::from(gain > max_gain);
            *l = gain.min(max_gain);
        }
        Ok(Self {
            gain: light,
            dark,
            level: level as f32,
            limited,
        })
    }

    /// The grey value at which an evenly bright surface comes out: the mean of the lighting,
    /// above the dark level.
    pub fn level(&self) -> f32 {
        self.level
    }

    /// How many pixels would need more than `max_gain`, and so are corrected only in part.
    pub fn limited(&self) -> usize {
        self.limited
    }

    /// The gain of every pixel.
    pub fn gain(&self) -> &Image<f32> {
        &self.gain
    }

    /// The corrected image. Integer results are rounded and limited to the range of the type;
    /// a NaN pixel stays NaN in `f32`.
    ///
    /// # Errors
    /// [`Error::SizeMismatch`] when the image has not the size of the correction.
    pub fn apply<P: Pixel>(&self, img: impl AsImageView<Pixel = P>) -> Result<Image<P>, Error> {
        let img = img.as_view();
        check_same_size(&self.gain.as_view(), &img)?;
        let w = img.width();
        let mut out = Image::zeros(w, img.height());
        for (y, dst) in out.data_mut().chunks_exact_mut(w.max(1)).enumerate() {
            let (src, gain) = (img.row(y), &self.gain.data()[y * w..][..w]);
            let pixels = dst.iter_mut().zip(src).zip(gain);
            match &self.dark {
                None => pixels.for_each(|((d, v), g)| *d = P::from_f32_sat(v.to_f32() * g)),
                Some(dark) => pixels
                    .zip(&dark.data()[y * w..][..w])
                    .for_each(|(((d, v), g), k)| *d = P::from_f32_sat((v.to_f32() - k) * g)),
            }
        }
        Ok(out)
    }
}

fn check_max_gain(max_gain: f32) -> Result<(), Error> {
    if max_gain.is_finite() && max_gain >= 1.0 {
        return Ok(());
    }
    Err(Error::InvalidConfig(
        "max_gain must be finite and at least 1",
    ))
}

fn check_finite(img: &Image<f32>) -> Result<(), Error> {
    if img.data().iter().all(|v| v.is_finite()) {
        return Ok(());
    }
    Err(Error::Degenerate("a pixel of the lighting is not finite"))
}

fn widen<P: Pixel>(img: &ImageView<'_, P>) -> Image<f32> {
    Image::from_fn(img.width(), img.height(), |x, y| img.row(y)[x].to_f32())
}

/// The Gaussian mean of the selected pixels around each pixel, NaN where there is none. The
/// image does not continue past its border, so that nothing outside is assumed.
fn smooth_selected(
    light: &Image<f32>,
    weight: &Image<f32>,
    sigma: f32,
) -> Result<Image<f32>, Error> {
    let nothing = BorderMode::Constant(0.0);
    let mut sum = gaussian_with_border(light, sigma, nothing)?;
    let total = gaussian_with_border(weight, sigma, nothing)?;
    for (s, &t) in sum.data_mut().iter_mut().zip(total.data()) {
        // Far above the rounding of the running sums of a wide Gaussian.
        *s = if t > 1e-3 { *s / t } else { f32::NAN };
    }
    if sum.data().iter().all(|v| v.is_nan()) {
        return Err(Error::Degenerate(
            "too few pixels are selected for a Gaussian this wide: lower sigma",
        ));
    }
    Ok(sum)
}

/// The least-squares surface through the selected pixels, at every pixel. `terms` is 3 for a
/// plane and 6 for a quadric, of `1, u, v, u², uv, v²` with `u` and `v` from −1 to 1.
fn fit_surface(light: &Image<f32>, weight: &Image<f32>, terms: usize) -> Result<Image<f32>, Error> {
    const POWERS: [(usize, usize); 6] = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)];
    let (w, h) = (light.width(), light.height());
    let axis = |i: usize, n: usize| (2.0 * i as f64 + 1.0) / n as f64 - 1.0;
    let us: Vec<f64> = (0..w).map(|x| axis(x, w)).collect();
    let powers = &POWERS[..terms];
    let mut a = DMatrix::<f64>::zeros(terms, terms);
    let mut b = DVector::<f64>::zeros(terms);
    for y in 0..h {
        // Along a row `v` is fixed: sums of the powers of `u` are enough.
        let (mut s, mut t) = ([0.0f64; 5], [0.0f64; 3]);
        let row = light.data()[y * w..][..w].iter();
        for ((&z, &k), &u) in row.zip(&weight.data()[y * w..][..w]).zip(&us) {
            if k > 0.0 {
                let z = f64::from(z);
                let u2 = u * u;
                for (s, p) in s.iter_mut().zip([1.0, u, u2, u2 * u, u2 * u2]) {
                    *s += p;
                }
                for (t, p) in t.iter_mut().zip([1.0, u, u2]) {
                    *t += p * z;
                }
            }
        }
        let v = axis(y, h);
        for (i, &(pi, qi)) in powers.iter().enumerate() {
            b[i] += t[pi] * v.powi(qi as i32);
            for (j, &(pj, qj)) in powers.iter().enumerate() {
                a[(i, j)] += s[pi + pj] * v.powi((qi + qj) as i32);
            }
        }
    }
    // The pseudo-inverse: an image or a mask one pixel wide leaves some terms open, and they
    // are then 0.
    let svd = a.svd(true, true);
    let tolerance = 1e-10 * svd.singular_values.max();
    let c = svd
        .solve(&b, tolerance)
        .map_err(|_| Error::Degenerate("the background cannot be fitted"))?;
    let c = |i: usize| if i < terms { c[i] } else { 0.0 };
    let mut out = Image::zeros(w, h);
    for (y, row) in out.data_mut().chunks_exact_mut(w).enumerate() {
        let v = axis(y, h);
        let (c0, c1) = (c(0) + v * (c(2) + v * c(5)), c(1) + v * c(4));
        for (o, &u) in row.iter_mut().zip(&us) {
            *o = (c0 + u * (c1 + u * c(3))) as f32;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 64;
    const H: usize = 48;

    fn light(x: usize, y: usize) -> f32 {
        let (u, v) = (x as f32 / 32.0 - 1.0, y as f32 / 24.0 - 1.0);
        150.0 + 30.0 * u - 20.0 * v - 25.0 * u * u + 10.0 * u * v - 15.0 * v * v
    }

    #[test]
    fn an_even_surface_comes_out_at_the_mean_level() {
        let dark = Image::from_fn(W, H, |x, _| 5.0 + (x % 3) as f32);
        let flat = Image::from_fn(W, H, |x, y| light(x, y) + dark.data()[x]);
        let correction = ShadingCorrection::from_flat(&flat, Some(&dark.as_view()), 10.0).unwrap();
        let mean = (0..W * H).map(|i| light(i % W, i / W)).sum::<f32>() / (W * H) as f32;
        assert!((correction.level() - mean).abs() < 0.01);
        assert_eq!(correction.limited(), 0);
        // Half as bright a surface is half the level.
        for share in [1.0, 0.5] {
            let img = Image::from_fn(W, H, |x, y| share * light(x, y) + dark.data()[x]);
            for v in correction.apply(&img).unwrap().data() {
                assert!((v - share * correction.level()).abs() < 1e-3, "{v}");
            }
        }
    }

    /// The surface fits are exact on what they model, whatever the mask hides.
    #[test]
    fn a_fitted_background_ignores_what_is_masked() {
        let part = |x: usize, y: usize| (20..30).contains(&x) && (10..40).contains(&y);
        let mask = Image::from_fn(W, H, |x, y| u8::from(!part(x, y)));
        let plane = |x: usize, y: usize| 100.0 + x as f32 - 0.5 * y as f32;
        type Light = fn(usize, usize) -> f32;
        let cases: [(ShadingModel, Light); 2] =
            [(ShadingModel::Plane, plane), (ShadingModel::Quadric, light)];
        for (background, light) in cases {
            let img = Image::from_fn(W, H, |x, y| if part(x, y) { f32::NAN } else { light(x, y) });
            let c = ShadingCorrection::from_image(&img, background, Some(&mask.as_view()), 9.0);
            let c = c.unwrap();
            for (i, g) in c.gain().data().iter().enumerate() {
                let want = c.level() / light(i % W, i / W);
                assert!(
                    (g - want).abs() < 1e-4,
                    "{background:?} {i}: {g} not {want}"
                );
            }
        }
    }

    #[test]
    fn a_gaussian_background_flattens_slow_changes() {
        let img = Image::from_fn(W, H, light);
        let c =
            ShadingCorrection::from_image(&img, ShadingModel::Gaussian { sigma: 3.0 }, None, 9.0)
                .unwrap();
        // At the border the Gaussian sees one side of a pixel only: its mean lies 0.8 sigma
        // inwards on each axis, 2.4 px at up to 2.8 levels a pixel, of a light of at least 60.
        for (i, v) in c.apply(&img).unwrap().data().iter().enumerate() {
            let inside = (9..W - 9).contains(&(i % W)) && (9..H - 9).contains(&(i / W));
            let off = (v / c.level() - 1.0).abs();
            assert!(
                off < if inside {
                    0.005
                } else {
                    2.0 * 2.4 * 2.8 / 60.0
                },
                "{off} at {i}"
            );
        }
        // Far from the only selected pixel nothing is known, so nothing is changed.
        let mut mask = Image::<u8>::zeros(W, H);
        mask.data_mut()[0] = 1;
        let sigma = ShadingModel::Gaussian { sigma: 2.0 };
        let c = ShadingCorrection::from_image(&img, sigma, Some(&mask.as_view()), 9.0).unwrap();
        assert_eq!(c.gain().data()[W * H - 1], 1.0);
        assert!((c.level() - light(0, 0)).abs() < 1e-3);
    }

    #[test]
    fn a_dark_corner_is_not_amplified_without_limit() {
        let mut flat = Image::new_fill(10, 10, 100u8);
        (flat.data_mut()[0], flat.data_mut()[1]) = (0, 10);
        let c = ShadingCorrection::from_flat(&flat, None, 4.0).unwrap();
        assert_eq!(
            (c.limited(), c.gain().data()[0], c.gain().data()[1]),
            (2, 4.0, 4.0)
        );
        let out = c.apply(Image::new_fill(10, 10, 100u8)).unwrap();
        assert_eq!((out.data()[0], out.data()[50]), (255, 98));
    }

    /// A bright part in the middle that no mask hides pulls a quadric below 0 in the corners.
    #[test]
    fn a_part_taken_for_lighting_is_refused() {
        let part = |x: usize, y: usize| (x as f32 - 31.5).hypot(y as f32 - 23.5) < 15.0;
        let img = Image::from_fn(W, H, |x, y| if part(x, y) { 160u8 } else { 40 });
        let mask = Image::from_fn(W, H, |x, y| u8::from(!part(x, y)));
        let correct =
            |model, mask: Option<_>| ShadingCorrection::from_image(&img, model, mask, 10.0);
        let got = correct(ShadingModel::Quadric, None);
        assert!(
            matches!(got, Err(Error::Degenerate(why)) if why.contains("mask")),
            "{got:?}"
        );
        for (model, mask) in [
            (ShadingModel::Plane, None),
            (ShadingModel::Plane, Some(&mask.as_view())),
            (ShadingModel::Quadric, Some(&mask.as_view())),
        ] {
            let c = correct(model, mask).unwrap();
            assert!(c.gain().data().iter().all(|g| (g - 1.0).abs() < 1e-4));
        }
    }

    #[test]
    fn a_gaussian_far_wider_than_the_image_is_refused() {
        let img = Image::new_fill(20, 20, 100u8);
        let wide = ShadingModel::Gaussian { sigma: 1000.0 };
        let got = ShadingCorrection::from_image(&img, wide, None, 4.0);
        assert!(matches!(got, Err(Error::Degenerate(why)) if why.contains("sigma")));
    }

    #[test]
    fn small_images_are_corrected() {
        for (w, h) in [(1, 1), (1, 9), (9, 1), (2, 2)] {
            let img = Image::from_fn(w, h, |x, y| 50.0 + x as f32 + 2.0 * y as f32);
            for background in [
                ShadingModel::Plane,
                ShadingModel::Quadric,
                ShadingModel::Gaussian { sigma: 1.0 },
            ] {
                let c = ShadingCorrection::from_image(&img, background, None, 4.0).unwrap();
                let out = c.apply(&img).unwrap();
                assert!(out.data().iter().all(|v| v.is_finite()), "{w}x{h}");
                if background != (ShadingModel::Gaussian { sigma: 1.0 }) {
                    assert!(out.data().iter().all(|v| (v - c.level()).abs() < 1e-3));
                }
            }
        }
    }

    #[test]
    fn bad_input_is_refused() {
        let flat = Image::new_fill(4, 4, 100.0f32);
        let none = Image::<u8>::zeros(4, 4);
        for max_gain in [0.5, f32::NAN, f32::INFINITY] {
            let got = ShadingCorrection::from_flat(&flat, None, max_gain);
            assert!(matches!(got, Err(Error::InvalidConfig(_))));
        }
        for sigma in [0.0, -1.0, f32::NAN] {
            let background = ShadingModel::Gaussian { sigma };
            let got = ShadingCorrection::from_image(&flat, background, None, 4.0);
            assert!(matches!(got, Err(Error::InvalidConfig(_))));
        }
        let mut bad = flat.clone();
        bad.data_mut()[3] = f32::NAN;
        for got in [
            ShadingCorrection::from_flat(&bad, None, 4.0),
            ShadingCorrection::from_flat(&none, None, 4.0),
            ShadingCorrection::from_flat(&flat, Some(&flat.as_view()), 4.0),
            ShadingCorrection::from_image(&bad, ShadingModel::Plane, None, 4.0),
        ] {
            assert!(matches!(got, Err(Error::Degenerate(_))), "{got:?}");
        }
        let got =
            ShadingCorrection::from_image(&flat, ShadingModel::Plane, Some(&none.as_view()), 4.0);
        assert_eq!(got, Err(Error::InsufficientData { need: 1, got: 0 }));
        let c = ShadingCorrection::from_flat(&flat, None, 4.0).unwrap();
        assert!(c.apply(Image::<u8>::zeros(4, 5)).is_err());
    }
}
