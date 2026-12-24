//! What to look at in a frame before measuring on it.

use crate::raster::{AsImageView, Error, ImageView, Pixel};

use super::check_same_size;
use super::histogram::Values;

/// The exposure and the sharpness of an image, from [`check_image`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ImageCheck {
    /// The number of pixels that were looked at.
    pub pixels: usize,
    /// Share of the pixels at or below the black level, from 0 to 1.
    pub clipped_dark: f32,
    /// Share of the pixels at or above the white level, from 0 to 1. An edge between two
    /// clipped regions has lost its shape, and its position with it.
    pub clipped_bright: f32,
    /// Mean grey value.
    pub mean: f32,
    /// The grey value that 1 % of the pixels do not exceed.
    pub percentile_1: f32,
    /// The median grey value.
    pub median: f32,
    /// The grey value that 99 % of the pixels do not exceed.
    pub percentile_99: f32,
    /// The root mean square of the gradient, divided by the standard deviation of the grey
    /// values, in 1/px. `None` for an image of one value, or without a pixel whose four
    /// neighbours count too.
    ///
    /// The gradient is taken by central differences. Dividing makes the number independent of
    /// exposure and gain. It does depend on **the content**: the more edges in view, the
    /// higher. So it says nothing alone. Compare it with the value of a sharp image of the
    /// same scene, and refuse a frame that falls well below. It depends on **noise** too, which
    /// raises it (noise alone has about 1), so a dark, noisy frame can look sharp.
    pub sharpness: Option<f32>,
}

/// Measure clipping, level and sharpness of an image, or of the part that `mask` selects.
///
/// `levels` holds the black and the white level: the values at which the camera stops telling
/// dark from darker and bright from brighter. That is `[0.0, 255.0]` for an 8-bit image, and
/// `[0.0, 4095.0]` for a 12-bit one stored as `u16`.
///
/// # Errors
/// - [`Error::InvalidConfig`] when the levels do not ascend.
/// - [`Error::SizeMismatch`] when the mask has another size.
/// - [`Error::InsufficientData`] when there is no pixel to look at.
/// - [`Error::Degenerate`] when a pixel to look at is not finite.
///
/// # Example
/// ```
/// use vm_primitives::{Image, gaussian};
/// use vm_primitives::prep::check_image;
///
/// // A stripe pattern, overexposed in one quarter.
/// let img = Image::from_fn(80, 80, |x, y| match (x < 40 && y < 40, x / 8 % 2) {
///     (true, _) => 255u8,
///     (_, stripe) => 60 + 100 * stripe as u8,
/// });
/// let check = check_image(&img, [0.0, 255.0], None)?;
/// assert_eq!((check.clipped_dark, check.clipped_bright), (0.0, 0.25));
///
/// let blurred = check_image(&gaussian(&img, 2.0)?, [0.0, 255.0], None)?;
/// assert!(blurred.sharpness < check.sharpness);
/// # Ok::<(), vm_primitives::Error>(())
/// ```
pub fn check_image<P: Pixel>(
    img: impl AsImageView<Pixel = P>,
    levels: [f32; 2],
    mask: Option<&ImageView<'_, u8>>,
) -> Result<ImageCheck, Error> {
    let [black, white] = levels;
    // Not `black >= white`: a NaN must fail too.
    let ascending = black < white;
    if !ascending {
        return Err(Error::InvalidConfig(
            "the white level must be above the black level",
        ));
    }
    let img = img.as_view();
    if let Some(m) = mask {
        check_same_size(&img, m)?;
    }
    let mut values = Values::of(&img, mask)?;

    let n = values.count();
    let (mut dark, mut bright, mut sum) = (0u64, 0u64, 0.0f64);
    values.for_each(|v, times| {
        dark += if v <= black { times } else { 0 };
        bright += if v >= white { times } else { 0 };
        sum += f64::from(v) * times as f64;
    });
    if !sum.is_finite() {
        return Err(Error::Degenerate("a counted pixel is not finite"));
    }
    let mean = sum / n as f64;
    let mut squares = 0.0f64;
    values.for_each(|v, times| {
        let d = f64::from(v) - mean;
        squares += d * d * times as f64;
    });
    let gradient = mean_square_gradient(&img, mask);
    let variance = squares / n as f64;
    let share = |k: u64| (k as f64 / n as f64) as f32;
    Ok(ImageCheck {
        pixels: n as usize,
        clipped_dark: share(dark),
        clipped_bright: share(bright),
        mean: mean as f32,
        percentile_1: values.percentile(1.0)?,
        median: values.percentile(50.0)?,
        percentile_99: values.percentile(99.0)?,
        sharpness: gradient
            .filter(|_| variance > 0.0)
            .map(|g| (g / variance).sqrt() as f32),
    })
}

/// The mean of `gx² + gy²` over the pixels that count with all four neighbours.
fn mean_square_gradient<P: Pixel>(
    img: &ImageView<'_, P>,
    mask: Option<&ImageView<'_, u8>>,
) -> Option<f64> {
    let (w, h) = (img.width(), img.height());
    if w < 3 || h < 3 {
        return None;
    }
    let (mut sum, mut n) = (0.0f64, 0usize);
    for y in 1..h - 1 {
        let [above, row, below] = [y - 1, y, y + 1].map(|y| img.row(y));
        let square = |a: P, b: P| {
            let d = f64::from(a.to_f32()) - f64::from(b.to_f32());
            d * d
        };
        let along = row.windows(3).map(|r| square(r[2], r[0]));
        let across = below[1..]
            .iter()
            .zip(&above[1..])
            .map(|(&b, &a)| square(b, a));
        let squares = along.zip(across).map(|(x, y)| x + y);
        match mask.map(|m| [y - 1, y, y + 1].map(|y| m.row(y))) {
            None => {
                sum += squares.sum::<f64>();
                n += w - 2;
            }
            Some([a, r, b]) => {
                let counts = r.windows(3).zip(a[1..].iter().zip(&b[1..]));
                for (s, (r, (&a, &b))) in squares.zip(counts) {
                    if a > 0 && b > 0 && r.iter().all(|&v| v > 0) {
                        sum += s;
                        n += 1;
                    }
                }
            }
        }
    }
    (n > 0).then(|| sum / (4 * n) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::gaussian;
    use crate::raster::Image;

    /// Vertical stripes with a sine profile: the gradient and the deviation are known.
    #[test]
    fn the_sharpness_of_a_sine_is_its_frequency() {
        for period in [8.0f64, 16.0, 40.0] {
            let step = std::f64::consts::TAU / period;
            let img = Image::from_fn(162, 20, |x, _| {
                (100.0 + 50.0 * (step * x as f64).sin()) as f32
            });
            let got = check_image(&img, [0.0, 255.0], None).unwrap();
            let sharpness = got.sharpness.expect("a pattern");
            // Of a central difference: sin(ω)/ω of the derivative, up to the window's ends.
            assert!((f64::from(sharpness) - step.sin()).abs() < 0.01 * step);
            assert!((got.mean - 100.0).abs() < 1.0);
        }
    }

    #[test]
    fn sharpness_ignores_exposure_and_falls_with_blur() {
        let img = Image::from_fn(60, 50, |x, y| (((x / 5 + y / 7) % 3) * 40) as f32 + 20.0);
        let sharpness = |img: &Image<f32>| {
            let check = check_image(img, [0.0, 255.0], None).unwrap();
            check.sharpness.expect("a pattern")
        };
        let base = sharpness(&img);
        let lit = Image::from_fn(60, 50, |x, y| 1.5 * img.data()[y * 60 + x] + 7.0);
        assert!((sharpness(&lit) / base - 1.0).abs() < 1e-5);
        let mut last = base;
        for sigma in [0.7, 1.5, 3.0] {
            let blurred = sharpness(&gaussian(&img, sigma).unwrap());
            assert!(blurred < last, "{blurred} after {last}");
            last = blurred;
        }
    }

    #[test]
    fn only_the_masked_pixels_count() {
        let mut img = Image::from_fn(20, 10, |x, _| 100 + x as u8);
        let mask = Image::from_fn(20, 10, |x, _| u8::from(x < 10));
        let want = check_image(
            img.as_view().subview(0, 0, 10, 10).unwrap(),
            [0.0, 255.0],
            None,
        );
        img.data_mut()[15] = 255;
        let got = check_image(&img, [0.0, 255.0], Some(&mask.as_view()));
        assert_eq!(got, want);
        let got = got.unwrap();
        assert_eq!((got.pixels, got.mean, got.median), (100, 104.5, 104.0));
    }

    #[test]
    fn small_and_flat_images_have_no_sharpness() {
        for (w, h) in [(1, 1), (1, 9), (9, 1), (2, 2)] {
            let img = Image::from_fn(w, h, |x, y| (x + y) as u8);
            assert_eq!(
                check_image(&img, [0.0, 255.0], None).unwrap().sharpness,
                None
            );
        }
        let flat = check_image(Image::new_fill(9, 9, 255u8), [0.0, 255.0], None).unwrap();
        assert_eq!((flat.sharpness, flat.clipped_bright), (None, 1.0));
    }

    #[test]
    fn bad_input_is_refused() {
        let img = Image::from_vec(3, 1, vec![1.0f32, f32::INFINITY, f32::NAN]).unwrap();
        for levels in [[0.0, 0.0], [1.0, 0.0], [f32::NAN, 1.0]] {
            let got = check_image(&img, levels, None);
            assert!(matches!(got, Err(Error::InvalidConfig(_))));
        }
        let only = |k: usize| Image::from_fn(3, 1, |x, _| u8::from(x == k));
        for k in [1, 2] {
            let got = check_image(&img, [0.0, 1.0], Some(&only(k).as_view()));
            assert!(matches!(got, Err(Error::Degenerate(_))), "{got:?}");
        }
        assert!(check_image(&img, [0.0, 1.0], Some(&only(0).as_view())).is_ok());
        let none = Error::InsufficientData { need: 1, got: 0 };
        for got in [
            check_image(&img, [0.0, 1.0], Some(&only(7).as_view())),
            check_image(Image::<u8>::zeros(0, 3), [0.0, 1.0], None),
        ] {
            assert_eq!(got, Err(none.clone()));
        }
    }
}
