//! The correlation of two images at their present place.

use vm_primitives::{AsImageView, Error, ImageView, Pixel};

/// How well two images agree over the pixels that both have, from [`masked_zncc`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct MaskedZncc {
    /// The correlation, from −1 to 1. `None` when an image has the same value at all the
    /// pixels compared, or there is none.
    pub zncc: Option<f64>,
    /// How many pixels were compared.
    pub pixels: usize,
}

/// Zero-mean normalised cross-correlation of two images of one size, pixel by pixel, where both
/// masks are not 0. No mask means the whole image.
///
/// It compares the images as they lie and searches nothing: 1 when one is the other times a
/// gain plus an offset, near 0 when they have nothing in common. It tells whether two views of a
/// plane, such as those of a [`Mosaic`](crate::metric::Mosaic), show the same thing at the same place.
///
/// # Errors
/// - [`Error::SizeMismatch`] when an image or a mask has another size than `a`.
/// - [`Error::Degenerate`] for a NaN or infinite pixel where both masks are not 0.
///
/// # Example
/// ```
/// use vision_metrology::Image;
/// use vision_metrology::corr::masked_zncc;
///
/// let a = Image::from_fn(32, 32, |x, y| ((x * y) % 50) as u8);
/// let brighter = Image::from_fn(32, 32, |x, y| 2 * ((x * y) % 50) as u8 + 30);
/// let half = Image::from_fn(32, 32, |x, _| u8::from(x < 16));
///
/// let same = masked_zncc(&a, &brighter, Some(&half.as_view()), None)?;
/// assert_eq!(same.pixels, 16 * 32);
/// assert!(same.zncc.unwrap() > 0.999_999);
/// # Ok::<(), vision_metrology::Error>(())
/// ```
pub fn masked_zncc<P: Pixel>(
    a: impl AsImageView<Pixel = P>,
    b: impl AsImageView<Pixel = P>,
    mask_a: Option<&ImageView<'_, u8>>,
    mask_b: Option<&ImageView<'_, u8>>,
) -> Result<MaskedZncc, Error> {
    let (a, b) = (a.as_view(), b.as_view());
    let (w, h) = (a.width(), a.height());
    let masks = [mask_a, mask_b];
    let sizes = [Some(&b).map(|v| (v.width(), v.height()))]
        .into_iter()
        .chain(masks.map(|m| m.map(|v| (v.width(), v.height()))));
    for (width, height) in sizes.flatten() {
        if (width, height) != (w, h) {
            return Err(Error::SizeMismatch {
                expected: w * h,
                actual: width * height,
            });
        }
    }
    // Every pair of values, row by row.
    let each = |visit: &mut dyn FnMut(f64, f64)| {
        for y in 0..h {
            let [on_a, on_b] = masks.map(|m| m.map(|m| m.row(y)));
            for (x, (p, q)) in a.row(y).iter().zip(b.row(y)).enumerate() {
                if on_a.is_none_or(|m| m[x] != 0) && on_b.is_none_or(|m| m[x] != 0) {
                    visit(f64::from(p.to_f32()), f64::from(q.to_f32()));
                }
            }
        }
    };
    let (mut pixels, mut sum) = (0usize, [0.0f64; 2]);
    let (mut low, mut high) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    each(&mut |p, q| {
        pixels += 1;
        for (i, v) in [p, q].into_iter().enumerate() {
            sum[i] += v;
            low[i] = low[i].min(v);
            high[i] = high[i].max(v);
        }
    });
    if !sum.iter().all(|v| v.is_finite()) {
        return Err(Error::Degenerate("masked_zncc: a pixel is not finite"));
    }
    // Asked of the values: rounding gives equal ones a spread.
    if !(0..2).all(|i| low[i] < high[i]) {
        return Ok(MaskedZncc { zncc: None, pixels });
    }
    let mean = sum.map(|s| s / pixels as f64);
    let (mut pp, mut qq, mut pq) = (0.0, 0.0, 0.0);
    each(&mut |p, q| {
        let (p, q) = (p - mean[0], q - mean[1]);
        pp += p * p;
        qq += q * q;
        pq += p * q;
    });
    let zncc = (pq / (pp.sqrt() * qq.sqrt())).clamp(-1.0, 1.0);
    Ok(MaskedZncc {
        zncc: Some(zncc),
        pixels,
    })
}
