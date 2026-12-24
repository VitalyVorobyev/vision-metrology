//! Arithmetic on images, pixel by pixel.

use crate::raster::{AsImageView, Error, Image, ImageView, Pixel};

use super::check_same_size;

/// What [`combine_images`] and [`combine_with_value`] do with a pixel `a` and its partner `b`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ImageOp {
    /// `a + b`.
    Add,
    /// `a − b`. In an integer image a negative difference becomes 0: use
    /// [`AbsDiff`](Self::AbsDiff), or subtract `f32` images to keep the sign.
    Subtract,
    /// `|a − b|`.
    AbsDiff,
    /// `a · b`, not rescaled: two 8-bit values above 15 already give 255. Multiply `f32`
    /// images, or an image by a number.
    Multiply,
    /// The smaller of the two.
    Min,
    /// The larger of the two.
    Max,
}

/// `a op b` for every pixel of two images of the same size and pixel type.
///
/// Integer results are exact and limited to the range of the type. In `f32`, a NaN in either
/// image gives a NaN.
///
/// # Errors
/// [`Error::SizeMismatch`] when the images differ in width or height.
///
/// # Example
/// ```
/// use vm_primitives::Image;
/// use vm_primitives::prep::{ImageOp, combine_images};
///
/// let part = Image::from_vec(3, 1, vec![10u8, 200, 90])?;
/// let reference = Image::from_vec(3, 1, vec![12u8, 100, 90])?;
/// let change = combine_images(&part, ImageOp::AbsDiff, &reference)?;
/// assert_eq!(change.data(), [2, 100, 0]);
/// # Ok::<(), vm_primitives::Error>(())
/// ```
pub fn combine_images<P: Pixel>(
    a: impl AsImageView<Pixel = P>,
    op: ImageOp,
    b: impl AsImageView<Pixel = P>,
) -> Result<Image<P>, Error> {
    let (a, b) = (a.as_view(), b.as_view());
    check_same_size(&a, &b)?;
    // One loop per operation, so that the choice is not made for every pixel.
    Ok(match op {
        ImageOp::Add => zip(&a, &b, P::plus),
        ImageOp::Subtract => zip(&a, &b, P::minus),
        ImageOp::AbsDiff => zip(&a, &b, P::distance),
        ImageOp::Multiply => zip(&a, &b, P::times),
        ImageOp::Min => zip(&a, &b, P::smaller),
        ImageOp::Max => zip(&a, &b, P::larger),
    })
}

fn zip<P: Pixel>(
    a: &ImageView<'_, P>,
    b: &ImageView<'_, P>,
    f: impl Fn(P, P) -> P + Copy,
) -> Image<P> {
    let (w, h) = (a.width(), a.height());
    let mut out = Image::zeros(w, h);
    for (y, dst) in out.data_mut().chunks_exact_mut(w.max(1)).enumerate() {
        for ((d, &a), &b) in dst.iter_mut().zip(a.row(y)).zip(b.row(y)) {
            *d = f(a, b);
        }
    }
    out
}

/// `pixel op value` for every pixel of an image.
///
/// `value` need not be a whole number; an integer result is rounded and limited to the range
/// of its type.
///
/// # Errors
/// [`Error::InvalidConfig`] when `value` is not finite.
///
/// # Example
/// ```
/// use vm_primitives::Image;
/// use vm_primitives::prep::{ImageOp, combine_with_value};
///
/// let img = Image::from_vec(3, 1, vec![10u8, 200, 90])?;
/// let limited = combine_with_value(&img, ImageOp::Min, 100.0)?;
/// assert_eq!(limited.data(), [10, 100, 90]);
/// # Ok::<(), vm_primitives::Error>(())
/// ```
pub fn combine_with_value<P: Pixel>(
    img: impl AsImageView<Pixel = P>,
    op: ImageOp,
    value: f32,
) -> Result<Image<P>, Error> {
    if !value.is_finite() {
        return Err(Error::InvalidConfig("the value must be finite"));
    }
    let (img, b) = (img.as_view(), f64::from(value));
    Ok(match op {
        ImageOp::Add => map_levels(&img, |a| a + b),
        ImageOp::Subtract => map_levels(&img, |a| a - b),
        ImageOp::AbsDiff => map_levels(&img, |a| (a - b).abs()),
        ImageOp::Multiply => map_levels(&img, |a| a * b),
        // A NaN pixel fails the comparison and is kept.
        ImageOp::Min => map_levels(&img, |a| if a > b { b } else { a }),
        ImageOp::Max => map_levels(&img, |a| if a < b { b } else { a }),
    })
}

/// `gain · pixel + offset` for every pixel, into any pixel type.
///
/// The type of the result chooses the output: a 12-bit camera image becomes an 8-bit one with
/// a gain of 1/16. The value is computed in `f64` and rounded once. A NaN pixel stays NaN in
/// `f32` and becomes 0 in an integer type.
///
/// # Errors
/// [`Error::InvalidConfig`] when `gain` or `offset` is not finite.
///
/// # Example
/// ```
/// use vm_primitives::Image;
/// use vm_primitives::prep::linear_map;
///
/// let camera = Image::from_vec(3, 1, vec![0u16, 1000, 4095])?;
/// let small: Image<u8> = linear_map(&camera, 1.0 / 16.0, 0.0)?;
/// assert_eq!(small.data(), [0, 63, 255]);
/// # Ok::<(), vm_primitives::Error>(())
/// ```
pub fn linear_map<P: Pixel, T: Pixel>(
    img: impl AsImageView<Pixel = P>,
    gain: f32,
    offset: f32,
) -> Result<Image<T>, Error> {
    if !(gain.is_finite() && offset.is_finite()) {
        return Err(Error::InvalidConfig("gain and offset must be finite"));
    }
    let (gain, offset) = (f64::from(gain), f64::from(offset));
    Ok(map_levels(&img.as_view(), |v| gain * v + offset))
}

/// `f` of every pixel, rounded to `T`.
///
/// An integer image of more pixels than its type has values goes through a table.
pub(super) fn map_levels<P: Pixel, T: Pixel>(
    img: &ImageView<'_, P>,
    f: impl Fn(f64) -> f64,
) -> Image<T> {
    let (w, h) = (img.width(), img.height());
    let table: Option<Vec<T>> = P::LEVELS
        .filter(|&n| n <= w * h)
        .map(|n| (0..n).map(|v| T::from_f64_sat(f(v as f64))).collect());
    let mut out = Image::zeros(w, h);
    for (y, dst) in out.data_mut().chunks_exact_mut(w.max(1)).enumerate() {
        let pairs = dst.iter_mut().zip(img.row(y));
        match &table {
            Some(t) => pairs.for_each(|(d, v)| *d = t[v.level()]),
            None => pairs.for_each(|(d, v)| *d = T::from_f64_sat(f(f64::from(v.to_f32())))),
        }
    }
    out
}

/// Replace every pixel `v` of an integer image by `lut[v]`.
///
/// The table may be shorter than the pixel type's range: 4096 entries serve a 12-bit image
/// stored as `u16`.
///
/// # Errors
/// [`Error::OutOfBounds`] when a pixel has no entry in the table.
///
/// # Example
/// ```
/// use vm_primitives::Image;
/// use vm_primitives::prep::apply_lut;
///
/// // A gamma of 0.5, which brightens the dark half.
/// let gamma: Vec<u8> = (0..256)
///     .map(|v| (255.0 * (v as f32 / 255.0).sqrt()).round() as u8)
///     .collect();
/// let img = Image::from_vec(3, 1, vec![0u8, 64, 255])?;
/// assert_eq!(apply_lut(&img, &gamma)?.data(), [0, 128, 255]);
/// # Ok::<(), vm_primitives::Error>(())
/// ```
pub fn apply_lut<P: Copy + Into<usize>, T: Copy>(
    img: impl AsImageView<Pixel = P>,
    lut: &[T],
) -> Result<Image<T>, Error> {
    let img = img.as_view();
    let (w, h) = (img.width(), img.height());
    let Some(&fill) = lut.first() else {
        return if w * h == 0 {
            Image::from_vec(w, h, Vec::new())
        } else {
            Err(Error::OutOfBounds)
        };
    };
    let mut out = Image::new_fill(w, h, fill);
    let mut missing = false;
    for (y, dst) in out.data_mut().chunks_exact_mut(w.max(1)).enumerate() {
        for (d, &v) in dst.iter_mut().zip(img.row(y)) {
            match lut.get(v.into()) {
                Some(&t) => *d = t,
                None => missing = true,
            }
        }
    }
    if missing {
        return Err(Error::OutOfBounds);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const OPS: [ImageOp; 6] = [
        ImageOp::Add,
        ImageOp::Subtract,
        ImageOp::AbsDiff,
        ImageOp::Multiply,
        ImageOp::Min,
        ImageOp::Max,
    ];

    fn exact(op: ImageOp, a: f64, b: f64) -> f64 {
        match op {
            ImageOp::Add => a + b,
            ImageOp::Subtract => a - b,
            ImageOp::AbsDiff => (a - b).abs(),
            ImageOp::Multiply => a * b,
            ImageOp::Min => a.min(b),
            ImageOp::Max => a.max(b),
        }
    }

    /// Every pair of 8-bit values, and a spread of 16-bit ones up to both ends.
    #[test]
    fn integers_are_exact_and_saturate() {
        let a8 = Image::from_fn(256, 256, |x, _| x as u8);
        let b8 = Image::from_fn(256, 256, |_, y| y as u8);
        let wide = |i: usize| (i * 257) as u16;
        let a16 = Image::from_fn(256, 256, |x, _| wide(x));
        let b16 = Image::from_fn(256, 256, |_, y| wide(y));
        for op in OPS {
            let c8 = combine_images(&a8, op, &b8).unwrap();
            let c16 = combine_images(&a16, op, &b16).unwrap();
            for i in 0..65536 {
                let (x, y) = ((i % 256) as f64, (i / 256) as f64);
                let want = exact(op, x, y).clamp(0.0, 255.0);
                assert_eq!(f64::from(c8.data()[i]), want, "{op:?} {x} {y}");
                let want = exact(op, 257.0 * x, 257.0 * y).clamp(0.0, 65535.0);
                assert_eq!(f64::from(c16.data()[i]), want, "{op:?} {x} {y}, 16 bits");
            }
        }
    }

    /// The table for large images and the direct path for small ones agree with the
    /// definition, on ties and past both ends of the type.
    #[test]
    fn a_value_is_combined_as_defined() {
        for value in [-3.0f32, 0.0, 0.5, 2.5, 100.0, 1e9] {
            for op in OPS {
                for h in [1usize, 2] {
                    let img = Image::from_fn(255, h, |x, y| (x + y) as u8);
                    let got = combine_with_value(&img, op, value).unwrap();
                    for (&v, &g) in img.data().iter().zip(got.data()) {
                        let want = exact(op, f64::from(v), f64::from(value));
                        assert_eq!(g, want.round().clamp(0.0, 255.0) as u8, "{op:?} {v}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_nan_stays_where_it_is() {
        let img = Image::from_vec(3, 1, vec![1.0f32, f32::NAN, 3.0]).unwrap();
        let other = Image::from_vec(3, 1, vec![2.0f32; 3]).unwrap();
        for op in OPS {
            for got in [
                combine_images(&img, op, &other).unwrap(),
                combine_images(&other, op, &img).unwrap(),
                combine_with_value(&img, op, 2.0).unwrap(),
            ] {
                let nan: Vec<bool> = got.data().iter().map(|v| v.is_nan()).collect();
                assert_eq!(nan, [false, true, false], "{op:?}");
            }
            let got = combine_images(&img, op, &other).unwrap();
            assert_eq!(f64::from(got.data()[2]), exact(op, 3.0, 2.0), "{op:?}");
        }
        let bytes: Image<u8> = linear_map(&img, 10.0, 0.0).unwrap();
        assert_eq!(bytes.data(), [10, 0, 30]);
    }

    /// The largest 16-bit values lose nothing on the way, and a tie rounds away from zero.
    #[test]
    fn a_linear_map_rounds_once() {
        let img = Image::from_vec(4, 1, vec![0u16, 1, 5, 65535]).unwrap();
        let half: Image<u16> = linear_map(&img, 0.5, 0.0).unwrap();
        assert_eq!(half.data(), [0, 1, 3, 32768]);
        let turned: Image<u16> = linear_map(&img, -1.0, 65535.0).unwrap();
        assert_eq!(turned.data(), [65535, 65534, 65530, 0]);
        let wide: Image<f32> = linear_map(&img, 2.0, 0.25).unwrap();
        assert_eq!(wide.data(), [0.25, 2.25, 10.25, 131_070.25]);
    }

    #[test]
    fn bad_input_is_refused() {
        let (a, b) = (Image::<u8>::zeros(4, 3), Image::<u8>::zeros(3, 4));
        assert!(matches!(
            combine_images(&a, ImageOp::Add, &b),
            Err(Error::SizeMismatch { .. })
        ));
        for bad in [f32::NAN, f32::INFINITY] {
            assert!(combine_with_value(&a, ImageOp::Add, bad).is_err());
            assert!(linear_map::<_, u8>(&a, bad, 0.0).is_err());
            assert!(linear_map::<_, u8>(&a, 0.0, bad).is_err());
        }
        let beyond = Image::from_vec(2, 1, vec![0u16, 4096]).unwrap();
        assert_eq!(apply_lut(&beyond, &[0u8; 4096]), Err(Error::OutOfBounds));
        assert_eq!(apply_lut(&beyond, &[7u8; 4097]).unwrap().data(), [7, 7]);
        assert!(apply_lut::<_, u8>(&beyond, &[]).is_err());
        assert!(apply_lut::<_, u8>(Image::<u8>::zeros(0, 2), &[]).is_ok());
    }
}
