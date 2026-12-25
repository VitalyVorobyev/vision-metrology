//! Resampling a source image through a precomputed [`Map`].

use vm_primitives::{
    AsImageView, BorderMode, Error, Image, ImageView, Pixel, sample_bicubic, sample_bilinear,
    sample_nearest,
};

use super::map::Map;

/// Interpolation kernel used when gathering through a [`Map`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Interp {
    /// Round to the nearest source pixel, a tie away from zero. One tap.
    Nearest,
    /// Bilinear blend of the four surrounding source pixels.
    Bilinear,
    /// A cubic through the 4×4 surrounding source pixels, as
    /// [`sample_bicubic`]. It keeps fine texture sharper when an image is turned or enlarged,
    /// and overshoots beside steps; integer results are limited to the range of their type.
    Bicubic,
}

impl Map {
    /// Resample `src` into `dst` through this map.
    ///
    /// `dst.len()` must equal `width() * height()`. Out-of-source taps are
    /// filled from `border`, exactly like any other sampling call in this
    /// library; see [`Map::apply_with_mask`] to also learn *which* pixels
    /// that happened to.
    ///
    /// # Errors
    /// [`Error::SizeMismatch`] if `dst.len() != width() * height()`.
    pub fn apply<P: Pixel>(
        &self,
        src: impl AsImageView<Pixel = P>,
        dst: &mut [P],
        interp: Interp,
        border: BorderMode<P>,
    ) -> Result<(), Error> {
        let src = src.as_view();
        self.gather(&src, dst, None, interp, border)
    }

    /// Resample `src` through this map and return an owned [`Image<P>`].
    ///
    /// Allocates a new destination buffer of size `width() × height()`. For
    /// zero-allocation per-frame warping, reuse a `Vec<P>` with [`Map::apply`].
    ///
    /// # Panics
    /// Cannot panic: destination buffer dimensions match `width() * height()`.
    pub fn apply_image<P: Pixel>(
        &self,
        src: impl AsImageView<Pixel = P>,
        interp: Interp,
        border: BorderMode<P>,
    ) -> Image<P> {
        let mut dst = vec![P::ZERO; self.width() * self.height()];
        self.apply(src, &mut dst, interp, border)
            .expect("allocated buffer matches map size");
        Image::from_vec(self.width(), self.height(), dst).expect("valid image dimensions")
    }

    /// Resample `src` into `dst` through this map, also reporting per-pixel
    /// validity into `mask`.
    ///
    /// `mask[i]` is `255` iff every interpolation tap `dst[i]` read (the one
    /// tap for [`Interp::Nearest`], all four for [`Interp::Bilinear`], all 16 for
    /// [`Interp::Bicubic`]) fell
    /// inside `src`, `0` otherwise — see the [module docs](super) for why
    /// this is the property that matters, not just the destination pixel's
    /// own coordinate.
    ///
    /// `dst.len()` and `mask.len()` must both equal `width() * height()`.
    ///
    /// # Errors
    /// [`Error::SizeMismatch`] if either length is wrong.
    pub fn apply_with_mask<P: Pixel>(
        &self,
        src: impl AsImageView<Pixel = P>,
        dst: &mut [P],
        mask: &mut [u8],
        interp: Interp,
        border: BorderMode<P>,
    ) -> Result<(), Error> {
        let src = src.as_view();
        self.gather(&src, dst, Some(mask), interp, border)
    }

    fn gather<P: Pixel>(
        &self,
        src: &ImageView<'_, P>,
        dst: &mut [P],
        mut mask: Option<&mut [u8]>,
        interp: Interp,
        border: BorderMode<P>,
    ) -> Result<(), Error> {
        let expected = self.coords.len();
        if dst.len() != expected {
            return Err(Error::SizeMismatch {
                expected,
                actual: dst.len(),
            });
        }
        if let Some(m) = mask.as_deref()
            && m.len() != expected
        {
            return Err(Error::SizeMismatch {
                expected,
                actual: m.len(),
            });
        }

        let (sw, sh) = (src.width() as isize, src.height() as isize);

        for (i, p) in self.coords.iter().enumerate() {
            let (value, valid) = if !is_safe_index_coord(p.x, p.y) {
                (oob_fallback(src, p.x, p.y, border), false)
            } else {
                match interp {
                    Interp::Nearest => {
                        let xi = p.x.round() as isize;
                        let yi = p.y.round() as isize;
                        if xi >= 0 && yi >= 0 && xi < sw && yi < sh {
                            // SAFETY: bounds just checked against `src`'s own
                            // dimensions.
                            let v = unsafe { *src.get_unchecked(xi as usize, yi as usize) };
                            (v, true)
                        } else {
                            (sample_nearest(src, p.x, p.y, border), false)
                        }
                    }
                    Interp::Bilinear => {
                        let x0 = p.x.floor() as isize;
                        let y0 = p.y.floor() as isize;
                        let (x1, y1) = (x0 + 1, y0 + 1);
                        if x0 >= 0 && y0 >= 0 && x1 < sw && y1 < sh {
                            let (x0u, y0u, x1u, y1u) =
                                (x0 as usize, y0 as usize, x1 as usize, y1 as usize);
                            let dx = p.x - x0 as f32;
                            let dy = p.y - y0 as f32;
                            // SAFETY: all four taps just checked in bounds.
                            let (p00, p10, p01, p11) = unsafe {
                                (
                                    src.get_unchecked(x0u, y0u).to_f32(),
                                    src.get_unchecked(x1u, y0u).to_f32(),
                                    src.get_unchecked(x0u, y1u).to_f32(),
                                    src.get_unchecked(x1u, y1u).to_f32(),
                                )
                            };
                            let top = p00 * (1.0 - dx) + p10 * dx;
                            let bottom = p01 * (1.0 - dx) + p11 * dx;
                            let blended = top * (1.0 - dy) + bottom * dy;
                            (P::from_f32_sat(blended), true)
                        } else {
                            let blended = sample_bilinear(src, p.x, p.y, border);
                            (P::from_f32_sat(blended), false)
                        }
                    }
                    Interp::Bicubic => {
                        let (x0, y0) = (p.x.floor() as isize, p.y.floor() as isize);
                        let inside = x0 >= 1 && y0 >= 1 && x0 + 2 < sw && y0 + 2 < sh;
                        let blended = sample_bicubic(src, p.x, p.y, border);
                        (P::from_f32_sat(blended), inside)
                    }
                }
            };

            dst[i] = value;
            if let Some(m) = mask.as_deref_mut() {
                m[i] = if valid { 255 } else { 0 };
            }
        }

        Ok(())
    }
}

/// Guard against `NaN`, infinities, and magnitudes that overflow `isize` when rounded/floored.
#[inline]
fn is_safe_index_coord(x: f32, y: f32) -> bool {
    const LIMIT: f32 = 1.0e7;
    x.is_finite() && y.is_finite() && x.abs() <= LIMIT && y.abs() <= LIMIT
}

#[cold]
fn oob_fallback<P: Pixel>(src: &ImageView<'_, P>, x: f32, y: f32, border: BorderMode<P>) -> P {
    match border {
        BorderMode::Constant(v) => v,
        _ => {
            if src.width() == 0 || src.height() == 0 {
                return P::from_f32_sat(0.0);
            }
            let cx = if x.is_nan() {
                0.0
            } else {
                x.clamp(0.0, (src.width() - 1) as f32)
            };
            let cy = if y.is_nan() {
                0.0
            } else {
                y.clamp(0.0, (src.height() - 1) as f32)
            };
            sample_nearest(src, cx, cy, border)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Interp;
    use crate::warp::Map;
    use vm_primitives::{Affine2f, BorderMode, Image, Projective2f};

    /// Destination column 4 is the horizon, `w = 0`: a point at infinity.
    #[test]
    fn a_projective_horizon_is_outside_the_source() {
        let src = Image::from_vec(16, 16, vec![9u8; 256]).expect("valid image");
        let h = Projective2f::from_matrix_unchecked(nalgebra::Matrix3::new(
            1.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.25, 0.0, 1.0,
        ));
        let map = Map::projective(5, 3, &h);
        let (mut dst, mut mask) = (vec![0u8; 15], vec![0u8; 15]);
        map.apply_with_mask(
            &src,
            &mut dst,
            &mut mask,
            Interp::Bilinear,
            BorderMode::Constant(1),
        )
        .expect("apply succeeds");
        for y in 0..3 {
            assert_eq!(mask[y * 5], 255);
            assert_eq!((mask[y * 5 + 4], dst[y * 5 + 4]), (0, 1), "row {y}");
        }
    }

    #[test]
    fn mask_marks_out_of_source_taps_and_nothing_else() {
        // Moved right by 3, so the first three columns lie outside the source.
        let src = Image::new_fill(6, 4, 7u8);
        let m: Affine2f = nalgebra::convert(nalgebra::Translation2::new(-3.0f32, 0.0));
        let map = Map::affine(6, 4, &m);
        let (mut dst, mut mask) = (vec![1u8; 24], vec![1u8; 24]);
        map.apply_with_mask(
            &src,
            &mut dst,
            &mut mask,
            Interp::Nearest,
            BorderMode::Constant(0),
        )
        .expect("its size");
        for (d, m) in dst.chunks(6).zip(mask.chunks(6)) {
            assert_eq!(
                (d, m),
                (&[0, 0, 0, 7, 7, 7][..], &[0, 0, 0, 255, 255, 255][..])
            );
        }
    }

    /// Half a pixel past the last column or row a pixel is missing. The one that follows the last
    /// column in memory belongs to the next row.
    #[test]
    fn a_pixel_past_the_last_column_or_row_is_not_read() {
        let src = Image::from_fn(3, 3, |x, y| (10 + x + 3 * y) as f32);
        let coords = [(2.5, 0.0), (2.5, 2.0), (0.0, 2.5), (2.5, 2.5)];
        let map = Map::from_fn(4, 1, |x, _| coords[x as usize]);
        for (interp, want) in [
            (Interp::Nearest, [0.0; 4]),
            (Interp::Bilinear, [6.0, 9.0, 8.0, 4.5]),
        ] {
            let (mut dst, mut mask) = ([1f32; 4], [1u8; 4]);
            map.apply_with_mask(&src, &mut dst, &mut mask, interp, BorderMode::Constant(0.0))
                .expect("its size");
            assert_eq!((dst, mask), (want, [0; 4]), "{interp:?}");
        }
    }

    /// A cubic image is resampled exactly where all 16 pixels exist, and the mask says where.
    #[test]
    fn bicubic_is_exact_on_a_cubic_and_marks_the_missing_border() {
        let f = |x: f32, y: f32| x * x * x - 20.0 * x * y + 3.0 * y * y;
        let src = Image::from_fn(12, 10, |x, y| f(x as f32, y as f32));
        let map = Map::affine(
            12,
            10,
            &nalgebra::convert(nalgebra::Translation2::new(0.5, 0.25)),
        );
        let (mut dst, mut mask) = (vec![0f32; 120], vec![0u8; 120]);
        map.apply_with_mask(
            &src,
            &mut dst,
            &mut mask,
            Interp::Bicubic,
            BorderMode::Clamp,
        )
        .expect("its size");
        for (i, (&v, &m)) in dst.iter().zip(&mask).enumerate() {
            let (x, y) = (i % 12, i / 12);
            let whole = (1..10).contains(&x) && (1..8).contains(&y);
            assert_eq!(m > 0, whole, "({x}, {y})");
            let want = f(x as f32 + 0.5, y as f32 + 0.25);
            assert!(
                !whole || (v - want).abs() < 1e-3,
                "({x}, {y}): {v}, not {want}"
            );
        }
    }

    #[test]
    fn size_mismatch_is_reported_for_dst_and_mask() {
        let src = Image::new_fill(2, 2, 0u8);
        let map = Map::affine(2, 2, &Affine2f::identity());
        let (interp, border) = (Interp::Nearest, BorderMode::Clamp);
        let (mut whole, mut short) = ([0u8; 4], [0u8; 3]);
        assert!(map.apply(&src, &mut short, interp, border).is_err());
        let got = map.apply_with_mask(&src, &mut whole, &mut short, interp, border);
        assert!(got.is_err());
    }

    #[test]
    fn non_finite_and_huge_coords_do_not_overflow() {
        let src = Image::from_vec(2, 2, vec![10u8, 20, 30, 40]).expect("valid image");
        let coords = [
            (f32::INFINITY, 0.0),
            (f32::NEG_INFINITY, 0.0),
            (f32::NAN, f32::NAN),
            (f32::MAX, f32::MIN),
        ];
        let map = Map::from_fn(4, 1, |x, _| coords[x as usize]);
        for interp in [Interp::Nearest, Interp::Bilinear, Interp::Bicubic] {
            let mut dst = vec![0u8; 4];
            let mut mask = vec![255u8; 4];
            map.apply_with_mask(&src, &mut dst, &mut mask, interp, BorderMode::Constant(99))
                .expect("constant border handles non-finite coords");
            assert_eq!(dst, [99, 99, 99, 99]);
            assert_eq!(mask, [0, 0, 0, 0]);

            map.apply_with_mask(&src, &mut dst, &mut mask, interp, BorderMode::Clamp)
                .expect("clamp border handles non-finite coords");
            // The nearest pixel, and the first one where there is no number.
            assert_eq!(dst, [20, 10, 10, 20]);
            assert_eq!(mask, [0, 0, 0, 0]);
        }
    }
}
