//! Linear, rank, and grayscale morphological filters (ADR-0023) on `u8` and any [`Pixel`].
//!
//! - [`box_mean`]: a `(2r+1)²` box mean on `u8`, rounded half up, exact in integers.
//! - [`binomial`]: binomial smoothing of even order on `u8`, exact in integers.
//! - [`gaussian`]: Gaussian by σ on any [`Pixel`] (`u8`, `u16`, `f32`), returning `Image<f32>`.
//!   The exact truncated FIR is used below σ = 8, and a three-box cascade above it.
//! - [`median`]: `O(1)`-per-radius `(2r+1)²` 2-D median on `u8`, exact in integers.
//! - [`erode_gray`], [`dilate_gray`], [`open_gray`], [`close_gray`], [`morph_gradient`],
//!   [`top_hat`], [`black_hat`]: van Herk–Gil-Werman `O(1)`-per-radius `(2r+1)²` grayscale
//!   morphology on `u8`.
//! - [`local_stats`]: mean, standard deviation and count of valid pixels over a `(2r+1)²` window on
//!   any [`Pixel`], under an optional mask, at a cost that does not depend on the radius.
//!
//! Primary free functions default to [`BorderMode::Clamp`]; use `*_with_border` for an explicit
//! [`BorderMode`]. Reuse a [`FilterWorkspace`] with `*_into` (auto-resizing `dst: &mut Image`) or
//! `*_into_view` (pre-sized strided [`ImageViewMut`](crate::ImageViewMut)) to allocate nothing once
//! warmed up (invariant 6).

mod cascade;
mod fir;
mod gaussian;
mod gray_morph;
mod integer;
mod kernel;
mod local_stats;
mod median;
mod workspace;

use crate::raster::{AsImageView, BorderMode, Error, Image, ImageView, Pixel};

// Crate-internal building blocks for other modules (the pyramid pre-smooth uses the FIR).
pub(crate) use fir::{FirScratch, separable_fir_f32};
// Binary morphology with a square element is the grey one on 0 and 1.
pub(crate) use gray_morph::{
    GrayMorphScratch, MAX_RADIUS as GRAY_MORPH_MAX_RADIUS, dilate_gray_into,
};
pub(crate) use kernel::Kernel1D;
pub use local_stats::LocalStats;
pub use workspace::FilterWorkspace;

/// Box mean of width `2·radius + 1` on `u8` with default [`BorderMode::Clamp`], rounded half up.
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `(2·radius + 1)² ≥ 2²²`.
pub fn box_mean(src: impl AsImageView<Pixel = u8>, radius: usize) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().box_mean(src, radius)
}

/// Box mean of width `2·radius + 1` on `u8` with explicit `border`, rounded half up.
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `(2·radius + 1)² ≥ 2²²`.
pub fn box_mean_with_border(
    src: impl AsImageView<Pixel = u8>,
    radius: usize,
    border: BorderMode<u8>,
) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().box_mean_with_border(src, radius, border)
}

/// Binomial smoothing on `u8` (`order` even in `2..=12`) with default [`BorderMode::Clamp`].
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `order` is odd or outside `2..=12`.
pub fn binomial(src: impl AsImageView<Pixel = u8>, order: usize) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().binomial(src, order)
}

/// Binomial smoothing on `u8` (`order` even in `2..=12`) with explicit `border`.
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `order` is odd or outside `2..=12`.
pub fn binomial_with_border(
    src: impl AsImageView<Pixel = u8>,
    order: usize,
    border: BorderMode<u8>,
) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().binomial_with_border(src, order, border)
}

/// Gaussian of standard deviation `sigma` (in pixels) on any [`Pixel`] (`u8`, `u16`, `f32`)
/// with default [`BorderMode::Clamp`], returning `Image<f32>`.
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `sigma` is not finite and positive.
pub fn gaussian<V: AsImageView>(src: V, sigma: f32) -> Result<Image<f32>, Error>
where
    V::Pixel: Pixel,
{
    FilterWorkspace::new().gaussian(src, sigma)
}

/// Gaussian of standard deviation `sigma` (in pixels) on any [`Pixel`] (`u8`, `u16`, `f32`)
/// with explicit `border`, returning `Image<f32>`.
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `sigma` is not finite and positive.
pub fn gaussian_with_border<V: AsImageView>(
    src: V,
    sigma: f32,
    border: BorderMode<f32>,
) -> Result<Image<f32>, Error>
where
    V::Pixel: Pixel,
{
    FilterWorkspace::new().gaussian_with_border(src, sigma, border)
}

/// 2-D `(2·radius + 1)²` median filter on `u8` with default [`BorderMode::Clamp`], exact in
/// integers.
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `radius > 32767`.
pub fn median(src: impl AsImageView<Pixel = u8>, radius: usize) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().median(src, radius)
}

/// 2-D `(2·radius + 1)²` median filter on `u8` with explicit `border`, exact in integers.
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `radius > 32767`.
pub fn median_with_border(
    src: impl AsImageView<Pixel = u8>,
    radius: usize,
    border: BorderMode<u8>,
) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().median_with_border(src, radius, border)
}

/// Grayscale `(2·radius + 1)²` erosion (box minimum) on `u8` with default [`BorderMode::Clamp`].
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `radius > 32767`.
pub fn erode_gray(src: impl AsImageView<Pixel = u8>, radius: usize) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().erode_gray(src, radius)
}

/// Grayscale `(2·radius + 1)²` erosion (box minimum) on `u8` with explicit `border`.
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `radius > 32767`.
pub fn erode_gray_with_border(
    src: impl AsImageView<Pixel = u8>,
    radius: usize,
    border: BorderMode<u8>,
) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().erode_gray_with_border(src, radius, border)
}

/// Grayscale `(2·radius + 1)²` dilation (box maximum) on `u8` with default [`BorderMode::Clamp`].
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `radius > 32767`.
pub fn dilate_gray(src: impl AsImageView<Pixel = u8>, radius: usize) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().dilate_gray(src, radius)
}

/// Grayscale `(2·radius + 1)²` dilation (box maximum) on `u8` with explicit `border`.
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `radius > 32767`.
pub fn dilate_gray_with_border(
    src: impl AsImageView<Pixel = u8>,
    radius: usize,
    border: BorderMode<u8>,
) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().dilate_gray_with_border(src, radius, border)
}

/// Grayscale morphological opening (`dilate(erode(src))`) on `u8` with default
/// [`BorderMode::Clamp`].
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `radius > 32767`.
pub fn open_gray(src: impl AsImageView<Pixel = u8>, radius: usize) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().open_gray(src, radius)
}

/// Grayscale morphological opening (`dilate(erode(src))`) on `u8` with explicit `border`.
///
/// [`BorderMode::Constant`] puts the image on an endless plane of that value. The result is what
/// the plane would give inside the image, so opening never raises a pixel.
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `radius > 32767`.
pub fn open_gray_with_border(
    src: impl AsImageView<Pixel = u8>,
    radius: usize,
    border: BorderMode<u8>,
) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().open_gray_with_border(src, radius, border)
}

/// Grayscale morphological closing (`erode(dilate(src))`) on `u8` with default
/// [`BorderMode::Clamp`].
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `radius > 32767`.
pub fn close_gray(src: impl AsImageView<Pixel = u8>, radius: usize) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().close_gray(src, radius)
}

/// Grayscale morphological closing (`erode(dilate(src))`) on `u8` with explicit `border`.
///
/// [`BorderMode::Constant`] puts the image on an endless plane of that value. The result is what
/// the plane would give inside the image, so closing never lowers a pixel.
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `radius > 32767`.
pub fn close_gray_with_border(
    src: impl AsImageView<Pixel = u8>,
    radius: usize,
    border: BorderMode<u8>,
) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().close_gray_with_border(src, radius, border)
}

/// Grayscale morphological gradient (`dilate(src) - erode(src)`) on `u8` with default
/// [`BorderMode::Clamp`].
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `radius > 32767`.
pub fn morph_gradient(
    src: impl AsImageView<Pixel = u8>,
    radius: usize,
) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().morph_gradient(src, radius)
}

/// Grayscale morphological gradient (`dilate(src) - erode(src)`) on `u8` with explicit `border`.
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `radius > 32767`.
pub fn morph_gradient_with_border(
    src: impl AsImageView<Pixel = u8>,
    radius: usize,
    border: BorderMode<u8>,
) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().morph_gradient_with_border(src, radius, border)
}

/// White top-hat (`src - open(src)`) on `u8` with default [`BorderMode::Clamp`].
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `radius > 32767`.
pub fn top_hat(src: impl AsImageView<Pixel = u8>, radius: usize) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().top_hat(src, radius)
}

/// White top-hat (`src - open(src)`) on `u8` with explicit `border`.
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `radius > 32767`.
pub fn top_hat_with_border(
    src: impl AsImageView<Pixel = u8>,
    radius: usize,
    border: BorderMode<u8>,
) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().top_hat_with_border(src, radius, border)
}

/// Black top-hat (`close(src) - src`) on `u8` with default [`BorderMode::Clamp`].
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `radius > 32767`.
pub fn black_hat(src: impl AsImageView<Pixel = u8>, radius: usize) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().black_hat(src, radius)
}

/// Black top-hat (`close(src) - src`) on `u8` with explicit `border`.
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `radius > 32767`.
pub fn black_hat_with_border(
    src: impl AsImageView<Pixel = u8>,
    radius: usize,
    border: BorderMode<u8>,
) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().black_hat_with_border(src, radius, border)
}

/// Mean, standard deviation and count of the valid pixels in a window of `(2·radius + 1)²` pixels
/// around each pixel, on any [`Pixel`] with default [`BorderMode::Clamp`].
///
/// With a `mask` of the size of `src`, only pixels where it is not 0 count. A NaN or infinite pixel
/// never does. The time does not depend on `radius`.
///
/// On `u8` and `u16` the sums are exact and only the last step rounds to `f32`. On `f32` the
/// result differs from the exact one by less than the spacing of `f32` at the brightest pixel in
/// the window, and a flat window has a spread of exactly 0.
///
/// # Errors
/// - [`Error::InvalidConfig`] when `radius > 1023`.
/// - [`Error::SizeMismatch`] when `mask` has another size than `src`.
///
/// # Example
/// ```
/// use vm_primitives::{Image, filter::local_stats};
///
/// // Stripes one pixel wide, 90 and 110, with a flat area on the right.
/// let img = Image::from_fn(40, 20, |x, _| if x >= 20 || x % 2 == 0 { 90u8 } else { 110 });
/// let s = local_stats(&img, 2, None)?;
/// let at = |x: usize| 10 * 40 + x;
/// assert_eq!(s.std.data()[at(30)], 0.0);
/// assert!((s.std.data()[at(10)] - 9.8).abs() < 0.01);
/// assert_eq!(s.count.data()[at(10)], 25);
/// # Ok::<(), vm_primitives::Error>(())
/// ```
pub fn local_stats<V: AsImageView>(
    src: V,
    radius: usize,
    mask: Option<ImageView<'_, u8>>,
) -> Result<LocalStats, Error>
where
    V::Pixel: Pixel,
{
    local_stats_with_border(src, radius, mask, BorderMode::Clamp)
}

/// [`local_stats`] with explicit `border`.
///
/// A pixel that [`BorderMode::Clamp`] or [`BorderMode::Reflect101`] repeats outside the image keeps
/// its mask. The pixels of [`BorderMode::Constant`] are valid.
///
/// # Errors
/// As [`local_stats`].
pub fn local_stats_with_border<V: AsImageView>(
    src: V,
    radius: usize,
    mask: Option<ImageView<'_, u8>>,
    border: BorderMode<V::Pixel>,
) -> Result<LocalStats, Error>
where
    V::Pixel: Pixel,
{
    let mut out = LocalStats::default();
    FilterWorkspace::new().local_stats_into(src, radius, mask, border, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod api_tests {
    use super::*;

    use crate::raster::{ImageView, ImageViewMut};
    use integer::{IntScratch, box_mean_into};

    fn img(w: usize, h: usize) -> Image<u8> {
        Image::from_fn(w, h, |x, y| (((y * w + x) * 37) % 256) as u8)
    }

    #[test]
    fn public_box_matches_the_internal_kernel() {
        let src = img(20, 11);
        let out = box_mean(&src, 2).unwrap();
        let mut want = vec![0u8; 20 * 11];
        box_mean_into(
            src.data(),
            20,
            11,
            2,
            &BorderMode::Clamp,
            &mut IntScratch::default(),
            &mut want,
        );
        assert_eq!(out.data(), &want[..]);
        assert_eq!(
            out.data(),
            box_mean_with_border(&src, 2, BorderMode::Clamp)
                .unwrap()
                .data()
        );
    }

    #[test]
    fn gaussian_accepts_u8_u16_and_f32_and_matches_to_f32() {
        let (w, h) = (18usize, 13usize);
        let src_u8 = img(w, h);
        let src_u16 = Image::from_fn(w, h, |x, y| ((y * 31 + x * 17) % 4096) as u16);

        let g_u8 = gaussian(&src_u8, 1.4).unwrap();
        let g_u8_ref = gaussian(src_u8.to_f32(), 1.4).unwrap();
        assert_eq!(g_u8.data(), g_u8_ref.data());

        let g_u16 = gaussian_with_border(&src_u16, 1.4, BorderMode::Reflect101).unwrap();
        let g_u16_ref =
            gaussian_with_border(src_u16.to_f32(), 1.4, BorderMode::Reflect101).unwrap();
        assert_eq!(g_u16.data(), g_u16_ref.data());
    }

    #[test]
    fn public_functions_reject_bad_parameters() {
        let src = img(8, 8);
        assert!(binomial(&src, 3).is_err());
        assert!(binomial(&src, 14).is_err());
        assert!(box_mean(&src, 1 << 11).is_err());
        assert!(median(&src, 32_768).is_err());
        let f = Image::from_vec(4, 4, vec![1.0f32; 16]).unwrap();
        assert!(gaussian(&f, 0.0).is_err());
        assert!(gaussian(&f, f32::NAN).is_err());
    }

    #[test]
    fn public_functions_accept_a_strided_view() {
        let data: Vec<u8> = (0..9 * 5).map(|i| (i % 251) as u8).collect();
        let view = ImageView::from_slice(6, 5, 9, &data).unwrap();
        let out = binomial(view, 2).unwrap();
        assert_eq!((out.width(), out.height()), (6, 5));
        let contiguous: Vec<u8> = (0..5)
            .flat_map(|y| data[y * 9..y * 9 + 6].to_vec())
            .collect();
        let copy = Image::from_vec(6, 5, contiguous).unwrap();
        assert_eq!(out.data(), binomial(&copy, 2).unwrap().data());
    }

    #[test]
    fn workspace_into_auto_resizes_empty_and_matches_free_functions() {
        let (w, h) = (15usize, 11usize);
        let src_u8 = img(w, h);
        let src_f32 = Image::from_fn(w, h, |x, y| ((y * w + x) % 97) as f32);

        let mut ws = FilterWorkspace::new();
        let mut dst_u8 = Image::empty();
        let mut dst_f32 = Image::empty();

        ws.box_mean_into(&src_u8, 2, &mut dst_u8).unwrap();
        assert_eq!(dst_u8.data(), box_mean(&src_u8, 2).unwrap().data());

        ws.binomial_with_border_into(&src_u8, 4, BorderMode::Reflect101, &mut dst_u8)
            .unwrap();
        assert_eq!(
            dst_u8.data(),
            binomial_with_border(&src_u8, 4, BorderMode::Reflect101)
                .unwrap()
                .data()
        );

        ws.gaussian_into(&src_f32, 2.0, &mut dst_f32).unwrap();
        assert_eq!(dst_f32.data(), gaussian(&src_f32, 2.0).unwrap().data());

        ws.gaussian_into(&src_u8, 2.0, &mut dst_f32).unwrap();
        assert_eq!(dst_f32.data(), gaussian(&src_u8, 2.0).unwrap().data());

        ws.median_with_border_into(&src_u8, 3, BorderMode::Constant(128), &mut dst_u8)
            .unwrap();
        assert_eq!(
            dst_u8.data(),
            median_with_border(&src_u8, 3, BorderMode::Constant(128))
                .unwrap()
                .data()
        );

        ws.top_hat_with_border_into(&src_u8, 2, BorderMode::Reflect101, &mut dst_u8)
            .unwrap();
        assert_eq!(
            dst_u8.data(),
            top_hat_with_border(&src_u8, 2, BorderMode::Reflect101)
                .unwrap()
                .data()
        );

        // Resizing from non-empty back to empty clears destination without error.
        let empty = Image::<u8>::empty();
        ws.box_mean_into(&empty, 1, &mut dst_u8).unwrap();
        assert_eq!((dst_u8.width(), dst_u8.height()), (0, 0));
    }

    #[test]
    fn workspace_into_view_matches_free_functions_on_strided_buffers() {
        let (w, h) = (15usize, 11usize);
        let src_u8 = img(w, h);
        let src_f32 = Image::from_fn(w, h, |x, y| ((y * w + x) % 97) as f32);

        let stride_src = w + 5;
        let stride_dst = w + 7;
        let mut strided_src_u8 = vec![99u8; stride_src * h];
        let mut strided_src_f32 = vec![-1.0f32; stride_src * h];
        for y in 0..h {
            strided_src_u8[y * stride_src..y * stride_src + w]
                .copy_from_slice(src_u8.as_view().row(y));
            strided_src_f32[y * stride_src..y * stride_src + w]
                .copy_from_slice(src_f32.as_view().row(y));
        }
        let view_u8 = ImageView::from_slice(w, h, stride_src, &strided_src_u8).unwrap();
        let view_f32 = ImageView::from_slice(w, h, stride_src, &strided_src_f32).unwrap();

        let mut dst_u8_buf = vec![0u8; stride_dst * h];
        let mut dst_f32_buf = vec![0.0f32; stride_dst * h];
        let mut dst_u8 = ImageViewMut::from_slice_mut(w, h, stride_dst, &mut dst_u8_buf).unwrap();
        let mut dst_f32 = ImageViewMut::from_slice_mut(w, h, stride_dst, &mut dst_f32_buf).unwrap();

        let mut ws = FilterWorkspace::new();
        ws.box_mean_into_view(view_u8, 2, BorderMode::Clamp, &mut dst_u8)
            .unwrap();
        let want_box = box_mean(&src_u8, 2).unwrap();
        for y in 0..h {
            assert_eq!(dst_u8.as_view().row(y), want_box.as_view().row(y));
        }

        ws.gaussian_into_view(view_f32, 2.0, BorderMode::Clamp, &mut dst_f32)
            .unwrap();
        let want_g = gaussian(&src_f32, 2.0).unwrap();
        for y in 0..h {
            assert_eq!(dst_f32.as_view().row(y), want_g.as_view().row(y));
        }

        assert!(erode_gray(&src_u8, 32_768).is_err());
    }

    #[test]
    fn workspace_into_view_checks_dimensions_and_empty_images() {
        let mut ws = FilterWorkspace::new();
        let src = img(8, 6);
        let mut bad = Image::zeros(7, 6);
        assert!(matches!(
            ws.box_mean_into_view(&src, 1, BorderMode::Clamp, &mut bad.as_view_mut()),
            Err(Error::SizeMismatch { .. })
        ));
        assert!(matches!(
            ws.binomial_into_view(&src, 2, BorderMode::Clamp, &mut bad.as_view_mut()),
            Err(Error::SizeMismatch { .. })
        ));
        assert!(matches!(
            ws.median_into_view(&src, 2, BorderMode::Clamp, &mut bad.as_view_mut()),
            Err(Error::SizeMismatch { .. })
        ));

        let src_f = Image::new_fill(8, 6, 1.0f32);
        let mut bad_f = Image::zeros(8, 5);
        assert!(matches!(
            ws.gaussian_into_view(&src_f, 1.5, BorderMode::Clamp, &mut bad_f.as_view_mut()),
            Err(Error::SizeMismatch { .. })
        ));

        let empty = Image::<u8>::empty();
        let mut empty_dst = Image::<u8>::empty();
        ws.box_mean_into_view(&empty, 1, BorderMode::Clamp, &mut empty_dst.as_view_mut())
            .unwrap();
    }
}
