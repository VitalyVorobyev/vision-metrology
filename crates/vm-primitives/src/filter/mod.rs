//! Linear, rank, and grayscale morphological filters (ADR-0023) on `u8` and `f32`.
//!
//! - [`box_mean`]: a `(2r+1)²` box mean, rounded half up, exact in integers.
//! - [`binomial`]: binomial smoothing of even order, exact in integers.
//! - [`gaussian`]: Gaussian by σ. The exact truncated FIR is used below σ = 8, and a
//!   three-box cascade above it; its error is stated in ADR-0023.
//! - [`median`]: `O(1)`-per-radius `(2r+1)²` 2-D median on `u8`, exact in integers.
//! - [`erode_gray`], [`dilate_gray`], [`open_gray`], [`close_gray`], [`morph_gradient`],
//!   [`top_hat`], [`black_hat`]: van Herk–Gil-Werman `O(1)`-per-radius `(2r+1)²` grayscale
//!   morphology on `u8`.
//!
//! Every operation comes in a stateless free function, an owned convenience method on
//! [`FilterWorkspace`], and a destination-buffer `*_into` method on [`FilterWorkspace`] that
//! allocates nothing once warmed up to the frame dimensions and filter width (invariant 6).

mod cascade;
mod fir;
mod gaussian;
mod gray_morph;
mod integer;
mod kernel;
mod median;
mod workspace;

use crate::core::{BorderMode, Error, Image, ImageView};

// Crate-internal building blocks for other modules (the pyramid pre-smooth uses the FIR).
pub(crate) use fir::{FirScratch, separable_fir_f32};
pub(crate) use kernel::Kernel1D;
pub use workspace::FilterWorkspace;

/// Box mean of width `2·radius + 1` on `u8`, rounded half up. Each output is
/// `round(sum / (2r+1)²)` over the window, computed exactly in integers.
///
/// Out-of-image samples are resolved by `border`. A `Constant` border supplies its value.
/// Reuse a [`FilterWorkspace`] to avoid allocating scratch per frame.
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `(2·radius + 1)² ≥ 2²²`, the largest window for which
/// the rounding divide is exact.
pub fn box_mean(
    src: &ImageView<'_, u8>,
    radius: usize,
    border: BorderMode<u8>,
) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().box_mean(src, radius, border)
}

/// Binomial smoothing on `u8`: the separable kernel `C(order, k) / 2^order` in each
/// direction, rounded half up. Exact in integers. The kernel has radius `order / 2`.
/// Reuse a [`FilterWorkspace`] to avoid allocating scratch per frame.
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `order` is odd or outside `2..=12`.
pub fn binomial(
    src: &ImageView<'_, u8>,
    order: usize,
    border: BorderMode<u8>,
) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().binomial(src, order, border)
}

/// Gaussian of standard deviation `sigma` (in pixels) on `f32`. Below σ = 8 this is the exact
/// FIR truncated at `ceil(3σ)`; from σ = 8 on it is a three-box cascade.
/// Reuse a [`FilterWorkspace`] to avoid allocating scratch per frame.
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `sigma` is not finite and positive.
pub fn gaussian(
    src: &ImageView<'_, f32>,
    sigma: f64,
    border: BorderMode<f32>,
) -> Result<Image<f32>, Error> {
    FilterWorkspace::new().gaussian(src, sigma, border)
}

/// 2-D `(2·radius + 1)²` median filter on `u8`, computed in constant time per radius using a
/// two-level Perreault–Hébert histogram. Out-of-image samples are resolved by `border`.
/// Reuse a [`FilterWorkspace`] to avoid allocating scratch per frame.
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `radius > 32767`.
pub fn median(
    src: &ImageView<'_, u8>,
    radius: usize,
    border: BorderMode<u8>,
) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().median(src, radius, border)
}

/// Grayscale `(2·radius + 1)²` erosion (box minimum) on `u8`.
/// Reuse a [`FilterWorkspace`] to avoid allocating scratch per frame.
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `radius > 32767`.
pub fn erode_gray(
    src: &ImageView<'_, u8>,
    radius: usize,
    border: BorderMode<u8>,
) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().erode_gray(src, radius, border)
}

/// Grayscale `(2·radius + 1)²` dilation (box maximum) on `u8`.
/// Reuse a [`FilterWorkspace`] to avoid allocating scratch per frame.
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `radius > 32767`.
pub fn dilate_gray(
    src: &ImageView<'_, u8>,
    radius: usize,
    border: BorderMode<u8>,
) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().dilate_gray(src, radius, border)
}

/// Grayscale morphological opening (`dilate(erode(src))`) with a `(2·radius + 1)²` box element.
/// Reuse a [`FilterWorkspace`] to avoid allocating scratch per frame.
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `radius > 32767`.
pub fn open_gray(
    src: &ImageView<'_, u8>,
    radius: usize,
    border: BorderMode<u8>,
) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().open_gray(src, radius, border)
}

/// Grayscale morphological closing (`erode(dilate(src))`) with a `(2·radius + 1)²` box element.
/// Reuse a [`FilterWorkspace`] to avoid allocating scratch per frame.
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `radius > 32767`.
pub fn close_gray(
    src: &ImageView<'_, u8>,
    radius: usize,
    border: BorderMode<u8>,
) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().close_gray(src, radius, border)
}

/// Grayscale morphological gradient (`dilate(src) - erode(src)`) on `u8`.
/// Reuse a [`FilterWorkspace`] to avoid allocating scratch per frame.
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `radius > 32767`.
pub fn morph_gradient(
    src: &ImageView<'_, u8>,
    radius: usize,
    border: BorderMode<u8>,
) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().morph_gradient(src, radius, border)
}

/// White top-hat (`src - open(src)`) on `u8`.
/// Reuse a [`FilterWorkspace`] to avoid allocating scratch per frame.
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `radius > 32767`.
pub fn top_hat(
    src: &ImageView<'_, u8>,
    radius: usize,
    border: BorderMode<u8>,
) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().top_hat(src, radius, border)
}

/// Black top-hat (`close(src) - src`) on `u8`.
/// Reuse a [`FilterWorkspace`] to avoid allocating scratch per frame.
///
/// # Errors
/// Returns [`Error::InvalidConfig`] when `radius > 32767`.
pub fn black_hat(
    src: &ImageView<'_, u8>,
    radius: usize,
    border: BorderMode<u8>,
) -> Result<Image<u8>, Error> {
    FilterWorkspace::new().black_hat(src, radius, border)
}

#[cfg(test)]
mod api_tests {
    use super::*;

    use crate::core::ImageViewMut;
    use integer::{IntScratch, box_mean_into};

    fn img(w: usize, h: usize) -> Image<u8> {
        Image::from_vec(w, h, (0..w * h).map(|i| ((i * 37) % 256) as u8).collect()).unwrap()
    }

    #[test]
    fn public_box_matches_the_internal_kernel() {
        let src = img(20, 11);
        let out = box_mean(&src.as_view(), 2, BorderMode::Clamp).unwrap();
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
    }

    #[test]
    fn public_functions_reject_bad_parameters() {
        let src = img(8, 8);
        assert!(binomial(&src.as_view(), 3, BorderMode::Clamp).is_err());
        assert!(binomial(&src.as_view(), 14, BorderMode::Clamp).is_err());
        assert!(box_mean(&src.as_view(), 1 << 11, BorderMode::Clamp).is_err());
        assert!(median(&src.as_view(), 32_768, BorderMode::Clamp).is_err());
        let f = Image::from_vec(4, 4, vec![1.0f32; 16]).unwrap();
        assert!(gaussian(&f.as_view(), 0.0, BorderMode::Clamp).is_err());
        assert!(gaussian(&f.as_view(), f64::NAN, BorderMode::Clamp).is_err());
    }

    #[test]
    fn public_functions_accept_a_strided_view() {
        // A 6x5 view with stride 9 inside a larger buffer.
        let data: Vec<u8> = (0..9 * 5).map(|i| (i % 251) as u8).collect();
        let view = ImageView::from_slice(6, 5, 9, &data).unwrap();
        let out = binomial(&view, 2, BorderMode::Clamp).unwrap();
        assert_eq!((out.width(), out.height()), (6, 5));
        let contiguous: Vec<u8> = (0..5)
            .flat_map(|y| data[y * 9..y * 9 + 6].to_vec())
            .collect();
        let copy = Image::from_vec(6, 5, contiguous).unwrap();
        assert_eq!(
            out.data(),
            binomial(&copy.as_view(), 2, BorderMode::Clamp)
                .unwrap()
                .data()
        );
    }

    #[test]
    fn workspace_into_matches_free_functions_on_strided_buffers() {
        let (w, h) = (15usize, 11usize);
        let src_u8 = img(w, h);
        let src_f32 = Image::from_vec(w, h, (0..w * h).map(|i| (i % 97) as f32).collect()).unwrap();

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
        ws.box_mean_into(&view_u8, 2, BorderMode::Clamp, &mut dst_u8)
            .unwrap();
        let want_box = box_mean(&src_u8.as_view(), 2, BorderMode::Clamp).unwrap();
        for y in 0..h {
            assert_eq!(dst_u8.as_view().row(y), want_box.as_view().row(y));
        }

        ws.binomial_into(&view_u8, 4, BorderMode::Reflect101, &mut dst_u8)
            .unwrap();
        let want_bin = binomial(&src_u8.as_view(), 4, BorderMode::Reflect101).unwrap();
        for y in 0..h {
            assert_eq!(dst_u8.as_view().row(y), want_bin.as_view().row(y));
        }

        ws.gaussian_into(&view_f32, 2.0, BorderMode::Clamp, &mut dst_f32)
            .unwrap();
        let want_g = gaussian(&src_f32.as_view(), 2.0, BorderMode::Clamp).unwrap();
        for y in 0..h {
            assert_eq!(dst_f32.as_view().row(y), want_g.as_view().row(y));
        }

        ws.median_into(&view_u8, 3, BorderMode::Constant(128), &mut dst_u8)
            .unwrap();
        let want_med = median(&src_u8.as_view(), 3, BorderMode::Constant(128)).unwrap();
        for y in 0..h {
            assert_eq!(dst_u8.as_view().row(y), want_med.as_view().row(y));
        }

        ws.top_hat_into(&view_u8, 2, BorderMode::Reflect101, &mut dst_u8)
            .unwrap();
        let want_top = top_hat(&src_u8.as_view(), 2, BorderMode::Reflect101).unwrap();
        for y in 0..h {
            assert_eq!(dst_u8.as_view().row(y), want_top.as_view().row(y));
        }

        assert!(erode_gray(&src_u8.as_view(), 32_768, BorderMode::Clamp).is_err());
    }

    #[test]
    fn workspace_into_checks_dimensions_and_empty_images() {
        let mut ws = FilterWorkspace::new();
        let src = img(8, 6);
        let mut bad = Image::new_fill(7, 6, 0u8);
        assert!(matches!(
            ws.box_mean_into(&src.as_view(), 1, BorderMode::Clamp, &mut bad.as_view_mut()),
            Err(Error::SizeMismatch { .. })
        ));
        assert!(matches!(
            ws.binomial_into(&src.as_view(), 2, BorderMode::Clamp, &mut bad.as_view_mut()),
            Err(Error::SizeMismatch { .. })
        ));
        assert!(matches!(
            ws.median_into(&src.as_view(), 2, BorderMode::Clamp, &mut bad.as_view_mut()),
            Err(Error::SizeMismatch { .. })
        ));

        let src_f = Image::new_fill(8, 6, 1.0f32);
        let mut bad_f = Image::new_fill(8, 5, 0.0f32);
        assert!(matches!(
            ws.gaussian_into(
                &src_f.as_view(),
                1.5,
                BorderMode::Clamp,
                &mut bad_f.as_view_mut()
            ),
            Err(Error::SizeMismatch { .. })
        ));

        let empty = Image::<u8>::new_fill(0, 0, 0);
        let mut empty_dst = Image::<u8>::new_fill(0, 0, 0);
        ws.box_mean_into(
            &empty.as_view(),
            1,
            BorderMode::Clamp,
            &mut empty_dst.as_view_mut(),
        )
        .unwrap();
    }
}
