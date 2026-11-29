//! Linear and rank filters: exact box, binomial, and 2-D median on `u8`, Gaussian on `f32`.
//!
//! - [`box_mean`]: a `(2r+1)²` box mean, rounded half up, exact in integers.
//! - [`binomial`]: binomial smoothing of even order, exact in integers.
//! - [`gaussian`]: Gaussian by σ. The exact truncated FIR is used below σ = 8, and a
//!   three-box cascade above it; its error is stated in ADR-0023.
//! - [`median`]: `O(1)`-per-radius `(2r+1)²` 2-D median on `u8`, exact in integers.
//!
//! Every operation comes in a stateless free function, an owned convenience method on
//! [`FilterWorkspace`], and a destination-buffer `*_into` method on [`FilterWorkspace`] that
//! allocates nothing once warmed up to the frame dimensions and filter width (invariant 6).

mod cascade;
mod fir;
mod gaussian;
mod integer;
mod kernel;
mod median;

use crate::core::{BorderMode, Error, Image, ImageView, ImageViewMut};

use gaussian::{GaussianScratch, gaussian_into};
use integer::{IntScratch, binomial_into, box_mean_into};
use median::{MedianScratch, median_into};

// Crate-internal building blocks for other modules (the pyramid pre-smooth uses the FIR).
pub(crate) use fir::{FirScratch, separable_fir_f32};
pub(crate) use kernel::Kernel1D;

fn check_dims<T>(src: &ImageView<'_, T>, dst: &ImageViewMut<'_, T>) -> Result<(), Error> {
    if dst.width() != src.width() || dst.height() != src.height() {
        return Err(Error::SizeMismatch {
            expected: src.width() * src.height(),
            actual: dst.width() * dst.height(),
        });
    }
    Ok(())
}

fn check_box_radius(radius: usize) -> Result<(), Error> {
    let win = 2 * radius + 1;
    if win * win >= 1 << 22 {
        return Err(Error::InvalidConfig(
            "box window too large for exact rounding",
        ));
    }
    Ok(())
}

fn check_binomial_order(order: usize) -> Result<(), Error> {
    if !(order.is_multiple_of(2) && (2..=12).contains(&order)) {
        return Err(Error::InvalidConfig(
            "binomial order must be even and in 2..=12",
        ));
    }
    Ok(())
}

fn check_gaussian_sigma(sigma: f64) -> Result<(), Error> {
    if !(sigma.is_finite() && sigma > 0.0) {
        return Err(Error::InvalidConfig("sigma must be finite and > 0"));
    }
    Ok(())
}

fn check_median_radius(radius: usize) -> Result<(), Error> {
    if radius > median::MAX_RADIUS {
        return Err(Error::InvalidConfig("median radius must be at most 32767"));
    }
    Ok(())
}

fn contiguous_or_gather<'a, T: Copy>(
    src: &'a ImageView<'_, T>,
    scratch: &'a mut Vec<T>,
) -> &'a [T] {
    if let Some(s) = src.as_contiguous_slice() {
        return s;
    }
    scratch.clear();
    scratch.reserve(src.width() * src.height());
    for y in 0..src.height() {
        scratch.extend_from_slice(src.row(y));
    }
    &scratch[..src.width() * src.height()]
}

fn with_contiguous_dst<T: Copy + Default>(
    dst: &mut ImageViewMut<'_, T>,
    scratch: &mut Vec<T>,
    f: impl FnOnce(&mut [T]),
) {
    let (w, h) = (dst.width(), dst.height());
    if let Some(s) = dst.as_contiguous_slice_mut() {
        f(s);
    } else {
        scratch.resize(w * h, T::default());
        let buf = &mut scratch[..w * h];
        f(buf);
        for y in 0..h {
            dst.row_mut(y).copy_from_slice(&buf[y * w..(y + 1) * w]);
        }
    }
}

/// Reusable scratch workspace for [`box_mean`], [`binomial`], [`gaussian`], and [`median`].
///
/// Create once and reuse across frames to avoid per-call scratch allocations (invariant 6).
/// The `*_into` methods write into a caller-supplied [`ImageViewMut`] and perform zero heap
/// allocations once warmed up to the frame dimensions and filter radius.
#[derive(Default, Debug)]
pub struct FilterWorkspace {
    int: IntScratch,
    gaussian: GaussianScratch,
    median: MedianScratch,
    src_u8: Vec<u8>,
    dst_u8: Vec<u8>,
    src_f32: Vec<f32>,
    dst_f32: Vec<f32>,
}

impl FilterWorkspace {
    /// Construct an empty workspace; internal buffers grow on demand and are reused across calls.
    pub fn new() -> Self {
        Self::default()
    }

    /// Exact box mean of width `2·radius + 1` on `u8`, rounded half up, writing into `dst`.
    ///
    /// Allocates nothing once warmed up to `(src.width(), src.height())` and `radius`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `(2·radius + 1)² ≥ 2²²`, or
    /// [`Error::SizeMismatch`] when `dst` dimensions differ from `src`.
    pub fn box_mean_into(
        &mut self,
        src: &ImageView<'_, u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut ImageViewMut<'_, u8>,
    ) -> Result<(), Error> {
        check_box_radius(radius)?;
        check_dims(src, dst)?;
        let (w, h) = (src.width(), src.height());
        if w == 0 || h == 0 {
            return Ok(());
        }
        let src_buf = contiguous_or_gather(src, &mut self.src_u8);
        let int = &mut self.int;
        with_contiguous_dst(dst, &mut self.dst_u8, |dst_buf| {
            box_mean_into(src_buf, w, h, radius, &border, int, dst_buf);
        });
        Ok(())
    }

    /// Exact box mean of width `2·radius + 1` on `u8`, returning an owned image while reusing
    /// internal scratch buffers.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `(2·radius + 1)² ≥ 2²²`.
    pub fn box_mean(
        &mut self,
        src: &ImageView<'_, u8>,
        radius: usize,
        border: BorderMode<u8>,
    ) -> Result<Image<u8>, Error> {
        check_box_radius(radius)?;
        let mut out = Image::new_fill(src.width(), src.height(), 0u8);
        self.box_mean_into(src, radius, border, &mut out.as_view_mut())?;
        Ok(out)
    }

    /// Binomial smoothing on `u8` (even `order` in `2..=12`), writing into `dst`.
    ///
    /// Allocates nothing once warmed up to `(src.width(), src.height())` and `order`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `order` is odd or outside `2..=12`, or
    /// [`Error::SizeMismatch`] when `dst` dimensions differ from `src`.
    pub fn binomial_into(
        &mut self,
        src: &ImageView<'_, u8>,
        order: usize,
        border: BorderMode<u8>,
        dst: &mut ImageViewMut<'_, u8>,
    ) -> Result<(), Error> {
        check_binomial_order(order)?;
        check_dims(src, dst)?;
        let (w, h) = (src.width(), src.height());
        if w == 0 || h == 0 {
            return Ok(());
        }
        let src_buf = contiguous_or_gather(src, &mut self.src_u8);
        let int = &mut self.int;
        with_contiguous_dst(dst, &mut self.dst_u8, |dst_buf| {
            binomial_into(src_buf, w, h, order, &border, int, dst_buf);
        });
        Ok(())
    }

    /// Binomial smoothing on `u8` (even `order` in `2..=12`), returning an owned image while
    /// reusing internal scratch buffers.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `order` is odd or outside `2..=12`.
    pub fn binomial(
        &mut self,
        src: &ImageView<'_, u8>,
        order: usize,
        border: BorderMode<u8>,
    ) -> Result<Image<u8>, Error> {
        check_binomial_order(order)?;
        let mut out = Image::new_fill(src.width(), src.height(), 0u8);
        self.binomial_into(src, order, border, &mut out.as_view_mut())?;
        Ok(out)
    }

    /// Gaussian of standard deviation `sigma` (in pixels) on `f32`, writing into `dst`.
    ///
    /// Allocates nothing once warmed up to `(src.width(), src.height())` and the kernel/cascade
    /// radius (including changing `sigma` at the same or smaller radius).
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `sigma` is not finite and positive, or
    /// [`Error::SizeMismatch`] when `dst` dimensions differ from `src`.
    pub fn gaussian_into(
        &mut self,
        src: &ImageView<'_, f32>,
        sigma: f64,
        border: BorderMode<f32>,
        dst: &mut ImageViewMut<'_, f32>,
    ) -> Result<(), Error> {
        check_gaussian_sigma(sigma)?;
        check_dims(src, dst)?;
        let (w, h) = (src.width(), src.height());
        if w == 0 || h == 0 {
            return Ok(());
        }
        let src_buf = contiguous_or_gather(src, &mut self.src_f32);
        let gaussian = &mut self.gaussian;
        with_contiguous_dst(dst, &mut self.dst_f32, |dst_buf| {
            gaussian_into(src_buf, w, h, sigma, &border, gaussian, dst_buf);
        });
        Ok(())
    }

    /// Gaussian of standard deviation `sigma` (in pixels) on `f32`, returning an owned image
    /// while reusing internal scratch buffers.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `sigma` is not finite and positive.
    pub fn gaussian(
        &mut self,
        src: &ImageView<'_, f32>,
        sigma: f64,
        border: BorderMode<f32>,
    ) -> Result<Image<f32>, Error> {
        check_gaussian_sigma(sigma)?;
        let mut out = Image::new_fill(src.width(), src.height(), 0.0f32);
        self.gaussian_into(src, sigma, border, &mut out.as_view_mut())?;
        Ok(out)
    }

    /// 2-D `(2·radius + 1)²` median filter on `u8`, writing into `dst`.
    ///
    /// Allocates nothing once warmed up to `(src.width(), src.height())` and `radius`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`, or
    /// [`Error::SizeMismatch`] when `dst` dimensions differ from `src`.
    pub fn median_into(
        &mut self,
        src: &ImageView<'_, u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut ImageViewMut<'_, u8>,
    ) -> Result<(), Error> {
        check_median_radius(radius)?;
        check_dims(src, dst)?;
        let (w, h) = (src.width(), src.height());
        if w == 0 || h == 0 {
            return Ok(());
        }
        let src_buf = contiguous_or_gather(src, &mut self.src_u8);
        let median_scratch = &mut self.median;
        with_contiguous_dst(dst, &mut self.dst_u8, |dst_buf| {
            median_into(src_buf, w, h, radius, &border, median_scratch, dst_buf);
        });
        Ok(())
    }

    /// 2-D `(2·radius + 1)²` median filter on `u8`, returning an owned image while reusing
    /// internal scratch buffers.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn median(
        &mut self,
        src: &ImageView<'_, u8>,
        radius: usize,
        border: BorderMode<u8>,
    ) -> Result<Image<u8>, Error> {
        check_median_radius(radius)?;
        let mut out = Image::new_fill(src.width(), src.height(), 0u8);
        self.median_into(src, radius, border, &mut out.as_view_mut())?;
        Ok(out)
    }
}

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

#[cfg(test)]
mod api_tests {
    use super::*;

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
