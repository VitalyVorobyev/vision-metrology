//! Reusable scratch workspace (`FilterWorkspace`) for zero-allocation frame processing.

use crate::core::{BorderMode, Error, Image, ImageView, ImageViewMut};

use super::gaussian::{GaussianScratch, gaussian_into};
use super::gray_morph::{
    self, GrayMorphScratch, black_hat_into, close_gray_into, dilate_gray_into, erode_gray_into,
    morph_gradient_into, open_gray_into, top_hat_into,
};
use super::integer::{IntScratch, binomial_into, box_mean_into};
use super::median::{self, MedianScratch, median_into};

type GrayMorphFn =
    fn(&[u8], usize, usize, usize, &BorderMode<u8>, &mut GrayMorphScratch, &mut [u8]);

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

fn check_radius_limit(radius: usize, max: usize, msg: &'static str) -> Result<(), Error> {
    if radius > max {
        return Err(Error::InvalidConfig(msg));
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

/// Reusable scratch workspace for all operators in [`crate::filter`].
///
/// Create once and reuse across frames to avoid per-call scratch allocations (invariant 6).
/// The `*_into` methods write into a caller-supplied [`ImageViewMut`] and perform zero heap
/// allocations once warmed up to the frame dimensions and filter radius.
#[derive(Default, Debug)]
pub struct FilterWorkspace {
    pub(super) int: IntScratch,
    gaussian: GaussianScratch,
    median: MedianScratch,
    gray_morph: GrayMorphScratch,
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

    fn gray_morph_into(
        &mut self,
        src: &ImageView<'_, u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut ImageViewMut<'_, u8>,
        op: GrayMorphFn,
    ) -> Result<(), Error> {
        check_radius_limit(
            radius,
            gray_morph::MAX_RADIUS,
            "morph radius must be at most 32767",
        )?;
        check_dims(src, dst)?;
        let (w, h) = (src.width(), src.height());
        if w == 0 || h == 0 {
            return Ok(());
        }
        let src_buf = contiguous_or_gather(src, &mut self.src_u8);
        let morph_scratch = &mut self.gray_morph;
        with_contiguous_dst(dst, &mut self.dst_u8, |dst_buf| {
            op(src_buf, w, h, radius, &border, morph_scratch, dst_buf);
        });
        Ok(())
    }

    fn gray_morph_owned(
        &mut self,
        src: &ImageView<'_, u8>,
        radius: usize,
        border: BorderMode<u8>,
        op: GrayMorphFn,
    ) -> Result<Image<u8>, Error> {
        check_radius_limit(
            radius,
            gray_morph::MAX_RADIUS,
            "morph radius must be at most 32767",
        )?;
        let mut out = Image::new_fill(src.width(), src.height(), 0u8);
        self.gray_morph_into(src, radius, border, &mut out.as_view_mut(), op)?;
        Ok(out)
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
        check_radius_limit(
            radius,
            median::MAX_RADIUS,
            "median radius must be at most 32767",
        )?;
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
        check_radius_limit(
            radius,
            median::MAX_RADIUS,
            "median radius must be at most 32767",
        )?;
        let mut out = Image::new_fill(src.width(), src.height(), 0u8);
        self.median_into(src, radius, border, &mut out.as_view_mut())?;
        Ok(out)
    }

    /// Grayscale `(2·radius + 1)²` erosion (box minimum) on `u8`, writing into `dst`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`, or
    /// [`Error::SizeMismatch`] when `dst` dimensions differ from `src`.
    pub fn erode_gray_into(
        &mut self,
        src: &ImageView<'_, u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut ImageViewMut<'_, u8>,
    ) -> Result<(), Error> {
        self.gray_morph_into(src, radius, border, dst, erode_gray_into)
    }

    /// Grayscale `(2·radius + 1)²` erosion (box minimum) on `u8`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn erode_gray(
        &mut self,
        src: &ImageView<'_, u8>,
        radius: usize,
        border: BorderMode<u8>,
    ) -> Result<Image<u8>, Error> {
        self.gray_morph_owned(src, radius, border, erode_gray_into)
    }

    /// Grayscale `(2·radius + 1)²` dilation (box maximum) on `u8`, writing into `dst`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`, or
    /// [`Error::SizeMismatch`] when `dst` dimensions differ from `src`.
    pub fn dilate_gray_into(
        &mut self,
        src: &ImageView<'_, u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut ImageViewMut<'_, u8>,
    ) -> Result<(), Error> {
        self.gray_morph_into(src, radius, border, dst, dilate_gray_into)
    }

    /// Grayscale `(2·radius + 1)²` dilation (box maximum) on `u8`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn dilate_gray(
        &mut self,
        src: &ImageView<'_, u8>,
        radius: usize,
        border: BorderMode<u8>,
    ) -> Result<Image<u8>, Error> {
        self.gray_morph_owned(src, radius, border, dilate_gray_into)
    }

    /// Grayscale morphological opening (`dilate(erode(src))`) on `u8`, writing into `dst`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`, or
    /// [`Error::SizeMismatch`] when `dst` dimensions differ from `src`.
    pub fn open_gray_into(
        &mut self,
        src: &ImageView<'_, u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut ImageViewMut<'_, u8>,
    ) -> Result<(), Error> {
        self.gray_morph_into(src, radius, border, dst, open_gray_into)
    }

    /// Grayscale morphological opening (`dilate(erode(src))`) on `u8`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn open_gray(
        &mut self,
        src: &ImageView<'_, u8>,
        radius: usize,
        border: BorderMode<u8>,
    ) -> Result<Image<u8>, Error> {
        self.gray_morph_owned(src, radius, border, open_gray_into)
    }

    /// Grayscale morphological closing (`erode(dilate(src))`) on `u8`, writing into `dst`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`, or
    /// [`Error::SizeMismatch`] when `dst` dimensions differ from `src`.
    pub fn close_gray_into(
        &mut self,
        src: &ImageView<'_, u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut ImageViewMut<'_, u8>,
    ) -> Result<(), Error> {
        self.gray_morph_into(src, radius, border, dst, close_gray_into)
    }

    /// Grayscale morphological closing (`erode(dilate(src))`) on `u8`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn close_gray(
        &mut self,
        src: &ImageView<'_, u8>,
        radius: usize,
        border: BorderMode<u8>,
    ) -> Result<Image<u8>, Error> {
        self.gray_morph_owned(src, radius, border, close_gray_into)
    }

    /// Grayscale morphological gradient (`dilate(src) - erode(src)`) on `u8`, writing into `dst`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`, or
    /// [`Error::SizeMismatch`] when `dst` dimensions differ from `src`.
    pub fn morph_gradient_into(
        &mut self,
        src: &ImageView<'_, u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut ImageViewMut<'_, u8>,
    ) -> Result<(), Error> {
        self.gray_morph_into(src, radius, border, dst, morph_gradient_into)
    }

    /// Grayscale morphological gradient (`dilate(src) - erode(src)`) on `u8`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn morph_gradient(
        &mut self,
        src: &ImageView<'_, u8>,
        radius: usize,
        border: BorderMode<u8>,
    ) -> Result<Image<u8>, Error> {
        self.gray_morph_owned(src, radius, border, morph_gradient_into)
    }

    /// White top-hat (`src - open(src)`) on `u8`, writing into `dst`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`, or
    /// [`Error::SizeMismatch`] when `dst` dimensions differ from `src`.
    pub fn top_hat_into(
        &mut self,
        src: &ImageView<'_, u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut ImageViewMut<'_, u8>,
    ) -> Result<(), Error> {
        self.gray_morph_into(src, radius, border, dst, top_hat_into)
    }

    /// White top-hat (`src - open(src)`) on `u8`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn top_hat(
        &mut self,
        src: &ImageView<'_, u8>,
        radius: usize,
        border: BorderMode<u8>,
    ) -> Result<Image<u8>, Error> {
        self.gray_morph_owned(src, radius, border, top_hat_into)
    }

    /// Black top-hat (`close(src) - src`) on `u8`, writing into `dst`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`, or
    /// [`Error::SizeMismatch`] when `dst` dimensions differ from `src`.
    pub fn black_hat_into(
        &mut self,
        src: &ImageView<'_, u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut ImageViewMut<'_, u8>,
    ) -> Result<(), Error> {
        self.gray_morph_into(src, radius, border, dst, black_hat_into)
    }

    /// Black top-hat (`close(src) - src`) on `u8`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn black_hat(
        &mut self,
        src: &ImageView<'_, u8>,
        radius: usize,
        border: BorderMode<u8>,
    ) -> Result<Image<u8>, Error> {
        self.gray_morph_owned(src, radius, border, black_hat_into)
    }
}
