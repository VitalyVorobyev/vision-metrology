//! Reusable scratch workspace (`FilterWorkspace`) for zero-allocation frame processing.

mod gray_morph;
mod local_stats;

use crate::raster::{AsImageView, BorderMode, Error, Image, ImageView, ImageViewMut, Pixel};

use super::gaussian::{GaussianScratch, gaussian_into};
use super::gray_morph::GrayMorphScratch;
use super::integer::{IntScratch, binomial_into, box_mean_into};
use super::local_stats::LocalStatsScratch;
use super::median::{self, MedianScratch, median_into};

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

fn check_gaussian_sigma(sigma: f32) -> Result<(), Error> {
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

fn contiguous_f32_or_widen<'a, P: Pixel>(
    src: &'a ImageView<'_, P>,
    scratch: &'a mut Vec<f32>,
) -> &'a [f32] {
    if let Some(packed) = src.as_contiguous_slice()
        && let Some(s) = P::as_f32_slice(packed)
    {
        return s;
    }
    let (w, h) = (src.width(), src.height());
    scratch.clear();
    scratch.reserve(w * h);
    for y in 0..h {
        for &p in src.row(y) {
            scratch.push(p.to_f32());
        }
    }
    &scratch[..w * h]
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
/// Both `*_into` (taking an auto-resized `&mut Image`) and `*_into_view` (taking a pre-sized
/// strided [`ImageViewMut`]) perform zero heap allocations once warmed up to the frame dimensions
/// and filter width.
#[derive(Default, Debug)]
pub struct FilterWorkspace {
    pub(super) int: IntScratch,
    gaussian: GaussianScratch,
    median: MedianScratch,
    gray_morph: GrayMorphScratch,
    local_stats: LocalStatsScratch,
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

    /// Exact box mean of width `2·radius + 1` on `u8` with default [`BorderMode::Clamp`],
    /// writing into an auto-resized `dst`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `(2·radius + 1)² ≥ 2²²`.
    pub fn box_mean_into(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        dst: &mut Image<u8>,
    ) -> Result<(), Error> {
        self.box_mean_with_border_into(src, radius, BorderMode::Clamp, dst)
    }

    /// Exact box mean of width `2·radius + 1` on `u8` with explicit `border`,
    /// writing into an auto-resized `dst`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `(2·radius + 1)² ≥ 2²²`.
    pub fn box_mean_with_border_into(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut Image<u8>,
    ) -> Result<(), Error> {
        check_box_radius(radius)?;
        let view = src.as_view();
        dst.resize_zeros(view.width(), view.height());
        self.box_mean_into_view(view, radius, border, &mut dst.as_view_mut())
    }

    /// Exact box mean of width `2·radius + 1` on `u8`, writing into a pre-sized `dst` view.
    ///
    /// Allocates nothing once warmed up to `(src.width(), src.height())` and `radius`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `(2·radius + 1)² ≥ 2²²`, or
    /// [`Error::SizeMismatch`] when `dst` dimensions differ from `src`.
    pub fn box_mean_into_view(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut ImageViewMut<'_, u8>,
    ) -> Result<(), Error> {
        check_box_radius(radius)?;
        let src = src.as_view();
        check_dims(&src, dst)?;
        let (w, h) = (src.width(), src.height());
        if w == 0 || h == 0 {
            return Ok(());
        }
        let src_buf = contiguous_or_gather(&src, &mut self.src_u8);
        let int = &mut self.int;
        with_contiguous_dst(dst, &mut self.dst_u8, |dst_buf| {
            box_mean_into(src_buf, w, h, radius, &border, int, dst_buf);
        });
        Ok(())
    }

    /// Exact box mean of width `2·radius + 1` on `u8` with default [`BorderMode::Clamp`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `(2·radius + 1)² ≥ 2²²`.
    pub fn box_mean(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
    ) -> Result<Image<u8>, Error> {
        self.box_mean_with_border(src, radius, BorderMode::Clamp)
    }

    /// Exact box mean of width `2·radius + 1` on `u8` with explicit `border`, returning an
    /// owned image while reusing internal scratch buffers.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `(2·radius + 1)² ≥ 2²²`.
    pub fn box_mean_with_border(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
    ) -> Result<Image<u8>, Error> {
        let mut out = Image::empty();
        self.box_mean_with_border_into(src, radius, border, &mut out)?;
        Ok(out)
    }

    /// Binomial smoothing on `u8` (even `order` in `2..=12`) with default [`BorderMode::Clamp`],
    /// writing into an auto-resized `dst`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `order` is odd or outside `2..=12`.
    pub fn binomial_into(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        order: usize,
        dst: &mut Image<u8>,
    ) -> Result<(), Error> {
        self.binomial_with_border_into(src, order, BorderMode::Clamp, dst)
    }

    /// Binomial smoothing on `u8` (even `order` in `2..=12`) with explicit `border`,
    /// writing into an auto-resized `dst`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `order` is odd or outside `2..=12`.
    pub fn binomial_with_border_into(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        order: usize,
        border: BorderMode<u8>,
        dst: &mut Image<u8>,
    ) -> Result<(), Error> {
        check_binomial_order(order)?;
        let view = src.as_view();
        dst.resize_zeros(view.width(), view.height());
        self.binomial_into_view(view, order, border, &mut dst.as_view_mut())
    }

    /// Binomial smoothing on `u8` (even `order` in `2..=12`), writing into a pre-sized `dst` view.
    ///
    /// Allocates nothing once warmed up to `(src.width(), src.height())` and `order`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `order` is odd or outside `2..=12`, or
    /// [`Error::SizeMismatch`] when `dst` dimensions differ from `src`.
    pub fn binomial_into_view(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        order: usize,
        border: BorderMode<u8>,
        dst: &mut ImageViewMut<'_, u8>,
    ) -> Result<(), Error> {
        check_binomial_order(order)?;
        let src = src.as_view();
        check_dims(&src, dst)?;
        let (w, h) = (src.width(), src.height());
        if w == 0 || h == 0 {
            return Ok(());
        }
        let src_buf = contiguous_or_gather(&src, &mut self.src_u8);
        let int = &mut self.int;
        with_contiguous_dst(dst, &mut self.dst_u8, |dst_buf| {
            binomial_into(src_buf, w, h, order, &border, int, dst_buf);
        });
        Ok(())
    }

    /// Binomial smoothing on `u8` (even `order` in `2..=12`) with default [`BorderMode::Clamp`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `order` is odd or outside `2..=12`.
    pub fn binomial(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        order: usize,
    ) -> Result<Image<u8>, Error> {
        self.binomial_with_border(src, order, BorderMode::Clamp)
    }

    /// Binomial smoothing on `u8` (even `order` in `2..=12`) with explicit `border`, returning
    /// an owned image while reusing internal scratch buffers.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `order` is odd or outside `2..=12`.
    pub fn binomial_with_border(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        order: usize,
        border: BorderMode<u8>,
    ) -> Result<Image<u8>, Error> {
        let mut out = Image::empty();
        self.binomial_with_border_into(src, order, border, &mut out)?;
        Ok(out)
    }

    /// Gaussian of standard deviation `sigma` (in pixels) on any [`Pixel`] source with
    /// default [`BorderMode::Clamp`], writing `f32` results into an auto-resized `dst`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `sigma` is not finite and positive.
    pub fn gaussian_into<V: AsImageView>(
        &mut self,
        src: V,
        sigma: f32,
        dst: &mut Image<f32>,
    ) -> Result<(), Error>
    where
        V::Pixel: Pixel,
    {
        self.gaussian_with_border_into(src, sigma, BorderMode::Clamp, dst)
    }

    /// Gaussian of standard deviation `sigma` (in pixels) on any [`Pixel`] source with
    /// explicit `border`, writing `f32` results into an auto-resized `dst`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `sigma` is not finite and positive.
    pub fn gaussian_with_border_into<V: AsImageView>(
        &mut self,
        src: V,
        sigma: f32,
        border: BorderMode<f32>,
        dst: &mut Image<f32>,
    ) -> Result<(), Error>
    where
        V::Pixel: Pixel,
    {
        check_gaussian_sigma(sigma)?;
        let view = src.as_view();
        dst.resize_zeros(view.width(), view.height());
        self.gaussian_into_view(view, sigma, border, &mut dst.as_view_mut())
    }

    /// Gaussian of standard deviation `sigma` (in pixels) on any [`Pixel`] source,
    /// writing `f32` results into a pre-sized `dst` view.
    ///
    /// Allocates nothing once warmed up to `(src.width(), src.height())` and the kernel/cascade
    /// radius (including changing `sigma` at the same or smaller radius).
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `sigma` is not finite and positive, or
    /// [`Error::SizeMismatch`] when `dst` dimensions differ from `src`.
    pub fn gaussian_into_view<V: AsImageView>(
        &mut self,
        src: V,
        sigma: f32,
        border: BorderMode<f32>,
        dst: &mut ImageViewMut<'_, f32>,
    ) -> Result<(), Error>
    where
        V::Pixel: Pixel,
    {
        check_gaussian_sigma(sigma)?;
        let src = src.as_view();
        if dst.width() != src.width() || dst.height() != src.height() {
            return Err(Error::SizeMismatch {
                expected: src.width() * src.height(),
                actual: dst.width() * dst.height(),
            });
        }
        let (w, h) = (src.width(), src.height());
        if w == 0 || h == 0 {
            return Ok(());
        }
        let src_buf = contiguous_f32_or_widen(&src, &mut self.src_f32);
        let gaussian = &mut self.gaussian;
        with_contiguous_dst(dst, &mut self.dst_f32, |dst_buf| {
            gaussian_into(src_buf, w, h, f64::from(sigma), &border, gaussian, dst_buf);
        });
        Ok(())
    }

    /// Gaussian of standard deviation `sigma` (in pixels) on any [`Pixel`] source with
    /// default [`BorderMode::Clamp`], returning an `f32` image.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `sigma` is not finite and positive.
    pub fn gaussian<V: AsImageView>(&mut self, src: V, sigma: f32) -> Result<Image<f32>, Error>
    where
        V::Pixel: Pixel,
    {
        self.gaussian_with_border(src, sigma, BorderMode::Clamp)
    }

    /// Gaussian of standard deviation `sigma` (in pixels) on any [`Pixel`] source with
    /// explicit `border`, returning an `f32` image while reusing internal scratch buffers.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `sigma` is not finite and positive.
    pub fn gaussian_with_border<V: AsImageView>(
        &mut self,
        src: V,
        sigma: f32,
        border: BorderMode<f32>,
    ) -> Result<Image<f32>, Error>
    where
        V::Pixel: Pixel,
    {
        let mut out = Image::empty();
        self.gaussian_with_border_into(src, sigma, border, &mut out)?;
        Ok(out)
    }

    /// 2-D `(2·radius + 1)²` median filter on `u8` with default [`BorderMode::Clamp`],
    /// writing into an auto-resized `dst`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn median_into(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        dst: &mut Image<u8>,
    ) -> Result<(), Error> {
        self.median_with_border_into(src, radius, BorderMode::Clamp, dst)
    }

    /// 2-D `(2·radius + 1)²` median filter on `u8` with explicit `border`,
    /// writing into an auto-resized `dst`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn median_with_border_into(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut Image<u8>,
    ) -> Result<(), Error> {
        check_radius_limit(
            radius,
            median::MAX_RADIUS,
            "median radius must be at most 32767",
        )?;
        let view = src.as_view();
        dst.resize_zeros(view.width(), view.height());
        self.median_into_view(view, radius, border, &mut dst.as_view_mut())
    }

    /// 2-D `(2·radius + 1)²` median filter on `u8`, writing into a pre-sized `dst` view.
    ///
    /// Allocates nothing once warmed up to `(src.width(), src.height())` and `radius`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`, or
    /// [`Error::SizeMismatch`] when `dst` dimensions differ from `src`.
    pub fn median_into_view(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut ImageViewMut<'_, u8>,
    ) -> Result<(), Error> {
        check_radius_limit(
            radius,
            median::MAX_RADIUS,
            "median radius must be at most 32767",
        )?;
        let src = src.as_view();
        check_dims(&src, dst)?;
        let (w, h) = (src.width(), src.height());
        if w == 0 || h == 0 {
            return Ok(());
        }
        let src_buf = contiguous_or_gather(&src, &mut self.src_u8);
        let median_scratch = &mut self.median;
        with_contiguous_dst(dst, &mut self.dst_u8, |dst_buf| {
            median_into(src_buf, w, h, radius, &border, median_scratch, dst_buf);
        });
        Ok(())
    }

    /// 2-D `(2·radius + 1)²` median filter on `u8` with default [`BorderMode::Clamp`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn median(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
    ) -> Result<Image<u8>, Error> {
        self.median_with_border(src, radius, BorderMode::Clamp)
    }

    /// 2-D `(2·radius + 1)²` median filter on `u8` with explicit `border`, returning an owned
    /// image while reusing internal scratch buffers.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn median_with_border(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
    ) -> Result<Image<u8>, Error> {
        let mut out = Image::empty();
        self.median_with_border_into(src, radius, border, &mut out)?;
        Ok(out)
    }
}
