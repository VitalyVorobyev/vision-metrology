//! Grayscale morphological operators on `FilterWorkspace`.

use crate::raster::{AsImageView, BorderMode, Error, Image, ImageViewMut};

use super::super::gray_morph::{
    self, GrayMorphScratch, black_hat_into, close_gray_into, dilate_gray_into, erode_gray_into,
    morph_gradient_into, open_gray_into, top_hat_into,
};
use super::{
    FilterWorkspace, check_dims, check_radius_limit, contiguous_or_gather, with_contiguous_dst,
};

type GrayMorphFn =
    fn(&[u8], usize, usize, usize, &BorderMode<u8>, &mut GrayMorphScratch, &mut [u8]);

impl FilterWorkspace {
    fn run_gray_morph_into_view(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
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
        let src = src.as_view();
        check_dims(&src, dst)?;
        let (w, h) = (src.width(), src.height());
        if w == 0 || h == 0 {
            return Ok(());
        }
        let src_buf = contiguous_or_gather(&src, &mut self.src_u8);
        let morph_scratch = &mut self.gray_morph;
        with_contiguous_dst(dst, &mut self.dst_u8, |dst_buf| {
            op(src_buf, w, h, radius, &border, morph_scratch, dst_buf);
        });
        Ok(())
    }

    fn run_gray_morph_into(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut Image<u8>,
        op: GrayMorphFn,
    ) -> Result<(), Error> {
        check_radius_limit(
            radius,
            gray_morph::MAX_RADIUS,
            "morph radius must be at most 32767",
        )?;
        let view = src.as_view();
        dst.resize_zeros(view.width(), view.height());
        self.run_gray_morph_into_view(view, radius, border, &mut dst.as_view_mut(), op)
    }

    fn run_gray_morph_owned(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
        op: GrayMorphFn,
    ) -> Result<Image<u8>, Error> {
        let mut out = Image::empty();
        self.run_gray_morph_into(src, radius, border, &mut out, op)?;
        Ok(out)
    }

    /// Grayscale `(2·radius + 1)²` erosion (box minimum) on `u8` with default [`BorderMode::Clamp`],
    /// writing into an auto-resized `dst`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn erode_gray_into(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        dst: &mut Image<u8>,
    ) -> Result<(), Error> {
        self.erode_gray_with_border_into(src, radius, BorderMode::Clamp, dst)
    }

    /// Grayscale `(2·radius + 1)²` erosion on `u8` with explicit `border`, writing into `dst`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn erode_gray_with_border_into(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut Image<u8>,
    ) -> Result<(), Error> {
        self.run_gray_morph_into(src, radius, border, dst, erode_gray_into)
    }

    /// Grayscale `(2·radius + 1)²` erosion on `u8`, writing into a pre-sized `dst` view.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`, or
    /// [`Error::SizeMismatch`] when `dst` dimensions differ from `src`.
    pub fn erode_gray_into_view(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut ImageViewMut<'_, u8>,
    ) -> Result<(), Error> {
        self.run_gray_morph_into_view(src, radius, border, dst, erode_gray_into)
    }

    /// Grayscale `(2·radius + 1)²` erosion (box minimum) on `u8` with default [`BorderMode::Clamp`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn erode_gray(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
    ) -> Result<Image<u8>, Error> {
        self.erode_gray_with_border(src, radius, BorderMode::Clamp)
    }

    /// Grayscale `(2·radius + 1)²` erosion on `u8` with explicit `border`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn erode_gray_with_border(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
    ) -> Result<Image<u8>, Error> {
        self.run_gray_morph_owned(src, radius, border, erode_gray_into)
    }

    /// Grayscale `(2·radius + 1)²` dilation (box maximum) on `u8` with default [`BorderMode::Clamp`],
    /// writing into an auto-resized `dst`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn dilate_gray_into(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        dst: &mut Image<u8>,
    ) -> Result<(), Error> {
        self.dilate_gray_with_border_into(src, radius, BorderMode::Clamp, dst)
    }

    /// Grayscale `(2·radius + 1)²` dilation on `u8` with explicit `border`, writing into `dst`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn dilate_gray_with_border_into(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut Image<u8>,
    ) -> Result<(), Error> {
        self.run_gray_morph_into(src, radius, border, dst, dilate_gray_into)
    }

    /// Grayscale `(2·radius + 1)²` dilation on `u8`, writing into a pre-sized `dst` view.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`, or
    /// [`Error::SizeMismatch`] when `dst` dimensions differ from `src`.
    pub fn dilate_gray_into_view(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut ImageViewMut<'_, u8>,
    ) -> Result<(), Error> {
        self.run_gray_morph_into_view(src, radius, border, dst, dilate_gray_into)
    }

    /// Grayscale `(2·radius + 1)²` dilation (box maximum) on `u8` with default [`BorderMode::Clamp`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn dilate_gray(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
    ) -> Result<Image<u8>, Error> {
        self.dilate_gray_with_border(src, radius, BorderMode::Clamp)
    }

    /// Grayscale `(2·radius + 1)²` dilation on `u8` with explicit `border`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn dilate_gray_with_border(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
    ) -> Result<Image<u8>, Error> {
        self.run_gray_morph_owned(src, radius, border, dilate_gray_into)
    }

    /// Grayscale morphological opening (`dilate(erode(src))`) on `u8` with default
    /// [`BorderMode::Clamp`], writing into an auto-resized `dst`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn open_gray_into(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        dst: &mut Image<u8>,
    ) -> Result<(), Error> {
        self.open_gray_with_border_into(src, radius, BorderMode::Clamp, dst)
    }

    /// Grayscale morphological opening on `u8` with explicit `border`, writing into `dst`.
    ///
    /// See [`open_gray_with_border`](crate::filter::open_gray_with_border) for the constant border.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn open_gray_with_border_into(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut Image<u8>,
    ) -> Result<(), Error> {
        self.run_gray_morph_into(src, radius, border, dst, open_gray_into)
    }

    /// Grayscale morphological opening on `u8`, writing into a pre-sized `dst` view.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`, or
    /// [`Error::SizeMismatch`] when `dst` dimensions differ from `src`.
    pub fn open_gray_into_view(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut ImageViewMut<'_, u8>,
    ) -> Result<(), Error> {
        self.run_gray_morph_into_view(src, radius, border, dst, open_gray_into)
    }

    /// Grayscale morphological opening on `u8` with default [`BorderMode::Clamp`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn open_gray(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
    ) -> Result<Image<u8>, Error> {
        self.open_gray_with_border(src, radius, BorderMode::Clamp)
    }

    /// Grayscale morphological opening on `u8` with explicit `border`.
    ///
    /// See [`open_gray_with_border`](crate::filter::open_gray_with_border) for the constant border.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn open_gray_with_border(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
    ) -> Result<Image<u8>, Error> {
        self.run_gray_morph_owned(src, radius, border, open_gray_into)
    }

    /// Grayscale morphological closing (`erode(dilate(src))`) on `u8` with default
    /// [`BorderMode::Clamp`], writing into an auto-resized `dst`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn close_gray_into(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        dst: &mut Image<u8>,
    ) -> Result<(), Error> {
        self.close_gray_with_border_into(src, radius, BorderMode::Clamp, dst)
    }

    /// Grayscale morphological closing on `u8` with explicit `border`, writing into `dst`.
    ///
    /// See [`close_gray_with_border`](crate::filter::close_gray_with_border) for the constant border.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn close_gray_with_border_into(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut Image<u8>,
    ) -> Result<(), Error> {
        self.run_gray_morph_into(src, radius, border, dst, close_gray_into)
    }

    /// Grayscale morphological closing on `u8`, writing into a pre-sized `dst` view.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`, or
    /// [`Error::SizeMismatch`] when `dst` dimensions differ from `src`.
    pub fn close_gray_into_view(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut ImageViewMut<'_, u8>,
    ) -> Result<(), Error> {
        self.run_gray_morph_into_view(src, radius, border, dst, close_gray_into)
    }

    /// Grayscale morphological closing on `u8` with default [`BorderMode::Clamp`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn close_gray(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
    ) -> Result<Image<u8>, Error> {
        self.close_gray_with_border(src, radius, BorderMode::Clamp)
    }

    /// Grayscale morphological closing on `u8` with explicit `border`.
    ///
    /// See [`close_gray_with_border`](crate::filter::close_gray_with_border) for the constant border.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn close_gray_with_border(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
    ) -> Result<Image<u8>, Error> {
        self.run_gray_morph_owned(src, radius, border, close_gray_into)
    }

    /// Grayscale morphological gradient (`dilate(src) - erode(src)`) on `u8` with default
    /// [`BorderMode::Clamp`], writing into an auto-resized `dst`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn morph_gradient_into(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        dst: &mut Image<u8>,
    ) -> Result<(), Error> {
        self.morph_gradient_with_border_into(src, radius, BorderMode::Clamp, dst)
    }

    /// Grayscale morphological gradient on `u8` with explicit `border`, writing into `dst`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn morph_gradient_with_border_into(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut Image<u8>,
    ) -> Result<(), Error> {
        self.run_gray_morph_into(src, radius, border, dst, morph_gradient_into)
    }

    /// Grayscale morphological gradient on `u8`, writing into a pre-sized `dst` view.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`, or
    /// [`Error::SizeMismatch`] when `dst` dimensions differ from `src`.
    pub fn morph_gradient_into_view(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut ImageViewMut<'_, u8>,
    ) -> Result<(), Error> {
        self.run_gray_morph_into_view(src, radius, border, dst, morph_gradient_into)
    }

    /// Grayscale morphological gradient on `u8` with default [`BorderMode::Clamp`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn morph_gradient(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
    ) -> Result<Image<u8>, Error> {
        self.morph_gradient_with_border(src, radius, BorderMode::Clamp)
    }

    /// Grayscale morphological gradient on `u8` with explicit `border`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn morph_gradient_with_border(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
    ) -> Result<Image<u8>, Error> {
        self.run_gray_morph_owned(src, radius, border, morph_gradient_into)
    }

    /// White top-hat (`src - open(src)`) on `u8` with default [`BorderMode::Clamp`],
    /// writing into an auto-resized `dst`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn top_hat_into(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        dst: &mut Image<u8>,
    ) -> Result<(), Error> {
        self.top_hat_with_border_into(src, radius, BorderMode::Clamp, dst)
    }

    /// White top-hat (`src - open(src)`) on `u8` with explicit `border`, writing into `dst`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn top_hat_with_border_into(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut Image<u8>,
    ) -> Result<(), Error> {
        self.run_gray_morph_into(src, radius, border, dst, top_hat_into)
    }

    /// White top-hat (`src - open(src)`) on `u8`, writing into a pre-sized `dst` view.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`, or
    /// [`Error::SizeMismatch`] when `dst` dimensions differ from `src`.
    pub fn top_hat_into_view(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut ImageViewMut<'_, u8>,
    ) -> Result<(), Error> {
        self.run_gray_morph_into_view(src, radius, border, dst, top_hat_into)
    }

    /// White top-hat (`src - open(src)`) on `u8` with default [`BorderMode::Clamp`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn top_hat(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
    ) -> Result<Image<u8>, Error> {
        self.top_hat_with_border(src, radius, BorderMode::Clamp)
    }

    /// White top-hat (`src - open(src)`) on `u8` with explicit `border`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn top_hat_with_border(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
    ) -> Result<Image<u8>, Error> {
        self.run_gray_morph_owned(src, radius, border, top_hat_into)
    }

    /// Black top-hat (`close(src) - src`) on `u8` with default [`BorderMode::Clamp`],
    /// writing into an auto-resized `dst`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn black_hat_into(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        dst: &mut Image<u8>,
    ) -> Result<(), Error> {
        self.black_hat_with_border_into(src, radius, BorderMode::Clamp, dst)
    }

    /// Black top-hat (`close(src) - src`) on `u8` with explicit `border`, writing into `dst`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn black_hat_with_border_into(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut Image<u8>,
    ) -> Result<(), Error> {
        self.run_gray_morph_into(src, radius, border, dst, black_hat_into)
    }

    /// Black top-hat (`close(src) - src`) on `u8`, writing into a pre-sized `dst` view.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`, or
    /// [`Error::SizeMismatch`] when `dst` dimensions differ from `src`.
    pub fn black_hat_into_view(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
        dst: &mut ImageViewMut<'_, u8>,
    ) -> Result<(), Error> {
        self.run_gray_morph_into_view(src, radius, border, dst, black_hat_into)
    }

    /// Black top-hat (`close(src) - src`) on `u8` with default [`BorderMode::Clamp`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn black_hat(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
    ) -> Result<Image<u8>, Error> {
        self.black_hat_with_border(src, radius, BorderMode::Clamp)
    }

    /// Black top-hat (`close(src) - src`) on `u8` with explicit `border`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] when `radius > 32767`.
    pub fn black_hat_with_border(
        &mut self,
        src: impl AsImageView<Pixel = u8>,
        radius: usize,
        border: BorderMode<u8>,
    ) -> Result<Image<u8>, Error> {
        self.run_gray_morph_owned(src, radius, border, black_hat_into)
    }
}
