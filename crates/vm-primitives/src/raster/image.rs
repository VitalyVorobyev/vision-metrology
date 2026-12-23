use super::Error;
use super::pixel::Pixel;

/// Borrow any image or image view as a read-only [`ImageView`].
///
/// Implemented for [`Image<T>`], [`ImageView<'_, T>`], [`ImageViewMut<'_, T>`],
/// and references to them, so algorithms accept `&img`, `&view`, `view`, or
/// `&mut view_mut` without calling `.as_view()` at every call site.
pub trait AsImageView {
    /// Pixel element type.
    type Pixel;

    /// Borrow as a read-only [`ImageView`].
    fn as_view(&self) -> ImageView<'_, Self::Pixel>;
}

impl<T> AsImageView for Image<T> {
    type Pixel = T;

    #[inline]
    fn as_view(&self) -> ImageView<'_, T> {
        Image::as_view(self)
    }
}

impl<T> AsImageView for ImageView<'_, T> {
    type Pixel = T;

    #[inline]
    fn as_view(&self) -> ImageView<'_, T> {
        ImageView {
            width: self.width,
            height: self.height,
            stride: self.stride,
            data: self.data,
        }
    }
}

impl<T> AsImageView for ImageViewMut<'_, T> {
    type Pixel = T;

    #[inline]
    fn as_view(&self) -> ImageView<'_, T> {
        ImageViewMut::as_view(self)
    }
}

impl<V: AsImageView + ?Sized> AsImageView for &V {
    type Pixel = V::Pixel;

    #[inline]
    fn as_view(&self) -> ImageView<'_, Self::Pixel> {
        (**self).as_view()
    }
}

impl<V: AsImageView + ?Sized> AsImageView for &mut V {
    type Pixel = V::Pixel;

    #[inline]
    fn as_view(&self) -> ImageView<'_, Self::Pixel> {
        (**self).as_view()
    }
}

/// Owned, contiguous 2-D image buffer.
///
/// Pixel `(x, y)` is stored at index `y * width + x` (row-major, no padding).
/// For borrowed/strided access, use [`ImageView`] or [`ImageViewMut`].
#[derive(Debug, Clone, PartialEq)]
pub struct Image<T> {
    width: usize,
    height: usize,
    data: Vec<T>,
}

impl<T> Image<T> {
    /// Create an empty `0 × 0` image with no heap allocation.
    ///
    /// Useful as a reusable destination placeholder passed to `FilterWorkspace::*_into`
    /// methods, which automatically resize the buffer to match the source.
    #[inline]
    pub fn empty() -> Self {
        Self {
            width: 0,
            height: 0,
            data: Vec::new(),
        }
    }

    /// Build a `width × height` image by evaluating `f(x, y)` in row-major order.
    ///
    /// # Panics
    /// Panics if `width * height` overflows `usize`.
    pub fn from_fn(width: usize, height: usize, mut f: impl FnMut(usize, usize) -> T) -> Self {
        let len = width.checked_mul(height).expect("image size overflow");
        let mut data = Vec::with_capacity(len);
        for y in 0..height {
            for x in 0..width {
                data.push(f(x, y));
            }
        }
        Self {
            width,
            height,
            data,
        }
    }

    /// Construct an image from a `Vec<T>`, verifying `data.len() == width * height`.
    ///
    /// # Errors
    /// Returns [`Error::SizeMismatch`] when the data length does not match
    /// `width * height`, or when `width * height` overflows `usize`.
    pub fn from_vec(width: usize, height: usize, data: Vec<T>) -> Result<Self, Error> {
        let expected = width.checked_mul(height).ok_or(Error::SizeMismatch {
            expected: usize::MAX,
            actual: data.len(),
        })?;

        if data.len() != expected {
            return Err(Error::SizeMismatch {
                expected,
                actual: data.len(),
            });
        }

        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Image width in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Image height in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Flat pixel slice in row-major order, length `width * height`.
    pub fn data(&self) -> &[T] {
        &self.data
    }

    /// Mutable flat pixel slice in row-major order, length `width * height`.
    pub fn data_mut(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Borrow the image as a read-only view (stride = width, no padding).
    pub fn as_view(&self) -> ImageView<'_, T> {
        ImageView {
            width: self.width,
            height: self.height,
            stride: self.width,
            data: &self.data,
        }
    }

    /// Borrow the image as a mutable view (stride = width, no padding).
    pub fn as_view_mut(&mut self) -> ImageViewMut<'_, T> {
        ImageViewMut {
            width: self.width,
            height: self.height,
            stride: self.width,
            data: &mut self.data,
        }
    }
}

impl<T> Default for Image<T> {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl<T: Clone> Image<T> {
    /// Create a `width × height` image filled with `value`.
    ///
    /// # Panics
    /// Panics if `width * height` overflows `usize`.
    pub fn new_fill(width: usize, height: usize, value: T) -> Self {
        let len = width.checked_mul(height).expect("image size overflow");
        Self {
            width,
            height,
            data: vec![value; len],
        }
    }

    /// Resize the image to `width × height`, preserving existing buffer capacity when
    /// `width * height <= self.data().capacity()` and filling any growth with `value`.
    ///
    /// # Panics
    /// Panics if `width * height` overflows `usize`.
    pub fn resize_fill(&mut self, width: usize, height: usize, value: T) {
        let len = width.checked_mul(height).expect("image size overflow");
        self.width = width;
        self.height = height;
        self.data.resize(len, value);
    }
}

impl<T: Pixel> Image<T> {
    /// Create a `width × height` image initialized to [`Pixel::ZERO`].
    ///
    /// # Panics
    /// Panics if `width * height` overflows `usize`.
    #[inline]
    pub fn zeros(width: usize, height: usize) -> Self {
        Self::new_fill(width, height, T::ZERO)
    }

    /// Resize the image to `width × height` filled with [`Pixel::ZERO`], reusing existing
    /// buffer capacity when large enough.
    ///
    /// # Panics
    /// Panics if `width * height` overflows `usize`.
    #[inline]
    pub fn resize_zeros(&mut self, width: usize, height: usize) {
        self.resize_fill(width, height, T::ZERO);
    }

    /// Convert all pixels to `f32` via [`Pixel::to_f32`], preserving dimensions.
    pub fn to_f32(&self) -> Image<f32> {
        Image {
            width: self.width,
            height: self.height,
            data: self.data.iter().map(|&p| p.to_f32()).collect(),
        }
    }
}

/// Read-only 2-D image view, potentially with stride > width.
///
/// Pixel `(x, y)` is at data index `y * stride + x`.
/// Construct from an owned [`Image`] via [`Image::as_view`], or from a
/// raw slice via [`ImageView::from_slice`].
#[derive(Debug, Clone, Copy)]
pub struct ImageView<'a, T> {
    width: usize,
    height: usize,
    stride: usize,
    data: &'a [T],
}

impl<'a, T> ImageView<'a, T> {
    /// Create a view from a raw slice with explicit stride.
    ///
    /// # Errors
    /// Returns [`Error::InvalidStride`] when `stride < width`.
    /// Returns [`Error::SizeMismatch`] when `data` is too short.
    pub fn from_slice(
        width: usize,
        height: usize,
        stride: usize,
        data: &'a [T],
    ) -> Result<Self, Error> {
        if stride < width {
            return Err(Error::InvalidStride);
        }

        let min_len = stride.checked_mul(height).ok_or(Error::SizeMismatch {
            expected: usize::MAX,
            actual: data.len(),
        })?;

        if data.len() < min_len {
            return Err(Error::SizeMismatch {
                expected: min_len,
                actual: data.len(),
            });
        }

        Ok(Self {
            width,
            height,
            stride,
            data,
        })
    }

    /// View width in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// View height in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Row stride in elements (distance between the first pixels of adjacent rows).
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Return row `y` as a slice of length `width`.
    ///
    /// # Panics
    /// Panics if `y >= height`.
    pub fn row(&self, y: usize) -> &'a [T] {
        assert!(y < self.height, "row index out of bounds");
        let start = y * self.stride;
        &self.data[start..start + self.width]
    }

    /// Return a reference to pixel `(x, y)`, or `None` if out of bounds.
    pub fn get(&self, x: usize, y: usize) -> Option<&'a T> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let idx = y * self.stride + x;
        self.data.get(idx)
    }

    /// Returns a pixel reference without bounds checks.
    ///
    /// # Safety
    /// Caller must guarantee `x < self.width()` and `y < self.height()`.
    pub unsafe fn get_unchecked(&self, x: usize, y: usize) -> &'a T {
        // SAFETY: Caller guarantees `x < width` and `y < height`. With view
        // invariants this implies `idx` is in bounds of `data`.
        unsafe { self.data.get_unchecked(y * self.stride + x) }
    }

    /// Borrow a rectangular sub-view at pixel offset `(x, y)`.
    ///
    /// The returned view shares the same underlying data and stride.
    ///
    /// # Errors
    /// Returns [`Error::OutOfBounds`] if the sub-view would exceed the parent bounds.
    pub fn subview(
        &self,
        x: usize,
        y: usize,
        width: usize,
        height: usize,
    ) -> Result<ImageView<'a, T>, Error> {
        if x > self.width
            || y > self.height
            || width > (self.width - x)
            || height > (self.height - y)
        {
            return Err(Error::OutOfBounds);
        }

        let start = y
            .checked_mul(self.stride)
            .and_then(|v| v.checked_add(x))
            .ok_or(Error::OutOfBounds)?;
        let min_len = min_required_len(width, height, self.stride).ok_or(Error::OutOfBounds)?;
        let tail = self.data.get(start..).ok_or(Error::OutOfBounds)?;

        if tail.len() < min_len {
            return Err(Error::OutOfBounds);
        }

        Ok(ImageView {
            width,
            height,
            stride: self.stride,
            data: tail,
        })
    }

    /// Returns `true` when `stride == width` (no padding between rows).
    pub fn is_contiguous(&self) -> bool {
        self.stride == self.width
    }

    /// Return all pixels as a flat slice when the view is contiguous (`stride == width`).
    ///
    /// Returns `None` when `stride > width`.
    pub fn as_contiguous_slice(&self) -> Option<&'a [T]> {
        if !self.is_contiguous() {
            return None;
        }
        let len = self.width * self.height;
        self.data.get(0..len)
    }
}

/// Mutable 2-D image view, potentially with stride > width.
///
/// Construct from an owned [`Image`] via [`Image::as_view_mut`], or from a
/// raw mutable slice via [`ImageViewMut::from_slice_mut`].
#[derive(Debug)]
pub struct ImageViewMut<'a, T> {
    width: usize,
    height: usize,
    stride: usize,
    data: &'a mut [T],
}

impl<'a, T> ImageViewMut<'a, T> {
    /// Create a mutable view from a raw slice with explicit stride.
    ///
    /// # Errors
    /// Returns [`Error::InvalidStride`] when `stride < width`.
    /// Returns [`Error::SizeMismatch`] when `data` is too short.
    pub fn from_slice_mut(
        width: usize,
        height: usize,
        stride: usize,
        data: &'a mut [T],
    ) -> Result<Self, Error> {
        if stride < width {
            return Err(Error::InvalidStride);
        }

        let min_len = stride.checked_mul(height).ok_or(Error::SizeMismatch {
            expected: usize::MAX,
            actual: data.len(),
        })?;

        if data.len() < min_len {
            return Err(Error::SizeMismatch {
                expected: min_len,
                actual: data.len(),
            });
        }

        Ok(Self {
            width,
            height,
            stride,
            data,
        })
    }

    /// View width in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// View height in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Row stride in elements.
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Return row `y` as a slice of length `width`.
    ///
    /// # Panics
    /// Panics if `y >= height`.
    pub fn row(&self, y: usize) -> &[T] {
        assert!(y < self.height, "row index out of bounds");
        let start = y * self.stride;
        &self.data[start..start + self.width]
    }

    /// Return mutable row `y` as a slice of length `width`.
    ///
    /// # Panics
    /// Panics if `y >= height`.
    pub fn row_mut(&mut self, y: usize) -> &mut [T] {
        assert!(y < self.height, "row index out of bounds");
        let start = y * self.stride;
        &mut self.data[start..start + self.width]
    }

    /// Borrow a rectangular sub-view at pixel offset `(x, y)`.
    ///
    /// # Errors
    /// Returns [`Error::OutOfBounds`] if the sub-view would exceed the parent bounds.
    pub fn subview(
        &self,
        x: usize,
        y: usize,
        width: usize,
        height: usize,
    ) -> Result<ImageView<'_, T>, Error> {
        self.as_view().subview(x, y, width, height)
    }

    /// Return a reference to pixel `(x, y)`, or `None` if out of bounds.
    pub fn get(&self, x: usize, y: usize) -> Option<&T> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let idx = y * self.stride + x;
        self.data.get(idx)
    }

    /// Return a mutable reference to pixel `(x, y)`, or `None` if out of bounds.
    pub fn get_mut(&mut self, x: usize, y: usize) -> Option<&mut T> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let idx = y * self.stride + x;
        self.data.get_mut(idx)
    }

    /// Returns a pixel reference without bounds checks.
    ///
    /// # Safety
    /// Caller must guarantee `x < self.width()` and `y < self.height()`.
    pub unsafe fn get_unchecked(&self, x: usize, y: usize) -> &T {
        // SAFETY: Caller guarantees `x < width` and `y < height`. With view
        // invariants this implies `idx` is in bounds of `data`.
        unsafe { self.data.get_unchecked(y * self.stride + x) }
    }

    /// Returns a mutable pixel reference without bounds checks.
    ///
    /// # Safety
    /// Caller must guarantee `x < self.width()` and `y < self.height()`.
    pub unsafe fn get_unchecked_mut(&mut self, x: usize, y: usize) -> &mut T {
        // SAFETY: Caller guarantees `x < width` and `y < height`. With view
        // invariants this implies `idx` is in bounds of `data`.
        unsafe { self.data.get_unchecked_mut(y * self.stride + x) }
    }

    /// Borrow a mutable rectangular sub-view at pixel offset `(x, y)`.
    ///
    /// # Errors
    /// Returns [`Error::OutOfBounds`] if the sub-view would exceed the parent bounds.
    pub fn subview_mut(
        &mut self,
        x: usize,
        y: usize,
        width: usize,
        height: usize,
    ) -> Result<ImageViewMut<'_, T>, Error> {
        if x > self.width
            || y > self.height
            || width > (self.width - x)
            || height > (self.height - y)
        {
            return Err(Error::OutOfBounds);
        }

        let start = y
            .checked_mul(self.stride)
            .and_then(|v| v.checked_add(x))
            .ok_or(Error::OutOfBounds)?;
        let min_len = min_required_len(width, height, self.stride).ok_or(Error::OutOfBounds)?;

        let (_, tail) = self.data.split_at_mut(start);
        if tail.len() < min_len {
            return Err(Error::OutOfBounds);
        }

        Ok(ImageViewMut {
            width,
            height,
            stride: self.stride,
            data: tail,
        })
    }

    /// Downgrade to a read-only [`ImageView`].
    pub fn as_view(&self) -> ImageView<'_, T> {
        ImageView {
            width: self.width,
            height: self.height,
            stride: self.stride,
            data: self.data,
        }
    }

    /// Returns `true` when `stride == width` (no padding between rows).
    pub fn is_contiguous(&self) -> bool {
        self.stride == self.width
    }

    /// Return all pixels as a flat slice when the view is contiguous.
    ///
    /// Returns `None` when `stride > width`.
    pub fn as_contiguous_slice(&self) -> Option<&[T]> {
        if !self.is_contiguous() {
            return None;
        }
        let len = self.width * self.height;
        self.data.get(0..len)
    }

    /// Return all pixels as a mutable flat slice when the view is contiguous.
    pub(crate) fn as_contiguous_slice_mut(&mut self) -> Option<&mut [T]> {
        if !self.is_contiguous() {
            return None;
        }
        let len = self.width * self.height;
        self.data.get_mut(0..len)
    }
}

fn min_required_len(width: usize, height: usize, stride: usize) -> Option<usize> {
    if width == 0 || height == 0 {
        return Some(0);
    }

    let rows_before_last = height.checked_sub(1)?;
    let base = rows_before_last.checked_mul(stride)?;
    base.checked_add(width)
}

#[cfg(test)]
mod tests {
    use super::{AsImageView, Image, ImageView, ImageViewMut};
    use crate::raster::BorderMode;

    #[test]
    #[allow(clippy::needless_borrows_for_generic_args)]
    fn as_image_view_supports_images_views_and_references() {
        let mut img = Image::from_fn(3, 2, |x, y| (y * 10 + x) as u8);
        fn read_sum(src: impl AsImageView<Pixel = u8>) -> u32 {
            let v = src.as_view();
            (0..v.height())
                .flat_map(|y| v.row(y).iter().copied().map(u32::from))
                .sum()
        }
        let want = read_sum(img.as_view());
        assert_eq!(want, 36);
        assert_eq!(read_sum(&img), want);
        let view = img.as_view();
        assert_eq!(read_sum(view), want);
        assert_eq!(read_sum(&view), want);
        {
            let mut view_mut = img.as_view_mut();
            assert_eq!(read_sum(&view_mut), want);
            assert_eq!(read_sum(&mut view_mut), want);
            assert_eq!(read_sum(view_mut), want);
        }
        assert_eq!(read_sum(&mut img), want);
        assert_eq!(read_sum(img), want);
    }

    #[test]
    fn empty_zeros_resize_and_to_f32_work_and_reuse_capacity() {
        let empty = Image::<u8>::empty();
        assert_eq!((empty.width(), empty.height()), (0, 0));
        assert!(empty.data().is_empty());
        assert_eq!(Image::<u8>::default(), empty);

        let mut buf = Image::<u16>::zeros(8, 6);
        assert_eq!((buf.width(), buf.height()), (8, 6));
        assert!(buf.data().iter().all(|&p| p == 0));
        let ptr_before = buf.data().as_ptr();
        buf.resize_zeros(4, 5);
        assert_eq!((buf.width(), buf.height()), (4, 5));
        assert_eq!(buf.data().as_ptr(), ptr_before);
        buf.resize_fill(6, 4, 42);
        assert_eq!((buf.width(), buf.height()), (6, 4));
        assert_eq!(buf.data().as_ptr(), ptr_before);
        assert_eq!(&buf.data()[20..24], &[42, 42, 42, 42]);

        let u = Image::from_fn(2, 2, |x, y| (y * 10 + x) as u8);
        let f = u.to_f32();
        assert_eq!(f.data(), &[0.0f32, 1.0, 10.0, 11.0]);
        assert_eq!(BorderMode::<u8>::default(), BorderMode::Clamp);
    }

    #[test]
    fn view_indexing_with_stride() {
        let data = vec![1u8, 2, 3, 99, 4, 5, 6, 88];
        let view = ImageView::from_slice(3, 2, 4, &data).expect("valid view");

        assert_eq!(view.row(0), &[1, 2, 3]);
        assert_eq!(view.row(1), &[4, 5, 6]);
        assert_eq!(view.get(0, 1), Some(&4));
        assert_eq!(view.get(2, 1), Some(&6));
        assert_eq!(view.get(3, 1), None);
        assert!(!view.is_contiguous());
        assert!(view.as_contiguous_slice().is_none());
    }

    #[test]
    fn subview_non_contiguous_parent() {
        let data = vec![
            10u8, 11, 12, 13, 99, // row 0
            20, 21, 22, 23, 98, // row 1
            30, 31, 32, 33, 97, // row 2
        ];
        let parent = ImageView::from_slice(4, 3, 5, &data).expect("valid parent");
        let sub = parent.subview(1, 1, 3, 2).expect("valid subview");

        assert_eq!(sub.width(), 3);
        assert_eq!(sub.height(), 2);
        assert_eq!(sub.stride(), 5);
        assert_eq!(sub.row(0), &[21, 22, 23]);
        assert_eq!(sub.row(1), &[31, 32, 33]);
        assert_eq!(sub.get(2, 1), Some(&33));
    }

    #[test]
    fn subview_mut_non_contiguous_parent() {
        let mut data = vec![
            1u8, 2, 3, 4, 0, // row 0
            5, 6, 7, 8, 0, // row 1
            9, 10, 11, 12, 0, // row 2
        ];

        let mut parent = ImageViewMut::from_slice_mut(4, 3, 5, &mut data).expect("valid parent");
        let mut sub = parent.subview_mut(1, 0, 2, 3).expect("valid subview");
        *sub.get_mut(0, 2).expect("in bounds") = 42;

        assert_eq!(sub.row(0), &[2, 3]);
        assert_eq!(sub.row(2), &[42, 11]);
        assert_eq!(sub.get(0, 2), Some(&42));
    }

    /// The unchecked accessors on a view with padding between its rows, over every pixel.
    #[test]
    fn unchecked_access_reaches_every_pixel_of_a_strided_view() {
        // 4 x 3 with a stride of 5.
        let mut data: Vec<u16> = (0..15).collect();
        let mut view = ImageViewMut::from_slice_mut(4, 3, 5, &mut data).expect("valid view");
        for y in 0..3 {
            for x in 0..4 {
                // SAFETY: `x < 4` and `y < 3`.
                unsafe { *view.get_unchecked_mut(x, y) += 100 };
            }
        }
        let view = ImageView::from_slice(4, 3, 5, &data).expect("valid view");
        for y in 0..3 {
            for x in 0..4 {
                // SAFETY: `x < 4` and `y < 3`.
                assert_eq!(
                    unsafe { *view.get_unchecked(x, y) },
                    (y * 5 + x + 100) as u16
                );
            }
        }
        assert_eq!(data[4], 4, "padding is not written");
    }
}
