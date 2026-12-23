//! Adapts this crate's [`ImageView`] to corrmatch's own `ImageView`, and
//! maps corrmatch's error type onto [`Error`].
//!
//! corrmatch's `ImageView` borrows a `&[P]` slice with an explicit stride;
//! our own [`ImageView`] never exposes that slice when it is strided
//! (`stride > width` — most commonly a ROI `subview`), so the zero-copy path
//! only applies when [`ImageView::as_contiguous_slice`] succeeds. A strided
//! caller falls back to one row-by-row copy — the same cost
//! `examples/common/corr.rs::roi_patch` already pays for the same reason.

use std::borrow::Cow;

use vm_primitives::{Error, ImageView, Pixel, Rect2f};

mod engine {
    /// The pixel types of the engine, kept out of this crate's public API.
    pub trait Engine: corrmatch::Pixel {}
    impl<P: corrmatch::Pixel> Engine for P {}
}

/// A pixel type that [`find`](super::find) can search: `u8`, `u16` or `f32`.
///
/// The template and the scene have the same type, and the search runs on it directly:
/// `u16` and `f32` images are not reduced to 8 bits. Sealed: it cannot be implemented
/// outside this crate.
pub trait CorrPixel: Pixel + engine::Engine {}

impl CorrPixel for u8 {}
impl CorrPixel for u16 {}
impl CorrPixel for f32 {}

/// The pixels of `img` row by row: borrowed when it is contiguous, else copied.
pub(super) fn contiguous<'a, P: CorrPixel>(img: &ImageView<'a, P>) -> Cow<'a, [P]> {
    match img.as_contiguous_slice() {
        Some(pixels) => Cow::Borrowed(pixels),
        None => Cow::Owned(copy_bounds(img, 0, 0, img.width(), img.height())),
    }
}

/// Wraps a contiguous `width x height` buffer as a corrmatch view.
pub(super) fn corr_view<P: CorrPixel>(
    buf: &[P],
    width: usize,
    height: usize,
) -> Result<corrmatch::ImageView<'_, P>, Error> {
    corrmatch::ImageView::from_slice(buf, width, height)
        .map_err(|_| Error::InvalidConfig("corr: invalid image dimensions"))
}

/// Rounds `rect` (nearest, then clamped to `[0, img_w) x [0, img_h)`) to an
/// integer pixel window, returning `(x0, y0, width, height)`.
///
/// # Errors
/// [`Error::InvalidConfig`] when the rounded rect does not overlap the
/// image at all.
pub(super) fn rect_bounds(
    img_w: usize,
    img_h: usize,
    rect: Rect2f,
) -> Result<(usize, usize, usize, usize), Error> {
    let x0 = rect.x.round().max(0.0) as usize;
    let y0 = rect.y.round().max(0.0) as usize;
    let x1 = ((rect.x + rect.width).round() as isize).clamp(0, img_w as isize) as usize;
    let y1 = ((rect.y + rect.height).round() as isize).clamp(0, img_h as isize) as usize;
    if x0 >= img_w || y0 >= img_h || x1 <= x0 || y1 <= y0 {
        return Err(Error::InvalidConfig(
            "corr: rect does not overlap the image",
        ));
    }
    Ok((x0, y0, x1 - x0, y1 - y0))
}

/// Copies the `width x height` window at `(x0, y0)` out of `img` into a
/// contiguous, owned buffer. Caller guarantees the window is in bounds
/// (e.g. via [`rect_bounds`]).
pub(super) fn copy_bounds<P: Pixel>(
    img: &ImageView<'_, P>,
    x0: usize,
    y0: usize,
    width: usize,
    height: usize,
) -> Vec<P> {
    let mut buf = Vec::with_capacity(width * height);
    for y in y0..y0 + height {
        buf.extend_from_slice(&img.row(y)[x0..x0 + width]);
    }
    buf
}

/// Maps a corrmatch error onto this crate's [`Error`], dropping any dynamic
/// detail: the payloads here are `'static`.
pub(super) fn map_corr_err(e: corrmatch::CorrMatchError) -> Error {
    use corrmatch::CorrMatchError as C;
    match e {
        C::InvalidDimensions { .. } => Error::InvalidConfig("corr: invalid image dimensions"),
        C::NonFinitePixel => Error::Degenerate("corr: the image holds a NaN or infinite pixel"),
        C::DegenerateTemplate { .. } => {
            Error::Degenerate("corr: all pixels of the template are equal")
        }
        C::InvalidConfig { reason } => Error::InvalidConfig(reason),
        // The buffers and the features are this crate's own, so nothing else can occur.
        _ => Error::InvalidConfig("corr: the matcher refused the input"),
    }
}
