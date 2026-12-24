//! Preparing an image before anything is measured on it.
//!
//! - [`combine_images`], [`combine_with_value`], [`linear_map`], [`apply_lut`]: arithmetic,
//!   pixel by pixel.
//! - [`histogram`]: counts per bin, and percentiles from them; [`stretch_contrast`]: any image
//!   to 8 bits between two percentiles.
//! - [`ShadingCorrection`]: uneven lighting removed with an image of a flat surface, or with a
//!   background estimated from the image itself.
//! - [`ColorView`]: interleaved RGB or BGR to single planes and to luma.
//! - [`check_image`]: clipping, level and sharpness, to refuse a bad exposure before measuring.
//!
//! **Rounding.** Integer results are rounded to the nearest value, a tie away from zero, and
//! limited to the range of the pixel type.
//!
//! **Masks.** A `mask` is an 8-bit image of the same size; a pixel counts where it is not 0.

mod arith;
mod check;
mod color;
mod histogram;
mod shading;

pub use arith::{ImageOp, apply_lut, combine_images, combine_with_value, linear_map};
pub use check::{ImageCheck, check_image};
pub use color::{Channel, ChannelOrder, ColorView, LUMA_BT601, LUMA_BT709};
pub use histogram::{Histogram, HistogramBins, histogram, stretch_contrast};
pub use shading::{ShadingCorrection, ShadingModel};

use crate::raster::{Error, ImageView};

/// [`Error::SizeMismatch`] unless both views have the same width and height.
fn check_same_size<A, B>(a: &ImageView<'_, A>, b: &ImageView<'_, B>) -> Result<(), Error> {
    if (a.width(), a.height()) == (b.width(), b.height()) {
        return Ok(());
    }
    Err(Error::SizeMismatch {
        expected: a.width() * a.height(),
        actual: b.width() * b.height(),
    })
}

/// Call `f` with every pixel of `img` that the mask selects, in row-major order.
#[inline(always)]
fn for_each_masked<P: Copy>(
    img: &ImageView<'_, P>,
    mask: Option<&ImageView<'_, u8>>,
    mut f: impl FnMut(P),
) {
    for y in 0..img.height() {
        match mask {
            None => img.row(y).iter().for_each(|&v| f(v)),
            Some(m) => {
                for (&v, &m) in img.row(y).iter().zip(m.row(y)) {
                    if m > 0 {
                        f(v);
                    }
                }
            }
        }
    }
}
