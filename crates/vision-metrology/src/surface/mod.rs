//! Surface inspection: what on a part does not belong there.
//!
//! A [`ReferenceModel`] learns from images of good parts what each pixel looks like, and by how much it
//! varies. A [`SurfaceInspector`] then compares an image with it and marks the pixels that deviate by
//! more than the good parts do. The masks go into
//! [`label_components`](crate::segment::label_components) and
//! [`blob_features`](crate::segment::blob_features).
//!
//! Every image must show the part in the same place to a fraction of a pixel. Find the part with
//! [`matching`](crate::matching) and rectify the image with [`warp`](crate::warp) first.
//!
//! ```
//! use vision_metrology::Image;
//! use vision_metrology::surface::{InspectConfig, Limit, ReferenceModel, SurfaceInspector};
//!
//! // Good parts: a dark bar on a bright ground, each a little brighter or darker than the last.
//! let part = |level: u8| Image::from_fn(40, 30, |x, _| if x < 20 { 60 + level } else { 180 + level });
//! let mut reference = ReferenceModel::new(40, 30)?;
//! for level in [0, 3, 1, 4, 2] {
//!     reference.add(part(level), None)?;
//! }
//!
//! let limit = Limit { absolute: 10.0, relative: 4.0 };
//! // Five images are enough for this drawing. Take 20 or more real ones, and leave `min_images` out.
//! let cfg = InspectConfig {
//!     bright: Some(limit),
//!     dark: Some(limit),
//!     min_images: 5,
//!     ..Default::default()
//! };
//! let inspector = SurfaceInspector::new(&reference, &cfg)?;
//!
//! let mut bad = part(2);
//! bad.data_mut()[15 * 40 + 30] = 120; // a dark spot
//! let found = inspector.inspect(&bad, None)?;
//! assert_eq!(found.dark.data().iter().filter(|&&v| v != 0).count(), 1);
//! assert_eq!(found.bright.data().iter().filter(|&&v| v != 0).count(), 0);
//! assert_eq!(found.deviation.data()[15 * 40 + 30], -62.0);
//! # Ok::<(), vision_metrology::Error>(())
//! ```

mod inspect;
mod persist;
mod reference;

pub use inspect::{InspectConfig, Inspection, Limit, SurfaceInspector};
pub use reference::ReferenceModel;

use vm_primitives::{Error, ImageView, Pixel};

fn is_integer<P: Pixel>() -> bool {
    P::as_f32_slice(&[]).is_none()
}

/// Checks that `image` and `mask` have `width` by `height` pixels and that every pixel under the
/// mask is finite.
fn check_input<P: Pixel>(
    image: &ImageView<'_, P>,
    mask: Option<&ImageView<'_, u8>>,
    (width, height): (usize, usize),
) -> Result<(), Error> {
    let sizes = [
        Some((image.width(), image.height())),
        mask.map(|m| (m.width(), m.height())),
    ];
    for (w, h) in sizes.into_iter().flatten() {
        if (w, h) != (width, height) {
            return Err(Error::SizeMismatch {
                expected: width * height,
                actual: w * h,
            });
        }
    }
    if is_integer::<P>() {
        return Ok(());
    }
    for y in 0..height {
        let row = image.row(y);
        let finite = match mask {
            None => row.iter().all(|v| v.to_f32().is_finite()),
            Some(m) => (row.iter().zip(m.row(y))).all(|(v, &m)| m == 0 || v.to_f32().is_finite()),
        };
        if !finite {
            return Err(Error::Degenerate(
                "a NaN or infinite pixel; leave it out with the mask",
            ));
        }
    }
    Ok(())
}
