//! Binary morphology helpers for machine-vision metrology.
//!
//! Pixels are treated as binary with threshold `> 0`.
//! Binary outputs use `0` (background) and `255` (foreground) in `u8`.
//!
//! ## Morphological operations
//! - [`erode_binary`] / [`dilate_binary`] — parameterized by a [`StructuringElement`].
//! - [`open_binary`] / [`close_binary`] — opening and closing.
//!
//! All four treat everything outside the image as background: they return what they would
//! for the same pixels inside a larger image padded with background. So opening never adds
//! foreground and closing never removes any, at the border too.
//!
//! Their cost does not depend on the radius.
//!
//! ## Distance transform
//! - [`euclidean_distance`] — exact.
//! - [`chamfer_distance`] — 3-4 chamfer approximation to Euclidean distance.
//!
//! ## Skeletonization
//! - [`thin_binary`] — Zhang-Suen iterative thinning.

mod distance;
mod euclidean;
mod flat;
mod se;
mod thin;

pub use distance::chamfer_distance;
pub use euclidean::{DistanceScratch, euclidean_distance};
pub use se::StructuringElement;
pub use thin::thin_binary;

use crate::raster::{AsImageView, Image};

// ---------------------------------------------------------------------------
// Parameterized erode / dilate
// ---------------------------------------------------------------------------

/// Erode a binary image using the given structuring element.
///
/// A pixel is set in the output only if **all** pixels in the structuring
/// element's support are foreground (`> 0`) in the source.
///
/// Everything outside the image is background, so a region that touches the
/// border is eroded from that side too: a full image loses a frame as wide as
/// the element's radius.
pub fn erode_binary(src: impl AsImageView<Pixel = u8>, se: &StructuringElement) -> Image<u8> {
    let src = src.as_view();
    image(src.width(), src.height(), flat::erode(src, se))
}

/// Dilate a binary image using the given structuring element.
///
/// A pixel is set in the output if **any** pixel in the structuring element's
/// support is foreground (`> 0`) in the source.
///
/// Everything outside the image is background, so the border adds nothing. The
/// output has the size of the source: growth past the border is cut off.
pub fn dilate_binary(src: impl AsImageView<Pixel = u8>, se: &StructuringElement) -> Image<u8> {
    let src = src.as_view();
    image(src.width(), src.height(), flat::dilate(src, se, 0))
}

/// Open = erode then dilate (removes small foreground specks).
///
/// Never adds foreground, and opening twice changes nothing more. Everything
/// outside the image is background, so a part cut by the border opens as if it
/// ended there: with a disk, its corners at the border are rounded.
pub fn open_binary(src: impl AsImageView<Pixel = u8>, se: &StructuringElement) -> Image<u8> {
    let eroded = erode_binary(src, se);
    dilate_binary(&eroded, se)
}

/// Close = dilate then erode (fills small holes in foreground regions).
///
/// Never removes foreground, and closing twice changes nothing more. Everything
/// outside the image is background, so a narrow gap between a region and the
/// border stays open.
///
/// The dilation is kept past the border, on a scratch image larger than the
/// source by the element's radius on every side. So with a radius near the size of
/// the image, a closing takes several times the memory and time of a small one: a disk needs
/// 5 bytes for each pixel of the larger image, 50 MB for 1280 × 1024 at radius 1000.
///
/// ```
/// use vm_primitives::{Image, StructuringElement, close_binary};
///
/// // A region that fills the image is kept whole, up to the border.
/// let full = Image::new_fill(5, 5, 255u8);
/// let out = close_binary(&full, &StructuringElement::Square(1));
/// assert_eq!(out.data(), full.data());
/// ```
pub fn close_binary(src: impl AsImageView<Pixel = u8>, se: &StructuringElement) -> Image<u8> {
    let src = src.as_view();
    if src.width() == 0 || src.height() == 0 {
        return Image::new_fill(src.width(), src.height(), 0);
    }
    // The erosion looks one radius past the frame. Cropping the dilation to the frame first
    // would show it background there and remove foreground at the border.
    let se = &match *se {
        // A wider square changes nothing more. A disk flattens for ever.
        StructuringElement::Square(r) => {
            StructuringElement::Square(r.min(src.width().max(src.height())))
        }
        StructuringElement::Disk(r) => StructuringElement::Disk(r),
    };
    let pad = se.radius();
    let w = src.width() + 2 * pad;
    let mut closed = flat::dilate(src, se, pad);
    flat::erode_in_place(&mut closed, w, se);
    Image::from_fn(src.width(), src.height(), |x, y| {
        closed[(y + pad) * w + x + pad]
    })
}

fn image(w: usize, h: usize, data: Vec<u8>) -> Image<u8> {
    Image::from_vec(w, h, data).expect("one value per pixel")
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use crate::raster::Image;

    use crate::{StructuringElement, close_binary, dilate_binary, erode_binary, open_binary};

    /// Every structuring element up to radius 4.
    fn elements() -> impl Iterator<Item = StructuringElement> {
        (0..=4).flat_map(|r| [StructuringElement::Square(r), StructuringElement::Disk(r)])
    }

    /// Masks that reach the border: full, pseudo-random at several densities, and frames
    /// that are empty or one pixel wide or high.
    fn masks() -> Vec<Image<u8>> {
        let mut state = 0x9e37_79b9_u32;
        let mut out = Vec::new();
        for (w, h) in [
            (5, 5),
            (17, 11),
            (1, 9),
            (9, 1),
            (1, 1),
            (0, 0),
            (0, 3),
            (3, 0),
        ] {
            out.push(Image::new_fill(w, h, 255u8));
            for percent in [5, 30, 60, 90] {
                out.push(Image::from_fn(w, h, |_, _| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    // 1 rather than 255: any non-zero value is foreground.
                    u8::from((state >> 16) % 100 < percent)
                }));
            }
        }
        out
    }

    /// Every result is the definition's, pixel by pixel: all pixels under the element, or any,
    /// with background outside the image. The radii reach past the image.
    #[test]
    fn each_operation_is_its_definition() {
        let at = |img: &Image<u8>, x: isize, y: isize| {
            let (w, h) = (img.width() as isize, img.height() as isize);
            (0..w).contains(&x) && (0..h).contains(&y) && img.data()[(y * w + x) as usize] > 0
        };
        // The offsets of the element, by its own `contains`.
        let offsets = |se: &StructuringElement| {
            let r = se.radius() as isize;
            let all = (-r..=r).flat_map(move |dy| (-r..=r).map(move |dx| (dx, dy)));
            all.filter(|&(dx, dy)| se.contains(dx, dy))
                .collect::<Vec<_>>()
        };
        let sizes = [5, 8, 13, 20];
        let large = sizes
            .into_iter()
            .flat_map(|r| [StructuringElement::Square(r), StructuringElement::Disk(r)]);
        for se in elements().chain(large) {
            let (under, r) = (offsets(&se), se.radius());
            for mask in masks() {
                let (w, h) = (mask.width(), mask.height());
                let any = |img: &Image<u8>, x: isize, y: isize| {
                    under.iter().any(|(dx, dy)| at(img, x + dx, y + dy))
                };
                let all = |img: &Image<u8>, x: isize, y: isize| {
                    under.iter().all(|(dx, dy)| at(img, x + dx, y + dy))
                };
                let pick = |v: bool| if v { 255u8 } else { 0 };
                let erode = Image::from_fn(w, h, |x, y| pick(all(&mask, x as isize, y as isize)));
                let dilate = Image::from_fn(w, h, |x, y| pick(any(&mask, x as isize, y as isize)));
                let open = Image::from_fn(w, h, |x, y| pick(any(&erode, x as isize, y as isize)));
                // The dilation on a frame larger by the radius.
                let wide = Image::from_fn(w + 2 * r, h + 2 * r, |x, y| {
                    pick(any(&mask, x as isize - r as isize, y as isize - r as isize))
                });
                let close = Image::from_fn(w, h, |x, y| {
                    pick(all(&wide, (x + r) as isize, (y + r) as isize))
                });
                let case = format!("{w}x{h} {se:?}");
                assert_eq!(erode_binary(&mask, &se), erode, "erode {case}");
                assert_eq!(dilate_binary(&mask, &se), dilate, "dilate {case}");
                assert_eq!(open_binary(&mask, &se), open, "open {case}");
                if w * h > 0 {
                    assert_eq!(close_binary(&mask, &se), close, "close {case}");
                }
            }
        }
    }

    /// An element far larger than the image costs no more than one of its size.
    #[test]
    fn a_huge_element_is_cut_to_the_image() {
        let mut mask = Image::new_fill(20, 10, 0u8);
        mask.data_mut()[57] = 1;
        for se in [
            StructuringElement::Square(usize::MAX),
            StructuringElement::Disk(usize::MAX),
        ] {
            assert!(dilate_binary(&mask, &se).data().iter().all(|&v| v == 255));
            assert!(erode_binary(&mask, &se).data().iter().all(|&v| v == 0));
        }
        for mask in masks() {
            let wide = |r| close_binary(&mask, &StructuringElement::Square(r));
            let size = mask.width().max(mask.height());
            assert_eq!(wide(usize::MAX), wide(size));
            assert_eq!(wide(2 * size + 9), wide(size));
        }
    }
}
