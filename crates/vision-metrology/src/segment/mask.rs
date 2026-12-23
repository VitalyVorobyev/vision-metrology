//! Set operations on masks, and filling their holes.

use vm_primitives::{AsImageView, Connectivity, Error, Image, ImageView};

use super::flood::Flood;

/// How [`combine_masks`] joins two masks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MaskOp {
    /// The pixels of both.
    Intersect,
    /// The pixels of either.
    Union,
    /// The pixels of the first that are not in the second.
    Subtract,
    /// The pixels of exactly one.
    Xor,
}

/// Join two masks of one size, pixel by pixel.
///
/// A pixel is in a mask when it is not 0. The result holds 0 and 255.
///
/// # Errors
/// [`Error::SizeMismatch`] when the masks differ in size.
///
/// # Example
/// ```
/// use vision_metrology::Image;
/// use vision_metrology::segment::{MaskOp, combine_masks};
///
/// let part = Image::from_vec(4, 1, vec![0u8, 255, 255, 255])?;
/// let hole = Image::from_vec(4, 1, vec![0u8, 0, 1, 0])?;
/// let metal = combine_masks(&part, MaskOp::Subtract, &hole)?;
/// assert_eq!(metal.data(), [0, 255, 0, 255]);
/// # Ok::<(), vision_metrology::Error>(())
/// ```
pub fn combine_masks(
    a: impl AsImageView<Pixel = u8>,
    op: MaskOp,
    b: impl AsImageView<Pixel = u8>,
) -> Result<Image<u8>, Error> {
    let (a, b) = (a.as_view(), b.as_view());
    let size = |v: &ImageView<'_, u8>| (v.width(), v.height());
    if size(&a) != size(&b) {
        return Err(Error::SizeMismatch {
            expected: a.width() * a.height(),
            actual: b.width() * b.height(),
        });
    }
    let join: fn(bool, bool) -> bool = match op {
        MaskOp::Intersect => |a, b| a && b,
        MaskOp::Union => |a, b| a || b,
        MaskOp::Subtract => |a, b| a && !b,
        MaskOp::Xor => |a, b| a != b,
    };
    let mut out = Image::zeros(a.width(), a.height());
    for (y, dst) in out
        .data_mut()
        .chunks_exact_mut(a.width().max(1))
        .enumerate()
    {
        for (d, (&a, &b)) in dst.iter_mut().zip(a.row(y).iter().zip(b.row(y))) {
            *d = if join(a > 0, b > 0) { 255 } else { 0 };
        }
    }
    Ok(out)
}

/// The pixels that are not in a mask: 255 where it is 0, and 0 elsewhere.
pub fn invert_mask(mask: impl AsImageView<Pixel = u8>) -> Image<u8> {
    let mask = mask.as_view();
    let mut out = Image::zeros(mask.width(), mask.height());
    for (y, dst) in out
        .data_mut()
        .chunks_exact_mut(mask.width().max(1))
        .enumerate()
    {
        for (d, &v) in dst.iter_mut().zip(mask.row(y)) {
            *d = if v == 0 { 255 } else { 0 };
        }
    }
    out
}

/// Fill the holes of the regions in a mask.
///
/// A hole is a piece of background that the foreground encloses. Background that touches the
/// border of the image is not a hole: nobody knows how it goes on outside. With `max_area`
/// only holes of at most that many pixels are filled, which closes the specks of a threshold
/// and leaves a drilled hole open.
///
/// `connectivity` is that of the foreground, the same as for
/// [`label_connected_components`](super::label_connected_components). With
/// [`Connectivity::C8`] a diagonal line of pixels encloses a hole, and with
/// [`Connectivity::C4`] the background leaks through it.
///
/// The result holds 0 and 255. What lies inside a hole is filled with it only when it is
/// background: an island in a filled hole joins the region, one in a hole that stays keeps its
/// own holes, which are judged by themselves.
///
/// # Example
/// ```
/// use vision_metrology::segment::fill_holes;
/// use vision_metrology::{Connectivity, Image};
///
/// // A 5×5 frame, one pixel wide, around 9 pixels of background.
/// let frame = Image::from_fn(7, 7, |x, y| {
///     let d = x.abs_diff(3).max(y.abs_diff(3));
///     if d == 2 { 255u8 } else { 0 }
/// });
/// let filled = |max| fill_holes(&frame, max, Connectivity::C8).data()[3 * 7 + 3];
/// assert_eq!((filled(None), filled(Some(8))), (255, 0));
/// ```
pub fn fill_holes(
    mask: impl AsImageView<Pixel = u8>,
    max_area: Option<u32>,
    connectivity: Connectivity,
) -> Image<u8> {
    let mut out = invert_mask(mask);
    let (w, h) = (out.width(), out.height());
    // Where two foreground pixels meet at a corner, the foreground passes or the background
    // does, never both.
    let background = match connectivity {
        Connectivity::C4 => Connectivity::C8,
        Connectivity::C8 => Connectivity::C4,
    };
    let mut flood = Flood::new(w, h, background);
    // Background is 255 until it is visited. What stays is 1, what is filled 0.
    let mut piece = Vec::new();
    for start in 0..w * h {
        if out.data()[start] != 255 {
            continue;
        }
        piece.clear();
        let mut enter = |i: usize| {
            let new = out.data()[i] == 255;
            if new {
                out.data_mut()[i] = 0;
                piece.push(i);
            }
            new
        };
        enter(start);
        flood.run(start, enter);
        let on_border = |&i: &usize| i < w || i >= w * (h - 1) || i % w == 0 || i % w == w - 1;
        let small = max_area.is_none_or(|max| piece.len() <= max as usize);
        if !small || piece.iter().any(on_border) {
            for &i in &piece {
                out.data_mut()[i] = 1;
            }
        }
    }
    invert_mask(&out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::segment::{component_stats, label_connected_components};

    fn noise(w: usize, h: usize, seed: u32, percent: u32) -> Image<u8> {
        let mut state = seed;
        Image::from_fn(w, h, |_, _| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            if (state >> 16) % 100 < percent { 3 } else { 0 }
        })
    }

    #[test]
    fn each_operation_is_its_truth_table() {
        let a = Image::from_vec(4, 1, vec![0u8, 0, 1, 7]).unwrap();
        let b = Image::from_vec(4, 1, vec![0u8, 9, 0, 255]).unwrap();
        for (op, want) in [
            (MaskOp::Intersect, [0, 0, 0, 255]),
            (MaskOp::Union, [0, 255, 255, 255]),
            (MaskOp::Subtract, [0, 0, 255, 0]),
            (MaskOp::Xor, [0, 255, 255, 0]),
        ] {
            assert_eq!(combine_masks(&a, op, &b).unwrap().data(), want, "{op:?}");
        }
        assert_eq!(invert_mask(&a).data(), [255, 255, 0, 0]);
        // As many pixels, in another shape.
        let tall = Image::<u8>::zeros(1, 4);
        assert!(combine_masks(&a, MaskOp::Union, &tall).is_err());
        assert_eq!(invert_mask(Image::<u8>::zeros(0, 3)).height(), 3);
    }

    /// The definition, by labelling the background with the other connectivity.
    #[test]
    fn a_hole_is_background_that_does_not_reach_the_border() {
        for (w, h) in [(0, 0), (0, 2), (1, 1), (1, 9), (9, 1), (2, 2), (40, 31)] {
            for (fore, back) in [
                (Connectivity::C4, Connectivity::C8),
                (Connectivity::C8, Connectivity::C4),
            ] {
                let mask = noise(w, h, 11, 55);
                let map = label_connected_components(invert_mask(&mask), back);
                for max in [None, Some(0), Some(1), Some(4)] {
                    let holes: Vec<u32> = component_stats(&map, 1)
                        .iter()
                        .filter(|s| {
                            let b = &s.bbox;
                            let inside = b.x > 0.0
                                && b.y > 0.0
                                && b.x + b.width < w as f32
                                && b.y + b.height < h as f32;
                            inside && max.is_none_or(|m| s.pixel_count <= m)
                        })
                        .map(|s| s.label)
                        .collect();
                    let want = Image::from_fn(w, h, |x, y| {
                        let label = map.labels().data()[y * w + x];
                        if label == 0 || holes.contains(&label) {
                            255
                        } else {
                            0
                        }
                    });
                    assert_eq!(
                        fill_holes(&mask, max, fore),
                        want,
                        "{w}x{h} {fore:?} {max:?}"
                    );
                }
            }
        }
    }
}
