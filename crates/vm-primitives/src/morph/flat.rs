//! Erosion and dilation by any element whose rows are runs centred on its middle column, at a
//! cost that does not grow with the element.
//!
//! An element is given by `half[dy]`, the half-width of its row at a distance `dy` from the
//! middle one. For a pixel whose nearest seed in its column is `d` rows away, the element
//! placed there covers `half[d]` pixels on both sides of it in its own row, and no seed further
//! away in the column covers more, because `half` does not grow. So the dilation of the seeds
//! is, row by row, the union of one run per column. A scan from the left and one from the right
//! find that union: a pixel is covered when a run from its side reaches it.
//!
//! A square goes through the grey dilation of `filter` instead, which gives the same and takes
//! about half the time.

use crate::filter::{GRAY_MORPH_MAX_RADIUS, GrayMorphScratch, dilate_gray_into};
use crate::raster::{BorderMode, ImageView};

use super::StructuringElement;

/// The half-widths of the element's rows, from the middle one outwards. A radius beyond
/// `limit` is cut to it: larger than any distance in the image, it changes nothing.
fn half_widths(se: &StructuringElement, limit: usize) -> Vec<i32> {
    match *se {
        StructuringElement::Square(r) => {
            let r = r.min(limit);
            vec![r as i32; r + 1]
        }
        StructuringElement::Disk(r) => {
            let r = r.min(limit) as u64;
            (0..=r).map(|dy| (r * r - dy * dy).isqrt() as i32).collect()
        }
    }
}

/// What lies outside the frame: seeds everywhere, or nothing.
#[derive(Clone, Copy, PartialEq)]
enum Outside {
    Seeds,
    Nothing,
}

/// Dilation of the foreground of `src` on a frame larger by `pad` on every side.
pub(super) fn dilate(src: ImageView<'_, u8>, se: &StructuringElement, pad: usize) -> Vec<u8> {
    let (w, h) = (src.width(), src.height());
    let (fw, fh) = (w + 2 * pad, h + 2 * pad);
    let mut out = vec![0u8; fw * fh];
    for y in 0..h {
        let to = &mut out[(y + pad) * fw + pad..][..w];
        for (o, &v) in to.iter_mut().zip(src.row(y)) {
            *o = u8::from(v > 0);
        }
    }
    spread(&mut out, fw, se, Outside::Nothing);
    // 0 and 1 to 0 and 255.
    out.iter_mut().for_each(|v| *v = v.wrapping_neg());
    out
}

/// Erosion of the foreground of `src`, with background outside the image.
pub(super) fn erode(src: ImageView<'_, u8>, se: &StructuringElement) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.width() * src.height());
    for y in 0..src.height() {
        out.extend_from_slice(src.row(y));
    }
    erode_in_place(&mut out, src.width(), se);
    out
}

/// [`erode`] of an image without a stride, `w` pixels wide.
pub(super) fn erode_in_place(image: &mut Vec<u8>, w: usize, se: &StructuringElement) {
    image.iter_mut().for_each(|v| *v = u8::from(*v == 0));
    // What the background does not reach is left.
    spread(image, w, se, Outside::Seeds);
    image.iter_mut().for_each(|v| *v = v.wrapping_sub(1));
}

/// Replace the seeds in `image`, the pixels that hold 1, by their dilation, 1 inside and 0
/// outside.
fn spread(image: &mut Vec<u8>, w: usize, se: &StructuringElement, outside: Outside) {
    // Seeds everywhere stay so, as in the erosion of an empty mask.
    if !image.contains(&0) {
        return;
    }
    let h = image.len() / w;
    match *se {
        StructuringElement::Square(r) if r.min(w.max(h)) <= GRAY_MORPH_MAX_RADIUS => {
            let border = BorderMode::Constant(u8::from(outside == Outside::Seeds));
            let (mut scratch, mut out) = (GrayMorphScratch::default(), vec![0; image.len()]);
            // Beyond the size of the image a larger radius changes nothing.
            let r = r.min(w.max(h));
            dilate_gray_into(image, w, h, r, &border, &mut scratch, &mut out);
            *image = out;
        }
        _ => spread_runs(image, w, &half_widths(se, w + h), outside),
    }
}

/// [`spread`] for an element given by the half-widths of its rows.
fn spread_runs(image: &mut [u8], w: usize, half: &[i32], outside: Outside) {
    // One more than the last row of the element: out of reach.
    let far = half.len() as u32;
    let start = if outside == Outside::Seeds { 0 } else { far };

    // Rows to the nearest seed in the column, at or above each pixel.
    let mut above = vec![0u32; image.len()];
    let mut last = vec![start; w];
    for (row, above) in image.chunks_exact(w).zip(above.chunks_exact_mut(w)) {
        step(&mut last, row, far);
        above.copy_from_slice(&last);
    }
    // From below, the same, and each row is finished on the way.
    last.fill(start);
    let mut reach = vec![0i32; w];
    let rows = image.chunks_exact_mut(w).zip(above.chunks_exact_mut(w));
    for (row, near) in rows.rev() {
        step(&mut last, row, far);
        for (n, &b) in near.iter_mut().zip(&last) {
            *n = b.min(*n);
        }
        let nearest = near.iter().fold(far, |m, &n| m.min(n));
        if nearest == far && outside == Outside::Nothing {
            row.fill(0);
            continue;
        }
        for (r, &n) in reach.iter_mut().zip(near.iter()) {
            // −1: a run that does not even cover its own pixel.
            *r = half.get(n as usize).copied().unwrap_or(-1);
        }
        cover(row, &reach, half[0], outside);
    }
}

/// One row further from the last seed of each column, or on a seed.
fn step(last: &mut [u32], row: &[u8], far: u32) {
    for (last, &seed) in last.iter_mut().zip(row) {
        let next = (*last + 1).min(far);
        *last = if seed > 0 { 0 } else { next };
    }
}

/// Set `row[x]` to 1 where some `x'` has `|x − x'| ≤ reach[x']`. Seeds outside the frame have
/// the widest reach.
fn cover(row: &mut [u8], reach: &[i32], widest: i32, outside: Outside) {
    // How many pixels from here on a run from the left still covers, this one included.
    let start = if outside == Outside::Seeds { widest } else { 0 };
    let mut left = start;
    for (v, &r) in row.iter_mut().zip(reach) {
        left = left.max(r + 1);
        *v = u8::from(left > 0);
        left -= 1;
    }
    left = start;
    for (v, &r) in row.iter_mut().zip(reach).rev() {
        left = left.max(r + 1);
        *v |= u8::from(left > 0);
        left -= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The grey dilation and the runs of columns are two ways to one result.
    #[test]
    fn both_ways_give_the_same_squares() {
        let mut state = 7u32;
        for (w, h) in [(1, 1), (1, 30), (30, 1), (37, 23)] {
            let seeds: Vec<u8> = (0..w * h)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    u8::from(state >> 16 & 31 == 0)
                })
                .collect();
            for r in [0, 1, 2, 7, 22, 60] {
                for outside in [Outside::Seeds, Outside::Nothing] {
                    let se = StructuringElement::Square(r);
                    let (mut gray, mut runs) = (seeds.clone(), seeds.clone());
                    spread(&mut gray, w, &se, outside);
                    spread_runs(&mut runs, w, &half_widths(&se, w + h), outside);
                    assert_eq!(gray, runs, "{w}x{h}, radius {r}");
                }
            }
        }
    }
}
