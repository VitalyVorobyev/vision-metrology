//! van Herk–Gil-Werman (`O(1)` in kernel radius) separable grayscale morphology on `u8`.
//!
//! Computes exact `(2r + 1) × (2r + 1)` flat structuring-element erosion, dilation, opening,
//! closing, morphological gradient (`dilate - erode`), top-hat (`src - open`), and black-hat
//! (`close - src`) on `u8` images with arbitrary [`BorderMode`].
//!
//! Each 1-D pass requires only 3 comparisons per pixel independent of radius `r`, using pure
//! safe Rust slices decorated with `#[multiversion(targets = "simd")]`.

use multiversion::multiversion;

use crate::raster::{BorderMode, resolve_index};

/// Maximum kernel radius supported (`2r + 1` fits comfortably without window overflow).
pub(crate) const MAX_RADIUS: usize = 32_767;

/// Reusable scratch buffers for grayscale morphology. Grows on demand so warmed calls allocate
/// nothing.
#[derive(Default, Debug)]
pub(crate) struct GrayMorphScratch {
    /// Horizontal pass output (`width * height`).
    h_tmp: Vec<u8>,
    /// Secondary full-frame scratch for composite ops (`width * height`).
    tmp2: Vec<u8>,
    /// The source padded with a constant border, for the composite ops.
    padded: Vec<u8>,
    /// Padded 1-D scanline (`padded_blocks * win`).
    pad: Vec<u8>,
    /// 1-D forward prefix extrema (`padded_blocks * win`).
    g: Vec<u8>,
    /// 1-D backward suffix extrema (`padded_blocks * win`).
    h: Vec<u8>,
    /// Vertical block suffix buffer (`min(win, height) * width`).
    h_rows: Vec<u8>,
    /// Running vertical backward accumulator row (`width`).
    acc_row: Vec<u8>,
    /// Running vertical forward accumulator row (`width`).
    g_row: Vec<u8>,
    /// Constant-border fill row (`width`).
    const_row: Vec<u8>,
}

impl GrayMorphScratch {
    /// Room for passes over a `width × height` frame with radius `rx` along rows and `ry`
    /// along columns.
    fn ensure(&mut self, width: usize, height: usize, (rx, ry): (usize, usize)) {
        let wh = width * height;
        grow(&mut self.h_tmp, wh);
        grow(&mut self.tmp2, wh);
        let win = 2 * rx + 1;
        let len_h = (width + 2 * rx).div_ceil(win) * win;
        grow(&mut self.pad, len_h);
        grow(&mut self.g, len_h);
        grow(&mut self.h, len_h);
        grow(&mut self.h_rows, (2 * ry + 1).min(height) * width);
        grow(&mut self.acc_row, width);
        grow(&mut self.g_row, width);
        grow(&mut self.const_row, width);
    }
}

fn grow(v: &mut Vec<u8>, len: usize) {
    if v.len() < len {
        v.resize(len, 0);
    }
}

#[inline(always)]
fn ext<const DILATE: bool>(a: u8, b: u8) -> u8 {
    if DILATE { a.max(b) } else { a.min(b) }
}

#[inline(always)]
const fn identity<const DILATE: bool>() -> u8 {
    if DILATE { 0 } else { 255 }
}

#[inline(always)]
fn border_fill(border: &BorderMode<u8>) -> u8 {
    match border {
        BorderMode::Constant(c) => *c,
        _ => 0,
    }
}

/// Apply 1-D extremum (`min` for `DILATE=false`, `max` for `DILATE=true`) to every row,
/// writing into `scratch.h_tmp[..width * height]`.
#[multiversion(targets = "simd")]
fn horizontal_pass<const DILATE: bool>(
    src: &[u8],
    width: usize,
    height: usize,
    radius: usize,
    border: &BorderMode<u8>,
    scratch: &mut GrayMorphScratch,
) {
    let win = 2 * radius + 1;
    let l_padded = width + 2 * radius;
    let blocks = l_padded.div_ceil(win);
    let m = blocks * win;
    let id = identity::<DILATE>();
    let fill = border_fill(border);

    let pad = &mut scratch.pad[..m];
    let g = &mut scratch.g[..m];
    let h = &mut scratch.h[..m];
    let h_tmp = &mut scratch.h_tmp[..width * height];

    pad[l_padded..m].fill(id);

    for y in 0..height {
        let row = &src[y * width..(y + 1) * width];
        pad[radius..radius + width].copy_from_slice(row);
        for k in 0..radius {
            pad[k] = match resolve_index(k as isize - radius as isize, width, border) {
                Some(i) => row[i],
                None => fill,
            };
            pad[radius + width + k] = match resolve_index((width + k) as isize, width, border) {
                Some(i) => row[i],
                None => fill,
            };
        }

        for b in 0..blocks {
            let s = b * win;
            let mut acc_f = id;
            for i in s..s + win {
                acc_f = ext::<DILATE>(acc_f, pad[i]);
                g[i] = acc_f;
            }
            let mut acc_b = id;
            for i in (s..s + win).rev() {
                acc_b = ext::<DILATE>(acc_b, pad[i]);
                h[i] = acc_b;
            }
        }

        let dst_row = &mut h_tmp[y * width..(y + 1) * width];
        for x in 0..width {
            dst_row[x] = ext::<DILATE>(h[x], g[x + win - 1]);
        }
    }
}

#[inline(always)]
fn row_combine<const DILATE: bool>(acc: &mut [u8], row: &[u8]) {
    for (a, &v) in acc.iter_mut().zip(row.iter()) {
        *a = ext::<DILATE>(*a, v);
    }
}

#[inline(always)]
fn row_combine_two<const DILATE: bool>(dst: &mut [u8], a: &[u8], b: &[u8]) {
    for ((d, &va), &vb) in dst.iter_mut().zip(a.iter()).zip(b.iter()) {
        *d = ext::<DILATE>(va, vb);
    }
}

#[inline(always)]
fn resolve_padded_row<'a>(
    h_tmp: &'a [u8],
    const_row: &'a [u8],
    width: usize,
    height: usize,
    radius: usize,
    p: usize,
    border: &BorderMode<u8>,
) -> &'a [u8] {
    match resolve_index(p as isize - radius as isize, height, border) {
        Some(sy) => &h_tmp[sy * width..(sy + 1) * width],
        None => const_row,
    }
}

/// Apply 1-D vertical extremum over `scratch.h_tmp` -> `dst` using block-streaming suffix rows.
#[multiversion(targets = "simd")]
fn vertical_pass<const DILATE: bool>(
    width: usize,
    height: usize,
    radius: usize,
    border: &BorderMode<u8>,
    scratch: &mut GrayMorphScratch,
    dst: &mut [u8],
) {
    let win = 2 * radius + 1;
    let l_padded = height + 2 * radius;
    let id = identity::<DILATE>();
    let fill = border_fill(border);

    scratch.const_row[..width].fill(fill);
    let h_tmp = &scratch.h_tmp[..width * height];
    let const_row = &scratch.const_row[..width];
    let h_rows = &mut scratch.h_rows[..win.min(height) * width];
    let acc_row = &mut scratch.acc_row[..width];
    let g_row = &mut scratch.g_row[..width];

    let mut y0 = 0usize;
    let mut by = 0usize;
    while y0 < height {
        let out_count = (height - y0).min(win);
        let block_end = (by + 1) * win;

        // Backward suffix pass inside block `by`, clamping above `l_padded` cleanly.
        acc_row.fill(id);
        let start_p = block_end.min(l_padded);
        let mut applied_const = false;
        for p in (y0..start_p).rev() {
            let jy = p - y0;
            let sy_opt = resolve_index(p as isize - radius as isize, height, border);
            match sy_opt {
                Some(sy) => {
                    row_combine::<DILATE>(acc_row, &h_tmp[sy * width..(sy + 1) * width]);
                }
                None => {
                    if !applied_const {
                        row_combine::<DILATE>(acc_row, const_row);
                        applied_const = true;
                    }
                }
            }
            if jy < out_count {
                h_rows[jy * width..(jy + 1) * width].copy_from_slice(acc_row);
            }
        }
        // Row `jy == 0` sees the full block `by`, so `h[y0]` equals `op(h[y0], g[y0 + win - 1])`.
        dst[y0 * width..(y0 + 1) * width].copy_from_slice(&h_rows[..width]);

        // Forward prefix pass in block `by + 1` for `jy = 1..out_count`.
        if out_count > 1 {
            let first_row =
                resolve_padded_row(h_tmp, const_row, width, height, radius, block_end, border);
            g_row.copy_from_slice(first_row);
            let y1 = y0 + 1;
            row_combine_two::<DILATE>(
                &mut dst[y1 * width..(y1 + 1) * width],
                &h_rows[width..2 * width],
                g_row,
            );

            for jy in 2..out_count {
                let p = block_end + jy - 1;
                let row = resolve_padded_row(h_tmp, const_row, width, height, radius, p, border);
                row_combine::<DILATE>(g_row, row);
                let y = y0 + jy;
                row_combine_two::<DILATE>(
                    &mut dst[y * width..(y + 1) * width],
                    &h_rows[jy * width..(jy + 1) * width],
                    g_row,
                );
            }
        }

        y0 += out_count;
        by += 1;
    }
}

/// One extremum over a `(2·rx + 1) × (2·ry + 1)` box, `radii = (rx, ry)`.
fn extremum_2d_into<const DILATE: bool>(
    src: &[u8],
    width: usize,
    height: usize,
    (rx, ry): (usize, usize),
    border: &BorderMode<u8>,
    scratch: &mut GrayMorphScratch,
    dst: &mut [u8],
) {
    horizontal_pass::<DILATE>(src, width, height, rx, border, scratch);
    vertical_pass::<DILATE>(width, height, ry, border, scratch, dst);
}

/// Two extrema in a row: opening is `<false, true>` and closing `<true, false>`.
///
/// The second pass sees the first one's result up to one radius past the frame. Under `Clamp`
/// and `Reflect101` the values there repeat ones inside, so applying the border rule to the
/// cropped first pass still keeps opening below and closing above the input. Under `Constant`
/// it does not: the true values near the frame are not the constant. There, both passes run on
/// the image padded with it.
fn compound_into<const FIRST: bool, const SECOND: bool>(
    src: &[u8],
    width: usize,
    height: usize,
    radius: usize,
    border: &BorderMode<u8>,
    scratch: &mut GrayMorphScratch,
    dst: &mut [u8],
) {
    let BorderMode::Constant(fill) = *border else {
        let radii = (radius, radius);
        let mut tmp2 = core::mem::take(&mut scratch.tmp2);
        let first = &mut tmp2[..width * height];
        extremum_2d_into::<FIRST>(src, width, height, radii, border, scratch, first);
        extremum_2d_into::<SECOND>(first, width, height, radii, border, scratch, dst);
        scratch.tmp2 = tmp2;
        return;
    };

    // A radius past the image size changes nothing, which keeps the padded image within nine
    // times the source. Along a row, the first pass moves monotonically towards the constant
    // outside the frame, so the second pass at `x` is decided by the frame and by its far ends
    // `x - r` and `x + r`. For any `r >= width` the frame positions see the whole row, and the
    // far ends see the columns up to `x` and from `x` on.
    let (rx, ry) = (radius.min(width), radius.min(height));
    let (pw, ph) = (width + 2 * rx, height + 2 * ry);
    scratch.ensure(pw, ph, (rx, ry));
    let mut padded = core::mem::take(&mut scratch.padded);
    let mut tmp2 = core::mem::take(&mut scratch.tmp2);
    let first = &mut tmp2[..pw * ph];

    padded.clear();
    padded.resize(pw * ph, fill);
    for (row, out) in src
        .chunks_exact(width)
        .zip(padded.chunks_exact_mut(pw).skip(ry))
    {
        out[rx..rx + width].copy_from_slice(row);
    }
    extremum_2d_into::<FIRST>(&padded, pw, ph, (rx, ry), border, scratch, first);
    extremum_2d_into::<SECOND>(first, pw, ph, (rx, ry), border, scratch, &mut padded);
    for (row, out) in padded
        .chunks_exact(pw)
        .skip(ry)
        .zip(dst.chunks_exact_mut(width))
    {
        out.copy_from_slice(&row[rx..rx + width]);
    }

    scratch.padded = padded;
    scratch.tmp2 = tmp2;
}

#[multiversion(targets = "simd")]
fn saturating_sub_in_place_lhs(dst: &mut [u8], rhs: &[u8]) {
    for (d, &vr) in dst.iter_mut().zip(rhs.iter()) {
        *d = d.saturating_sub(vr);
    }
}

#[multiversion(targets = "simd")]
fn saturating_sub_in_place_rhs(lhs: &[u8], dst: &mut [u8]) {
    for (d, &vl) in dst.iter_mut().zip(lhs.iter()) {
        *d = vl.saturating_sub(*d);
    }
}

fn prepare_and_check(
    src: &[u8],
    width: usize,
    height: usize,
    radius: usize,
    dst: &[u8],
    scratch: &mut GrayMorphScratch,
) -> bool {
    assert_eq!(src.len(), width * height, "src length mismatch");
    assert_eq!(dst.len(), width * height, "dst length mismatch");
    assert!(radius <= MAX_RADIUS, "morph radius exceeds MAX_RADIUS");
    if width == 0 || height == 0 {
        return false;
    }
    scratch.ensure(width, height, (radius, radius));
    true
}

/// Grayscale `(2·radius + 1)²` erosion (box minimum) on `u8`.
pub(crate) fn erode_gray_into(
    src: &[u8],
    width: usize,
    height: usize,
    radius: usize,
    border: &BorderMode<u8>,
    scratch: &mut GrayMorphScratch,
    dst: &mut [u8],
) {
    if !prepare_and_check(src, width, height, radius, dst, scratch) {
        return;
    }
    if radius == 0 {
        dst.copy_from_slice(src);
        return;
    }
    extremum_2d_into::<false>(src, width, height, (radius, radius), border, scratch, dst);
}

/// Grayscale `(2·radius + 1)²` dilation (box maximum) on `u8`.
pub(crate) fn dilate_gray_into(
    src: &[u8],
    width: usize,
    height: usize,
    radius: usize,
    border: &BorderMode<u8>,
    scratch: &mut GrayMorphScratch,
    dst: &mut [u8],
) {
    if !prepare_and_check(src, width, height, radius, dst, scratch) {
        return;
    }
    if radius == 0 {
        dst.copy_from_slice(src);
        return;
    }
    extremum_2d_into::<true>(src, width, height, (radius, radius), border, scratch, dst);
}

/// Grayscale morphological opening (`dilate(erode(src))`) with a `(2·radius + 1)²` box element.
pub(crate) fn open_gray_into(
    src: &[u8],
    width: usize,
    height: usize,
    radius: usize,
    border: &BorderMode<u8>,
    scratch: &mut GrayMorphScratch,
    dst: &mut [u8],
) {
    if !prepare_and_check(src, width, height, radius, dst, scratch) {
        return;
    }
    if radius == 0 {
        dst.copy_from_slice(src);
        return;
    }
    compound_into::<false, true>(src, width, height, radius, border, scratch, dst);
}

/// Grayscale morphological closing (`erode(dilate(src))`) with a `(2·radius + 1)²` box element.
pub(crate) fn close_gray_into(
    src: &[u8],
    width: usize,
    height: usize,
    radius: usize,
    border: &BorderMode<u8>,
    scratch: &mut GrayMorphScratch,
    dst: &mut [u8],
) {
    if !prepare_and_check(src, width, height, radius, dst, scratch) {
        return;
    }
    if radius == 0 {
        dst.copy_from_slice(src);
        return;
    }
    compound_into::<true, false>(src, width, height, radius, border, scratch, dst);
}

/// Grayscale morphological gradient (`dilate(src) - erode(src)`) with a `(2·radius + 1)²` box element.
pub(crate) fn morph_gradient_into(
    src: &[u8],
    width: usize,
    height: usize,
    radius: usize,
    border: &BorderMode<u8>,
    scratch: &mut GrayMorphScratch,
    dst: &mut [u8],
) {
    if !prepare_and_check(src, width, height, radius, dst, scratch) {
        return;
    }
    if radius == 0 {
        dst.fill(0);
        return;
    }
    let mut tmp2 = core::mem::take(&mut scratch.tmp2);
    extremum_2d_into::<false>(
        src,
        width,
        height,
        (radius, radius),
        border,
        scratch,
        &mut tmp2[..width * height],
    );
    extremum_2d_into::<true>(src, width, height, (radius, radius), border, scratch, dst);
    saturating_sub_in_place_lhs(dst, &tmp2[..width * height]);
    scratch.tmp2 = tmp2;
}

/// White top-hat (`src - open(src)`) with a `(2·radius + 1)²` box structuring element.
pub(crate) fn top_hat_into(
    src: &[u8],
    width: usize,
    height: usize,
    radius: usize,
    border: &BorderMode<u8>,
    scratch: &mut GrayMorphScratch,
    dst: &mut [u8],
) {
    if !prepare_and_check(src, width, height, radius, dst, scratch) {
        return;
    }
    if radius == 0 {
        dst.fill(0);
        return;
    }
    open_gray_into(src, width, height, radius, border, scratch, dst);
    saturating_sub_in_place_rhs(src, dst);
}

/// Black top-hat (`close(src) - src`) with a `(2·radius + 1)²` box structuring element.
pub(crate) fn black_hat_into(
    src: &[u8],
    width: usize,
    height: usize,
    radius: usize,
    border: &BorderMode<u8>,
    scratch: &mut GrayMorphScratch,
    dst: &mut [u8],
) {
    if !prepare_and_check(src, width, height, radius, dst, scratch) {
        return;
    }
    if radius == 0 {
        dst.fill(0);
        return;
    }
    close_gray_into(src, width, height, radius, border, scratch, dst);
    saturating_sub_in_place_lhs(dst, src);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_extremum<const DILATE: bool>(
        src: &[u8],
        w: usize,
        h: usize,
        r: usize,
        border: &BorderMode<u8>,
    ) -> Vec<u8> {
        let mut out = vec![0u8; w * h];
        let fill = border_fill(border);
        let ri = r as isize;
        for y in 0..h {
            for x in 0..w {
                let mut best = identity::<DILATE>();
                for dy in -ri..=ri {
                    let sy = resolve_index(y as isize + dy, h, border);
                    for dx in -ri..=ri {
                        let sx = resolve_index(x as isize + dx, w, border);
                        let px = match (sy, sx) {
                            (Some(yy), Some(xx)) => src[yy * w + xx],
                            _ => fill,
                        };
                        best = ext::<DILATE>(best, px);
                    }
                }
                out[y * w + x] = best;
            }
        }
        out
    }

    /// `SECOND(FIRST(src))` by definition. A constant border is a plane of that value around
    /// the image, so both passes run on the image padded with it, and the frame is cut out.
    fn naive_compound<const FIRST: bool, const SECOND: bool>(
        src: &[u8],
        w: usize,
        h: usize,
        r: usize,
        border: &BorderMode<u8>,
    ) -> Vec<u8> {
        let BorderMode::Constant(c) = *border else {
            let first = naive_extremum::<FIRST>(src, w, h, r, border);
            return naive_extremum::<SECOND>(&first, w, h, r, border);
        };
        // Farther than either pass can see from the frame.
        let p = 2 * r + 1;
        let (pw, ph) = (w + 2 * p, h + 2 * p);
        let mut plane = vec![c; pw * ph];
        for y in 0..h {
            plane[(y + p) * pw + p..][..w].copy_from_slice(&src[y * w..][..w]);
        }
        let first = naive_extremum::<FIRST>(&plane, pw, ph, r, border);
        let second = naive_extremum::<SECOND>(&first, pw, ph, r, border);
        (0..h)
            .flat_map(|y| second[(y + p) * pw + p..][..w].to_vec())
            .collect()
    }

    fn seeded_image(w: usize, h: usize, seed: u64) -> Vec<u8> {
        let mut state = seed | 1;
        (0..w * h)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                (state >> 56) as u8
            })
            .collect()
    }

    #[test]
    fn all_seven_ops_match_naive_2d_reference_bit_for_bit() {
        let mut scratch = GrayMorphScratch::default();
        let borders = [
            BorderMode::Clamp,
            BorderMode::Reflect101,
            BorderMode::Constant(0),
            BorderMode::Constant(128),
            BorderMode::Constant(255),
        ];
        let cases = [
            (1, 1, 0),
            (1, 1, 3),
            (2, 3, 5),
            (7, 5, 1),
            (16, 15, 2),
            (31, 29, 5),
            (43, 37, 11),
            // Narrower than the element in one direction or both.
            (1, 9, 2),
            (9, 1, 4),
            (3, 20, 5),
            (6, 4, 6),
            (4, 5, 13),
        ];

        for (idx, &(w, h, r)) in cases.iter().enumerate() {
            let src = seeded_image(w, h, 0xABCD_EF00 + idx as u64);
            let mut got = vec![0u8; w * h];
            for border in &borders {
                let want_erode = naive_extremum::<false>(&src, w, h, r, border);
                let want_dilate = naive_extremum::<true>(&src, w, h, r, border);
                let want_open = naive_compound::<false, true>(&src, w, h, r, border);
                let want_close = naive_compound::<true, false>(&src, w, h, r, border);
                let want_grad: Vec<u8> = want_dilate
                    .iter()
                    .zip(&want_erode)
                    .map(|(&d, &e)| d.saturating_sub(e))
                    .collect();
                let want_top: Vec<u8> = src
                    .iter()
                    .zip(&want_open)
                    .map(|(&s, &o)| s.saturating_sub(o))
                    .collect();
                let want_black: Vec<u8> = want_close
                    .iter()
                    .zip(&src)
                    .map(|(&c, &s)| c.saturating_sub(s))
                    .collect();

                erode_gray_into(&src, w, h, r, border, &mut scratch, &mut got);
                assert_eq!(got, want_erode, "erode mismatch {w}x{h} r={r} {border:?}");

                dilate_gray_into(&src, w, h, r, border, &mut scratch, &mut got);
                assert_eq!(got, want_dilate, "dilate mismatch {w}x{h} r={r} {border:?}");

                open_gray_into(&src, w, h, r, border, &mut scratch, &mut got);
                assert_eq!(got, want_open, "open mismatch {w}x{h} r={r} {border:?}");

                close_gray_into(&src, w, h, r, border, &mut scratch, &mut got);
                assert_eq!(got, want_close, "close mismatch {w}x{h} r={r} {border:?}");

                morph_gradient_into(&src, w, h, r, border, &mut scratch, &mut got);
                assert_eq!(got, want_grad, "grad mismatch {w}x{h} r={r} {border:?}");

                top_hat_into(&src, w, h, r, border, &mut scratch, &mut got);
                assert_eq!(got, want_top, "top_hat mismatch {w}x{h} r={r} {border:?}");

                black_hat_into(&src, w, h, r, border, &mut scratch, &mut got);
                assert_eq!(
                    got, want_black,
                    "black_hat mismatch {w}x{h} r={r} {border:?}"
                );
            }
        }
    }

    #[test]
    fn a_constant_border_does_not_eat_into_a_flat_image() {
        let mut scratch = GrayMorphScratch::default();
        let mut got = vec![7u8; 25];
        for r in [1, 2, 5, 40] {
            let full = [255u8; 25];
            close_gray_into(
                &full,
                5,
                5,
                r,
                &BorderMode::Constant(0),
                &mut scratch,
                &mut got,
            );
            assert_eq!(got, full, "close r={r}");
            let zero = [0u8; 25];
            open_gray_into(
                &zero,
                5,
                5,
                r,
                &BorderMode::Constant(255),
                &mut scratch,
                &mut got,
            );
            assert_eq!(got, zero, "open r={r}");
        }
    }

    #[test]
    fn close_never_lowers_open_never_raises_and_both_are_idempotent() {
        let mut scratch = GrayMorphScratch::default();
        let borders = [
            BorderMode::Clamp,
            BorderMode::Reflect101,
            BorderMode::Constant(0),
            BorderMode::Constant(90),
            BorderMode::Constant(255),
        ];
        let sizes = [(1, 1), (1, 12), (12, 1), (5, 5), (3, 17), (33, 21)];
        for (seed, (w, h)) in (1u64..).zip(sizes) {
            let src = seeded_image(w, h, seed);
            for border in &borders {
                for r in [1, 2, 4, 9, 40] {
                    let mut once = vec![0u8; w * h];
                    let mut twice = vec![0u8; w * h];
                    let at = format!("{w}x{h} r={r} {border:?}");
                    close_gray_into(&src, w, h, r, border, &mut scratch, &mut once);
                    close_gray_into(&once, w, h, r, border, &mut scratch, &mut twice);
                    assert!(once.iter().zip(&src).all(|(c, s)| c >= s), "close {at}");
                    assert!(once == twice, "close twice {at}");
                    open_gray_into(&src, w, h, r, border, &mut scratch, &mut once);
                    open_gray_into(&once, w, h, r, border, &mut scratch, &mut twice);
                    assert!(once.iter().zip(&src).all(|(o, s)| o <= s), "open {at}");
                    assert!(once == twice, "open twice {at}");
                }
            }
        }
    }

    /// Every small shape, each with a fresh scratch: the two axes then clamp the radius
    /// differently, and nothing is left over from a larger call.
    #[test]
    fn small_images_match_the_definition_under_a_constant_border() {
        let border = BorderMode::Constant(100);
        for (w, h) in (1..=7).flat_map(|w| (1..=7).map(move |h| (w, h))) {
            let src = seeded_image(w, h, (w * 8 + h) as u64);
            let mut got = vec![0u8; w * h];
            for r in 1..=8 {
                let mut scratch = GrayMorphScratch::default();
                open_gray_into(&src, w, h, r, &border, &mut scratch, &mut got);
                let want = naive_compound::<false, true>(&src, w, h, r, &border);
                assert_eq!(got, want, "open {w}x{h} r={r}");
                let mut scratch = GrayMorphScratch::default();
                close_gray_into(&src, w, h, r, &border, &mut scratch, &mut got);
                let want = naive_compound::<true, false>(&src, w, h, r, &border);
                assert_eq!(got, want, "close {w}x{h} r={r}");
            }
        }
    }

    #[test]
    fn the_largest_radius_on_a_small_image_needs_little_memory() {
        let (w, h) = (7, 3);
        let src = seeded_image(w, h, 5);
        let mut scratch = GrayMorphScratch::default();
        let (mut got, mut want) = (vec![0u8; w * h], vec![0u8; w * h]);
        for c in [0, 128, 255] {
            let border = BorderMode::Constant(c);
            // Any element wider than the image sees the same: all of it, and the constant.
            close_gray_into(&src, w, h, w, &border, &mut scratch, &mut want);
            close_gray_into(&src, w, h, MAX_RADIUS, &border, &mut scratch, &mut got);
            assert_eq!(got, want);
            open_gray_into(&src, w, h, w, &border, &mut scratch, &mut want);
            open_gray_into(&src, w, h, MAX_RADIUS, &border, &mut scratch, &mut got);
            assert_eq!(got, want);
        }
        assert!(scratch.tmp2.len() <= 9 * w * h, "{}", scratch.tmp2.len());
    }

    #[test]
    fn morphological_identities_duality_and_idempotence_hold() {
        let mut scratch = GrayMorphScratch::default();
        let (w, h, r) = (37usize, 29usize, 4usize);
        let src = seeded_image(w, h, 999);
        let inv: Vec<u8> = src.iter().map(|&v| 255 - v).collect();

        let mut e = vec![0u8; w * h];
        let mut d_inv = vec![0u8; w * h];
        erode_gray_into(&src, w, h, r, &BorderMode::Clamp, &mut scratch, &mut e);
        dilate_gray_into(&inv, w, h, r, &BorderMode::Clamp, &mut scratch, &mut d_inv);
        for (ve, vd) in e.iter().zip(&d_inv) {
            assert_eq!(*ve, 255 - *vd);
        }

        // Open and close are idempotent under Clamp/Reflect101 (extensive/anti-extensive properties).
        for border in [BorderMode::Clamp, BorderMode::Reflect101] {
            let mut o1 = vec![0u8; w * h];
            let mut o2 = vec![0u8; w * h];
            open_gray_into(&src, w, h, r, &border, &mut scratch, &mut o1);
            open_gray_into(&o1, w, h, r, &border, &mut scratch, &mut o2);
            assert_eq!(o1, o2, "open not idempotent for {border:?}");

            let mut c1 = vec![0u8; w * h];
            let mut c2 = vec![0u8; w * h];
            close_gray_into(&src, w, h, r, &border, &mut scratch, &mut c1);
            close_gray_into(&c1, w, h, r, &border, &mut scratch, &mut c2);
            assert_eq!(c1, c2, "close not idempotent for {border:?}");
        }
    }
}
