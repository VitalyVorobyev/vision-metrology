//! Constant-time (`O(1)` in kernel radius) 2-D median filter on `u8` images.
//!
//! Uses three specialized integer paths for the same exact `(2r + 1)²` definition:
//! - `r == 0`: identity copy.
//! - `r == 1`: 19-comparator 3×3 sorting network vectorized across contiguous padded rows.
//! - `2 <= r <= 127`: L1-resident vertical-strip Perreault–Hébert histogram in `u16` (`(2r + 1)² ≤ 65_025`).
//! - `128 <= r <= 32_767`: Perreault–Hébert histogram with `u32` window accumulators so arbitrary
//!   radii up to `32_767` stay overflow-free and `O(1)` per radius.
//!
//! All paths are pure safe Rust and bit-identical to sorting every `(2r + 1)²` window.

use multiversion::multiversion;

use crate::raster::{BorderMode, resolve_index};

/// Largest supported kernel radius: keeps column histogram counts (`2r + 1 ≤ 65_535`) inside
/// `u16` and total window sample counts (`(2r + 1)² ≤ 4_294_836_225`) inside `u32`.
pub(crate) const MAX_RADIUS: usize = 32_767;

/// Largest radius whose full `(2r + 1)²` window sum (`≤ 255² = 65_025`) fits in `u16`.
const U16_WIN_MAX_RADIUS: usize = 127;

/// Output columns per vertical strip on the `u16` histogram path (~80 KB column state at `r = 15`).
const STRIPE_W: usize = 128;

/// Reusable scratch for the 2-D `u8` median filter. Grows on demand to the largest image width
/// and radius seen so subsequent frames perform zero heap allocations.
#[derive(Default, Debug)]
pub(crate) struct MedianScratch {
    /// Per-column fine histograms grouped into 16 buckets of 16 bins.
    col_fine: Vec<[[u16; 16]; 16]>,
    /// Per-column 16-bin coarse sums matching `col_fine`.
    col_coarse: Vec<[u16; 16]>,
    /// Pre-resolved horizontal column index (`width` is sentinel for `BorderMode::Constant`).
    h_col: Vec<usize>,
    /// Three padded source rows (`width + 2`) reused on the 3×3 sorting-network path.
    pad_rows: [Vec<u8>; 3],
}

impl MedianScratch {
    fn ensure(&mut self, width: usize, radius: usize) {
        let cols = if radius <= U16_WIN_MAX_RADIUS {
            (STRIPE_W.min(width) + 2 * radius).max(width + 1)
        } else {
            width + 1
        };
        if self.col_fine.len() < cols {
            self.col_fine.resize(cols, [[0; 16]; 16]);
            self.col_coarse.resize(cols, [0; 16]);
        }
        let h_len = if radius <= U16_WIN_MAX_RADIUS {
            (STRIPE_W.min(width) + 2 * radius).max(width + 2 * radius)
        } else {
            width + 2 * radius
        };
        if self.h_col.len() < h_len {
            self.h_col.resize(h_len, 0);
        }
        for row in &mut self.pad_rows {
            if row.len() < width + 2 {
                row.resize(width + 2, 0);
            }
        }
    }
}

/// 2-D `(2·radius + 1)²` median filter on a tightly packed `u8` slice.
///
/// # Panics
/// Panics when slice lengths do not equal `width * height`, or `radius > MAX_RADIUS`.
pub(crate) fn median_into(
    src: &[u8],
    width: usize,
    height: usize,
    radius: usize,
    border: &BorderMode<u8>,
    scratch: &mut MedianScratch,
    dst: &mut [u8],
) {
    assert_eq!(src.len(), width * height, "src length mismatch");
    assert_eq!(dst.len(), width * height, "dst length mismatch");
    assert!(radius <= MAX_RADIUS, "median radius exceeds MAX_RADIUS");

    if width == 0 || height == 0 {
        return;
    }
    if radius == 0 {
        dst.copy_from_slice(src);
        return;
    }

    scratch.ensure(width, radius);

    if radius == 1 {
        median3x3_dispatch(src, width, height, border, &mut scratch.pad_rows, dst);
        return;
    }
    if radius <= U16_WIN_MAX_RADIUS {
        median_u16_striped_dispatch(src, width, height, radius, border, scratch, dst);
        return;
    }

    let padded_w = width + 2 * radius;
    for (p, slot) in scratch.h_col[..padded_w].iter_mut().enumerate() {
        *slot = resolve_index(p as isize - radius as isize, width, border).unwrap_or(width);
    }
    median_u32_dispatch(src, width, height, radius, border, scratch, dst);
}

#[inline(always)]
fn sort3(a: u8, b: u8, c: u8) -> (u8, u8, u8) {
    let lo = a.min(b);
    let hi = a.max(b);
    let mid_hi = hi.min(c);
    let max = hi.max(c);
    (lo.min(mid_hi), lo.max(mid_hi), max)
}

#[inline(always)]
fn median3(a: u8, b: u8, c: u8) -> u8 {
    a.max(b.min(c)).min(b.max(c))
}

fn fill_padded_row(
    src: &[u8],
    width: usize,
    y: isize,
    height: usize,
    border: &BorderMode<u8>,
    out: &mut [u8],
) {
    let fill = match border {
        BorderMode::Constant(c) => *c,
        _ => 0,
    };
    match resolve_index(y, height, border) {
        None => out[..width + 2].fill(fill),
        Some(sy) => {
            let row = &src[sy * width..(sy + 1) * width];
            out[1..width + 1].copy_from_slice(row);
            out[0] = match resolve_index(-1, width, border) {
                Some(ix) => row[ix],
                None => fill,
            };
            out[width + 1] = match resolve_index(width as isize, width, border) {
                Some(ix) => row[ix],
                None => fill,
            };
        }
    }
}

#[multiversion(targets = "simd")]
fn median3x3_dispatch(
    src: &[u8],
    width: usize,
    height: usize,
    border: &BorderMode<u8>,
    pad_rows: &mut [Vec<u8>; 3],
    dst: &mut [u8],
) {
    fill_padded_row(src, width, -1, height, border, &mut pad_rows[0]);
    fill_padded_row(src, width, 0, height, border, &mut pad_rows[1]);

    for y in 0..height {
        let idx0 = y % 3;
        let idx1 = (y + 1) % 3;
        let idx2 = (y + 2) % 3;
        fill_padded_row(
            src,
            width,
            y as isize + 1,
            height,
            border,
            &mut pad_rows[idx2],
        );

        let r0 = &pad_rows[idx0][..width + 2];
        let r1 = &pad_rows[idx1][..width + 2];
        let r2 = &pad_rows[idx2][..width + 2];
        let dst_row = &mut dst[y * width..(y + 1) * width];

        for x in 0..width {
            let (min0, mid0, max0) = sort3(r0[x], r1[x], r2[x]);
            let (min1, mid1, max1) = sort3(r0[x + 1], r1[x + 1], r2[x + 1]);
            let (min2, mid2, max2) = sort3(r0[x + 2], r1[x + 2], r2[x + 2]);
            let a = min0.max(min1).max(min2);
            let b = median3(mid0, mid1, mid2);
            let c = max0.min(max1).min(max2);
            dst_row[x] = median3(a, b, c);
        }
    }
}

#[multiversion(targets = "simd")]
fn median_u16_striped_dispatch(
    src: &[u8],
    width: usize,
    height: usize,
    radius: usize,
    border: &BorderMode<u8>,
    scratch: &mut MedianScratch,
    dst: &mut [u8],
) {
    let d = 2 * radius + 1;
    let target = (d * d / 2) as u16;
    let fill = match border {
        BorderMode::Constant(c) => *c,
        _ => 0,
    };

    let mut x0 = 0usize;
    while x0 < width {
        let tw = (width - x0).min(STRIPE_W);
        let strip_cols = tw + 2 * radius;
        let col_fine = &mut scratch.col_fine[..strip_cols];
        let col_coarse = &mut scratch.col_coarse[..strip_cols];
        col_fine.fill([[0; 16]; 16]);
        col_coarse.fill([0; 16]);

        let interior = x0 >= radius && x0 + tw + radius <= width;
        let src_cols = &mut scratch.h_col[..strip_cols];
        if !interior {
            for (c, slot) in src_cols.iter_mut().enumerate() {
                *slot = resolve_index((x0 + c) as isize - radius as isize, width, border)
                    .unwrap_or(width);
            }
        }

        // Initialize strip column histograms at y = 0.
        let mut const_rows = 0u16;
        for k in 0..d {
            match resolve_index(k as isize - radius as isize, height, border) {
                None => const_rows += 1,
                Some(sy) => {
                    let row = &src[sy * width..(sy + 1) * width];
                    if interior {
                        let slice = &row[x0 - radius..x0 - radius + strip_cols];
                        for (c, &px) in slice.iter().enumerate() {
                            col_add(&mut col_fine[c], &mut col_coarse[c], px);
                        }
                    } else {
                        for (c, &sx) in src_cols.iter().enumerate() {
                            let px = if sx < width { row[sx] } else { fill };
                            col_add(&mut col_fine[c], &mut col_coarse[c], px);
                        }
                    }
                }
            }
        }
        if const_rows > 0 {
            let v = fill as usize;
            let b = v >> 4;
            let f = v & 15;
            for c in 0..strip_cols {
                col_fine[c][b][f] += const_rows;
                col_coarse[c][b] += const_rows;
            }
        }

        for y in 0..height {
            let mut win_coarse = [0u16; 16];
            let mut win_fine = [[0u16; 16]; 16];
            let mut fine_x = [-1isize; 16];

            for cc in &col_coarse[..d] {
                add_16_u16(&mut win_coarse, cc);
            }

            let dst_row = &mut dst[y * width + x0..y * width + x0 + tw];
            for (x, out) in dst_row.iter_mut().enumerate() {
                if x > 0 {
                    sub_add_16_u16(&mut win_coarse, &col_coarse[x - 1], &col_coarse[x + d - 1]);
                }

                let mut sum = 0u16;
                let mut b = 0usize;
                while b < 15 {
                    let next = sum + win_coarse[b];
                    if next > target {
                        break;
                    }
                    sum = next;
                    b += 1;
                }

                let prev = fine_x[b];
                if prev < 0 || (x - prev as usize) >= d {
                    win_fine[b].fill(0);
                    for cf in &col_fine[x..x + d] {
                        add_16_u16(&mut win_fine[b], &cf[b]);
                    }
                } else {
                    let mut s = prev as usize;
                    while s < x {
                        sub_add_16_u16(&mut win_fine[b], &col_fine[s][b], &col_fine[s + d][b]);
                        s += 1;
                    }
                }
                fine_x[b] = x as isize;

                let mut f = 0usize;
                while f < 15 {
                    let next = sum + win_fine[b][f];
                    if next > target {
                        break;
                    }
                    sum = next;
                    f += 1;
                }
                *out = ((b << 4) | f) as u8;
            }

            if y + 1 < height {
                let out_row = resolve_index(y as isize - radius as isize, height, border)
                    .map(|sy| &src[sy * width..(sy + 1) * width]);
                let in_row = resolve_index(y as isize + radius as isize + 1, height, border)
                    .map(|sy| &src[sy * width..(sy + 1) * width]);
                if interior {
                    let start = x0 - radius;
                    step_columns(
                        col_fine,
                        col_coarse,
                        out_row.map(|r| &r[start..start + strip_cols]),
                        in_row.map(|r| &r[start..start + strip_cols]),
                        fill,
                    );
                } else {
                    step_strip_border_columns(
                        col_fine, col_coarse, src_cols, width, out_row, in_row, fill,
                    );
                }
            }
        }

        x0 += tw;
    }
}

#[multiversion(targets = "simd")]
fn median_u32_dispatch(
    src: &[u8],
    width: usize,
    height: usize,
    radius: usize,
    border: &BorderMode<u8>,
    scratch: &mut MedianScratch,
    dst: &mut [u8],
) {
    let d = 2 * radius + 1;
    let padded_w = width + 2 * radius;
    let target = (d * d / 2) as u32;

    let col_fine = &mut scratch.col_fine[..=width];
    let col_coarse = &mut scratch.col_coarse[..=width];
    col_fine.fill([[0; 16]; 16]);
    col_coarse.fill([0; 16]);

    let fill = match border {
        BorderMode::Constant(c) => {
            let v = *c as usize;
            col_fine[width][v >> 4][v & 15] = d as u16;
            col_coarse[width][v >> 4] = d as u16;
            *c
        }
        _ => 0,
    };

    let mut const_rows = 0u16;
    for k in 0..d {
        match resolve_index(k as isize - radius as isize, height, border) {
            Some(sy) => {
                for (j, &px) in src[sy * width..(sy + 1) * width].iter().enumerate() {
                    col_add(&mut col_fine[j], &mut col_coarse[j], px);
                }
            }
            None => const_rows += 1,
        }
    }
    if const_rows > 0 {
        let v = fill as usize;
        let b = v >> 4;
        let f = v & 15;
        for j in 0..width {
            col_fine[j][b][f] += const_rows;
            col_coarse[j][b] += const_rows;
        }
    }

    let h_col = &scratch.h_col[..padded_w];

    for y in 0..height {
        let mut win_coarse = [0u32; 16];
        let mut win_fine = [[0u32; 16]; 16];
        let mut fine_x = [-1isize; 16];

        for &c in &h_col[..d] {
            add_16_u32(&mut win_coarse, &col_coarse[c]);
        }

        let dst_row = &mut dst[y * width..(y + 1) * width];
        for (x, out) in dst_row.iter_mut().enumerate() {
            if x > 0 {
                sub_add_16_u32(
                    &mut win_coarse,
                    &col_coarse[h_col[x - 1]],
                    &col_coarse[h_col[x + d - 1]],
                );
            }

            let mut sum = 0u32;
            let mut b = 0usize;
            while b < 15 {
                let next = sum + win_coarse[b];
                if next > target {
                    break;
                }
                sum = next;
                b += 1;
            }

            let prev = fine_x[b];
            if prev < 0 || (x - prev as usize) >= d {
                win_fine[b].fill(0);
                for &c in &h_col[x..x + d] {
                    add_16_u32(&mut win_fine[b], &col_fine[c][b]);
                }
            } else {
                let mut s = prev as usize;
                while s < x {
                    sub_add_16_u32(
                        &mut win_fine[b],
                        &col_fine[h_col[s]][b],
                        &col_fine[h_col[s + d]][b],
                    );
                    s += 1;
                }
            }
            fine_x[b] = x as isize;

            let mut f = 0usize;
            while f < 15 {
                let next = sum + win_fine[b][f];
                if next > target {
                    break;
                }
                sum = next;
                f += 1;
            }
            *out = ((b << 4) | f) as u8;
        }

        if y + 1 < height {
            let out_row = resolve_index(y as isize - radius as isize, height, border)
                .map(|sy| &src[sy * width..(sy + 1) * width]);
            let in_row = resolve_index(y as isize + radius as isize + 1, height, border)
                .map(|sy| &src[sy * width..(sy + 1) * width]);
            step_columns(
                &mut col_fine[..width],
                &mut col_coarse[..width],
                out_row,
                in_row,
                fill,
            );
        }
    }
}

#[inline(always)]
fn add_16_u16(dst: &mut [u16; 16], src: &[u16; 16]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = d.wrapping_add(s);
    }
}

#[inline(always)]
fn sub_add_16_u16(dst: &mut [u16; 16], sub: &[u16; 16], add: &[u16; 16]) {
    for i in 0..16 {
        dst[i] = dst[i].wrapping_sub(sub[i]).wrapping_add(add[i]);
    }
}

#[inline(always)]
fn add_16_u32(dst: &mut [u32; 16], src: &[u16; 16]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s as u32;
    }
}

#[inline(always)]
fn sub_add_16_u32(dst: &mut [u32; 16], sub: &[u16; 16], add: &[u16; 16]) {
    for i in 0..16 {
        dst[i] = dst[i] - sub[i] as u32 + add[i] as u32;
    }
}

#[inline(always)]
fn col_sub(col_f: &mut [[u16; 16]; 16], col_c: &mut [u16; 16], v: u8) {
    let idx = v as usize;
    col_f[idx >> 4][idx & 15] -= 1;
    col_c[idx >> 4] -= 1;
}

#[inline(always)]
fn col_add(col_f: &mut [[u16; 16]; 16], col_c: &mut [u16; 16], v: u8) {
    let idx = v as usize;
    col_f[idx >> 4][idx & 15] += 1;
    col_c[idx >> 4] += 1;
}

fn step_columns(
    col_fine: &mut [[[u16; 16]; 16]],
    col_coarse: &mut [[u16; 16]],
    out_row: Option<&[u8]>,
    in_row: Option<&[u8]>,
    fill: u8,
) {
    match (out_row, in_row) {
        (Some(sub), Some(add)) => {
            for ((cf, cc), (&vs, &va)) in col_fine
                .iter_mut()
                .zip(col_coarse.iter_mut())
                .zip(sub.iter().zip(add.iter()))
            {
                if vs != va {
                    col_sub(cf, cc, vs);
                    col_add(cf, cc, va);
                }
            }
        }
        (None, Some(add)) => {
            for ((cf, cc), &va) in col_fine
                .iter_mut()
                .zip(col_coarse.iter_mut())
                .zip(add.iter())
            {
                if fill != va {
                    col_sub(cf, cc, fill);
                    col_add(cf, cc, va);
                }
            }
        }
        (Some(sub), None) => {
            for ((cf, cc), &vs) in col_fine
                .iter_mut()
                .zip(col_coarse.iter_mut())
                .zip(sub.iter())
            {
                if vs != fill {
                    col_sub(cf, cc, vs);
                    col_add(cf, cc, fill);
                }
            }
        }
        (None, None) => {}
    }
}

fn step_strip_border_columns(
    col_fine: &mut [[[u16; 16]; 16]],
    col_coarse: &mut [[u16; 16]],
    src_cols: &[usize],
    width: usize,
    out_row: Option<&[u8]>,
    in_row: Option<&[u8]>,
    fill: u8,
) {
    for ((cf, cc), &sx) in col_fine
        .iter_mut()
        .zip(col_coarse.iter_mut())
        .zip(src_cols.iter())
    {
        let vs = match out_row {
            Some(row) if sx < width => row[sx],
            _ => fill,
        };
        let va = match in_row {
            Some(row) if sx < width => row[sx],
            _ => fill,
        };
        if vs != va {
            col_sub(cf, cc, vs);
            col_add(cf, cc, va);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_median(src: &[u8], w: usize, h: usize, r: usize, border: &BorderMode<u8>) -> Vec<u8> {
        let mut out = vec![0u8; w * h];
        let mut win = Vec::with_capacity((2 * r + 1) * (2 * r + 1));
        let fill = match border {
            BorderMode::Constant(c) => *c,
            _ => 0,
        };
        let ri = r as isize;
        for y in 0..h {
            for x in 0..w {
                win.clear();
                for dy in -ri..=ri {
                    let sy = resolve_index(y as isize + dy, h, border);
                    for dx in -ri..=ri {
                        let sx = resolve_index(x as isize + dx, w, border);
                        let px = match (sy, sx) {
                            (Some(yy), Some(xx)) => src[yy * w + xx],
                            _ => fill,
                        };
                        win.push(px);
                    }
                }
                win.sort_unstable();
                out[y * w + x] = win[win.len() / 2];
            }
        }
        out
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
    fn bit_exact_against_naive_sort_across_radii_sizes_and_borders() {
        let mut scratch = MedianScratch::default();
        let borders = [
            BorderMode::Clamp,
            BorderMode::Reflect101,
            BorderMode::Constant(0),
            BorderMode::Constant(128),
            BorderMode::Constant(255),
        ];
        let cases = [
            (1, 1, 0),
            (1, 1, 1),
            (1, 1, 3),
            (2, 3, 5),
            (7, 5, 1),
            (16, 15, 2),
            (31, 29, 4),
            (43, 37, 9),
            (260, 20, 2),
        ];

        for (i, &(w, h, r)) in cases.iter().enumerate() {
            let src = seeded_image(w, h, 0xDEAD_BEEF_0000 + i as u64);
            let mut got = vec![0u8; w * h];
            for border in &borders {
                median_into(&src, w, h, r, border, &mut scratch, &mut got);
                let want = naive_median(&src, w, h, r, border);
                assert_eq!(got, want, "mismatch for {w}x{h} r={r} border={border:?}");
            }
        }
    }

    #[test]
    fn large_radius_u32_path_matches_naive_sort() {
        // Test the r > U16_WIN_MAX_RADIUS path explicitly on a tiny image so naive sort stays fast.
        let mut scratch = MedianScratch::default();
        let (w, h, r) = (5usize, 4usize, 130usize);
        let src = seeded_image(w, h, 0xCAFE_BABE);
        let mut got = vec![0u8; w * h];
        for border in [
            BorderMode::Clamp,
            BorderMode::Reflect101,
            BorderMode::Constant(99),
        ] {
            median_into(&src, w, h, r, &border, &mut scratch, &mut got);
            let want = naive_median(&src, w, h, r, &border);
            assert_eq!(got, want, "u32 path mismatch for {border:?}");
        }
    }

    #[test]
    fn structured_patterns_constant_ramp_and_salt_pepper_impulses() {
        let mut scratch = MedianScratch::default();
        let c = vec![173u8; 25 * 21];
        let mut out = vec![0u8; c.len()];
        median_into(
            &c,
            25,
            21,
            3,
            &BorderMode::Reflect101,
            &mut scratch,
            &mut out,
        );
        assert!(out.iter().all(|&v| v == 173));

        let (w, h) = (19, 17);
        let mut img = vec![100u8; w * h];
        img[4 * w + 5] = 255;
        img[10 * w + 11] = 0;
        img[0] = 255;
        median_into(
            &img,
            w,
            h,
            1,
            &BorderMode::Clamp,
            &mut scratch,
            &mut out[..w * h],
        );
        assert!(out[..w * h].iter().all(|&v| v == 100));

        let mut extremes = seeded_image(23, 19, 42);
        for (k, px) in extremes.iter_mut().enumerate() {
            *px = if k % 3 == 0 { 0 } else { 255 };
        }
        median_into(
            &extremes,
            23,
            19,
            2,
            &BorderMode::Constant(255),
            &mut scratch,
            &mut out[..23 * 19],
        );
        let want = naive_median(&extremes, 23, 19, 2, &BorderMode::Constant(255));
        assert_eq!(&out[..23 * 19], &want[..]);
    }
}
