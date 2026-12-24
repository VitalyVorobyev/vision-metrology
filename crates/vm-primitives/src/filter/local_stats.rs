//! Mean and standard deviation over a square window, at a cost that does not depend on its size.
//!
//! `u8` and `u16` keep running sums in integers, so nothing is lost: a flat window has a variance
//! of exactly 0. `f32` cannot do that. Differences of large running sums would leave rounding noise
//! in a bright flat area, and one huge pixel would spoil the rest of its row. So the `f32` path never
//! subtracts: it splits the window into two runs whose mean and squared deviation were built by
//! adding (van Herk), and merges them (Chan, Golub and LeVeque).

use multiversion::multiversion;

use crate::raster::{BorderMode, Error, Image, ImageView, Pixel, resolve_index};

/// The largest radius: windows of up to 2047 × 2047 pixels.
pub(super) const MAX_RADIUS: usize = 1023;

/// Mean and standard deviation of the pixels around each pixel, from
/// [`local_stats`](super::local_stats).
///
/// All three images have the size of the source.
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub struct LocalStats {
    /// Mean of the valid pixels in the window, in grey levels. NaN where the window holds none.
    pub mean: Image<f32>,
    /// Standard deviation of the valid pixels in the window about their mean, in grey levels: the
    /// root of the mean squared deviation, not divided by `count − 1`. It is 0 in a flat window
    /// and never negative. NaN where the window holds no valid pixel.
    pub std: Image<f32>,
    /// Number of valid pixels in the window: `(2·radius + 1)²` where neither the mask nor a
    /// non-finite pixel takes any away. A pixel that the border repeats counts each time.
    pub count: Image<u32>,
}

/// Reusable scratch. It grows to the largest size seen.
#[derive(Default, Debug)]
pub(super) struct LocalStatsScratch {
    int: IntRows,
    float: FloatRows,
}

/// Running sums per column of the padded image, `width + 2·radius` long.
#[derive(Default, Debug)]
struct IntRows {
    n: Vec<u32>,
    s: Vec<u64>,
    q: Vec<u64>,
}

/// Count, mean and summed squared deviation of a run of pixels, per column.
#[derive(Default, Debug)]
struct Moments {
    n: Vec<f64>,
    mean: Vec<f64>,
    m2: Vec<f64>,
}

impl Moments {
    fn resize(&mut self, len: usize) {
        for v in [&mut self.n, &mut self.mean, &mut self.m2] {
            v.clear();
            v.resize(len, 0.0);
        }
    }
}

#[derive(Default, Debug)]
struct FloatRows {
    /// One row of the image with its border, as single pixels.
    row: Moments,
    /// For each row of a block of `2·radius + 1` rows, the run from it to the block's end.
    below: Moments,
    /// The run from the start of the next block to the window's last row.
    above: Moments,
    /// The window's columns.
    cols: Moments,
    /// The same two runs along a row.
    right: Moments,
}

pub(super) fn run<P: Pixel>(
    src: &ImageView<'_, P>,
    mask: Option<&ImageView<'_, u8>>,
    radius: usize,
    border: BorderMode<P>,
    scratch: &mut LocalStatsScratch,
    out: &mut LocalStats,
) -> Result<(), Error> {
    if radius > MAX_RADIUS {
        return Err(Error::InvalidConfig(
            "local statistics take a radius of at most 1023",
        ));
    }
    let (w, h) = (src.width(), src.height());
    if let Some(m) = mask
        && (m.width(), m.height()) != (w, h)
    {
        return Err(Error::SizeMismatch {
            expected: w * h,
            actual: m.width() * m.height(),
        });
    }
    out.mean.resize_zeros(w, h);
    out.std.resize_zeros(w, h);
    out.count.resize_fill(w, h, 0);
    if w == 0 || h == 0 {
        return Ok(());
    }
    let job = Job {
        src,
        mask,
        r: radius,
        border,
    };
    if P::as_f32_slice(&[]).is_some() {
        float_run(&job, &mut scratch.float, out);
    } else {
        int_run(&job, &mut scratch.int, out);
    }
    Ok(())
}

struct Job<'a, P> {
    src: &'a ImageView<'a, P>,
    mask: Option<&'a ImageView<'a, u8>>,
    r: usize,
    border: BorderMode<P>,
}

impl<P: Pixel> Job<'_, P> {
    /// Calls `put(k, value, valid)` for each sample of row `y` with `r` samples of border on
    /// either side, where `k` counts from 0. `y` may lie outside the image.
    #[inline(always)]
    fn padded_row(&self, y: isize, mut put: impl FnMut(usize, P, bool)) {
        let (w, r) = (self.src.width(), self.r);
        let fill = match self.border {
            BorderMode::Constant(c) => c,
            _ => P::ZERO,
        };
        let Some(y) = resolve_index(y, self.src.height(), &self.border) else {
            for k in 0..w + 2 * r {
                put(k, fill, true);
            }
            return;
        };
        let row = self.src.row(y);
        let mask = self.mask.map(|m| m.row(y));
        match mask {
            None => {
                for (x, &v) in row.iter().enumerate() {
                    put(r + x, v, true);
                }
            }
            Some(mask) => {
                for (x, (&v, &m)) in row.iter().zip(mask).enumerate() {
                    put(r + x, v, m != 0);
                }
            }
        }
        for k in (0..r).chain(w + r..w + 2 * r) {
            match resolve_index(k as isize - r as isize, w, &self.border) {
                Some(x) => put(k, row[x], mask.is_none_or(|m| m[x] != 0)),
                None => put(k, fill, true),
            }
        }
    }
}

#[multiversion(targets("x86_64+avx2+fma", "x86_64+avx", "x86_64+sse4.1"))]
fn int_run<P: Pixel>(job: &Job<'_, P>, s: &mut IntRows, out: &mut LocalStats) {
    let (w, h, r) = (job.src.width(), job.src.height(), job.r);
    let len = w + 2 * r;
    s.n.clear();
    s.n.resize(len, 0);
    for v in [&mut s.s, &mut s.q] {
        v.clear();
        v.resize(len, 0);
    }
    let IntRows { n, s, q } = s;
    let value = |v: P| v.to_f32() as u64;
    let (n, s, q) = (&mut n[..len], &mut s[..len], &mut q[..len]);
    let add = |y: isize, n: &mut [u32], s: &mut [u64], q: &mut [u64]| {
        job.padded_row(y, |k, v, ok| {
            let v = if ok { value(v) } else { 0 };
            n[k] += u32::from(ok);
            s[k] += v;
            q[k] += v * v;
        });
    };
    for y in -(r as isize)..r as isize {
        add(y, n, s, q);
    }
    for y in 0..h {
        add((y + r) as isize, n, s, q);
        let range = y * w..(y + 1) * w;
        let mean = &mut out.mean.data_mut()[range.clone()];
        let std = &mut out.std.data_mut()[range.clone()];
        let count = &mut out.count.data_mut()[range];
        let (mut wn, mut ws, mut wq) = (0u32, 0u64, 0u64);
        for k in 0..2 * r {
            (wn, ws, wq) = (wn + n[k], ws + s[k], wq + q[k]);
        }
        for x in 0..w {
            let k = x + 2 * r;
            (wn, ws, wq) = (wn + n[k], ws + s[k], wq + q[k]);
            let nf = f64::from(wn);
            // `n·Σv² − (Σv)²` is exact and never negative. In `u16` it needs more than 64 bits
            // from a radius of 128.
            let spread = match u64::from(wn).checked_mul(wq) {
                Some(nq) => (nq - ws * ws) as f64,
                None => (u128::from(wn) * u128::from(wq) - u128::from(ws) * u128::from(ws)) as f64,
            };
            // With `n = 0` both are 0/0, the documented NaN.
            mean[x] = (ws as f64 / nf) as f32;
            std[x] = (spread.sqrt() / nf) as f32;
            count[x] = wn;
            (wn, ws, wq) = (wn - n[x], ws - s[x], wq - q[x]);
        }
        job.padded_row(y as isize - r as isize, |k, v, ok| {
            let v = if ok { value(v) } else { 0 };
            n[k] -= u32::from(ok);
            s[k] -= v;
            q[k] -= v * v;
        });
    }
}

/// How the second of two runs of `na` and `nb` pixels enters their union: its weight in the mean, and
/// the factor of the squared difference of the means in the summed squared deviation.
#[inline(always)]
fn weights(na: f64, nb: f64) -> (f64, f64) {
    let n = na + nb;
    // 0 for two empty runs.
    let t = nb / if n > 0.0 { n } else { 1.0 };
    (t, na * t)
}

/// Mean and summed squared deviation of the union of runs `a` and `b`.
#[inline(always)]
fn merge(a: (f64, f64), b: (f64, f64), (t, w): (f64, f64)) -> (f64, f64) {
    let d = b.0 - a.0;
    (a.0 + d * t, a.1 + b.1 + d * d * w)
}

/// Merges, column by column, `b` into `a`. Without `MASKED`, the runs have `na` and `nb` pixels in
/// every column, and the counts per column stay unused.
#[inline(always)]
fn merge_into<const MASKED: bool>(a: &mut Moments, b: &Moments, na: usize, nb: usize) {
    let len = b.mean.len();
    let (a1, a2) = (&mut a.mean[..len], &mut a.m2[..len]);
    let (b1, b2) = (&b.mean[..len], &b.m2[..len]);
    if MASKED {
        let (a0, b0) = (&mut a.n[..len], &b.n[..len]);
        for i in 0..len {
            let w = weights(a0[i], b0[i]);
            (a1[i], a2[i]) = merge((a1[i], a2[i]), (b1[i], b2[i]), w);
            a0[i] += b0[i];
        }
    } else {
        let w = weights(na as f64, nb as f64);
        for i in 0..len {
            (a1[i], a2[i]) = merge((a1[i], a2[i]), (b1[i], b2[i]), w);
        }
    }
}

fn float_run<P: Pixel>(job: &Job<'_, P>, s: &mut FloatRows, out: &mut LocalStats) {
    let finite = |y: usize| job.src.row(y).iter().all(|v| v.to_f32().is_finite());
    let fill_finite = !matches!(job.border, BorderMode::Constant(c) if !c.to_f32().is_finite());
    if job.mask.is_none() && fill_finite && (0..job.src.height()).all(finite) {
        float_rows::<P, false>(job, s, out);
    } else {
        float_rows::<P, true>(job, s, out);
    }
}

#[multiversion(targets("x86_64+avx2+fma", "x86_64+avx", "x86_64+sse4.1"))]
fn float_rows<P: Pixel, const MASKED: bool>(
    job: &Job<'_, P>,
    s: &mut FloatRows,
    out: &mut LocalStats,
) {
    let (w, h, r) = (job.src.width(), job.src.height(), job.r);
    let (len, win) = (w + 2 * r, 2 * r + 1);
    let FloatRows {
        row,
        below,
        above,
        cols,
        right,
    } = s;
    row.resize(len);
    cols.resize(len);
    // The last block may need fewer rows.
    let depth = win.min(h);
    below.resize(len * depth);
    right.resize(win);
    let load = |y: isize, row: &mut Moments| {
        let (n, mean) = (&mut row.n[..], &mut row.mean[..]);
        job.padded_row(y, |k, v, ok| {
            let v = f64::from(v.to_f32());
            if MASKED {
                let ok = ok && v.is_finite();
                n[k] = if ok { 1.0 } else { 0.0 };
                mean[k] = if ok { v } else { 0.0 };
            } else {
                mean[k] = v;
            }
        });
    };

    for block in (0..h).step_by(win) {
        // The runs that end with the block, from its last row up. Row `y` of the output starts
        // at row `y − r` of the image.
        above.resize(len);
        for i in (0..win).rev() {
            load((block + i) as isize - r as isize, row);
            merge_into::<MASKED>(above, row, win - 1 - i, 1);
            if i < depth {
                let at = i * len..(i + 1) * len;
                below.n[at.clone()].copy_from_slice(&above.n);
                below.mean[at.clone()].copy_from_slice(&above.mean);
                below.m2[at].copy_from_slice(&above.m2);
            }
        }
        above.resize(len);
        for i in 0..win.min(h - block) {
            if i > 0 {
                load((block + win + i - 1) as isize - r as isize, row);
                merge_into::<MASKED>(above, row, i - 1, 1);
            }
            let at = i * len..(i + 1) * len;
            cols.n.copy_from_slice(&below.n[at.clone()]);
            cols.mean.copy_from_slice(&below.mean[at.clone()]);
            cols.m2.copy_from_slice(&below.m2[at]);
            merge_into::<MASKED>(cols, above, win - i, i);
            let range = (block + i) * w..(block + i + 1) * w;
            row_windows::<MASKED>(
                cols,
                right,
                win,
                &mut out.mean.data_mut()[range.clone()],
                &mut out.std.data_mut()[range.clone()],
                &mut out.count.data_mut()[range],
            );
        }
    }
}

/// The same split along one row: `cols` holds a window's columns, and each output merges the run to
/// the end of its block with the run into the next one.
#[inline(always)]
fn row_windows<const MASKED: bool>(
    cols: &Moments,
    right: &mut Moments,
    win: usize,
    mean: &mut [f32],
    std: &mut [f32],
    count: &mut [u32],
) {
    let col = |k: usize| (cols.mean[k], cols.m2[k]);
    let full = win as f64;
    let n_of = |k: usize| if MASKED { cols.n[k] } else { full };
    let w = mean.len();
    for block in (0..w).step_by(win) {
        let (mut n, mut run) = (0.0, (0.0, 0.0));
        for i in (0..win).rev() {
            let nk = n_of(block + i);
            run = merge(run, col(block + i), weights(n, nk));
            n += nk;
            (right.n[i], right.mean[i], right.m2[i]) = (n, run.0, run.1);
        }
        (n, run) = (0.0, (0.0, 0.0));
        for i in 0..win.min(w - block) {
            if i > 0 {
                let k = block + win + i - 1;
                let nk = n_of(k);
                run = merge(run, col(k), weights(n, nk));
                n += nk;
            }
            let (m, m2) = merge((right.mean[i], right.m2[i]), run, weights(right.n[i], n));
            let n = right.n[i] + n;
            let x = block + i;
            count[x] = n as u32;
            (mean[x], std[x]) = if n > 0.0 {
                (m as f32, (m2 / n).sqrt() as f32)
            } else {
                (f32::NAN, f32::NAN)
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::{FilterWorkspace, box_mean, local_stats, local_stats_with_border};
    use crate::raster::AsImageView;

    /// Every sample of the window, by the definition.
    fn brute<P: Pixel>(
        src: &ImageView<'_, P>,
        mask: Option<&ImageView<'_, u8>>,
        r: usize,
        border: BorderMode<P>,
    ) -> LocalStats {
        let (w, h) = (src.width(), src.height());
        let mut out = LocalStats {
            mean: Image::zeros(w, h),
            std: Image::zeros(w, h),
            count: Image::new_fill(w, h, 0),
        };
        for y in 0..h {
            for x in 0..w {
                let mut v = Vec::new();
                for yy in y as isize - r as isize..=(y + r) as isize {
                    for xx in x as isize - r as isize..=(x + r) as isize {
                        let at = resolve_index(xx, w, &border).zip(resolve_index(yy, h, &border));
                        let (p, ok) = match (at, border) {
                            (Some((i, j)), _) => {
                                (src.row(j)[i], mask.is_none_or(|m| m.row(j)[i] != 0))
                            }
                            (None, BorderMode::Constant(c)) => (c, true),
                            _ => unreachable!(),
                        };
                        if ok && p.to_f32().is_finite() {
                            v.push(f64::from(p.to_f32()));
                        }
                    }
                }
                let n = v.len() as f64;
                let mean = v.iter().sum::<f64>() / n;
                let var = v.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
                out.mean.data_mut()[y * w + x] = mean as f32;
                out.std.data_mut()[y * w + x] = var.sqrt() as f32;
                out.count.data_mut()[y * w + x] = v.len() as u32;
            }
        }
        out
    }

    fn assert_close(got: &LocalStats, want: &LocalStats, tol: f32, what: &str) {
        assert_eq!(got.count, want.count, "{what}: count");
        for (name, g, w) in [
            ("mean", &got.mean, &want.mean),
            ("std", &got.std, &want.std),
        ] {
            assert_eq!((g.width(), g.height()), (w.width(), w.height()));
            for (i, (a, b)) in g.data().iter().zip(w.data()).enumerate() {
                assert!(
                    (a - b).abs() <= tol || (a.is_nan() && b.is_nan()),
                    "{what}: {name} at {i}: {a} against {b}"
                );
            }
        }
    }

    fn noise(i: usize) -> usize {
        (i.wrapping_mul(2_654_435_761) >> 7) ^ (i.wrapping_mul(40_503) >> 3)
    }

    fn sizes() -> [(usize, usize); 6] {
        [(23, 17), (1, 1), (1, 9), (9, 1), (3, 2), (40, 5)]
    }

    fn borders<P: Pixel>(c: P) -> [BorderMode<P>; 3] {
        [
            BorderMode::Clamp,
            BorderMode::Reflect101,
            BorderMode::Constant(c),
        ]
    }

    fn against_brute<P: Pixel>(value: impl Fn(usize) -> P, c: P, tol: f32) {
        for (w, h) in sizes() {
            let src = Image::from_fn(w, h, |x, y| value(y * w + x));
            let mask = Image::from_fn(w, h, |x, y| (noise(y * w + x + 99) % 3) as u8);
            for r in [0, 1, 2, 5, 11] {
                for border in borders(c) {
                    let what = format!("{w}x{h} r={r} {border:?}");
                    let (src, mask) = (src.as_view(), mask.as_view());
                    let got = local_stats_with_border(src, r, None, border).unwrap();
                    assert_close(&got, &brute(&src, None, r, border), tol, &what);
                    let got = local_stats_with_border(src, r, Some(mask), border).unwrap();
                    assert_close(&got, &brute(&src, Some(&mask), r, border), tol, &what);
                }
            }
        }
    }

    #[test]
    fn matches_the_definition_on_every_pixel_type_and_border() {
        against_brute(|i| (noise(i) % 256) as u8, 7u8, 2e-5);
        against_brute(|i| (noise(i) % 65_536) as u16, 60_000u16, 4e-3);
        against_brute(|i| noise(i) as u32 as f32 * 1e-7 - 200.0, 3.5f32, 3e-5);
    }

    #[test]
    fn a_flat_window_has_no_spread_at_any_level() {
        for level in [0.1f32, 1.0 / 3.0, 65_535.0, 1e7 + 1.0, 3.3e30] {
            let mut img = Image::new_fill(90, 70, level);
            // One pixel far above the rest must leave no trace outside its window.
            img.data_mut()[10 * 90 + 10] = level * 1e6;
            let s = local_stats(&img, 6, None).unwrap();
            for (i, (&m, &d)) in s.mean.data().iter().zip(s.std.data()).enumerate() {
                let (x, y) = (i % 90, i / 90);
                if x.abs_diff(10) > 6 || y.abs_diff(10) > 6 {
                    assert_eq!((m, d), (level, 0.0), "level {level} at {x}, {y}");
                } else {
                    assert!(d > 0.0);
                }
            }
        }
        let s = local_stats(Image::new_fill(300, 280, u16::MAX), 130, None).unwrap();
        assert!(s.std.data().iter().all(|&d| d == 0.0));
        assert!(s.mean.data().iter().all(|&m| m == 65_535.0));
    }

    #[test]
    fn a_small_spread_on_a_high_level_is_kept() {
        // ±1 on a level of 4e6, where a sum of squares in f32 would hold nothing of it.
        let img = Image::from_fn(64, 64, |x, y| {
            4e6 + if (x + y) % 2 == 0 { 1.0 } else { -1.0 }
        });
        let s = local_stats(&img, 4, None).unwrap();
        for y in 4..60 {
            for x in 4..60 {
                let d = s.std.data()[y * 64 + x];
                assert!((d - 1.0).abs() < 1e-4, "{d} at {x}, {y}");
            }
        }
    }

    #[test]
    fn u16_windows_beyond_64_bits_stay_exact() {
        // Half 0, half 65535 over a window of 257² pixels: the spread is known in closed form.
        let img = Image::from_fn(300, 300, |x, _| if x % 2 == 0 { 0u16 } else { u16::MAX });
        let s = local_stats(&img, 128, None).unwrap();
        let p = 128.0f64 / 257.0; // the share of odd columns around an even one
        let want = 65_535.0 * (p * (1.0 - p)).sqrt();
        let got = f64::from(s.std.data()[150 * 300 + 150]);
        assert!((got - want).abs() < 0.004, "{got} against {want}");
    }

    #[test]
    fn strides_and_transposes_change_nothing() {
        let (w, h, stride) = (31usize, 19usize, 40usize);
        let buf: Vec<u16> = (0..stride * h).map(|i| (noise(i) % 5000) as u16).collect();
        let view = ImageView::from_slice(w, h, stride, &buf).unwrap();
        let packed = Image::from_fn(w, h, |x, y| view.row(y)[x]);
        let turned = Image::from_fn(h, w, |x, y| view.row(x)[y]);
        let a = local_stats(view, 3, None).unwrap();
        assert_eq!(a, local_stats(&packed, 3, None).unwrap());
        let t = local_stats(&turned, 3, None).unwrap();
        for y in 0..h {
            for x in 0..w {
                assert_eq!(a.std.data()[y * w + x], t.std.data()[x * h + y]);
                assert_eq!(a.mean.data()[y * w + x], t.mean.data()[x * h + y]);
            }
        }
        // The two paths agree, whatever they compute with.
        let f = local_stats(packed.to_f32(), 3, None).unwrap();
        assert_close(&f, &a, 1e-3, "f32 against u16");
    }

    #[test]
    fn a_non_finite_pixel_counts_as_masked_out() {
        let mut img = Image::from_fn(20, 20, |x, y| (x * y) as f32);
        let mut mask = Image::new_fill(20, 20, 255u8);
        for (at, v) in [
            (105, f32::NAN),
            (210, f32::INFINITY),
            (399, f32::NEG_INFINITY),
        ] {
            img.data_mut()[at] = v;
            mask.data_mut()[at] = 0;
        }
        let clean = Image::from_fn(20, 20, |x, y| (x * y) as f32);
        let a = local_stats(&img, 2, None).unwrap();
        assert_eq!(a, local_stats(&clean, 2, Some(mask.as_view())).unwrap());
        assert_eq!(a.count.data()[105], 24);
    }

    #[test]
    fn a_window_without_a_valid_pixel_is_nan_with_a_count_of_zero() {
        fn check(src: impl AsImageView<Pixel = impl Pixel>) {
            let mut mask = Image::new_fill(12, 9, 0u8);
            mask.data_mut()[0] = 1;
            let s = local_stats(src, 1, Some(mask.as_view())).unwrap();
            assert_eq!(s.count.data()[0], 4);
            assert!(s.mean.data()[0].is_finite() && s.std.data()[0] == 0.0);
            assert_eq!(s.count.data()[50], 0);
            assert!(s.mean.data()[50].is_nan() && s.std.data()[50].is_nan());
        }
        check(Image::new_fill(12, 9, 3u8));
        check(Image::new_fill(12, 9, 3.0f32));
    }

    #[test]
    fn the_mean_agrees_with_box_mean() {
        let img = Image::from_fn(50, 33, |x, y| (noise(y * 50 + x) % 256) as u8);
        let (s, m) = (
            local_stats(&img, 4, None).unwrap(),
            box_mean(&img, 4).unwrap(),
        );
        for (a, &b) in s.mean.data().iter().zip(m.data()) {
            assert_eq!((a + 0.5).floor() as u8, b);
        }
    }

    #[test]
    fn bad_input_is_an_error_and_an_empty_image_an_empty_result() {
        let img = Image::new_fill(8, 8, 1u8);
        assert!(matches!(
            local_stats(&img, 1024, None),
            Err(Error::InvalidConfig(_))
        ));
        let small = Image::new_fill(8, 7, 1u8);
        assert!(matches!(
            local_stats(&img, 1, Some(small.as_view())),
            Err(Error::SizeMismatch { .. })
        ));
        let none = local_stats(Image::<f32>::empty(), 2, None).unwrap();
        assert_eq!((none.mean.width(), none.count.height()), (0, 0));
        // The scratch of a large call does not leak into a small one.
        let mut ws = FilterWorkspace::new();
        let mut out = LocalStats::default();
        let big = Image::from_fn(64, 64, |x, y| (x * y) as f32);
        ws.local_stats_into(&big, 9, None, BorderMode::Clamp, &mut out)
            .unwrap();
        let small = Image::from_fn(5, 4, |x, y| (x + y) as f32);
        ws.local_stats_into(&small, 1, None, BorderMode::Clamp, &mut out)
            .unwrap();
        assert_eq!(out, local_stats(&small, 1, None).unwrap());
    }
}
