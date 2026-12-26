use std::ops::Range;

use vm_primitives::{Error, ImageView, Pixel};

#[derive(Debug, Default)]
pub(super) struct Plane {
    pub w: usize,
    pub h: usize,
    /// 0 where `valid` is not set.
    pub data: Vec<f32>,
    pub valid: Vec<bool>,
    /// Forward 3×3 erosion of `valid`, filled by `load`; read through `window_valid`.
    pub window: Vec<bool>,
    /// The sums of each row. Read through `row`.
    sums: Vec<RowSums>,
}

#[derive(Debug, Clone, Copy)]
struct RowSums {
    /// All pixels are valid.
    whole: bool,
    /// Of the pixels, and of their squares.
    sums: [f64; 2],
}

/// A row of a [`Plane`].
pub(super) struct Row<'a> {
    pub data: &'a [f32],
    pub valid: &'a [bool],
    /// All pixels are valid.
    pub whole: bool,
    /// The sum of the pixels, and of their squares.
    pub sums: [f64; 2],
}

/// Whether every flag is set. It reads all of them, which is faster than to stop at the first.
#[inline]
pub(super) fn all(flags: &[bool]) -> bool {
    flags.iter().fold(true, |all, &v| all & v)
}

/// Whether a flag is set, as fast as [`all`].
#[inline]
pub(super) fn any(flags: &[bool]) -> bool {
    flags.iter().fold(false, |any, &v| any | v)
}

/// The sum of `f` over two slices of one length, in parts that can be vectorised.
#[inline]
pub(super) fn sum<A: Copy, B: Copy>(a: &[A], b: &[B], f: impl Fn(A, B) -> f64) -> f64 {
    const LANES: usize = 8;
    let ((a, rest_a), (b, rest_b)) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    let mut sums = [0.0; LANES];
    for (a, b) in a.iter().zip(b) {
        for l in 0..LANES {
            sums[l] += f(a[l], b[l]);
        }
    }
    let rest = rest_a.iter().zip(rest_b);
    sums.iter().sum::<f64>() + rest.map(|(&a, &b)| f(a, b)).sum::<f64>()
}

impl Plane {
    pub fn resize(&mut self, w: usize, h: usize) {
        self.w = w;
        self.h = h;
        self.data.resize(w * h, 0.0);
        self.valid.resize(w * h, false);
    }

    pub fn load<P: Pixel>(
        &mut self,
        img: &ImageView<'_, P>,
        mask: Option<&ImageView<'_, u8>>,
    ) -> Result<(f64, f64, usize), Error> {
        self.resize(img.width(), img.height());
        let w = self.w;
        let mut n = 0;
        let mut finite = true;
        for y in 0..self.h {
            let row = y * w..(y + 1) * w;
            let (data, valid) = (&mut self.data[row.clone()], &mut self.valid[row]);
            match mask {
                Some(m) => {
                    for (valid, &m) in valid.iter_mut().zip(m.row(y)) {
                        *valid = m != 0;
                    }
                }
                None => valid.fill(true),
            }
            for ((out, &valid), pixel) in data.iter_mut().zip(&*valid).zip(img.row(y)) {
                let v = pixel.to_f32();
                finite &= !valid | v.is_finite();
                *out = if valid { v } else { 0.0 };
            }
            n += valid.iter().filter(|&&v| v).count();
        }
        if !finite {
            return Err(Error::InvalidConfig(
                "non-finite unmasked translation pixel",
            ));
        }
        self.prepare_window();
        // Differences from one of the pixels: the deviation of a flat image is exactly 0.
        let first = self.valid.iter().position(|&v| v);
        let first = first.map_or(0.0, |i| f64::from(self.data[i]));
        let count = n.max(1) as f64;
        let off = |v: f32, valid: bool, from: f64| if valid { f64::from(v) - from } else { 0.0 };
        let mean = first + sum(&self.data, &self.valid, |v, valid| off(v, valid, first)) / count;
        let squares = sum(&self.data, &self.valid, |v, valid| {
            off(v, valid, mean) * off(v, valid, mean)
        });
        let scale = (squares / count).sqrt();
        if scale > 0.0 {
            for (v, valid) in self.data.iter_mut().zip(&self.valid) {
                *v = (off(*v, *valid, mean) / scale) as f32;
            }
        }
        self.prepare_rows();
        Ok((mean, scale, n))
    }

    pub fn downsample(&mut self, src: &Self) {
        self.resize(src.w / 2, src.h / 2);
        let w = self.w;
        for y in 0..self.h {
            let row = y * w..(y + 1) * w;
            let above = 2 * y * src.w..2 * y * src.w + 2 * w;
            let below = above.start + src.w..above.end + src.w;
            let data = pairs(&src.data[above.clone()]).zip(pairs(&src.data[below.clone()]));
            let valid = pairs(&src.valid[above]).zip(pairs(&src.valid[below]));
            let out = self.data[row.clone()].iter_mut().zip(&mut self.valid[row]);
            for (((out, out_valid), (above, below)), ([a, b], [c, d])) in out.zip(data).zip(valid) {
                *out_valid = a & b & c & d;
                let sum = above
                    .iter()
                    .chain(below)
                    .map(|&v| f64::from(v))
                    .sum::<f64>();
                *out = if *out_valid { (sum * 0.25) as f32 } else { 0.0 };
            }
        }
        self.prepare_rows();
    }

    fn prepare_rows(&mut self) {
        let w = self.w;
        self.sums.clear();
        self.sums.extend((0..self.h).map(|y| {
            let row = &self.data[y * w..(y + 1) * w];
            RowSums {
                whole: all(&self.valid[y * w..(y + 1) * w]),
                sums: [
                    sum(row, row, |v, _| f64::from(v)),
                    sum(row, row, |v, _| f64::from(v) * f64::from(v)),
                ],
            }
        }));
    }

    pub fn row(&self, y: usize) -> Row<'_> {
        let row = y * self.w..(y + 1) * self.w;
        let RowSums { whole, sums } = self.sums[y];
        Row {
            data: &self.data[row.clone()],
            valid: &self.valid[row],
            whole,
            sums,
        }
    }

    /// Mark the pixels whose bilinear taps stay valid for every position within ±½ px:
    /// a sample at `(x, y)` with `window_valid(x, y)` stays valid for any `(x + dx, y + dy)`
    /// with `|dx|, |dy| < ½`. Separable forward 3-run erosion in place, row-major, so
    /// `window[r * w + c]` covers rows `r..=r+2` and columns `c..=c+2`.
    fn prepare_window(&mut self) {
        let (w, h) = (self.w, self.h);
        self.window.resize(w * h, false);
        self.window.copy_from_slice(&self.valid);
        for row in self.window.chunks_exact_mut(w) {
            let inner = w.saturating_sub(2);
            for x in 0..inner {
                row[x] = row[x] & row[x + 1] & row[x + 2];
            }
            row[inner..].fill(false);
        }
        // Each row reads only itself and the two rows below, all still horizontal.
        for y in 0..h {
            let (row, below) = self.window[y * w..].split_at_mut(w);
            if below.len() < 2 * w {
                row.fill(false);
                continue;
            }
            for ((v, a), b) in row.iter_mut().zip(&below[..w]).zip(&below[w..]) {
                *v = *v & a & b;
            }
        }
    }

    /// Whether the ±½ px tap window about `(x, y)` is valid: the 3×3 block
    /// `[rx-1, rx+1] × [ry-1, ry+1]` about `(rx, ry) = round(x, y)` is in bounds and valid.
    #[cfg(any(test, feature = "corr-experimental"))]
    pub fn window_valid(&self, x: f64, y: f64) -> bool {
        let (fx, fy) = (x.round(), y.round());
        if !(fx >= 1.0 && fy >= 1.0 && fx + 1.0 < self.w as f64 && fy + 1.0 < self.h as f64) {
            return false;
        }
        self.window[(fy as usize - 1) * self.w + fx as usize - 1]
    }

    /// [`Self::window_valid`] of the pixels `(x, y)` moved by `shift`, for the `x` in `xs` whose
    /// window is in the image: those `x`, and a flag for each.
    pub fn window_row(
        &self,
        shift: [f64; 2],
        y: usize,
        xs: Range<usize>,
    ) -> (Range<usize>, &[bool]) {
        let [dx, dy] = shift.map(|v| (v + 0.5).floor() as i64);
        let top = y as i64 + dy - 1;
        let from = (xs.start as i64).max(1 - dx);
        let to = (xs.end as i64).min(self.w as i64 - 1 - dx);
        if top < 0 || top + 2 >= self.h as i64 || from >= to {
            return (xs.start..xs.start, &[]);
        }
        let left = top as usize * self.w + (from + dx - 1) as usize;
        let xs = from as usize..to as usize;
        (xs.clone(), &self.window[left..left + xs.len()])
    }

    /// Bilinear value and exact derivatives. All four taps must be valid, even
    /// at integer coordinates: an excluded pixel never enters a gradient.
    #[cfg(any(test, feature = "corr-experimental"))]
    pub fn sample(&self, x: f64, y: f64) -> Option<(f64, f64, f64)> {
        if self.w < 2 || self.h < 2 {
            return None;
        }
        if x < 0.0 || y < 0.0 || x >= (self.w - 1) as f64 || y >= (self.h - 1) as f64 {
            return None;
        }
        let (ix, iy) = (x.floor() as usize, y.floor() as usize);
        let j = iy * self.w + ix;
        if [j, j + 1, j + self.w, j + self.w + 1]
            .iter()
            .any(|&i| !self.valid[i])
        {
            return None;
        }
        let (u, v) = (x - ix as f64, y - iy as f64);
        let [a, b, c, d] = [j, j + 1, j + self.w, j + self.w + 1].map(|i| self.data[i] as f64);
        Some((
            (1.0 - v) * ((1.0 - u) * a + u * b) + v * ((1.0 - u) * c + u * d),
            (1.0 - v) * (b - a) + v * (d - c),
            (1.0 - u) * (c - a) + u * (d - b),
        ))
    }
}

fn pairs<T>(row: &[T]) -> std::slice::Iter<'_, [T; 2]> {
    row.as_chunks::<2>().0.iter()
}
