use std::ops::Range;

use vm_primitives::{Error, ImageView, Pixel};

use super::subpixel::{lagrange, lagrange_slope};

#[derive(Debug, Default)]
pub(super) struct Plane {
    pub w: usize,
    pub h: usize,
    /// 0 where `valid` is not set.
    pub data: Vec<f32>,
    pub valid: Vec<bool>,
    /// By `reach - 1`: whether all pixels up to `2 * reach` to the right and below are valid
    /// too. Filled by `load`; read through `window_row`.
    windows: [Vec<bool>; 2],
    /// The sums of each row. Read through `row`.
    sums: Vec<RowSums>,
}

/// Pixels on each side of a pixel that [`Plane::slopes`] reads. And those that a two-point sample
/// reads along each axis, as long as its position moves by less than ½ px from the pixel.
pub(super) const NEAR: usize = 1;

/// Those of a four-point sample.
pub(super) const WIDE: usize = 2;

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

    /// `reach` is the largest that the caller gives [`window_row`](Self::window_row).
    pub fn load<P: Pixel>(
        &mut self,
        img: &ImageView<'_, P>,
        mask: Option<&ImageView<'_, u8>>,
        reach: usize,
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
        self.prepare_windows(reach);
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

    /// Each window is the forward 3×3 erosion of the one before, row-major, so that
    /// `windows[k][r * w + c]` covers rows `r..=r + 2 * (k + 1)` and as many columns.
    fn prepare_windows(&mut self, reach: usize) {
        let [near, wide] = &mut self.windows;
        erode(&self.valid, near, self.w);
        if reach == WIDE {
            erode(near, wide, self.w);
        }
    }

    /// Whether everything within `reach` of the pixel nearest to `(x, y)` is in the image and
    /// valid.
    #[cfg(test)]
    pub fn window_valid(&self, reach: usize, x: f64, y: f64) -> bool {
        let [x, y] = [x, y].map(|v| v.round() - reach as f64);
        let span = 2.0 * reach as f64;
        x >= 0.0
            && y >= 0.0
            && x + span < self.w as f64
            && y + span < self.h as f64
            && self.windows[reach - 1][y as usize * self.w + x as usize]
    }

    /// Whether everything within `reach` of the pixels `(x, y)` moved by `shift` is valid, for
    /// the `x` in `xs` where it is in the image: those `x`, and a flag for each. Positions are
    /// rounded to the nearest pixel.
    pub fn window_row(
        &self,
        reach: usize,
        shift: [f64; 2],
        y: usize,
        xs: Range<usize>,
    ) -> (Range<usize>, &[bool]) {
        let [dx, dy] = shift.map(|v| (v + 0.5).floor() as i64);
        let n = reach as i64;
        let top = y as i64 + dy - n;
        let from = (xs.start as i64).max(n - dx);
        let to = (xs.end as i64).min(self.w as i64 - n - dx);
        if top < 0 || top + 2 * n >= self.h as i64 || from >= to {
            return (xs.start..xs.start, &[]);
        }
        let left = top as usize * self.w + (from + dx - n) as usize;
        let xs = from as usize..to as usize;
        (xs.clone(), &self.windows[reach - 1][left..left + xs.len()])
    }

    /// The slopes of all pixels along x and y, by the 3×3 Scharr kernel. They are those of the
    /// image where everything within [`NEAR`] is valid.
    pub fn slopes(&self, [along_x, along_y]: &mut [Vec<f32>; 2]) {
        let w = self.w;
        for out in [&mut *along_x, &mut *along_y] {
            out.clear();
            out.resize(w * self.h, 0.0);
        }
        if w < 3 {
            return;
        }
        for (y, rows) in (1..).zip(self.data.windows(3 * w).step_by(w)) {
            let (above, rest) = rows.split_at(w);
            let (row, below) = rest.split_at(w);
            let inner = y * w + 1..(y + 1) * w - 1;
            let out = along_x[inner.clone()].iter_mut().zip(&mut along_y[inner]);
            let taps = above.windows(3).zip(row.windows(3)).zip(below.windows(3));
            for ((gx, gy), ((a, b), c)) in out.zip(taps) {
                let smooth = |a: f32, b: f32, c: f32| (3.0 * (a + c) + 10.0 * b) / 32.0;
                *gx = smooth(a[2] - a[0], b[2] - b[0], c[2] - c[0]);
                *gy = smooth(c[0] - a[0], c[1] - a[1], c[2] - a[2]);
            }
        }
    }

    /// How to read every position within ½ px of the pixel nearest to `(x, y)`: whether with two
    /// points along each axis, because four are not all valid. `None` if two are not either, or
    /// four are not in the image.
    #[cfg(test)]
    pub fn with_two(&self, x: f64, y: f64) -> Option<bool> {
        let reach = WIDE as f64;
        let inside = |v: f64, size: usize| v.round() >= reach && v.round() + reach < size as f64;
        (self.window_valid(NEAR, x, y) && inside(x, self.w) && inside(y, self.h))
            .then(|| !self.window_valid(WIDE, x, y))
    }

    /// Value and slopes at `(x, y)`, where [`with_two`](Self::with_two) allows it.
    #[cfg(test)]
    pub fn sample(&self, x: f64, y: f64, two: bool) -> (f64, f64, f64) {
        let first = [x, y].map(f64::floor);
        let taps = if two { Taps::two } else { Taps::four };
        let [wx, wy] = [x - first[0], y - first[1]].map(|f| taps(f as f32));
        let top = (first[1] as usize - 1) * self.w + first[0] as usize - 1;
        let sum = |wx: [f32; 4], wy: [f32; 4]| {
            let row = |k: usize| {
                let t = &self.data[top + k * self.w..][..4];
                (0..4).map(|j| f64::from(wx[j] * t[j])).sum::<f64>()
            };
            (0..4).map(|k| f64::from(wy[k]) * row(k)).sum()
        };
        (
            sum(wx.value, wy.value),
            sum(wx.slope, wy.value),
            sum(wx.value, wy.slope),
        )
    }
}

/// The weights of the pixels at -1, 0, 1 and 2 for the value between the middle two, and for its
/// slope.
#[derive(Clone, Copy)]
pub(super) struct Taps {
    pub value: [f32; 4],
    pub slope: [f32; 4],
}

impl Taps {
    /// Lagrange's weights.
    pub fn four(f: f32) -> Self {
        Self {
            value: lagrange(f),
            slope: lagrange_slope(f),
        }
    }

    /// Linear interpolation.
    pub fn two(f: f32) -> Self {
        Self {
            value: [0.0, 1.0 - f, f, 0.0],
            slope: [0.0, -1.0, 1.0, 0.0],
        }
    }
}

/// Whether a pixel, the two to its right and the two rows below are all set, in rows of `w`.
fn erode(from: &[bool], to: &mut Vec<bool>, w: usize) {
    to.resize(from.len(), false);
    for (to, from) in to.chunks_exact_mut(w).zip(from.chunks_exact(w)) {
        let inner = w.saturating_sub(2);
        for (to, run) in to.iter_mut().zip(from.windows(3)) {
            *to = run[0] & run[1] & run[2];
        }
        to[inner..].fill(false);
    }
    // Each row reads only itself and the two rows below, all still horizontal.
    for y in 0..to.len() / w {
        let (row, below) = to[y * w..].split_at_mut(w);
        if below.len() < 2 * w {
            row.fill(false);
            continue;
        }
        for ((v, a), b) in row.iter_mut().zip(&below[..w]).zip(&below[w..]) {
            *v = *v & a & b;
        }
    }
}

fn pairs<T>(row: &[T]) -> std::slice::Iter<'_, [T; 2]> {
    row.as_chunks::<2>().0.iter()
}
