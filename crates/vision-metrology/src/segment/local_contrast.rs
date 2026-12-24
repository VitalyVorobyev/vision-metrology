//! Threshold against the mean and the deviation of the neighbourhood.

use vm_primitives::{AsImageView, Error, Image, Pixel};

/// Which side of its neighbourhood the wanted object lies on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Foreground {
    /// Pixels brighter than their neighbourhood.
    #[default]
    Bright,
    /// Pixels darker than their neighbourhood, such as print on paper.
    Dark,
}

/// Configuration of [`threshold_local_contrast`].
#[derive(Debug, Clone, PartialEq)]
pub struct LocalContrastConfig {
    /// Half the window's side in pixels: the window is `2 * radius + 1` pixels wide and high.
    /// Make it larger than the widest object, whose middle is missed otherwise, and smaller
    /// than the distance over which the light changes. At least 1. Default: 15.
    pub radius: usize,
    /// How many standard deviations of the window a pixel must differ from its mean. It scales
    /// with the contrast of the image. Finite and not negative. Default: 0.2.
    pub deviations: f32,
    /// The least difference from the mean, in grey levels of the image: what keeps noise out
    /// where the window holds no object. Set it to three or four times the noise. The default
    /// suits 8-bit images and must be scaled for others. Finite and not negative.
    /// Default: 10.0.
    pub min_contrast: f32,
    /// Whether bright or dark objects are wanted. Default: [`Foreground::Bright`].
    pub foreground: Foreground,
}

impl Default for LocalContrastConfig {
    fn default() -> Self {
        Self {
            radius: 15,
            deviations: 0.2,
            min_contrast: 10.0,
            foreground: Foreground::Bright,
        }
    }
}

impl LocalContrastConfig {
    fn check(&self) -> Result<(), Error> {
        if self.radius == 0 {
            return Err(Error::InvalidConfig(
                "the window's radius must be at least 1",
            ));
        }
        for v in [self.deviations, self.min_contrast] {
            if !(v.is_finite() && v >= 0.0) {
                return Err(Error::InvalidConfig(
                    "deviations and min_contrast must be finite and not negative",
                ));
            }
        }
        Ok(())
    }
}

/// Mark the pixels that stand out from their neighbourhood.
///
/// With the mean `m` and the standard deviation `s` of the window around a pixel `v`, the
/// result is 255 where `v − m` is greater than both `deviations · s` and `min_contrast`
/// ([`Foreground::Dark`]: where `m − v` is). It follows uneven light, as
/// [`adaptive_threshold`](super::adaptive_threshold) does, and asks for more difference where
/// the neighbourhood itself varies more.
///
/// Near the border the window is cut off at the image. The time does not depend on the
/// radius.
///
/// # Errors
/// [`Error::InvalidConfig`] for a field outside its range, and [`Error::Degenerate`] when a
/// pixel is not finite.
///
/// # Example
/// ```
/// use vision_metrology::Image;
/// use vision_metrology::segment::{Foreground, LocalContrastConfig, threshold_local_contrast};
///
/// // Two dark marks of 3 px under light that falls off to the right.
/// let img = Image::from_fn(60, 9, |x, _| {
///     let light = 220.0 - 2.0 * x as f32;
///     if x % 30 / 3 == 4 { light - 30.0 } else { light }
/// });
/// let cfg = LocalContrastConfig {
///     radius: 6,
///     foreground: Foreground::Dark,
///     ..Default::default()
/// };
/// let mask = threshold_local_contrast(&img, &cfg)?;
/// let marked: Vec<usize> = (0..60).filter(|&x| mask.data()[x] > 0).collect();
/// assert_eq!(marked, [12, 13, 14, 42, 43, 44]);
/// # Ok::<(), vision_metrology::Error>(())
/// ```
pub fn threshold_local_contrast<P: Pixel>(
    img: impl AsImageView<Pixel = P>,
    cfg: &LocalContrastConfig,
) -> Result<Image<u8>, Error> {
    // Not Sauvola's rule, `v > m · (1 + k · (s / R − 1))`: it needs the range `R` of the
    // deviation for each pixel type, changes with an offset of the grey values, and is made
    // for dark print only.
    cfg.check()?;
    let img = img.as_view();
    let (w, h) = (img.width(), img.height());
    let mut out = Image::zeros(w, h);
    if w == 0 || h == 0 {
        return Ok(out);
    }
    if (0..h).any(|y| img.row(y).iter().any(|v| !v.to_f32().is_finite())) {
        return Err(Error::Degenerate("a pixel is not finite"));
    }
    let sign = match cfg.foreground {
        Foreground::Bright => 1.0,
        Foreground::Dark => -1.0,
    };
    let (k, least) = (f64::from(cfg.deviations), f64::from(cfg.min_contrast));
    let rx = cfg.radius.min(w);
    let mut windows = Windows::new(w, h, rx, cfg.radius.min(h));
    for (y, dst) in out.data_mut().chunks_exact_mut(w).enumerate() {
        let (rows, sums) = windows.at(y, |y, to| {
            for (t, v) in to.iter_mut().zip(img.row(y)) {
                let v = f64::from(v.to_f32());
                *t = [v, v * v];
            }
        });
        for (x, ((d, v), &[sum, squares])) in dst.iter_mut().zip(img.row(y)).zip(sums).enumerate() {
            let columns = (x + rx).min(w - 1) - x.saturating_sub(rx) + 1;
            let n = (rows * columns) as f64;
            let mean = sum / n;
            let deviation = (squares / n - mean * mean).max(0.0).sqrt();
            let difference = sign * (f64::from(v.to_f32()) - mean);
            *d = if difference > (k * deviation).max(least) {
                255
            } else {
                0
            };
        }
    }
    Ok(out)
}

/// The sum and the sum of squares of some pixels.
type Sums = [f64; 2];

fn add(a: &mut [Sums], b: &[Sums]) {
    for (a, b) in a.iter_mut().zip(b) {
        *a = [a[0] + b[0], a[1] + b[1]];
    }
}

/// Sums over a window that slides down the image, cut off at the border.
///
/// The rows are taken in blocks as high as the window, so that a window is the end of one
/// block and the start of the next. Each sum adds only pixels of its own window: nothing is
/// subtracted, so no rounding is carried along the image, and a huge value stays in the
/// windows that hold it.
struct Windows {
    w: usize,
    h: usize,
    rx: usize,
    ry: usize,
    /// Of the block that the window leaves: row `i` holds the sum of rows `i..` of the block.
    ends: Vec<Sums>,
    /// Of the block that the window enters: its rows so far, and their sum.
    rows: Vec<Sums>,
    start: Vec<Sums>,
    /// Rows of the image read so far, and how many of them are in `rows`.
    read: usize,
    filled: usize,
    total: Vec<Sums>,
    line: Vec<Sums>,
}

impl Windows {
    fn new(w: usize, h: usize, rx: usize, ry: usize) -> Self {
        let block = (2 * ry + 1).min(h) * w;
        Self {
            w,
            h,
            rx,
            ry,
            ends: vec![[0.0; 2]; block],
            rows: vec![[0.0; 2]; block],
            start: vec![[0.0; 2]; w],
            read: 0,
            filled: 0,
            total: vec![[0.0; 2]; w],
            line: vec![[0.0; 2]; w],
        }
    }

    /// The number of rows of the window around row `y` and its sums at each column. The calls
    /// must go through the rows in order; `row` reads one row of the image.
    fn at(&mut self, y: usize, mut row: impl FnMut(usize, &mut [Sums])) -> (usize, &[Sums]) {
        let w = self.w;
        let side = 2 * self.ry + 1;
        let first = y.saturating_sub(self.ry);
        if first % side == 1 {
            // The window leaves the first row of a block, which has been read to its end.
            std::mem::swap(&mut self.ends, &mut self.rows);
            for i in (1..self.filled).rev() {
                let (above, below) = self.ends.split_at_mut(i * w);
                add(&mut above[(i - 1) * w..], &below[..w]);
            }
            self.start.fill([0.0; 2]);
            self.filled = 0;
        }
        let end = (y + self.ry + 1).min(self.h);
        while self.read < end {
            row(self.read, &mut self.line);
            let sums = &mut self.rows[self.filled * w..][..w];
            along_row(&self.line, self.rx, sums);
            add(&mut self.start, sums);
            self.read += 1;
            self.filled += 1;
        }
        self.total.copy_from_slice(&self.start);
        let left = first % side;
        if left > 0 {
            add(&mut self.total, &self.ends[left * w..][..w]);
        }
        (end - first, &self.total)
    }
}

/// Sums over `2 * r + 1` neighbours along a row, in blocks as [`Windows`] does.
fn along_row(row: &[Sums], r: usize, out: &mut [Sums]) {
    let (side, w) = (2 * r + 1, row.len());
    let plus = |a: Sums, b: Sums| [a[0] + b[0], a[1] + b[1]];
    // From the start of the block to the window's last pixel.
    let mut sum = [0.0; 2];
    for (last, &v) in row.iter().enumerate() {
        sum = if last % side == 0 { v } else { plus(sum, v) };
        if last >= r {
            out[last - r] = sum;
        }
    }
    // Windows that end at the last pixel of the row.
    out[w.saturating_sub(r)..].fill(sum);
    // From the window's first pixel to the end of the block, when that is another block.
    let mut sum = [0.0; 2];
    for (first, &v) in row.iter().enumerate().rev() {
        sum = if first % side == side - 1 {
            v
        } else {
            plus(sum, v)
        };
        let x = first + r;
        if x >= w {
            continue;
        }
        let last = (x + r).min(w - 1);
        if first % side > 0 {
            let same = first / side == last / side;
            // In one block the window ends with the row, and so does the block.
            out[x] = if same { sum } else { plus(sum, out[x]) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene(w: usize, h: usize) -> Image<u8> {
        let mut state = 3u32;
        Image::from_fn(w, h, |x, y| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let bump = if (x / 5 + y / 4) % 3 == 0 { 60 } else { 0 };
            20 + bump + (x + y) as u8 % 90 + (state >> 27) as u8
        })
    }

    fn by_definition(img: &Image<f32>, cfg: &LocalContrastConfig) -> Image<u8> {
        let (w, h, r) = (img.width(), img.height(), cfg.radius);
        Image::from_fn(w, h, |x, y| {
            let mut values = Vec::new();
            for v in y.saturating_sub(r)..=y.saturating_add(r).min(h - 1) {
                for u in x.saturating_sub(r)..=x.saturating_add(r).min(w - 1) {
                    values.push(f64::from(img.data()[v * w + u]));
                }
            }
            let n = values.len() as f64;
            let mean = values.iter().sum::<f64>() / n;
            let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
            let v = f64::from(img.data()[y * w + x]) - mean;
            let v = if cfg.foreground == Foreground::Dark {
                -v
            } else {
                v
            };
            let need = (f64::from(cfg.deviations) * var.sqrt()).max(f64::from(cfg.min_contrast));
            if v > need { 255 } else { 0 }
        })
    }

    #[test]
    fn every_window_is_its_own_pixels() {
        for (w, h) in [(0, 0), (3, 0), (1, 1), (1, 23), (23, 1), (2, 2), (31, 26)] {
            let img = scene(w, h);
            for radius in [1, 2, 3, 6, 12, 13, 30, usize::MAX] {
                for foreground in [Foreground::Bright, Foreground::Dark] {
                    let cfg = LocalContrastConfig {
                        radius,
                        deviations: 0.31,
                        min_contrast: 3.3,
                        foreground,
                    };
                    let want = by_definition(&img.to_f32(), &cfg);
                    let got = threshold_local_contrast(&img, &cfg).unwrap();
                    assert_eq!(got, want, "{w}x{h}, {cfg:?}");
                    let float = threshold_local_contrast(img.to_f32(), &cfg).unwrap();
                    assert_eq!(float, want, "{w}x{h} in f32, {cfg:?}");
                }
            }
        }
    }

    /// A pixel of 10³⁰ changes only the windows that hold it.
    #[test]
    fn a_huge_pixel_stays_local() {
        let cfg = LocalContrastConfig {
            radius: 3,
            ..Default::default()
        };
        let img = scene(40, 30).to_f32();
        let mut bad = img.clone();
        bad.data_mut()[15 * 40 + 20] = 1e30;
        let [a, b] = [img, bad].map(|i| threshold_local_contrast(&i, &cfg).unwrap());
        for i in 0..40 * 30usize {
            if (i % 40).abs_diff(20) > 3 || (i / 40).abs_diff(15) > 3 {
                assert_eq!(a.data()[i], b.data()[i], "pixel {i}");
            }
        }
    }

    #[test]
    fn what_cannot_be_answered_is_refused() {
        let img = scene(9, 9).to_f32();
        let default = LocalContrastConfig::default;
        for cfg in [
            LocalContrastConfig {
                radius: 0,
                ..default()
            },
            LocalContrastConfig {
                deviations: -0.1,
                ..default()
            },
            LocalContrastConfig {
                min_contrast: f32::NAN,
                ..default()
            },
        ] {
            let got = threshold_local_contrast(&img, &cfg);
            assert!(matches!(got, Err(Error::InvalidConfig(_))), "{cfg:?}");
        }
        for v in [f32::NAN, f32::INFINITY] {
            let mut img = img.clone();
            img.data_mut()[7] = v;
            let got = threshold_local_contrast(&img, &default());
            assert!(matches!(got, Err(Error::Degenerate(_))), "{v}");
        }
    }
}
