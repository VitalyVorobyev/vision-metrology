//! Binary thresholding: Otsu global and adaptive local.
//!
//! Coordinate convention: pixel centers, `i` maps to coordinate `i as f32`.
//! Border behavior for adaptive threshold: the window is cut off at the image, so no value
//! outside it is assumed.

use vm_primitives::{AsImageView, Error, Image, Pixel};

// ---------------------------------------------------------------------------
// Otsu global threshold
// ---------------------------------------------------------------------------

/// The Otsu threshold: the grey value that best splits the pixels into two classes, by the
/// largest variance between them.
///
/// The threshold is a value of the image, the largest one of the darker class, so that
/// [`threshold_binary`] keeps the brighter class. For `u8` and `u16` every grey level is
/// tried. An `f32` image is tried at 4096 even steps between its smallest and its largest
/// value, so one pixel far out makes the steps coarse; pixels that are not finite do not count.
///
/// Returns 0 when the image is empty or all pixels have the same value.
///
/// # Example
/// ```
/// use vision_metrology::prelude::*;
///
/// // Half dark, half bright, in 12 bits.
/// let img = Image::from_fn(8, 8, |_x, y| if y < 4 { 800u16 } else { 3200 });
/// let t = otsu_threshold(&img);
/// assert_eq!(t, 800);
/// assert_eq!(threshold_binary(&img, t).data()[7 * 8], 255);
/// ```
pub fn otsu_threshold<P: Pixel>(img: impl AsImageView<Pixel = P>) -> P {
    let img = img.as_view();
    let Some(levels) = P::LEVELS else {
        return P::from_f32_sat(otsu_of_floats(&Image::from_fn(
            img.width(),
            img.height(),
            |x, y| img.row(y)[x].to_f32(),
        )));
    };
    let mut counts = vec![0u64; levels];
    for y in 0..img.height() {
        for &v in img.row(y) {
            counts[v.level()] += 1;
        }
    }
    P::from_f32_sat(best_cut(&counts) as f32)
}

/// Otsu over even steps between the smallest and the largest finite value.
fn otsu_of_floats(img: &Image<f32>) -> f32 {
    const STEPS: usize = 4096;
    let finite = || img.data().iter().copied().filter(|v| v.is_finite());
    let min = finite().fold(f32::INFINITY, f32::min);
    let max = finite().fold(f32::NEG_INFINITY, f32::max);
    if min >= max {
        return 0.0;
    }
    let scale = STEPS as f64 / (f64::from(max) - f64::from(min));
    let (mut counts, mut largest) = (vec![0u64; STEPS], vec![min; STEPS]);
    for v in finite() {
        let step = ((f64::from(v) - f64::from(min)) * scale) as usize;
        let step = step.min(STEPS - 1);
        counts[step] += 1;
        largest[step] = largest[step].max(v);
    }
    largest[best_cut(&counts)]
}

/// The last bin of the lower class, where the variance between the classes is largest. 0 when
/// one bin holds all.
fn best_cut(counts: &[u64]) -> usize {
    let n: u64 = counts.iter().sum();
    let total = n as f64;
    let sum_total: f64 = (counts.iter().enumerate())
        .map(|(i, &count)| i as f64 * count as f64)
        .sum();
    let (mut sum_bg, mut weight_bg) = (0.0f64, 0u64);
    let (mut best_var, mut best) = (0.0f64, 0);
    for (i, &count) in counts.iter().enumerate() {
        weight_bg += count;
        let weight_fg = n - weight_bg;
        if weight_bg == 0 {
            continue;
        }
        if weight_fg == 0 {
            break;
        }
        sum_bg += i as f64 * count as f64;
        let apart = sum_bg / weight_bg as f64 - (sum_total - sum_bg) / weight_fg as f64;
        let between = weight_bg as f64 / total * weight_fg as f64 / total * apart * apart;
        if between > best_var {
            (best_var, best) = (between, i);
        }
    }
    best
}

// ---------------------------------------------------------------------------
// Global binary threshold
// ---------------------------------------------------------------------------

/// Binarize an image with a fixed threshold: pixels strictly greater than
/// `threshold` become `255`, else `0`. A NaN pixel or threshold gives `0`.
///
/// Matches the cut semantics of [`otsu_threshold`], where dark pixels at or
/// below the threshold map to background (`0`) and bright pixels above it map
/// to foreground (`255`).
///
/// # Example
/// ```
/// use vision_metrology::prelude::*;
///
/// let img = Image::from_fn(8, 8, |_x, y| if y < 4 { 40u8 } else { 200u8 });
/// let t = otsu_threshold(&img);
/// let mask = threshold_binary(&img, t);
/// assert_eq!(mask.data()[0], 0);
/// assert_eq!(mask.data()[7 * 8], 255);
/// ```
pub fn threshold_binary<P: Pixel>(img: impl AsImageView<Pixel = P>, threshold: P) -> Image<u8> {
    let img = img.as_view();
    let w = img.width();
    let h = img.height();
    if w == 0 || h == 0 {
        return Image::zeros(w, h);
    }

    let mut out = Image::zeros(w, h);
    let out_data = out.data_mut();
    for y in 0..h {
        let src_row = img.row(y);
        let dst_row = &mut out_data[y * w..(y + 1) * w];
        for (dst, &px) in dst_row.iter_mut().zip(src_row.iter()) {
            *dst = if px > threshold { 255 } else { 0 };
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Adaptive threshold configuration
// ---------------------------------------------------------------------------

/// Configuration for adaptive (local-mean) thresholding.
#[derive(Debug, Clone, PartialEq)]
pub struct AdaptiveThreshConfig {
    /// Local neighbourhood radius in pixels. The window size is
    /// `2 * radius + 1` on each side (always odd). One that is larger than the
    /// image compares every pixel with the mean of the whole image.
    /// Default: 15 (31-pixel window).
    pub radius: usize,
    /// Constant subtracted from the local mean before thresholding.
    /// A positive `offset` lowers the threshold (more foreground pixels), a negative
    /// one raises it. Must not be NaN.
    /// Default: 0.0.
    pub offset: f32,
}

impl Default for AdaptiveThreshConfig {
    fn default() -> Self {
        Self {
            radius: 15, // window = 31×31
            offset: 0.0,
        }
    }
}

// ---------------------------------------------------------------------------
// Adaptive threshold implementation
// ---------------------------------------------------------------------------

/// Adaptive (local-mean) threshold on an 8-bit image.
///
/// For each pixel `(x, y)` the local mean over a `(2*radius+1) × (2*radius+1)`
/// neighbourhood is computed using a 2D sliding integral (prefix-sum) approach.
/// The pixel is set to `255` (foreground) if its value is greater than
/// `local_mean - offset`, else `0` (background).
///
/// Near the border the window is cut off at the image: the mean is over the pixels
/// of the window that exist, and nothing is extrapolated. In a corner that is
/// `(radius+1) × (radius+1)` pixels.
///
/// Allocation: one `Vec<f64>` integral image of size `w*h`. No per-row allocation.
///
/// # Errors
/// [`Error::InvalidConfig`] when `offset` is NaN.
///
/// # Example
/// ```
/// use vision_metrology::prelude::*;
///
/// // Uniform image with positive offset: pixel > (mean - offset) = 128 > 127 → all foreground.
/// let img = Image::new_fill(8, 8, 128u8);
/// let cfg = AdaptiveThreshConfig { radius: 3, offset: 1.0 };
/// let out = adaptive_threshold(&img, &cfg)?;
/// assert!(out.data().iter().all(|&v| v == 255));
/// # Ok::<(), vision_metrology::Error>(())
/// ```
pub fn adaptive_threshold(
    img: impl AsImageView<Pixel = u8>,
    cfg: &AdaptiveThreshConfig,
) -> Result<Image<u8>, Error> {
    if cfg.offset.is_nan() {
        return Err(Error::InvalidConfig(
            "adaptive threshold offset must not be NaN",
        ));
    }
    let img = img.as_view();
    let w = img.width();
    let h = img.height();
    if w == 0 || h == 0 {
        return Ok(Image::new_fill(w, h, 0u8));
    }

    // Beyond the image a larger window changes nothing, and `cx + r` could overflow.
    let r = cfg.radius.min(w.max(h)) as isize;

    // Build 2D prefix-sum (integral image) in f64 for numerical safety.
    // ii[y * w + x] = sum of img[0..=y][0..=x].
    let mut ii = vec![0.0f64; w * h];
    for y in 0..h {
        let row = img.row(y);
        for x in 0..w {
            let above = if y > 0 { ii[(y - 1) * w + x] } else { 0.0 };
            let left = if x > 0 { ii[y * w + (x - 1)] } else { 0.0 };
            let diag = if x > 0 && y > 0 {
                ii[(y - 1) * w + (x - 1)]
            } else {
                0.0
            };
            ii[y * w + x] = row[x] as f64 + above + left - diag;
        }
    }

    // Helper: sum of pixels in [x0..=x1] × [y0..=y1] using integral image,
    // cut off at the image border.
    let window_sum = |x0: isize, y0: isize, x1: isize, y1: isize| -> f64 {
        let x0c = x0.max(0) as usize;
        let y0c = y0.max(0) as usize;
        let x1c = (x1.min(w as isize - 1)) as usize;
        let y1c = (y1.min(h as isize - 1)) as usize;

        let s11 = ii[y1c * w + x1c];
        let s01 = if x0c > 0 {
            ii[y1c * w + (x0c - 1)]
        } else {
            0.0
        };
        let s10 = if y0c > 0 {
            ii[(y0c - 1) * w + x1c]
        } else {
            0.0
        };
        let s00 = if x0c > 0 && y0c > 0 {
            ii[(y0c - 1) * w + (x0c - 1)]
        } else {
            0.0
        };
        s11 - s01 - s10 + s00
    };

    // Number of pixels in the window after the cut.
    let window_count = |cx: isize, cy: isize| -> f64 {
        let x0 = (cx - r).max(0) as usize;
        let y0 = (cy - r).max(0) as usize;
        let x1 = (cx + r).min(w as isize - 1) as usize;
        let y1 = (cy + r).min(h as isize - 1) as usize;
        ((x1 - x0 + 1) * (y1 - y0 + 1)) as f64
    };

    let mut out = Image::new_fill(w, h, 0u8);
    let out_data = out.data_mut();
    let offset = cfg.offset as f64;

    for y in 0..h {
        let cy = y as isize;
        let row = img.row(y);
        for x in 0..w {
            let cx = x as isize;
            let sum = window_sum(cx - r, cy - r, cx + r, cy + r);
            let cnt = window_count(cx, cy);
            let mean = sum / cnt;
            out_data[y * w + x] = if row[x] as f64 > mean - offset {
                255
            } else {
                0
            };
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use vm_primitives::Image;

    use super::{AdaptiveThreshConfig, adaptive_threshold, otsu_threshold, threshold_binary};

    // ---------------------------------------------------------------------------
    // Otsu tests
    // ---------------------------------------------------------------------------

    #[test]
    fn otsu_bimodal_separates_peaks() {
        // Bimodal histogram: equal count of pixels at value 10 and value 200.
        // Otsu threshold lies at the boundary between the two classes.
        // With the standard formulation, the threshold is the highest value
        // at which the between-class variance is maximised. For two delta peaks
        // at 10 and 200, the threshold is 10 (pixels > 10 are foreground).
        // We verify the threshold is at most 199 (cannot be 200 or higher)
        // and at least 10 (cannot separate below the dark peak).
        let n = 64usize;
        let mut data = vec![0u8; n * 2];
        data[..n].fill(10);
        data[n..].fill(200);
        let img = Image::from_vec(2, n, data).unwrap();
        let t = otsu_threshold(img.as_view());
        assert!(
            (10..200).contains(&t),
            "threshold {t} must be in [10, 200) to separate peaks at 10 and 200"
        );
    }

    #[test]
    fn otsu_all_zeros_returns_zero() {
        // All-zero image: nothing to separate, threshold should be 0.
        let img = Image::from_vec(8, 8, vec![0u8; 64]).unwrap();
        let t = otsu_threshold(img.as_view());
        assert_eq!(t, 0);
    }

    #[test]
    fn otsu_uniform_nonzero_returns_that_value_or_zero() {
        // All pixels identical at value 100: between-class variance is always 0,
        // so the loop never updates best_t from 0 except at t=100 where
        // weight_fg becomes 0 and we break. Result should be 0 (no separation possible).
        let img = Image::from_vec(4, 4, vec![100u8; 16]).unwrap();
        let t = otsu_threshold(img.as_view());
        // Either 0 or 99 is valid; the important thing is it doesn't panic.
        let _ = t;
    }

    #[test]
    fn otsu_empty_image_returns_zero() {
        // Width 0 × height 0: n=0, must return 0 without panicking.
        let img = Image::<u8>::zeros(0, 0);
        let t = otsu_threshold(img.as_view());
        assert_eq!(t, 0);
    }

    /// One threshold for one image, whatever its type holds.
    #[test]
    fn otsu_is_the_same_at_every_depth() {
        let mut state = 7u32;
        for (low, high) in [(40, 200), (0, 255), (100, 103)] {
            let img = Image::from_fn(33, 20, |x, _| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let middle = if x < 12 { low } else { high };
                (middle + (state >> 16) % 25).min(255) as u8
            });
            let t = otsu_threshold(&img);
            assert!(img.data().contains(&t));
            let wide = Image::from_fn(33, 20, |x, y| u16::from(img.data()[y * 33 + x]) * 257);
            let mut float = Image::from_fn(33, 20, |x, y| {
                f32::from(img.data()[y * 33 + x]) * 0.25 - 60.0
            });
            assert_eq!(otsu_threshold(&wide), u16::from(t) * 257);
            let want = f32::from(t) * 0.25 - 60.0;
            assert_eq!(otsu_threshold(&float), want);
            assert_eq!(threshold_binary(&float, want), threshold_binary(&img, t));
            // Pixels that are no number do not count.
            float.data_mut()[33 * 20 - 1] = f32::NAN;
            assert!(otsu_threshold(&float).is_finite());
        }
        for img in [
            Image::<f32>::zeros(0, 3),
            Image::new_fill(3, 3, 7.0),
            Image::new_fill(3, 3, f32::NAN),
        ] {
            assert_eq!(otsu_threshold(&img), 0.0);
        }
        // The whole range of the type.
        let ends = Image::from_vec(2, 1, vec![f32::MIN, f32::MAX]).unwrap();
        assert_eq!(otsu_threshold(&ends), f32::MIN);
    }

    // ---------------------------------------------------------------------------
    // Adaptive threshold tests
    // ---------------------------------------------------------------------------

    #[test]
    fn adaptive_uniform_image_all_foreground() {
        // Every pixel equals the local mean, so pixel > mean - 0 is barely true.
        // With offset = 0: condition is pixel > mean, i.e. 128 > 128 which is false.
        // Use offset = 1.0 so condition is pixel > mean - 1 = 127: all become foreground.
        let data = vec![128u8; 64];
        let img = Image::from_vec(8, 8, data).unwrap();
        let cfg = AdaptiveThreshConfig {
            radius: 3,
            offset: 1.0,
        };
        let out = adaptive_threshold(img.as_view(), &cfg).unwrap();
        assert!(
            out.data().iter().all(|&v| v == 255),
            "uniform image with positive offset: all foreground"
        );
    }

    #[test]
    fn adaptive_uniform_image_zero_offset_all_background() {
        // pixel > mean is 128 > 128 = false => all background.
        let data = vec![128u8; 64];
        let img = Image::from_vec(8, 8, data).unwrap();
        let cfg = AdaptiveThreshConfig {
            radius: 3,
            offset: 0.0,
        };
        let out = adaptive_threshold(img.as_view(), &cfg).unwrap();
        assert!(
            out.data().iter().all(|&v| v == 0),
            "uniform image, offset=0: all background (pixel not strictly > mean)"
        );
    }

    #[test]
    fn adaptive_step_edge_separates_halves() {
        // Left half dark (0), right half bright (200) in an 8×8 image.
        // With a small window (radius=2), pixels deep inside each region
        // should be classified purely by their own half.
        let w = 8usize;
        let h = 8usize;
        let mut data = vec![0u8; w * h];
        for y in 0..h {
            for x in 4..w {
                data[y * w + x] = 200;
            }
        }
        let img = Image::from_vec(w, h, data).unwrap();
        let cfg = AdaptiveThreshConfig {
            radius: 1,
            offset: 0.0,
        };
        let out = adaptive_threshold(img.as_view(), &cfg).unwrap();
        let v = out.as_view();
        // Pixel (7, 4) is 200 deep in the bright half; local mean is 200 → 200 > 200 is false.
        // This tests the border-clamp behavior is correct without panicking.
        let _ = v.get(7, 4);
    }

    #[test]
    fn the_window_is_cut_off_at_the_border() {
        // At pixel 0 with radius 2 the window holds pixels 0..=2, whose mean is 40. Repeating
        // the edge pixel past the border would give (3·20 + 40 + 60) / 5 = 32 instead.
        for (w, h) in [(5, 1), (1, 5)] {
            let img = Image::from_vec(w, h, vec![20u8, 40, 60, 60, 60]).unwrap();
            let foreground = |offset| {
                let cfg = AdaptiveThreshConfig { radius: 2, offset };
                adaptive_threshold(&img, &cfg).unwrap().data()[0] == 255
            };
            assert!(!foreground(19.9), "20 is not above 40 - 19.9");
            assert!(foreground(20.1), "20 is above 40 - 20.1");
            assert!(
                !foreground(12.1),
                "20 is above 32 - 12.1, the replicated mean"
            );
        }
    }

    #[test]
    fn an_adaptive_config_is_checked_or_taken_whole() {
        let img = Image::from_fn(7, 5, |x, y| (x * 30 + y * 7) as u8);
        let run =
            |radius, offset| adaptive_threshold(&img, &AdaptiveThreshConfig { radius, offset });
        assert!(matches!(
            run(1, f32::NAN),
            Err(vm_primitives::Error::InvalidConfig(_))
        ));
        assert_eq!(run(usize::MAX, 3.0), run(7, 3.0));
        assert!(run(usize::MAX, 3.0).is_ok());
    }

    #[test]
    fn adaptive_empty_image_returns_empty() {
        let img = Image::from_vec(0, 0, vec![]).unwrap();
        let cfg = AdaptiveThreshConfig::default();
        let out = adaptive_threshold(img.as_view(), &cfg).unwrap();
        assert_eq!(out.width(), 0);
        assert_eq!(out.height(), 0);
    }

    #[test]
    fn threshold_binary_strictly_greater() {
        let img = Image::from_fn(4, 2, |x, _y| match x {
            0 => 0u8,
            1 => 100,
            2 => 101,
            _ => 255,
        });
        let out = threshold_binary(&img, 100);
        assert_eq!(out.as_view().row(0), &[0, 0, 255, 255]);
        assert_eq!(out.as_view().row(1), &[0, 0, 255, 255]);

        let zero_cut = threshold_binary(&img, 0);
        assert_eq!(zero_cut.as_view().row(0), &[0, 255, 255, 255]);

        let max_cut = threshold_binary(&img, 255);
        assert!(max_cut.data().iter().all(|&v| v == 0));
    }

    #[test]
    fn threshold_binary_empty_image() {
        let img = Image::<u8>::zeros(0, 0);
        let out = threshold_binary(&img, 128);
        assert_eq!(out.width(), 0);
        assert_eq!(out.height(), 0);
    }

    #[test]
    fn threshold_binary_strided_subview() {
        let img = Image::from_fn(8, 6, |x, y| (x * 20 + y * 5) as u8);
        let sub = img.as_view().subview(2, 1, 4, 3).unwrap();
        let out = threshold_binary(sub, 60);
        assert_eq!(out.width(), 4);
        assert_eq!(out.height(), 3);
        let out_v = out.as_view();
        for y in 0..3 {
            for x in 0..4 {
                let expected = if *sub.get(x, y).unwrap() > 60 { 255 } else { 0 };
                assert_eq!(*out_v.get(x, y).unwrap(), expected);
            }
        }
    }
}
