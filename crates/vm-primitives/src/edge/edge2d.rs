//! 2D edgel extraction at a single scale.
//!
//! Coordinate convention: pixel centers, so integer `(x, y)` is the center of
//! pixel index `(x, y)`.
//!
//! Normal direction: `n` is derived from image gradient `(gx, gy)` and points
//! from dark to bright (increasing intensity).
//!
//! Non-maximum suppression compares each pixel's gradient magnitude with its two
//! neighbours along the image axis closest to the gradient (x when `|gx| > |gy|`, y
//! when `|gy| > |gx|`, either when they are equal), so a clean edge is one pixel thick
//! along that axis at any orientation. The sub-pixel step
//! then fits the pre-suppression magnitude along the same axis (see [`Subpix2D`]).
//!
//! Threshold behavior: see [`Hysteresis`]. [`Hysteresis::Auto`] derives both
//! thresholds from the frame's peak NMS response; [`Hysteresis::Manual`] uses
//! the given pair (with low/high ordering fixed if needed).
//!
//! This module is intentionally single-scale. Pyramid/multi-scale integration
//! is done in higher-level crates.

use super::gradient::{rows_around, scharr_row, smooth_binomial3_f32};
use crate::geom::{Point2f, Vec2f, Vec2fExt, parabolic_peak_offset};
use crate::raster::{AsImageView, Error, Image, ImageView, Pixel};

/// A single subpixel 2-D edge element (edgel).
///
/// Produced by [`Edge2DDetector`] after NMS and hysteresis thresholding.
/// Positions follow the pixel-center convention: integer `(x, y)` is the
/// center of pixel `(x, y)`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Edgel {
    /// Subpixel position in pixel-center coordinates.
    pub p: Point2f,
    /// Unit normal pointing dark-to-bright (increasing intensity direction).
    pub n: Vec2f,
    /// Gradient magnitude at this edgel, before sub-pixel refinement: the raw Scharr
    /// response, not an intensity difference.
    ///
    /// It is proportional to the pixel values. A sharp step of height `h` along a row or a
    /// column gives `16·h`, or `12·h` after [`SmoothKind::Binomial3`], the default. At 45° it
    /// gives `18.4·h`, or `12.8·h`. A blurred step gives less.
    pub strength: f32,
    /// Integer grid cell `(x, y)` that contains this edgel (for chamfer maps).
    pub idx: (usize, usize),
}

impl Edgel {
    /// An edgel at `p` with the unit normal `n` (dark to bright) and gradient magnitude
    /// `strength`, in the grid cell `idx = (x, y)`: the pixel whose centre is nearest to `p`.
    pub fn new(p: Point2f, n: Vec2f, strength: f32, idx: (usize, usize)) -> Self {
        Self {
            p,
            n,
            strength,
            idx,
        }
    }
}

/// Sub-pixel refinement mode for [`Edge2DDetector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Subpix2D {
    /// No sub-pixel refinement: edgel position is the NMS peak pixel center.
    None,
    /// A parabola through the pre-suppression gradient magnitude at the edgel's
    /// pixel and its two neighbours along the image axis closest to the normal
    /// (the axis suppression compared along). Its vertex is where the magnitude
    /// ridge crosses the pixel's row (or column); the edgel moves from its pixel
    /// centre along the normal `n` to the point of the ridge there, at most ½ px
    /// along that axis.
    ParabolicAlongNormal,
}

/// Pre-smoothing kernel applied before Scharr gradient computation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum SmoothKind {
    /// No pre-smoothing.
    None,
    /// Separable 3-tap binomial filter `[1, 2, 1] / 4` applied in x then y.
    Binomial3,
}

/// How the two hysteresis thresholds are chosen.
///
/// An enum rather than two `f32` fields with a `0.0` "derive them" sentinel,
/// which would make "no threshold at all" indistinguishable from "choose for
/// me" and silently change meaning if a caller set one field and not the other.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub enum Hysteresis {
    /// Derive both from the frame's peak NMS response:
    /// `high = 0.2 · max_nms`, `low = 0.1 · max_nms`.
    ///
    /// Adaptive per frame, which is what makes the detector work out of the box
    /// on unknown illumination — and equally what makes it drift between frames
    /// of a sequence. Pin the thresholds with [`Manual`](Self::Manual) once the
    /// scene is known.
    #[default]
    Auto,
    /// Fixed thresholds in the units of [`Edgel::strength`], which is about 12 to 13 times the
    /// height of a sharp step with the default smoothing. Both must be at least 0. The smaller
    /// one is the weak threshold, in whichever field it is.
    Manual {
        /// Weak-edge floor: a pixel below this is never an edgel.
        low: f32,
        /// Strong-edge floor: a pixel above this seeds a chain.
        high: f32,
    },
}

/// Configuration for [`Edge2DDetector`].
///
/// All fields are public and cheaply cloneable. Construct with
/// `Edge2DConfig::default()` and override individual fields as needed.
#[derive(Debug, Clone, PartialEq)]
pub struct Edge2DConfig {
    /// Pre-smoothing kernel applied before the gradient.
    /// [`SmoothKind::None`] is how pre-smoothing is switched off.
    pub smooth_kind: SmoothKind,
    /// How the hysteresis thresholds are chosen.
    pub hysteresis: Hysteresis,
    /// Sub-pixel refinement mode applied after NMS.
    pub subpix: Subpix2D,
}

impl Default for Edge2DConfig {
    fn default() -> Self {
        Self {
            smooth_kind: SmoothKind::Binomial3,
            hysteresis: Hysteresis::Auto,
            subpix: Subpix2D::ParabolicAlongNormal,
        }
    }
}

impl Edge2DConfig {
    /// Check that the thresholds mean something.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] when a [`Hysteresis::Manual`] threshold is NaN or negative.
    pub fn validate(&self) -> Result<(), Error> {
        match self.hysteresis {
            // Written so that a NaN fails.
            Hysteresis::Manual { low, high } if !(low >= 0.0 && high >= 0.0) => Err(
                Error::InvalidConfig("edge hysteresis thresholds must not be NaN or negative"),
            ),
            _ => Ok(()),
        }
    }
}

/// 2-D subpixel edge detector (Scharr + NMS + hysteresis).
///
/// Create once with [`Edge2DDetector::new`] and call any of the `detect_*`
/// methods to extract [`Edgel`]s. Internal scratch buffers are reused across
/// calls so no per-frame heap allocation occurs outside the output `Vec<Edgel>`.
#[derive(Debug, Clone)]
pub struct Edge2DDetector {
    tmp: Image<f32>,
    gx: Image<f32>,
    gy: Image<f32>,
    mag: Image<f32>,
    nms: Image<f32>,
    visited: Vec<u8>,
    stack: Vec<usize>,
}

/// Read-only view into the internal gradient buffers of an [`Edge2DDetector`].
///
/// Returned by [`Edge2DDetector::detect_with_gradients`].
///
/// # Validity
/// The slices are borrowed from the detector's internal scratch memory.
/// They are **invalidated** by any subsequent call to a `detect_*` method on
/// the same detector. Do not retain the view across detect calls.
///
/// # Layout
/// All slices are in row-major order with `width` columns per row.
/// Pixel `(x, y)` is at index `y * width + x`.
#[derive(Debug)]
#[non_exhaustive]
pub struct GradientBuffers<'a> {
    /// Horizontal gradient: the raw Scharr response, positive where intensity grows with x.
    /// It is 32 times the slope along x of a ramp, in input units per pixel. See
    /// [`Edgel::strength`] for its scale on a step.
    pub gx: &'a [f32],
    /// Vertical gradient, positive where intensity grows with y, scaled as `gx`.
    pub gy: &'a [f32],
    /// Gradient magnitude `sqrt(gx^2 + gy^2)`, scaled as `gx`.
    pub mag: &'a [f32],
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
}

impl Edge2DDetector {
    /// Create a new detector with empty scratch buffers.
    ///
    /// Buffers are allocated on the first `detect_*` call.
    pub fn new() -> Self {
        Self {
            tmp: Image::new_fill(0, 0, 0.0),
            gx: Image::new_fill(0, 0, 0.0),
            gy: Image::new_fill(0, 0, 0.0),
            mag: Image::new_fill(0, 0, 0.0),
            nms: Image::new_fill(0, 0, 0.0),
            visited: Vec::new(),
            stack: Vec::new(),
        }
    }

    /// Detect edgels in a grayscale image of any [`Pixel`] type.
    ///
    /// `u8` and `u16` values are widened to `f32` on the way in, keeping their
    /// own numeric range (`0..=255`, `0..=65535`), so the gradient and the thresholds in
    /// [`Edge2DConfig`] scale with it (see [`Edgel::strength`]).
    ///
    /// Around a pixel that is NaN or infinite there are no edgels: an edge through it has a
    /// gap there. Edges elsewhere do not change.
    ///
    /// An image without edges gives an empty list.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] when `cfg` fails [`Edge2DConfig::validate`].
    ///
    /// # Example
    /// ```
    /// use vm_primitives::{Edge2DConfig, Edge2DDetector, Image};
    ///
    /// let mut data = vec![0u8; 32 * 32];
    /// for y in 0..32 { for x in 16..32 { data[y * 32 + x] = 200; } }
    /// let img = Image::from_vec(32, 32, data).unwrap();
    ///
    /// let mut det = Edge2DDetector::new();
    /// let edgels = det.detect(&img.as_view(), &Edge2DConfig::default())?;
    /// assert!(edgels.iter().all(|e| (e.p.x - 15.5).abs() < 1.0));
    /// # Ok::<(), vm_primitives::Error>(())
    /// ```
    pub fn detect<P: Pixel>(
        &mut self,
        img: impl AsImageView<Pixel = P>,
        cfg: &Edge2DConfig,
    ) -> Result<Vec<Edgel>, Error> {
        cfg.validate()?;
        let img = img.as_view();
        self.ensure_dims(img.width(), img.height());
        let w = img.width();
        copy_to_tmp(&img, self.tmp.data_mut(), w);
        Ok(self.detect_from_tmp(cfg))
    }

    /// Like [`detect`][Self::detect] but also lends a view of the internal
    /// gradient buffers.
    ///
    /// The returned [`GradientBuffers`] borrows from `self` and is valid only
    /// until the next `detect` call on this detector.
    ///
    /// # Errors
    /// As [`detect`](Self::detect).
    ///
    /// # Example
    /// ```
    /// use vm_primitives::{Edge2DConfig, Edge2DDetector, Image};
    ///
    /// let img = Image::<f32>::new_fill(64, 48, 0.0);
    /// let mut det = Edge2DDetector::new();
    /// let (edgels, grads) = det.detect_with_gradients(&img.as_view(), &Edge2DConfig::default())?;
    /// assert_eq!((grads.width, grads.height), (64, 48));
    /// assert_eq!(grads.gx.len(), 64 * 48);
    /// assert!(edgels.is_empty());
    /// # Ok::<(), vm_primitives::Error>(())
    /// ```
    pub fn detect_with_gradients<'a, P: Pixel>(
        &'a mut self,
        img: impl AsImageView<Pixel = P>,
        cfg: &Edge2DConfig,
    ) -> Result<(Vec<Edgel>, GradientBuffers<'a>), Error> {
        let edgels = self.detect(img, cfg)?;
        let (width, height) = (self.gx.width(), self.gx.height());
        let grads = GradientBuffers {
            gx: self.gx.data(),
            gy: self.gy.data(),
            mag: self.mag.data(),
            width,
            height,
        };
        Ok((edgels, grads))
    }

    fn ensure_dims(&mut self, w: usize, h: usize) {
        if self.tmp.width() != w || self.tmp.height() != h {
            self.tmp = Image::new_fill(w, h, 0.0);
            self.gx = Image::new_fill(w, h, 0.0);
            self.gy = Image::new_fill(w, h, 0.0);
            self.mag = Image::new_fill(w, h, 0.0);
            self.nms = Image::new_fill(w, h, 0.0);
        }

        let n = w.saturating_mul(h);
        if self.visited.len() != n {
            self.visited = vec![0; n];
        }
    }

    fn detect_from_tmp(&mut self, cfg: &Edge2DConfig) -> Vec<Edgel> {
        let w = self.tmp.width();
        let h = self.tmp.height();
        if w == 0 || h == 0 {
            return Vec::new();
        }

        match cfg.smooth_kind {
            SmoothKind::None => {}
            SmoothKind::Binomial3 => self.smooth_binomial3(),
        }

        self.compute_scharr();
        self.non_max_suppression();
        let final_count = self.hysteresis(cfg);

        self.build_edgels(cfg, final_count)
    }

    fn smooth_binomial3(&mut self) {
        let w = self.tmp.width();
        let h = self.tmp.height();
        smooth_binomial3_f32(self.tmp.data_mut(), self.gx.data_mut(), w, h);
    }

    /// Scharr gradient over `self.tmp` (already pre-smoothed by the caller).
    ///
    /// Calls [`scharr_row`], the kernel `DirectionField` builds itself from.
    fn compute_scharr(&mut self) {
        let (w, h) = (self.tmp.width(), self.tmp.height());
        let planes = self
            .gx
            .data_mut()
            .chunks_exact_mut(w)
            .zip(self.gy.data_mut().chunks_exact_mut(w))
            .zip(self.mag.data_mut().chunks_exact_mut(w));
        for (y, ((gx, gy), mag)) in planes.enumerate() {
            let out = gx.iter_mut().zip(gy).zip(mag);
            let src = rows_around(self.tmp.data(), y, w, h);
            scharr_row(src, 0, out, |((gx, gy), mag), gxx, gyy, m| {
                *gx = gxx;
                *gy = gyy;
                *mag = m;
            });
        }
    }

    fn non_max_suppression(&mut self) {
        let w = self.tmp.width();
        let h = self.tmp.height();
        let gx = self.gx.data();
        let gy = self.gy.data();
        let mag = self.mag.data();
        let nms = self.nms.data_mut();

        // The border has no neighbour on one side, so it holds no peak.
        if w < 3 || h < 3 {
            nms.fill(0.0);
            return;
        }
        nms[..w].fill(0.0);
        nms[(h - 1) * w..].fill(0.0);
        for y in 1..(h - 1) {
            let row = y * w..(y + 1) * w;
            suppress_row(
                [
                    &mag[row.start - w..row.start],
                    &mag[row.clone()],
                    &mag[row.end..row.end + w],
                ],
                &gx[row.clone()],
                &gy[row.clone()],
                &mut nms[row],
            );
        }
    }

    /// Mark the edgel pixels in `visited` and return their number.
    ///
    /// An infinite magnitude, next to an infinite pixel, has no peak position and would set
    /// the automatic thresholds, so it is passed over.
    fn hysteresis(&mut self, cfg: &Edge2DConfig) -> usize {
        let w = self.tmp.width();
        let h = self.tmp.height();
        let nms = self.nms.data();

        self.visited.fill(0);
        self.stack.clear();

        let (mut low, mut high) = match cfg.hysteresis {
            Hysteresis::Manual { low, high } => (low, high),
            Hysteresis::Auto => {
                let max = |m: f32, &v: &f32| if v > m { v } else { m };
                let mut max_nms = nms.iter().fold(0.0f32, max);
                // Rare, and a test per pixel would slow the loop above.
                if max_nms == f32::INFINITY {
                    max_nms = nms.iter().filter(|v| v.is_finite()).fold(0.0, max);
                }

                if max_nms <= 0.0 {
                    return 0;
                }

                (0.1 * max_nms, 0.2 * max_nms)
            }
        };

        if high < low {
            core::mem::swap(&mut high, &mut low);
        }

        for (idx, (&v, visited)) in nms.iter().zip(&mut self.visited).enumerate() {
            if v > 0.0 && v >= high && v.is_finite() {
                *visited = 1;
                self.stack.push(idx);
            }
        }

        let mut count = self.stack.len();

        while let Some(idx) = self.stack.pop() {
            let x = idx % w;
            let y = idx / w;

            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);

            for ny in y0..=y1 {
                for nx in x0..=x1 {
                    let nidx = ny * w + nx;
                    let v = nms[nidx];
                    if self.visited[nidx] == 0 && v > 0.0 && v >= low && v.is_finite() {
                        self.visited[nidx] = 1;
                        self.stack.push(nidx);
                        count += 1;
                    }
                }
            }
        }

        count
    }

    fn build_edgels(&self, cfg: &Edge2DConfig, count_hint: usize) -> Vec<Edgel> {
        let w = self.tmp.width();
        let h = self.tmp.height();
        let gx = self.gx.data();
        let gy = self.gy.data();
        let mag = self.mag.data();
        let nms_data = self.nms.data();

        let mut out = Vec::with_capacity(count_hint);

        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if self.visited[idx] == 0 {
                    continue;
                }

                let m = mag[idx];
                if m <= 1e-12 {
                    continue;
                }

                let n = Vec2f::new(gx[idx] / m, gy[idx] / m).normalized_or_zero();
                if n.norm() <= 1e-6 {
                    continue;
                }

                let mut t = 0.0f32;
                if cfg.subpix == Subpix2D::ParabolicAlongNormal {
                    t = axis_parabola_offset(mag, gx[idx], gy[idx], idx, w, n);
                }

                let p = Point2f::new(x as f32 + t * n.x, y as f32 + t * n.y);

                out.push(Edgel {
                    p,
                    n,
                    strength: nms_data[idx],
                    idx: (x, y),
                });
            }
        }

        out
    }
}

impl Default for Edge2DDetector {
    fn default() -> Self {
        Self::new()
    }
}

/// Whether `m` is a peak between its two neighbours on one axis.
///
/// The comparison is strict on one side, so a two-pixel plateau keeps exactly one pixel.
#[inline]
fn is_peak(before: f32, m: f32, after: f32) -> bool {
    (m > before) & (m >= after)
}

/// Whether a gradient `(gx, gy)` is closest to the x axis, and whether to the y axis.
///
/// Both hold when `|gx| == |gy|`, so a staircase at exactly 45° is not broken where the
/// two choices meet.
#[inline]
fn suppression_axes(gx: f32, gy: f32) -> (bool, bool) {
    let (ax, ay) = (gx.abs(), gy.abs());
    (ax >= ay, ay >= ax)
}

/// Non-maximum suppression of one interior row: `out` keeps the magnitudes that peak along
/// an axis of [`suppression_axes`] and is zero elsewhere.
///
/// `mag` holds the rows above, at and below. Whether a pixel is a peak is close to random
/// in textured regions, so the tests combine without branches.
fn suppress_row(mag: [&[f32]; 3], gx: &[f32], gy: &[f32], out: &mut [f32]) {
    let w = out.len();
    out[0] = 0.0;
    out[w - 1] = 0.0;
    let n = w - 2;
    let [above, row, below] = mag;
    let (left, mid, right) = (&row[..n], &row[1..][..n], &row[2..][..n]);
    let (above, below) = (&above[1..][..n], &below[1..][..n]);
    let (gx, gy, out) = (&gx[1..][..n], &gy[1..][..n], &mut out[1..][..n]);
    for x in 0..n {
        let m = mid[x];
        let (along_x, along_y) = suppression_axes(gx[x], gy[x]);
        let peak =
            (along_x & is_peak(left[x], m, right[x])) | (along_y & is_peak(above[x], m, below[x]));
        out[x] = if (m > 0.0) & peak { m } else { 0.0 };
    }
}

/// The image axis along which the interior pixel `idx` is a gradient-magnitude peak, as
/// the index step to its neighbour (`1` for x, `w` for y), or `None` when it is not one.
///
/// The same test as [`suppress_row`], with x taking precedence on a tie.
#[inline]
fn peak_axis(mag: &[f32], gx: f32, gy: f32, idx: usize, w: usize) -> Option<usize> {
    let peaks = |step: usize| is_peak(mag[idx - step], mag[idx], mag[idx + step]);
    let (along_x, along_y) = suppression_axes(gx, gy);
    if along_x && peaks(1) {
        Some(1)
    } else if along_y && peaks(w) {
        Some(w)
    } else {
        None
    }
}

/// Sub-pixel offset along the normal `n` of the gradient-magnitude ridge through the
/// interior edgel pixel `idx`, in px.
///
/// The parabola runs through the **pre-suppression** magnitude at `idx` and its two
/// grid neighbours along the axis suppression found the peak on ([`peak_axis`]). The
/// samples are exact, so no interpolation error enters; it is the three-point fit a 1-D
/// profile gets. A straight ridge `g(n·p − d)` sampled along that axis is `g` stretched
/// by `1 / |n·axis|`, so the vertex `u` along the axis is where the ridge crosses the
/// pixel's row (or column), and `u · (n·axis)` is the same point's distance along `n`.
/// `idx` is the maximum of the three, so `|u| ≤ ½`; the clamp only guards rounding.
///
/// Suppression decides only which pixels are edgels: its output has both neighbours of
/// a one-pixel ridge at zero, so a fit to it would return the pixel centre.
#[inline]
fn axis_parabola_offset(mag: &[f32], gx: f32, gy: f32, idx: usize, w: usize, n: Vec2f) -> f32 {
    let Some(step) = peak_axis(mag, gx, gy, idx, w) else {
        return 0.0;
    };
    let along = if step == 1 { n.x } else { n.y };
    parabolic_peak_offset(mag[idx - step], mag[idx], mag[idx + step])
        .map_or(0.0, |u| u.clamp(-0.5, 0.5) * along)
}

/// Widen `src` into the packed `f32` scratch plane.
fn copy_to_tmp<P: Pixel>(src: &ImageView<'_, P>, dst: &mut [f32], dst_w: usize) {
    if let Some(packed) = src.as_contiguous_slice() {
        for (d, s) in dst.iter_mut().zip(packed) {
            *d = s.to_f32();
        }
        return;
    }
    for y in 0..src.height() {
        let d = &mut dst[y * dst_w..(y + 1) * dst_w];
        for (dv, sv) in d.iter_mut().zip(src.row(y)) {
            *dv = sv.to_f32();
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::raster::Image;

    use super::{Edge2DConfig, Edge2DDetector, Edgel, Hysteresis, SmoothKind, Subpix2D, peak_axis};

    fn build_slanted_step(
        width: usize,
        height: usize,
        theta_deg: f32,
    ) -> (Vec<f32>, Vec<f32>, f32) {
        let th = theta_deg.to_radians();
        let n = vec![th.cos(), th.sin()];
        let t = n[0] * (0.5 * width as f32) + n[1] * (0.5 * height as f32);

        let mut img = vec![0.0f32; width * height];
        for y in 0..height {
            for x in 0..width {
                let d = n[0] * x as f32 + n[1] * y as f32 - t;
                img[y * width + x] = if d >= 0.0 { 1.0 } else { 0.0 };
            }
        }

        (img, n, t)
    }

    fn blur_binomial3(img: &mut [f32], w: usize, h: usize, passes: usize) {
        let mut tmp = vec![0.0f32; w * h];
        for _ in 0..passes {
            for y in 0..h {
                let row = y * w;
                for x in 0..w {
                    let xm1 = x.saturating_sub(1);
                    let xp1 = (x + 1).min(w - 1);
                    tmp[row + x] = 0.25 * (img[row + xm1] + 2.0 * img[row + x] + img[row + xp1]);
                }
            }
            for y in 0..h {
                let ym1 = y.saturating_sub(1);
                let yp1 = (y + 1).min(h - 1);
                let r0 = ym1 * w;
                let r1 = y * w;
                let r2 = yp1 * w;
                for x in 0..w {
                    img[r1 + x] = 0.25 * (tmp[r0 + x] + 2.0 * tmp[r1 + x] + tmp[r2 + x]);
                }
            }
        }
    }

    fn median_abs_distance(edgels: &[Edgel], n: &[f32], t: f32) -> f32 {
        let mut d: Vec<f32> = edgels
            .iter()
            .map(|e| (n[0] * e.p.x + n[1] * e.p.y - t).abs())
            .collect();
        d.sort_by(|a, b| a.partial_cmp(b).expect("finite compare"));
        d[d.len() / 2]
    }

    /// A pixel that is not finite is no edge, and it does not hide the edges elsewhere by
    /// raising the automatic thresholds above them.
    #[test]
    fn a_non_finite_pixel_leaves_the_other_edges() {
        let step = |x: usize| if x < 50 { 10.0f32 } else { 200.0 };
        let mut det = Edge2DDetector::new();
        for hysteresis in [
            Hysteresis::Auto,
            Hysteresis::Manual {
                low: 100.0,
                high: 200.0,
            },
        ] {
            let cfg = Edge2DConfig {
                hysteresis,
                ..Edge2DConfig::default()
            };
            let clean = det
                .detect(Image::from_fn(100, 60, |x, _| step(x)), &cfg)
                .unwrap();
            assert_eq!(clean.len(), 58);
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
                let img = Image::from_fn(
                    100,
                    60,
                    |x, y| {
                        if (x, y) == (20, 20) { bad } else { step(x) }
                    },
                );
                assert_eq!(
                    det.detect(&img, &cfg).unwrap(),
                    clean,
                    "{bad} with {hysteresis:?}"
                );
            }
        }
    }

    /// Suppression by rows must agree with the per-pixel rule, on frames too small to have
    /// an interior, on plateaus and 45° ties, and with scratch left by another frame.
    #[test]
    fn suppression_matches_the_per_pixel_rule() {
        let mut det = Edge2DDetector::new();
        let cfg = Edge2DConfig {
            smooth_kind: SmoothKind::None,
            ..Edge2DConfig::default()
        };
        let mut state = 7u32;
        let mut kept = 0usize;
        for (w, h) in [
            (1, 1),
            (1, 9),
            (9, 1),
            (2, 2),
            (3, 3),
            (4, 3),
            (3, 4),
            (23, 17),
        ] {
            // Few grey levels, so equal neighbours and |gx| == |gy| are common.
            for levels in [1, 2, 3, 200] {
                let img = Image::from_fn(w, h, |_, _| {
                    state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                    ((state >> 16) % levels) as u8
                });
                det.nms.data_mut().fill(f32::MAX);
                det.detect(img.as_view(), &cfg).unwrap();
                let (gx, gy, mag) = (det.gx.data(), det.gy.data(), det.mag.data());
                for (idx, &got) in det.nms.data().iter().enumerate() {
                    let (x, y) = (idx % w, idx / w);
                    let interior = x > 0 && x + 1 < w && y > 0 && y + 1 < h;
                    let peak = interior
                        && mag[idx] > 0.0
                        && peak_axis(mag, gx[idx], gy[idx], idx, w).is_some();
                    let want = if peak { mag[idx] } else { 0.0 };
                    assert_eq!(got, want, "{w}x{h}, {levels} levels, pixel ({x}, {y})");
                    kept += usize::from(peak);
                }
            }
        }
        assert!(kept > 50, "the frames must contain peaks, got {kept}");
    }

    #[test]
    fn slanted_edge_subpixel_improves_median_error() {
        let (w, h) = (128usize, 96usize);
        let (mut img_f, n, t) = build_slanted_step(w, h, 20.0);
        blur_binomial3(&mut img_f, w, h, 2);

        let img_u8: Vec<u8> = img_f
            .iter()
            .map(|&v| (v * 255.0).round().clamp(0.0, 255.0) as u8)
            .collect();
        let img = Image::from_vec(w, h, img_u8).expect("valid image");

        let mut det = Edge2DDetector::new();
        let cfg_none = Edge2DConfig {
            subpix: Subpix2D::None,
            ..Edge2DConfig::default()
        };
        let cfg_sub = Edge2DConfig {
            subpix: Subpix2D::ParabolicAlongNormal,
            ..Edge2DConfig::default()
        };

        let e_none = det.detect(img.as_view(), &cfg_none).unwrap();
        let e_sub = det.detect(img.as_view(), &cfg_sub).unwrap();

        // Thin in x at 20°: about one edgel per interior row.
        assert!(e_none.len() >= 90 && e_none.len() <= 96, "{}", e_none.len());
        assert_eq!(e_sub.len(), e_none.len());

        let m_none = median_abs_distance(&e_none, &n, t);
        let m_sub = median_abs_distance(&e_sub, &n, t);

        assert!(m_none <= 0.3, "{m_none}");
        assert!(m_sub <= 0.08, "{m_sub}");
        assert!(m_sub <= 0.5 * m_none, "{m_sub} vs {m_none}");
    }

    /// A box-sampled vertical step at `edge_x`, levels 0 and 1, one binomial pass.
    fn box_step(w: usize, h: usize, edge_x: f32) -> Image<f32> {
        let mut img = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                img[y * w + x] = (x as f32 + 0.5 - edge_x).clamp(0.0, 1.0);
            }
        }
        blur_binomial3(&mut img, w, h, 1);
        Image::from_vec(w, h, img).expect("valid image")
    }

    /// The sub-pixel step fits the pre-suppression magnitude: edgels follow the step
    /// across a pixel instead of staying on pixel centres.
    #[test]
    fn edgels_follow_the_subpixel_phase() {
        let (w, h) = (32usize, 16usize);
        let mut det = Edge2DDetector::new();
        for k in 0..10 {
            let edge_x = 15.0 + k as f32 / 10.0;
            let img = box_step(w, h, edge_x);
            let edgels = det.detect(img.as_view(), &Edge2DConfig::default()).unwrap();
            let inner: Vec<&Edgel> = edgels
                .iter()
                .filter(|e| (2..h - 2).contains(&e.idx.1))
                .collect();
            assert_eq!(inner.len(), h - 4, "one edgel per row at x = {edge_x}");
            for e in inner {
                let err = e.p.x - edge_x;
                assert!(err.abs() <= 0.06, "x = {edge_x}: edgel at {}", e.p.x);
            }
        }
    }

    #[test]
    fn vertical_step_normals_point_brightward() {
        let (w, h) = (96usize, 64usize);
        let edge_x = 40.3f32;

        let mut img_f = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                img_f[y * w + x] = if (x as f32) >= edge_x { 1.0 } else { 0.0 };
            }
        }
        blur_binomial3(&mut img_f, w, h, 2);
        let img_u8: Vec<u8> = img_f
            .iter()
            .map(|&v| (v * 255.0).round().clamp(0.0, 255.0) as u8)
            .collect();
        let img = Image::from_vec(w, h, img_u8).expect("valid image");

        let mut det = Edge2DDetector::new();
        let edgels = det.detect(img.as_view(), &Edge2DConfig::default()).unwrap();
        assert!(!edgels.is_empty());

        let pos = edgels.iter().filter(|e| e.n.x > 0.0).count();
        assert!(pos * 100 / edgels.len() >= 80);
    }

    #[test]
    fn threshold_levels_affect_edge_count() {
        let (w, h) = (128usize, 96usize);
        let (mut img_f, _, _) = build_slanted_step(w, h, 20.0);
        blur_binomial3(&mut img_f, w, h, 2);
        let img_u8: Vec<u8> = img_f
            .iter()
            .map(|&v| (v * 255.0).round().clamp(0.0, 255.0) as u8)
            .collect();
        let img = Image::from_vec(w, h, img_u8).expect("valid image");

        let mut det = Edge2DDetector::new();

        let cfg_lo = Edge2DConfig {
            hysteresis: Hysteresis::Manual {
                low: 25.0,
                high: 50.0,
            },
            ..Edge2DConfig::default()
        };
        let cfg_hi = Edge2DConfig {
            hysteresis: Hysteresis::Manual {
                low: 1.0e9,
                high: 1.0e9,
            },
            ..Edge2DConfig::default()
        };

        let c_lo = det.detect(img.as_view(), &cfg_lo).unwrap().len();
        let c_hi = det.detect(img.as_view(), &cfg_hi).unwrap().len();

        assert!(c_lo > 0);
        assert!(c_hi < c_lo);
    }

    #[test]
    fn u16_and_f32_paths_work() {
        let (w, h) = (64usize, 48usize);
        let (mut img_f, _, _) = build_slanted_step(w, h, 15.0);
        blur_binomial3(&mut img_f, w, h, 1);

        let img_u16: Vec<u16> = img_f.iter().map(|&v| (v * 1024.0).round() as u16).collect();
        let img_f32 = img_f.clone();

        let img16 = Image::from_vec(w, h, img_u16).expect("valid image");
        let img32 = Image::from_vec(w, h, img_f32).expect("valid image");

        let mut det = Edge2DDetector::new();
        let e16 = det
            .detect(img16.as_view(), &Edge2DConfig::default())
            .unwrap();
        let e32 = det
            .detect(img32.as_view(), &Edge2DConfig::default())
            .unwrap();

        assert!(!e16.is_empty());
        assert!(!e32.is_empty());
    }

    #[test]
    fn gradient_buffers_non_zero_at_step_edge() {
        // A vertical step edge in the centre of the image should produce
        // non-zero gradient magnitude in the columns near the step.
        let (w, h) = (64usize, 32usize);
        let edge_x = 32;
        let mut img_f = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                img_f[y * w + x] = if x >= edge_x { 1.0 } else { 0.0 };
            }
        }
        blur_binomial3(&mut img_f, w, h, 2);
        let img = Image::from_vec(w, h, img_f).expect("valid image");

        let mut det = Edge2DDetector::new();
        let (_edgels, grads) = det
            .detect_with_gradients(img.as_view(), &Edge2DConfig::default())
            .unwrap();

        assert_eq!(grads.width, w);
        assert_eq!(grads.height, h);
        assert_eq!(grads.gx.len(), w * h);
        assert_eq!(grads.gy.len(), w * h);
        assert_eq!(grads.mag.len(), w * h);

        // At the step edge region (columns near edge_x), magnitude should be > 0.
        let max_mag = grads.mag.iter().copied().fold(0.0f32, f32::max);
        assert!(
            max_mag > 0.0,
            "gradient magnitude should be non-zero at step edge"
        );

        // The peak gx column should be near edge_x.
        let (peak_idx, _) = grads
            .gx
            .iter()
            .copied()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).expect("finite"))
            .expect("non-empty");
        let peak_x = peak_idx % w;
        assert!(
            (peak_x as isize - edge_x as isize).abs() <= 3,
            "peak gx should be near edge_x={edge_x}, got peak_x={peak_x}"
        );
    }

    /// The gains the documentation of `Edgel::strength` and `GradientBuffers` states.
    #[test]
    fn strength_and_gradients_have_the_documented_gain() {
        let step = |x: usize| if x < 16 { 10.0f32 } else { 110.0 };
        let ramp = |x: usize| 5.0 * x as f32;
        let mut det = Edge2DDetector::new();
        for (smooth_kind, gain) in [(SmoothKind::None, 16.0), (SmoothKind::Binomial3, 12.0)] {
            let cfg = Edge2DConfig {
                smooth_kind,
                ..Edge2DConfig::default()
            };
            let across = det
                .detect(Image::from_fn(32, 24, |x, _| step(x)), &cfg)
                .unwrap();
            let down = det
                .detect(Image::from_fn(24, 32, |_, y| step(y)), &cfg)
                .unwrap();
            for edgels in [across, down] {
                assert!(!edgels.is_empty());
                assert!(edgels.iter().all(|e| e.strength == gain * 100.0));
            }
            let (_, grads) = det
                .detect_with_gradients(Image::from_fn(32, 24, |x, _| ramp(x)), &cfg)
                .unwrap();
            let centre = 12 * 32 + 16;
            assert_eq!((grads.gx[centre], grads.gy[centre]), (32.0 * 5.0, 0.0));
            assert_eq!(grads.mag[centre], 32.0 * 5.0);
        }
    }

    #[test]
    fn gradient_gx_sign_left_to_right_increase() {
        // A left-dark, right-bright step edge: gx should be positive at the edge.
        // Pixel values: 0 on the left, 1 on the right.
        let (w, h) = (32usize, 16usize);
        let edge_x = 16;
        let mut img_f = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                img_f[y * w + x] = if x >= edge_x { 1.0 } else { 0.0 };
            }
        }
        blur_binomial3(&mut img_f, w, h, 2);
        let img = Image::from_vec(w, h, img_f).expect("valid image");

        let mut det = Edge2DDetector::new();
        let cfg = Edge2DConfig {
            smooth_kind: SmoothKind::None,
            ..Edge2DConfig::default()
        };
        let (_edgels, grads) = det.detect_with_gradients(img.as_view(), &cfg).unwrap();

        // Sum gx values in the column at edge_x across all rows:
        // majority should be positive (left-to-right brightness increase → gx > 0).
        let row_mid = h / 2;
        let idx = row_mid * w + edge_x;
        // The Scharr gx should be positive here.
        assert!(
            grads.gx[idx] > 0.0,
            "gx at the step edge (left-dark, right-bright) should be positive, got {}",
            grads.gx[idx]
        );
    }

    #[test]
    fn detect_u8_with_gradients_returns_consistent_buffers() {
        // Verify that detect_u8_with_gradients produces the same edgel count
        // as detect_u8 on the same image.
        let (w, h) = (64usize, 48usize);
        let (mut img_f, _, _) = build_slanted_step(w, h, 30.0);
        blur_binomial3(&mut img_f, w, h, 2);
        let img_u8: Vec<u8> = img_f
            .iter()
            .map(|&v| (v * 255.0).clamp(0.0, 255.0) as u8)
            .collect();
        let img = Image::from_vec(w, h, img_u8).expect("valid image");

        let cfg = Edge2DConfig::default();
        let mut det = Edge2DDetector::new();

        let edgels_ref = det.detect(img.as_view(), &cfg).unwrap();
        let (edgels_w, grads) = det.detect_with_gradients(img.as_view(), &cfg).unwrap();

        assert_eq!(
            edgels_ref.len(),
            edgels_w.len(),
            "detect_u8 and detect_u8_with_gradients should produce same edgel count"
        );
        assert_eq!(grads.width, w);
        assert_eq!(grads.height, h);
    }
    #[test]
    fn thresholds_without_a_meaning_are_an_error() {
        let img = Image::from_fn(32, 24, |x, _| if x < 16 { 10u8 } else { 200 });
        let mut det = Edge2DDetector::new();
        let mut run = |low, high| {
            let cfg = Edge2DConfig {
                hysteresis: Hysteresis::Manual { low, high },
                ..Edge2DConfig::default()
            };
            det.detect(&img, &cfg)
        };
        for bad in [f32::NAN, -1.0, f32::NEG_INFINITY] {
            for got in [run(bad, 50.0), run(50.0, bad)] {
                assert!(
                    matches!(got, Err(crate::raster::Error::InvalidConfig(_))),
                    "{bad}: {got:?}"
                );
            }
        }
        // Thresholds that nothing passes are a config like any other.
        assert_eq!(run(f32::MAX, f32::INFINITY), Ok(Vec::new()));
        assert_eq!(run(50.0, 100.0), run(100.0, 50.0));
    }
}
