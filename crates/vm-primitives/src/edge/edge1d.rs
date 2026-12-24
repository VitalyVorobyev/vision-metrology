use std::num::NonZeroUsize;

use crate::geom::parabolic_peak_offset;
use crate::raster::{BorderMode, Error, Pixel};

use super::conv1d::{convolve_f32, convolve_f64};
use super::kernels1d::DoGKernel1D;

/// Subpixel refinement method applied to raw derivative peak positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SubpixRefine {
    /// No subpixel refinement; the reported position is the integer peak index.
    None,
    /// Fit a parabola to the three samples around the peak and use its vertex.
    ///
    /// At a strict local maximum the vertex always lies within ±0.5 samples.
    Parabolic3,
    /// Fit a parabola to the logarithm of the three samples around the peak (a
    /// Gaussian fit), which is exact for a Gaussian-shaped derivative peak.
    ///
    /// Falls back to [`Parabolic3`](Self::Parabolic3) when a neighbour of the peak
    /// is not strictly positive in the peak's own polarity.
    Gaussian3,
    /// Centroid of the edge's own response over `±radius` samples around the peak.
    ///
    /// The window ends early where the response changes sign, so an edge of the opposite
    /// polarity nearby, such as the other side of a bar, does not count.
    ///
    /// The window truncates a response wider than itself and pulls the centroid
    /// toward the peak sample, so located positions cluster at sample centres.
    /// Choose `radius` at least 3× the response's σ, about
    /// `√(sigma² + σ_psf² + 1/12)` samples for a step blurred by a PSF of σ_psf;
    /// `docs/performance.md` has the measured locking index per radius.
    ///
    /// Use [`Parabolic3`](Self::Parabolic3) for bars narrower than about 5 times that
    /// σ. The two sides overlap there and the centroid follows the outer flanks, so
    /// the bar reads wide: at `sigma` 1.2 and a PSF σ of 1, a bar of 4 samples reads
    /// 1.05 too wide with a radius of 6, and 0.36 with `Parabolic3`.
    Centroid {
        /// Half-width of the centroid window in samples.
        radius: usize,
    },
}

/// How the 1-D derivative is computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Derivative1D {
    /// Convolve with the analytic first derivative of a Gaussian, radius `ceil(3σ)`.
    #[default]
    DerivativeOfGaussian,
    /// Smooth with a normalised Gaussian of the given half-width (in samples), then
    /// take central differences `½(s[i+1] − s[i−1])`, one-sided at the two ends.
    ///
    /// This is the textbook "Gaussian, then finite differences" operator (numpy's
    /// `np.gradient` of a smoothed profile). It smooths and differences in `f64` and
    /// rounds only the results, so it agrees with a `float64` reference: a broad
    /// derivative peak divides `f32` rounding by its small curvature.
    SmoothThenCentral {
        /// Half-width of the smoothing kernel, in samples.
        radius: NonZeroUsize,
    },
}

/// Configuration for the 1-D edge detector.
#[derive(Debug, Clone, PartialEq)]
pub struct Edge1DConfig {
    /// Standard deviation of the Gaussian smoothing kernel in samples.
    pub sigma: f32,
    /// How the derivative is computed.
    pub derivative: Derivative1D,
    /// Border extension mode applied during convolution. Default: `Clamp`.
    pub border: BorderMode<f32>,
    /// Minimum positive derivative response to report a rising edge peak.
    ///
    /// At 0 every peak counts except those that rounding makes: a response below what a
    /// step of 4 `f32` steps of the values under the kernel gives is never an edge.
    pub pos_thresh: f32,
    /// Minimum absolute negative derivative response to report a falling edge peak, as
    /// [`pos_thresh`](Self::pos_thresh).
    pub neg_thresh: f32,
    /// Subpixel refinement method.
    pub refine: SubpixRefine,
}

impl Default for Edge1DConfig {
    fn default() -> Self {
        Self {
            sigma: 1.2,
            derivative: Derivative1D::default(),
            border: BorderMode::Clamp,
            pos_thresh: 0.0,
            neg_thresh: 0.0,
            refine: SubpixRefine::Parabolic3,
        }
    }
}

/// The largest response that rounding can give, as a step in the signal's values relative to
/// their magnitude: 4 `f32` steps.
///
/// A constant `v` should respond with 0, but the products of an odd kernel are rounded one
/// by one. Over σ from 0.4 to 200 samples that reached 1.6 steps of `v`, and 2.1 where the
/// signal itself was rounded; the kernel's length hardly matters.
const ROUNDING_STEP: f32 = 4.0 * f32::EPSILON;

/// Longest kernel half-width a config may ask for, in samples.
const MAX_RADIUS: usize = 1 << 16;

impl Edge1DConfig {
    /// Check that the smoothing kernel can be built and that the thresholds are numbers.
    ///
    /// The detector's methods check this on every call.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] when `sigma` is not finite and positive, when the kernel
    /// reaches more than 65 536 samples to each side (`ceil(3 * sigma)` samples, or the
    /// radius of [`SmoothThenCentral`](Derivative1D::SmoothThenCentral)), or when a
    /// threshold is NaN.
    pub fn validate(&self) -> Result<(), Error> {
        // The kernel divides by σ², which underflows long before σ does.
        if !(self.sigma > 0.0 && self.sigma.is_finite() && self.sigma.powi(-2).is_finite()) {
            return Err(Error::InvalidConfig(
                "edge sigma must be finite and positive",
            ));
        }
        let radius = match self.derivative {
            Derivative1D::DerivativeOfGaussian => DoGKernel1D::default_radius(self.sigma),
            Derivative1D::SmoothThenCentral { radius } => radius.get(),
        };
        if radius > MAX_RADIUS {
            return Err(Error::InvalidConfig(
                "edge smoothing kernel must reach at most 65536 samples",
            ));
        }
        if self.pos_thresh.is_nan() || self.neg_thresh.is_nan() {
            return Err(Error::InvalidConfig("edge thresholds must not be NaN"));
        }
        Ok(())
    }
}

/// Polarity of a 1-D edge (sign of the first derivative of intensity).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum EdgePolarity {
    /// Positive edge: intensity increases (dark-to-bright transition).
    Rising,
    /// Negative edge: intensity decreases (bright-to-dark transition).
    Falling,
}

/// A detected 1-D edge peak with subpixel position and strength.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct EdgePeak {
    /// Subpixel position in samples along the scanned signal.
    pub x: f32,
    /// Integer sample index of the peak in the derivative response buffer.
    pub idx: usize,
    /// Derivative response at the peak (signed; positive for rising edges).
    pub value: f32,
    /// Absolute derivative response strength (`|value|`).
    pub strength: f32,
    /// Whether this is a rising or falling intensity transition.
    pub polarity: EdgePolarity,
}

impl EdgePeak {
    /// A peak at `x` samples whose derivative response `value` peaks at sample `idx`. The
    /// strength is `|value|`.
    #[inline]
    pub fn new(x: f32, idx: usize, value: f32, polarity: EdgePolarity) -> Self {
        Self {
            x,
            idx,
            value,
            strength: value.abs(),
            polarity,
        }
    }
}

/// Reusable 1-D edge detector: smooth and differentiate, then find extrema.
///
/// Scratch buffers are owned and reused across `detect_*` calls to avoid per-call allocation.
/// Every setting comes with the call.
#[derive(Debug, Clone, Default)]
pub struct Edge1DDetector {
    /// The kernel of the last call; empty before the first.
    kernel: DoGKernel1D,
    /// The `SmoothThenCentral` Gaussian in `f64`, and the `(σ bits, radius)` it was built for.
    g64: Vec<f64>,
    g64_key: Option<(u32, usize)>,
    tmp: Vec<f32>,
    smooth: Vec<f32>,
    /// `SmoothThenCentral`'s smoothed signal before it is rounded to `smooth`.
    smooth64: Vec<f64>,
    resp: Vec<f32>,
    peaks: Vec<EdgePeak>,
}

impl Edge1DDetector {
    /// Create a new detector. The first call allocates its buffers.
    pub fn new() -> Self {
        Self::default()
    }

    /// Build the kernel for `sigma`, refilling the cached buffers in place; keep the cached
    /// kernel when it already matches.
    fn ensure_kernel(&mut self, sigma: f32) {
        let radius = DoGKernel1D::default_radius(sigma);
        // Exact: a σ one ulp away gets its own kernel, so a reused detector gives the
        // bits a fresh one gives (invariant 12). Refilling in place keeps a caliper moved
        // across strips of slightly different spacing allocation-free (invariant 6).
        if sigma.to_bits() != self.kernel.sigma().to_bits() || radius != self.kernel.radius() {
            self.kernel.rebuild(sigma, radius);
        }
    }

    /// The derivative response from the last `detect_*` call, one value per sample. A call
    /// that returned an error leaves it as it was.
    pub fn response(&self) -> &[f32] {
        &self.resp
    }

    /// Detect edges in a 1-D signal of any [`Pixel`] type; owned result.
    ///
    /// Prefer [`detect_ref`](Self::detect_ref) in a scan loop — it hands
    /// back the internal buffer instead of allocating per line.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] when `cfg` fails [`Edge1DConfig::validate`].
    pub fn detect<P: Pixel>(
        &mut self,
        signal: &[P],
        cfg: &Edge1DConfig,
    ) -> Result<Vec<EdgePeak>, Error> {
        self.detect_ref(signal, cfg).map(<[EdgePeak]>::to_vec)
    }

    /// Detect edges in a 1-D signal of any [`Pixel`] type, borrowing the
    /// internal peak buffer.
    ///
    /// The returned slice is valid until the next `detect*` call. An `f32`
    /// signal is read in place; `u8`/`u16` are widened into scratch first.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] when `cfg` fails [`Edge1DConfig::validate`].
    pub fn detect_ref<'a, P: Pixel>(
        &'a mut self,
        signal: &[P],
        cfg: &Edge1DConfig,
    ) -> Result<&'a [EdgePeak], Error> {
        cfg.validate()?;
        Ok(self.detect_validated(signal, cfg))
    }

    /// [`detect_ref`](Self::detect_ref) without the check, for a scan over many lines
    /// that has checked `cfg` once. Panics or finds nothing when `cfg` is not valid.
    // For `vision-metrology`'s laser and caliper; not part of the API.
    #[doc(hidden)]
    pub fn detect_validated<'a, P: Pixel>(
        &'a mut self,
        signal: &[P],
        cfg: &Edge1DConfig,
    ) -> &'a [EdgePeak] {
        // `f32` needs no widening, and a laser scan calls this once per row.
        if let Some(direct) = P::as_f32_slice(signal) {
            self.respond(direct, cfg);
            self.find_local_extrema(direct, cfg);
        } else {
            let mut tmp = std::mem::take(&mut self.tmp);
            tmp.clear();
            tmp.extend(signal.iter().map(|v| v.to_f32()));
            self.respond(&tmp, cfg);
            self.find_local_extrema(&tmp, cfg);
            self.tmp = tmp;
        }
        &self.peaks
    }

    /// Smooth a 1-D signal with the Gaussian `cfg` describes, borrowing the internal
    /// buffer.
    ///
    /// The kernel is the one the detector smooths with: σ = `cfg.sigma`, normalised, with
    /// the half-width `cfg.derivative` gives (`ceil(3σ)` for
    /// [`DerivativeOfGaussian`](Derivative1D::DerivativeOfGaussian), the explicit radius
    /// for [`SmoothThenCentral`](Derivative1D::SmoothThenCentral)), extended with
    /// `cfg.border`. For `SmoothThenCentral` this is the signal the central differences
    /// are taken of, rounded to `f32`. The slice is valid until the next call; it leaves
    /// [`response`](Self::response) as it was.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] when `cfg` fails [`Edge1DConfig::validate`].
    pub fn smooth_ref<'a, P: Pixel>(
        &'a mut self,
        signal: &[P],
        cfg: &Edge1DConfig,
    ) -> Result<&'a [f32], Error> {
        cfg.validate()?;
        Ok(self.smooth_validated(signal, cfg))
    }

    /// [`smooth_ref`](Self::smooth_ref) without the check, as
    /// [`detect_validated`](Self::detect_validated).
    #[doc(hidden)]
    pub fn smooth_validated<'a, P: Pixel>(
        &'a mut self,
        signal: &[P],
        cfg: &Edge1DConfig,
    ) -> &'a [f32] {
        if let Some(direct) = P::as_f32_slice(signal) {
            self.smooth_into(direct, cfg);
        } else {
            let mut tmp = std::mem::take(&mut self.tmp);
            tmp.clear();
            tmp.extend(signal.iter().map(|v| v.to_f32()));
            self.smooth_into(&tmp, cfg);
            self.tmp = tmp;
        }
        &self.smooth
    }

    /// Fill `smooth` with `signal` convolved with the Gaussian of `cfg`; for
    /// `SmoothThenCentral`, also `smooth64`, from which `smooth` is rounded.
    fn smooth_into(&mut self, signal: &[f32], cfg: &Edge1DConfig) {
        match cfg.derivative {
            Derivative1D::DerivativeOfGaussian => {
                self.ensure_kernel(cfg.sigma);
                self.smooth.clear();
                self.smooth.resize(signal.len(), 0.0);
                convolve_f32(
                    signal,
                    self.kernel.g(),
                    self.kernel.radius(),
                    cfg.border,
                    &mut self.smooth,
                );
            }
            Derivative1D::SmoothThenCentral { radius } => {
                let radius = radius.get();
                self.ensure_gaussian64(cfg.sigma, radius);
                convolve_f64(signal, &self.g64, radius, cfg.border, &mut self.smooth64);
                self.smooth.clear();
                self.smooth.extend(self.smooth64.iter().map(|&v| v as f32));
            }
        }
    }

    /// Build the normalised `f64` Gaussian of `sigma` and `radius` unless it is cached:
    /// `exp(−½ (x/σ)²)` over `x = −radius..=radius`, divided by its sum.
    fn ensure_gaussian64(&mut self, sigma: f32, radius: usize) {
        let key = (sigma.to_bits(), radius);
        if self.g64_key == Some(key) {
            return;
        }
        let sigma = f64::from(sigma);
        let r = radius as isize;
        self.g64.clear();
        self.g64
            .extend((-r..=r).map(|x| (-0.5 * (x as f64 / sigma).powi(2)).exp()));
        let sum: f64 = self.g64.iter().sum();
        self.g64.iter_mut().for_each(|g| *g /= sum);
        self.g64_key = Some(key);
    }

    /// Fill `resp` with the derivative of `signal` under `cfg`.
    fn respond(&mut self, signal: &[f32], cfg: &Edge1DConfig) {
        self.resp.clear();
        self.resp.resize(signal.len(), 0.0);
        if signal.is_empty() {
            return;
        }
        match cfg.derivative {
            Derivative1D::DerivativeOfGaussian => {
                self.ensure_kernel(cfg.sigma);
                convolve_f32(
                    signal,
                    self.kernel.dg(),
                    self.kernel.radius(),
                    cfg.border,
                    &mut self.resp,
                );
            }
            Derivative1D::SmoothThenCentral { .. } => {
                self.smooth_into(signal, cfg);
                central_difference_f64(&self.smooth64, &mut self.resp);
            }
        }
    }

    /// The kernel's reach in samples, and its largest response to a unit step.
    fn reach_and_swing(&self, cfg: &Edge1DConfig) -> (usize, f32) {
        match cfg.derivative {
            Derivative1D::DerivativeOfGaussian => {
                let r = self.kernel.radius();
                (r, self.kernel.dg()[..r].iter().map(|c| c.abs()).sum())
            }
            Derivative1D::SmoothThenCentral { radius } => {
                let r = radius.get();
                (r + 1, (0.5 * (self.g64[r - 1] + self.g64[r])) as f32)
            }
        }
    }

    /// Fill `peaks` with the local extrema of `resp`, the response to `signal`.
    fn find_local_extrema(&mut self, signal: &[f32], cfg: &Edge1DConfig) {
        self.peaks.clear();

        if self.resp.len() < 3 {
            return;
        }
        for i in 1..(self.resp.len() - 1) {
            let a = self.resp[i - 1];
            let b = self.resp[i];
            let c = self.resp[i + 1];

            if b >= a && b > c && b > cfg.pos_thresh && b.is_finite() {
                let x = refine_x(&self.resp, i, 1.0, cfg.refine);
                self.peaks
                    .push(EdgePeak::new(x, i, b, EdgePolarity::Rising));
            }

            if b <= a && b < c && -b > cfg.neg_thresh && b.is_finite() {
                let x = refine_x(&self.resp, i, -1.0, cfg.refine);
                self.peaks
                    .push(EdgePeak::new(x, i, b, EdgePolarity::Falling));
            }
        }
        self.drop_rounding(signal, cfg);
    }

    /// Drop the peaks that rounding explains: those no stronger than the response to a step
    /// of [`ROUNDING_STEP`] of the values under the kernel.
    fn drop_rounding(&mut self, signal: &[f32], cfg: &Edge1DConfig) {
        let (reach, swing) = self.reach_and_swing(cfg);
        let outside = match cfg.border {
            BorderMode::Constant(c) => c.abs(),
            _ => 0.0,
        };
        let floor = |values: &[f32]| ROUNDING_STEP * swing * largest(values).max(outside);
        // The largest value of all settles nearly every peak. Where one huge sample raises
        // it, the values under the kernel decide.
        let clear = floor(signal);
        self.peaks.retain(|p| {
            let under = || {
                let end = signal.len().min(p.idx.saturating_add(reach + 1));
                &signal[p.idx.saturating_sub(reach)..end]
            };
            p.strength > clear || p.strength > floor(under())
        });
    }
}

/// The largest magnitude in `values`, not counting a NaN; 0 when there is none.
fn largest(values: &[f32]) -> f32 {
    const LANES: usize = 8;
    let max = |m: f32, v: f32| if v.abs() > m { v.abs() } else { m };
    let (chunks, rest) = values.as_chunks::<LANES>();
    // In lanes, so that it vectorises: this runs over every signal.
    let mut lanes = [0.0f32; LANES];
    for c in chunks {
        for (m, &v) in lanes.iter_mut().zip(c) {
            *m = max(*m, v);
        }
    }
    lanes.iter().chain(rest).fold(0.0, |m, &v| max(m, v))
}

/// `out[i] = ½(s[i+1] − s[i−1])` inside, `s[1] − s[0]` and `s[n−1] − s[n−2]` at the
/// ends (zero for a single sample), differenced in `f64` and rounded to `f32`.
fn central_difference_f64(s: &[f64], out: &mut [f32]) {
    let n = s.len();
    match n {
        0 => {}
        1 => out[0] = 0.0,
        _ => {
            out[0] = (s[1] - s[0]) as f32;
            out[n - 1] = (s[n - 1] - s[n - 2]) as f32;
            for i in 1..n - 1 {
                out[i] = (0.5 * (s[i + 1] - s[i - 1])) as f32;
            }
        }
    }
}

/// Vertex offset of the parabola through `(−1, a)`, `(0, b)`, `(1, c)`, clamped to
/// ±0.5 (which a strict local maximum never exceeds).
fn parabola_offset(a: f32, b: f32, c: f32) -> f32 {
    parabolic_peak_offset(a, b, c)
        .filter(|t| t.is_finite())
        .map_or(0.0, |t| t.clamp(-0.5, 0.5))
}

/// Subpixel position of the peak at `idx`; `sign` is +1 for a rising (maximum) and
/// −1 for a falling (minimum) peak.
fn refine_x(resp: &[f32], idx: usize, sign: f32, method: SubpixRefine) -> f32 {
    match method {
        SubpixRefine::None => idx as f32,
        SubpixRefine::Parabolic3 => {
            idx as f32 + parabola_offset(resp[idx - 1], resp[idx], resp[idx + 1])
        }
        SubpixRefine::Gaussian3 => {
            let (a, b, c) = (sign * resp[idx - 1], sign * resp[idx], sign * resp[idx + 1]);
            if a > 0.0 && b > 0.0 && c > 0.0 {
                idx as f32 + parabola_offset(a.ln(), b.ln(), c.ln())
            } else {
                idx as f32 + parabola_offset(resp[idx - 1], resp[idx], resp[idx + 1])
            }
        }
        SubpixRefine::Centroid { radius } => {
            // Only the lobe that `idx` is in: past a change of sign the response belongs
            // to another edge.
            let own = |r: &&f32| sign * **r > 0.0;
            let reach = radius.min(resp.len());
            let before = resp[..idx].iter().rev().take(reach).take_while(own).count();
            let after = resp[idx + 1..].iter().take(reach).take_while(own).count();
            // Offsets from `idx`, so the sums are as exact far along the signal as at its
            // start.
            let (mut sum_w, mut sum_dw) = (0.0f64, 0.0f64);
            for (j, &r) in resp[idx - before..=idx + after].iter().enumerate() {
                let w = f64::from(r.abs());
                sum_w += w;
                sum_dw += (j as f64 - before as f64) * w;
            }
            // Not finite where the lobe holds an infinite response.
            let offset = sum_dw / sum_w;
            if offset.is_finite() {
                (idx as f64 + offset) as f32
            } else {
                idx as f32
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::raster::BorderMode;

    use std::num::NonZeroUsize;

    use super::{
        Derivative1D, Edge1DConfig, Edge1DDetector, EdgePolarity, SubpixRefine,
        central_difference_f64, parabola_offset, refine_x,
    };
    use crate::DoGKernel1D;
    use crate::edge::conv1d::convolve_f32;

    fn stripe_signal(len: usize, x_l: f32, x_r: f32) -> Vec<f32> {
        let mut out = vec![0.0f32; len];
        for (i, dst) in out.iter_mut().enumerate() {
            let x0 = i as f32 - 0.5;
            let x1 = i as f32 + 0.5;
            let overlap = (x1.min(x_r) - x0.max(x_l)).max(0.0);
            *dst = overlap.clamp(0.0, 1.0);
        }
        out
    }

    fn blur(signal: &[f32], sigma: f32) -> Vec<f32> {
        let k = DoGKernel1D::new(sigma);
        let mut out = vec![0.0f32; signal.len()];
        convolve_f32(signal, k.g(), k.radius(), BorderMode::Clamp, &mut out);
        out
    }

    fn nearest_peak_x(peaks: &[crate::EdgePeak], polarity: EdgePolarity, target: f32) -> f32 {
        peaks
            .iter()
            .filter(|p| p.polarity == polarity)
            .min_by(|a, b| {
                (a.x - target)
                    .abs()
                    .partial_cmp(&(b.x - target).abs())
                    .expect("finite compare")
            })
            .expect("peak for polarity should exist")
            .x
    }

    #[test]
    fn detects_stripe_edges_subpixel() {
        let sigma = 1.2;
        let x_l = 20.3;
        let x_r = 35.7;
        let sig = blur(&stripe_signal(96, x_l, x_r), sigma);

        let mut det = Edge1DDetector::new();
        let mut cfg = Edge1DConfig {
            sigma,
            border: BorderMode::Clamp,
            pos_thresh: 0.01,
            neg_thresh: 0.01,
            refine: SubpixRefine::None,
            ..Edge1DConfig::default()
        };

        let peaks = det.detect(&sig, &cfg).expect("a valid config");
        let rise = nearest_peak_x(&peaks, EdgePolarity::Rising, x_l);
        let fall = nearest_peak_x(&peaks, EdgePolarity::Falling, x_r);
        // Integer-only extrema are quantized to pixel centers.
        assert!((rise - x_l).abs() <= 0.3);
        assert!((fall - x_r).abs() <= 0.3);

        cfg.refine = SubpixRefine::Parabolic3;
        let peaks_ref = det.detect(&sig, &cfg).expect("a valid config");
        let rise_ref = nearest_peak_x(&peaks_ref, EdgePolarity::Rising, x_l);
        let fall_ref = nearest_peak_x(&peaks_ref, EdgePolarity::Falling, x_r);
        assert!((rise_ref - x_l).abs() <= 0.1);
        assert!((fall_ref - x_r).abs() <= 0.1);
    }

    #[test]
    fn centroid_refinement_locates_the_stripe_edges() {
        // The centroid window integrates the (single-signed) DoG lobe around
        // each edge, so on a clean blurred step it should land close to the
        // true edge -- looser than Parabolic3, but well under a pixel.
        let sigma = 1.2;
        let x_l = 20.3;
        let x_r = 35.7;
        let sig = blur(&stripe_signal(96, x_l, x_r), sigma);

        let mut det = Edge1DDetector::new();
        let cfg = Edge1DConfig {
            sigma,
            border: BorderMode::Clamp,
            pos_thresh: 0.01,
            neg_thresh: 0.01,
            refine: SubpixRefine::Centroid { radius: 2 },
            ..Edge1DConfig::default()
        };

        let peaks = det.detect(&sig, &cfg).expect("a valid config");
        let rise = nearest_peak_x(&peaks, EdgePolarity::Rising, x_l);
        let fall = nearest_peak_x(&peaks, EdgePolarity::Falling, x_r);
        assert!((rise - x_l).abs() <= 0.25, "rise {rise} vs {x_l}");
        assert!((fall - x_r).abs() <= 0.25, "fall {fall} vs {x_r}");
    }

    #[test]
    fn u8_and_u16_inputs_agree_with_f32() {
        // A uniform intensity scale does not move DoG extrema, so the three
        // typed entry points must report the same subpixel positions on the
        // same underlying stripe.
        let sigma = 1.2;
        let (x_l, x_r) = (20.3, 35.7);
        let sig_f = blur(&stripe_signal(96, x_l, x_r), sigma);
        let sig_u8: Vec<u8> = sig_f.iter().map(|&v| (v * 200.0).round() as u8).collect();
        let sig_u16: Vec<u16> = sig_f
            .iter()
            .map(|&v| (v * 50_000.0).round() as u16)
            .collect();

        let cfg = Edge1DConfig {
            sigma,
            border: BorderMode::Clamp,
            pos_thresh: 0.01,
            neg_thresh: 0.01,
            refine: SubpixRefine::Parabolic3,
            ..Edge1DConfig::default()
        };
        // Scale-invariant thresholds: keep them below the weakest response in
        // every scaling.
        let mut det = Edge1DDetector::new();
        let f_rise = nearest_peak_x(
            &det.detect(&sig_f, &cfg).expect("a valid config"),
            EdgePolarity::Rising,
            x_l,
        );
        let f_fall = nearest_peak_x(
            &det.detect(&sig_f, &cfg).expect("a valid config"),
            EdgePolarity::Falling,
            x_r,
        );

        let cfg_u = Edge1DConfig {
            pos_thresh: 1.0,
            neg_thresh: 1.0,
            ..cfg.clone()
        };
        let u8_rise = nearest_peak_x(
            &det.detect(&sig_u8, &cfg_u).expect("a valid config"),
            EdgePolarity::Rising,
            x_l,
        );
        let u8_fall = nearest_peak_x(
            &det.detect(&sig_u8, &cfg_u).expect("a valid config"),
            EdgePolarity::Falling,
            x_r,
        );
        let u16_rise = nearest_peak_x(
            &det.detect(&sig_u16, &cfg_u).expect("a valid config"),
            EdgePolarity::Rising,
            x_l,
        );
        let u16_fall = nearest_peak_x(
            &det.detect(&sig_u16, &cfg_u).expect("a valid config"),
            EdgePolarity::Falling,
            x_r,
        );

        // u8 quantization moves the parabola vertex slightly; u16 barely.
        assert!((u8_rise - f_rise).abs() <= 0.05, "{u8_rise} vs {f_rise}");
        assert!((u8_fall - f_fall).abs() <= 0.05, "{u8_fall} vs {f_fall}");
        assert!((u16_rise - f_rise).abs() <= 0.01);
        assert!((u16_fall - f_fall).abs() <= 0.01);
    }

    #[test]
    fn thresholds_reject_weak_peaks() {
        // Two stripes: full-contrast and 10%-contrast. A threshold between
        // their DoG responses must keep the strong pair and drop the weak one.
        let sigma = 1.2;
        let strong = stripe_signal(96, 20.0, 30.0);
        let weak: Vec<f32> = stripe_signal(96, 60.0, 70.0)
            .iter()
            .map(|v| v * 0.1)
            .collect();
        let combined: Vec<f32> = strong.iter().zip(&weak).map(|(a, b)| a + b).collect();
        let sig = blur(&combined, sigma);

        let mut det = Edge1DDetector::new();
        let permissive = Edge1DConfig {
            sigma,
            border: BorderMode::Clamp,
            pos_thresh: 0.0,
            neg_thresh: 0.0,
            refine: SubpixRefine::Parabolic3,
            ..Edge1DConfig::default()
        };
        let all = det.detect(&sig, &permissive).expect("a valid config");
        let strong_rise = all
            .iter()
            .filter(|p| p.polarity == EdgePolarity::Rising)
            .map(|p| p.strength)
            .fold(0.0f32, f32::max);
        let weak_rise = all
            .iter()
            .filter(|p| p.polarity == EdgePolarity::Rising && (p.x - 60.0).abs() < 3.0)
            .map(|p| p.strength)
            .fold(0.0f32, f32::max);
        assert!(
            weak_rise > 0.0,
            "weak edge must be found without thresholds"
        );
        assert!(weak_rise < strong_rise);

        let thr = 0.5 * (weak_rise + strong_rise);
        let strict = Edge1DConfig {
            pos_thresh: thr,
            neg_thresh: thr,
            ..permissive
        };
        let kept = det.detect(&sig, &strict).expect("a valid config");
        assert!(!kept.is_empty());
        for p in &kept {
            assert!(
                (p.x - 60.0).abs() > 3.0 && (p.x - 70.0).abs() > 3.0,
                "weak-stripe peak at {} survived the threshold",
                p.x
            );
        }
    }

    #[test]
    fn empty_and_short_signals_yield_no_peaks() {
        let mut det = Edge1DDetector::new();
        let cfg = Edge1DConfig::default();

        assert!(
            det.detect::<f32>(&[], &cfg)
                .expect("a valid config")
                .is_empty()
        );
        assert!(
            det.detect(&[1.0f32, 2.0], &cfg)
                .expect("a valid config")
                .is_empty()
        );
        assert!(
            det.detect::<u8>(&[], &cfg)
                .expect("a valid config")
                .is_empty()
        );
        assert!(
            det.detect(&[10u8, 200], &cfg)
                .expect("a valid config")
                .is_empty()
        );
        assert!(
            det.detect::<u16>(&[], &cfg)
                .expect("a valid config")
                .is_empty()
        );
    }

    #[test]
    fn detector_reuse_across_sigmas_is_consistent() {
        // One detector reused with a changed (and then unchanged) sigma must
        // give the same answers as a fresh detector at each sigma.
        let (x_l, x_r) = (20.3, 35.7);
        for &sigma in &[1.0f32, 2.0, 2.0] {
            let sig = blur(&stripe_signal(96, x_l, x_r), sigma);
            let cfg = Edge1DConfig {
                sigma,
                border: BorderMode::Clamp,
                pos_thresh: 0.005,
                neg_thresh: 0.005,
                refine: SubpixRefine::Parabolic3,
                ..Edge1DConfig::default()
            };

            let mut reused = Edge1DDetector::new();
            reused
                .detect(&[0.0; 16], &Edge1DConfig::default())
                .expect("a valid config");
            let a = nearest_peak_x(
                &reused.detect(&sig, &cfg).expect("a valid config"),
                EdgePolarity::Rising,
                x_l,
            );

            let mut fresh = Edge1DDetector::new();
            let b = nearest_peak_x(
                &fresh.detect(&sig, &cfg).expect("a valid config"),
                EdgePolarity::Rising,
                x_l,
            );
            assert_eq!(a, b, "sigma {sigma}");
        }
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn peak_bits(peaks: &[crate::EdgePeak]) -> Vec<(usize, u32, u32, EdgePolarity)> {
        peaks
            .iter()
            .map(|p| (p.idx, p.x.to_bits(), p.value.to_bits(), p.polarity))
            .collect()
    }

    /// The kernel caches compare σ exactly: over σ, σ + 1 ulp, σ, 2σ, σ a reused detector
    /// gives the response and peaks a fresh detector gives at each σ, bit for bit.
    #[test]
    fn reused_detector_matches_a_fresh_one_bit_for_bit() {
        let sigma = 1.2f32;
        let up = f32::from_bits(sigma.to_bits() + 1);
        let sig = blur(&stripe_signal(96, 20.3, 35.7), sigma);
        let central = Derivative1D::SmoothThenCentral {
            radius: NonZeroUsize::new(4).expect("nonzero"),
        };
        for derivative in [Derivative1D::DerivativeOfGaussian, central] {
            let cfg = |sigma| Edge1DConfig {
                sigma,
                derivative,
                pos_thresh: 0.005,
                neg_thresh: 0.005,
                ..Edge1DConfig::default()
            };
            let fresh = |s: f32| {
                let mut det = Edge1DDetector::new();
                let peaks = peak_bits(det.detect_ref(&sig, &cfg(s)).expect("a valid config"));
                (bits(det.response()), peaks)
            };
            // One ulp of σ moves the response, so reusing the σ kernel at σ + 1 ulp shows.
            assert_ne!(fresh(sigma).0, fresh(up).0, "{derivative:?}");

            let mut reused = Edge1DDetector::new();
            for s in [sigma, up, sigma, 2.0 * sigma, sigma] {
                let peaks = peak_bits(reused.detect_ref(&sig, &cfg(s)).expect("a valid config"));
                let got = (bits(reused.response()), peaks);
                assert_eq!(got, fresh(s), "{derivative:?} at σ = {s:e}");
            }
        }
    }

    /// A config that `validate` refuses is an error of every call, and the detector works on
    /// as if the call had not been made.
    #[test]
    fn every_call_refuses_a_bad_config() {
        let ok = Edge1DConfig::default();
        let bad = [
            Edge1DConfig {
                sigma: 0.0,
                ..ok.clone()
            },
            Edge1DConfig {
                sigma: -1.0,
                ..ok.clone()
            },
            Edge1DConfig {
                sigma: f32::NAN,
                ..ok.clone()
            },
            Edge1DConfig {
                sigma: f32::INFINITY,
                ..ok.clone()
            },
            Edge1DConfig {
                sigma: 1e-30,
                ..ok.clone()
            },
            Edge1DConfig {
                sigma: 1e6,
                ..ok.clone()
            },
            Edge1DConfig {
                derivative: Derivative1D::SmoothThenCentral {
                    radius: NonZeroUsize::MAX,
                },
                ..ok.clone()
            },
            Edge1DConfig {
                pos_thresh: f32::NAN,
                ..ok.clone()
            },
            Edge1DConfig {
                neg_thresh: f32::NAN,
                ..ok.clone()
            },
        ];
        let sig = blur(&stripe_signal(64, 20.3, 35.7), 1.0);
        let bytes: Vec<u8> = sig.iter().map(|&v| (100.0 * v) as u8).collect();
        let mut det = Edge1DDetector::new();
        for cfg in &bad {
            let refused = |e| matches!(e, crate::Error::InvalidConfig(_));
            // An empty signal too: the config is wrong whatever the signal.
            assert!(det.detect::<f32>(&[], cfg).is_err_and(refused), "{cfg:?}");
            assert!(det.detect(&bytes, cfg).is_err_and(refused), "{cfg:?}");
        }
        let peaks = peak_bits(det.detect_ref(&sig, &ok).expect("a valid config"));
        let response = bits(det.response());
        assert!(!peaks.is_empty());
        for cfg in &bad {
            assert!(det.detect_ref(&sig, cfg).is_err(), "{cfg:?}");
            assert!(det.smooth_ref(&sig, cfg).is_err(), "{cfg:?}");
            assert_eq!(bits(det.response()), response, "{cfg:?}");
        }
        let again = det.detect_ref(&sig, &ok).expect("a valid config");
        assert_eq!(peak_bits(again), peaks);
    }

    /// A new σ refills the kernel in place: at the same or a smaller radius its buffers
    /// are neither moved nor grown.
    #[test]
    fn a_new_sigma_reuses_the_kernel_buffers() {
        let mut det = Edge1DDetector::new();
        det.ensure_kernel(2.0);
        let buffers = |d: &Edge1DDetector| {
            let k = &d.kernel;
            (k.g().as_ptr(), k.dg().as_ptr(), k.capacities())
        };
        let before = buffers(&det);
        // Radii 6, 3, 6, 6: σ in samples of a strip 0.02 px longer, a smaller kernel,
        // and back.
        for s in [1.999_000_5f32, 1.0, 1.75, 2.0] {
            det.ensure_kernel(s);
            assert_eq!(det.kernel.sigma().to_bits(), s.to_bits());
            let fresh = DoGKernel1D::new(s);
            assert_eq!(bits(det.kernel.g()), bits(fresh.g()), "σ = {s}");
            assert_eq!(bits(det.kernel.dg()), bits(fresh.dg()), "σ = {s}");
            assert_eq!(buffers(&det), before, "σ = {s}");
        }
    }

    /// numpy's `np.gradient`: central inside, one-sided first-order at the ends.
    #[test]
    fn central_difference_matches_np_gradient_on_a_ramp() {
        let s: Vec<f64> = (0..6).map(|i| 2.0 * f64::from(i) + 1.0).collect();
        let mut out = vec![0.0f32; 6];
        central_difference_f64(&s, &mut out);
        assert_eq!(
            out,
            vec![2.0; 6],
            "a ramp of slope 2 everywhere, ends included"
        );

        let s = [0.0f64, 1.0, 4.0, 9.0];
        let mut out = vec![0.0f32; 4];
        central_difference_f64(&s, &mut out);
        assert_eq!(out, vec![1.0, 2.0, 4.0, 5.0], "np.gradient([0,1,4,9])");

        let mut one = vec![7.0f32];
        central_difference_f64(&[3.0], &mut one);
        assert_eq!(one, vec![0.0]);
    }

    /// Gaussian (radius 1, σ = 1, edge padding), then `np.gradient`, on a unit step:
    /// `g = [e^-½, 1, e^-½] / (1 + 2e^-½)`, so the smoothed step is
    /// `[0, 0, g0, 1 − g0, 1, 1]` and its gradient
    /// `[0, g0/2, (1 − g0)/2, (1 − g0)/2, g0/2, 0]` with `g0 = 0.274068…`.
    #[test]
    fn smooth_then_central_is_the_textbook_operator() {
        let mut det = Edge1DDetector::new();
        let cfg = Edge1DConfig {
            sigma: 1.0,
            derivative: Derivative1D::SmoothThenCentral {
                radius: NonZeroUsize::new(1).expect("nonzero"),
            },
            pos_thresh: 0.01,
            neg_thresh: 0.01,
            ..Edge1DConfig::default()
        };
        let peaks = det
            .detect(&[0.0f32, 0.0, 0.0, 1.0, 1.0, 1.0], &cfg)
            .expect("a valid config");
        let g0 = (-0.5f64).exp() / (1.0 + 2.0 * (-0.5f64).exp());
        let expected = [
            0.0,
            0.5 * g0,
            0.5 * (1.0 - g0),
            0.5 * (1.0 - g0),
            0.5 * g0,
            0.0,
        ];
        for (i, (&r, &e)) in det.response().iter().zip(&expected).enumerate() {
            assert!(
                (f64::from(r) - e).abs() < 1e-6,
                "response[{i}] = {r}, expected {e}"
            );
        }
        // The plateau [2, 3] peaks at its second sample; the parabola puts the edge
        // exactly between them.
        assert_eq!(peaks.len(), 1, "{peaks:?}");
        assert_eq!(peaks[0].idx, 3);
        assert!((peaks[0].x - 2.5).abs() < 1e-6, "x = {}", peaks[0].x);
    }

    /// On a broad, low-contrast step the derivative peak is nearly flat, so the parabola
    /// divides any rounding of the response by a tiny curvature. Smoothing and
    /// differencing in `f64` keeps the peak within 2e-6 samples of a `float64` reference;
    /// the same operator in `f32` is 8e-5 off.
    #[test]
    fn smooth_then_central_matches_a_float64_reference_on_a_broad_peak() {
        let sig: Vec<f32> = (0..41)
            .map(|i| 0.43 + 0.047 / (1.0 + (-(0.5 * f64::from(i) - 6.3) / 2.2).exp()))
            .map(|v| v as f32)
            .collect();
        let (sigma, r) = (1.0f64, 3usize);
        // The reference: numpy's edge padding, a normalised Gaussian, np.gradient.
        let k: Vec<f64> = (-3..=3)
            .map(|x| (-0.5 * (f64::from(x) / sigma).powi(2)).exp())
            .collect();
        let ksum: f64 = k.iter().sum();
        let n = sig.len();
        let at = |i: isize| f64::from(sig[i.clamp(0, n as isize - 1) as usize]);
        let smooth: Vec<f64> = (0..n as isize)
            .map(|i| {
                (0..=2 * r)
                    .map(|j| k[j] / ksum * at(i + j as isize - 3))
                    .sum()
            })
            .collect();
        let g: Vec<f64> = (0..n)
            .map(|i| match i {
                0 => smooth[1] - smooth[0],
                _ if i == n - 1 => smooth[n - 1] - smooth[n - 2],
                _ => 0.5 * (smooth[i + 1] - smooth[i - 1]),
            })
            .collect();
        let i = (1..n - 1)
            .max_by(|&a, &b| g[a].total_cmp(&g[b]))
            .expect("a peak");
        let want = i as f64 + 0.5 * (g[i - 1] - g[i + 1]) / (g[i - 1] - 2.0 * g[i] + g[i + 1]);

        let cfg = Edge1DConfig {
            sigma: 1.0,
            derivative: Derivative1D::SmoothThenCentral {
                radius: NonZeroUsize::new(r).expect("nonzero"),
            },
            pos_thresh: 1e-4,
            neg_thresh: 1e-4,
            ..Edge1DConfig::default()
        };
        let peaks = Edge1DDetector::new()
            .detect(&sig, &cfg)
            .expect("a valid config");
        assert_eq!(peaks.len(), 1, "{peaks:?}");
        let got = f64::from(peaks[0].x);
        assert!(
            (got - want).abs() < 1e-5,
            "peak at {got}, the float64 reference at {want}"
        );
    }

    /// `smooth_ref` is the signal `SmoothThenCentral` differentiates, and for the
    /// derivative of Gaussian it uses the same `ceil(3σ)` kernel.
    #[test]
    fn smooth_ref_is_the_detectors_own_smoothing() {
        let sig: Vec<f32> = (0..24).map(|i| if i < 11 { 0.2 } else { 0.9 }).collect();
        let central = Edge1DConfig {
            sigma: 1.0,
            derivative: Derivative1D::SmoothThenCentral {
                radius: NonZeroUsize::new(3).expect("nonzero"),
            },
            ..Edge1DConfig::default()
        };
        let mut det = Edge1DDetector::new();
        let smooth: Vec<f64> = det
            .smooth_ref(&sig, &central)
            .expect("a valid config")
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let mut diff = vec![0.0f32; sig.len()];
        central_difference_f64(&smooth, &mut diff);
        let _ = det.detect_ref(&sig, &central).expect("a valid config");
        let response = det.response().to_vec();
        // The detector differences the unrounded smoothing: within an `f32` ulp of it.
        for (i, (&r, &d)) in response.iter().zip(&diff).enumerate() {
            assert!(
                (r - d).abs() <= 1e-7,
                "response[{i}] = {r}, rounded smoothing gives {d}"
            );
        }
        // Smoothing does not disturb the response of the last detection.
        let _ = det
            .smooth_ref(&sig, &Edge1DConfig::default())
            .expect("a valid config");
        assert_eq!(det.response(), &response[..]);

        let k = DoGKernel1D::new(1.2);
        let mut want = vec![0.0f32; sig.len()];
        convolve_f32(&sig, k.g(), k.radius(), BorderMode::Clamp, &mut want);
        let u8_sig: Vec<u8> = sig.iter().map(|&v| (v * 10.0).round() as u8).collect();
        assert_eq!(
            det.smooth_ref(&sig, &Edge1DConfig::default())
                .expect("a valid config"),
            &want[..]
        );
        assert_eq!(
            det.smooth_ref(&u8_sig, &Edge1DConfig::default())
                .expect("a valid config")
                .len(),
            24
        );
    }

    /// At a strict local maximum (`b ≥ a`, `b > c`) the parabola vertex never leaves
    /// ±0.5, in value space or log space.
    #[test]
    fn subpixel_offsets_stay_within_half_a_sample() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32) / (1u64 << 24) as f32
        };
        for _ in 0..20_000 {
            let b = 0.05 + next();
            let a = b * next();
            let c = b * next() * 0.999_999;
            for d in [
                parabola_offset(a, b, c),
                parabola_offset(a.ln(), b.ln(), c.ln()),
            ] {
                assert!(d.abs() <= 0.5, "a={a} b={b} c={c} -> {d}");
            }
            assert!(parabola_offset(b, b, c) <= 0.0 && parabola_offset(b, b, c) >= -0.5);
        }
    }

    /// A sampled Gaussian peak is recovered exactly by the log-parabola, not by the
    /// plain parabola.
    #[test]
    fn gaussian3_recovers_a_sampled_gaussian_peak() {
        for &x0 in &[10.0f32, 10.13, 10.37, 9.71] {
            let resp: Vec<f32> = (0..21)
                .map(|i| (-((i as f32 - x0).powi(2)) / (2.0 * 1.3 * 1.3)).exp())
                .collect();
            let idx = x0.round() as usize;
            let g = refine_x(&resp, idx, 1.0, SubpixRefine::Gaussian3);
            let p = refine_x(&resp, idx, 1.0, SubpixRefine::Parabolic3);
            assert!((g - x0).abs() < 1e-4, "gaussian3 {g} vs {x0}");
            if (x0 - x0.round()).abs() > 0.1 {
                assert!(
                    (p - x0).abs() > 1e-3,
                    "parabolic3 is biased here: {p} vs {x0}"
                );
            }
            // A falling peak is the same fit on the negated response.
            let neg: Vec<f32> = resp.iter().map(|v| -v).collect();
            assert_eq!(refine_x(&neg, idx, -1.0, SubpixRefine::Gaussian3), g);
        }
    }

    /// With a non-positive neighbour the logarithm is undefined; Gaussian3 falls back to
    /// the plain parabola.
    #[test]
    fn gaussian3_falls_back_to_the_parabola() {
        let resp = [0.0f32, 2.0, 1.0];
        assert_eq!(
            refine_x(&resp, 1, 1.0, SubpixRefine::Gaussian3),
            refine_x(&resp, 1, 1.0, SubpixRefine::Parabolic3)
        );
    }

    /// The centroid counts the lobe of its own edge only, so the other side of a bar, or
    /// the next bar, inside the window does not pull it.
    #[test]
    fn the_centroid_ignores_neighbouring_edges() {
        let sigma = 1.2;
        let mut det = Edge1DDetector::new();
        for radius in [4, 6, 8, usize::MAX] {
            let cfg = Edge1DConfig {
                sigma,
                pos_thresh: 0.01,
                neg_thresh: 0.01,
                refine: SubpixRefine::Centroid { radius },
                ..Edge1DConfig::default()
            };
            // An 8 px bar near the origin and far from it, alone and with a second bar.
            for (len, x_l) in [(96, 20.3f32), (96, 20.5), (4096, 4000.25)] {
                let bar = |l: f32| blur(&stripe_signal(len, l, l + 8.0), 0.7);
                let one = bar(x_l);
                let two: Vec<f32> = one
                    .iter()
                    .zip(bar(x_l + 16.0))
                    .map(|(a, b)| a + b)
                    .collect();
                for sig in [one, two] {
                    let dark: Vec<f32> = sig.iter().map(|v| -v).collect();
                    for (sig, first, second) in [
                        (sig, EdgePolarity::Rising, EdgePolarity::Falling),
                        (dark, EdgePolarity::Falling, EdgePolarity::Rising),
                    ] {
                        let peaks = det.detect(&sig, &cfg).expect("a valid config");
                        let l = nearest_peak_x(&peaks, first, x_l);
                        let r = nearest_peak_x(&peaks, second, x_l + 8.0);
                        assert!(
                            (l - x_l).abs() < 0.05 && (r - x_l - 8.0).abs() < 0.05,
                            "radius {radius}, bar at {x_l}: edges at {l} and {r}"
                        );
                    }
                }
            }
        }
    }

    /// Moving the signal by whole samples moves the centroid by exactly as many.
    #[test]
    fn the_centroid_is_as_exact_far_from_the_origin() {
        let cfg = Edge1DConfig {
            pos_thresh: 0.01,
            refine: SubpixRefine::Centroid { radius: 6 },
            ..Edge1DConfig::default()
        };
        let mut det = Edge1DDetector::new();
        let mut rise = |shift: usize| {
            let x_l = 20.25 + shift as f32;
            let sig = blur(&stripe_signal(shift + 96, x_l, x_l + 30.0), 1.0);
            det.detect(&sig, &cfg).expect("a valid config")[0].x - shift as f32
        };
        let near = rise(0);
        for shift in [1000, 4000, 30_000] {
            // The spacing of `f32` at the shifted position.
            let ulp = (shift as f32) * f32::EPSILON;
            assert!((rise(shift) - near).abs() <= ulp, "shift {shift}");
        }
    }

    /// An infinite or huge sample never gives a peak whose position is not a number.
    #[test]
    fn a_non_finite_sample_gives_no_undefined_peak() {
        let mut det = Edge1DDetector::new();
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
            let mut sig = blur(&stripe_signal(96, 20.3, 35.7), 1.0);
            sig[60] = bad;
            for refine in [
                SubpixRefine::None,
                SubpixRefine::Parabolic3,
                SubpixRefine::Gaussian3,
                SubpixRefine::Centroid { radius: 6 },
            ] {
                let cfg = Edge1DConfig {
                    pos_thresh: 0.01,
                    neg_thresh: 0.01,
                    refine,
                    ..Edge1DConfig::default()
                };
                let peaks = det.detect(&sig, &cfg).expect("a valid config");
                for p in &peaks {
                    assert!(p.x.is_finite() && p.strength.is_finite(), "{bad}: {p:?}");
                }
                let rise = nearest_peak_x(&peaks, EdgePolarity::Rising, 20.3);
                assert!((rise - 20.3).abs() < 0.35, "{bad} {refine:?}: {rise}");
            }
        }
    }

    /// The refinement does not depend on the unit of the signal, down to 1e-15.
    #[test]
    fn faint_edges_are_refined_like_strong_ones() {
        let mut det = Edge1DDetector::new();
        let mut run = |gain: f32| {
            let sig: Vec<f32> = stripe_signal(96, 20.3, 35.7)
                .iter()
                .map(|v| v * gain)
                .collect();
            let cfg = Edge1DConfig::default();
            let peaks = det.detect(&sig, &cfg).expect("a valid config");
            peaks.iter().map(|p| p.x).collect::<Vec<f32>>()
        };
        let want = run(1.0);
        assert_eq!(want.len(), 2);
        for exp in [-20, -50, -80] {
            assert_eq!(run(2.0_f32.powi(exp)), want, "in units of 2^{exp}");
        }
    }

    #[test]
    fn validate_accepts_exactly_the_kernels_that_can_be_built() {
        let with = |sigma, derivative| Edge1DConfig {
            sigma,
            derivative,
            ..Edge1DConfig::default()
        };
        let dog = Derivative1D::DerivativeOfGaussian;
        let central = |r| Derivative1D::SmoothThenCentral {
            radius: NonZeroUsize::new(r).expect("nonzero"),
        };
        for cfg in [
            Edge1DConfig::default(),
            with(1e-3, dog),
            with(20_000.0, dog),
            with(1.0, central(1 << 16)),
            with(1e6, central(3)),
        ] {
            assert_eq!(cfg.validate(), Ok(()), "{cfg:?}");
            let sig = stripe_signal(96, 20.3, 35.7);
            let mut det = Edge1DDetector::new();
            let _ = det.detect(&sig, &cfg).expect("a valid config");
            assert!(det.response().iter().all(|r| r.is_finite()), "{cfg:?}");
        }
        for cfg in [
            with(0.0, dog),
            with(-1.0, dog),
            with(1e-30, dog),
            with(f32::NAN, dog),
            with(f32::INFINITY, dog),
            with(1e5, dog),
            with(0.0, central(3)),
            with(1.0, central((1 << 16) + 1)),
        ] {
            assert!(
                matches!(cfg.validate(), Err(crate::raster::Error::InvalidConfig(_))),
                "{cfg:?}"
            );
        }
    }
}
