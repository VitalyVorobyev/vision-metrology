//! Line Segment Detector (LSD).
//!
//! Implements
//! > von Gioi et al., "LSD: A Fast Line Segment Detector with a False Detection
//! > Control", IEEE TPAMI, 2010,
//!
//! with Scharr gradients in place of the 2×2 difference, so that positions stay on pixel
//! centres, and with a gradient floor relative to the image's intensity range.
//!
//! # Algorithm summary
//! 1. Compute the directed level-line field and drop gradients too weak to have a
//!    direction (`field`).
//! 2. Visit pixels by decreasing gradient magnitude. From each free one, grow a region of
//!    pixels whose level lines agree within a tolerance (`region`).
//! 3. Fit a rectangle weighted by magnitude, and refine a region that does not fill it.
//! 4. Count the aligned pixels among *all* pixels of the rectangle and accept it when
//!    noise would give fewer than `10^log_eps` such rectangles per image (`rect`, `nfa`).
//!
//! # Coordinate convention
//! Pixel centers are at integer coordinates. Endpoints are reported in this
//! frame, on the region's axis, level with its outermost pixel centers.
//!
//! # Border mode
//! Gradient computation uses `Clamp` border replication (consistent with the
//! rest of the crate).

use core::f64::consts::{FRAC_PI_2, PI};

use vm_primitives::pyr::level_to_base;
use vm_primitives::{AsImageView, Error, Pixel, Point2f, PreSmooth, Pyramid, PyramidConfig, Vec2f};

use super::field::LevelField;
use super::rect::{Rect, Validator};
use super::region::RegionGrower;

// ---------------------------------------------------------------------------
// Public output type
// ---------------------------------------------------------------------------

/// A detected line segment with subpixel endpoints.
///
/// Endpoints `p1`, `p2` are in image pixel coordinates (centers at integers).
/// `width` is the estimated support-region width in pixels (perpendicular
/// extent of the gradient-coherent region).
/// `nfa` is `log10(NFA)`: negative = statistically significant, positive = noise.
/// `angle` is the segment orientation in `(-π/2, π/2]` radians.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct LineSegment2f {
    /// First endpoint.
    pub p1: Point2f,
    /// Second endpoint (order: p1 is the pixel with smaller projection on the
    /// fitted line direction).
    pub p2: Point2f,
    /// Unit normal to the segment (perpendicular to `p2 - p1`).
    pub normal: Vec2f,
    /// Support-region width in pixels (perpendicular bounding-box extent).
    pub width: f32,
    /// `log10(NFA)`. Negative values indicate a statistically significant line.
    pub nfa: f32,
    /// Euclidean length from `p1` to `p2` in pixels.
    pub length: f32,
    /// Segment orientation in radians, in `(-π/2, π/2]`.
    pub angle: f32,
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// Configuration for [`LsdDetector`].
///
/// All fields have documented defaults; use `LsdConfig::default()` as the
/// starting point and override individual fields.
#[derive(Debug, Clone, PartialEq)]
pub struct LsdConfig {
    /// Pyramid levels to descend before detecting. `0` runs at full resolution.
    ///
    /// Each level halves both dimensions. Detecting on a coarser level is
    /// cheaper and suppresses high-frequency noise; endpoints are always
    /// reported in full-resolution coordinates via
    /// [`pyr::level_to_base`](vm_primitives::pyr::level_to_base).
    ///
    /// Default `1`: the reference implementation also detects on a reduced image.
    /// At full resolution, noise or texture that touches a long edge breaks it into
    /// pieces. Use `0` for fine detail on a clean image.
    pub downscale_levels: u32,

    /// Anti-alias pre-filter applied before each decimation step.
    ///
    /// Only meaningful when `downscale_levels > 0`. A plain box mean has no
    /// stop-band, so unfiltered decimation can turn fine texture into spurious
    /// coherent gradients. Default [`PreSmooth::Binomial121`].
    pub pre_smooth: PreSmooth,

    /// Gradient-angle tolerance, in radians.
    ///
    /// Neighbours are added to a growing region when their level line differs from
    /// the region's mean direction by at most this. It also sets the weakest usable
    /// gradient, `q / sin(angle_tolerance)` with `q` at 2/255 of the image's intensity range.
    /// A value above π/2 is an error, so that one in degrees is not taken for radians. Others
    /// are clamped to the range from 0.1° to 89°. Default: π/8, 22.5°.
    pub angle_tolerance: f32,

    /// NFA acceptance threshold in log₁₀ domain.
    ///
    /// A segment is accepted when `log10(NFA) < log_eps`. Default `0.0` means
    /// at most one false alarm expected per image on average.
    pub log_eps: f32,

    /// Minimum density: the share of its rectangle that a region must fill.
    ///
    /// A region below it, such as one that follows a curve, is refined into a straighter,
    /// shorter one before the NFA test. Default: `0.7`.
    pub density_th: f32,

    /// Number of gradient-magnitude bins for pseudo-sorting pixels.
    ///
    /// Higher values give finer pseudo-ordering at the cost of slightly more
    /// memory for the bucket arrays. At least 1. Default: `1024`.
    pub n_bins: usize,

    /// Minimum accepted segment length in pixels (in input-image coordinates).
    ///
    /// Segments shorter than this are discarded. Default: `3.0`.
    pub min_length: f32,
}

impl Default for LsdConfig {
    fn default() -> Self {
        Self {
            downscale_levels: 1,
            pre_smooth: PreSmooth::Binomial121,
            angle_tolerance: core::f32::consts::FRAC_PI_8,
            log_eps: 0.0,
            density_th: 0.7,
            n_bins: 1024,
            min_length: 3.0,
        }
    }
}

// ---------------------------------------------------------------------------
// Detector
// ---------------------------------------------------------------------------

/// Reusable scratch buffers for LSD.
///
/// Create once with [`LsdDetector::new`] and call [`LsdDetector::detect`] on each frame.
#[derive(Debug, Default)]
pub struct LsdDetector {
    /// Source pyramid; only levels `0..=downscale_levels` are built.
    pyr: Pyramid,
    field: LevelField,
    grower: RegionGrower,
    /// Seeds by decreasing magnitude bin, and in raster order within a bin.
    seeds: Vec<u32>,
    /// Start of each magnitude bin in `seeds`.
    bin_starts: Vec<u32>,
}

/// `angle_tolerance` is kept inside this range, 0.1° to 89°: a tolerance of 90° or more would align
/// every pixel with every line.
const ANGLE_RANGE: (f64, f64) = (0.1 * PI / 180.0, 89.0 * PI / 180.0);

/// The largest `angle_tolerance` that is no error: π/2, and the rounding of a conversion of 90°.
const MAX_ANGLE: f32 = core::f32::consts::FRAC_PI_2 + 1e-6;

/// The rectangle variants tried per position and width; see `Validator::improve`.
const VARIANTS: f64 = 11.0;

impl LsdDetector {
    /// Create a new detector with empty scratch buffers.
    pub fn new() -> Self {
        Self::default()
    }

    /// Detect line segments in a grayscale image of any [`Pixel`] type.
    ///
    /// Endpoints are returned in **input-image** coordinates regardless of
    /// `cfg.downscale_levels`.
    ///
    /// Regions grow from the strongest gradients, in raster order among similar ones, so a
    /// turned or mirrored image may be cut into other segments.
    ///
    /// Pixels next to a NaN or infinite one belong to no segment.
    ///
    /// The result is empty when no segment is found, and when the image is too small to be
    /// reduced [`LsdConfig::downscale_levels`] times.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] when a number in `cfg` is NaN, `angle_tolerance` is above π/2 or
    /// not finite, or `n_bins` is 0.
    pub fn detect<P: Pixel>(
        &mut self,
        img: impl AsImageView<Pixel = P>,
        cfg: &LsdConfig,
    ) -> Result<Vec<LineSegment2f>, Error> {
        let img = img.as_view();
        if [cfg.log_eps, cfg.density_th, cfg.min_length]
            .iter()
            .any(|v| v.is_nan())
        {
            return Err(Error::InvalidConfig("an LSD setting is NaN"));
        }
        if !(cfg.angle_tolerance.is_finite() && cfg.angle_tolerance <= MAX_ANGLE) {
            return Err(Error::InvalidConfig(
                "LSD angle_tolerance must be finite and at most pi/2 radians, not in degrees",
            ));
        }
        if cfg.n_bins == 0 {
            return Err(Error::InvalidConfig("LSD n_bins must be at least 1"));
        }
        if img.width() == 0 || img.height() == 0 {
            return Ok(Vec::new());
        }

        let level = cfg.downscale_levels as usize;
        self.pyr.build_with(
            img,
            level + 1,
            &PyramidConfig {
                pre_smooth: cfg.pre_smooth,
            },
        );

        // The pyramid stops early on small images; detecting on a level that
        // does not exist would silently change the reported scale.
        let Some(src) = self.pyr.level(level) else {
            return Ok(Vec::new());
        };
        let (w, h) = (src.width(), src.height());
        // As a share of π, so that π/8 in `f32` is an eighth to the last bit.
        let share = f64::from(cfg.angle_tolerance / core::f32::consts::PI);
        let tolerance = (share * PI).clamp(ANGLE_RANGE.0, ANGLE_RANGE.1);
        let max_mag = self.field.compute(src.data(), w, h, tolerance as f32);
        self.sort_seeds(max_mag, cfg.n_bins);
        self.grower.reset(w * h);
        Ok(self.run(cfg, tolerance))
    }

    /// Counting sort of the pixels with a direction into `n_bins` magnitude bins,
    /// strongest first.
    fn sort_seeds(&mut self, max_mag: f32, n_bins: usize) {
        let scale = (n_bins - 1) as f32 / max_mag.max(f32::MIN_POSITIVE);
        let bin = |m: f32| n_bins - 1 - ((m * scale).round() as usize).min(n_bins - 1);
        let mag = &self.field.mag;

        self.bin_starts.clear();
        self.bin_starts.resize(n_bins + 1, 0);
        for &m in mag.iter().filter(|&&m| m > 0.0) {
            self.bin_starts[bin(m) + 1] += 1;
        }
        for b in 1..=n_bins {
            self.bin_starts[b] += self.bin_starts[b - 1];
        }
        self.seeds.clear();
        self.seeds.resize(self.bin_starts[n_bins] as usize, 0);
        for (i, &m) in mag.iter().enumerate().filter(|&(_, &m)| m > 0.0) {
            let slot = &mut self.bin_starts[bin(m)];
            self.seeds[*slot as usize] = i as u32;
            *slot += 1;
        }
    }

    fn run(&mut self, cfg: &LsdConfig, tolerance: f64) -> Vec<LineSegment2f> {
        let (w, h) = (self.field.w as f64, self.field.h as f64);
        // Endpoints anywhere and widths up to the image size: (w·h)^(5/2) rectangles.
        let validator = Validator {
            log10_tests: 2.5 * (w * h).log10() + VARIANTS.log10(),
            log_eps: f64::from(cfg.log_eps),
        };
        let p = tolerance / PI;
        // A smaller region cannot pass the test even when every pixel is aligned.
        let min_size =
            (((validator.log_eps - validator.log10_tests) / p.log10()).ceil()).max(2.0) as usize;
        let step = f64::from(1u32 << cfg.downscale_levels);
        let min_length = f64::from(cfg.min_length) / step;

        let mut segments = Vec::new();
        for &seed in &self.seeds {
            if self.grower.is_used(seed) {
                continue;
            }
            self.grower.grow(&self.field, seed, tolerance.cos());
            if self.grower.region.len() < min_size {
                continue;
            }
            let Some(mut rect) =
                self.grower
                    .dense_rect(&self.field, f64::from(cfg.density_th), min_size)
            else {
                continue;
            };
            if rect.length() < min_length {
                continue;
            }
            let nfa = validator.improve(&mut rect, &self.field, p);
            if nfa < validator.log_eps {
                segments.push(segment(&rect, nfa, cfg.downscale_levels));
            }
        }
        segments
    }
}

/// Report a rectangle found at pyramid `level` in input-image coordinates.
fn segment(rect: &Rect, nfa: f64, level: u32) -> LineSegment2f {
    // The rectangle's axis is directed; the reported angle lies in (-π/2, π/2].
    let theta = f64::atan2(rect.axis[1], rect.axis[0]);
    let flip = theta <= -FRAC_PI_2 || theta > FRAC_PI_2;
    let [mut p1, mut p2] = rect.along.map(|t| {
        let [x, y] = rect.point(t);
        Point2f::new(
            level_to_base(x as f32, level),
            level_to_base(y as f32, level),
        )
    });
    let mut axis = Vec2f::new(rect.axis[0] as f32, rect.axis[1] as f32);
    let mut angle = theta;
    if flip {
        core::mem::swap(&mut p1, &mut p2);
        axis = -axis;
        angle += if theta > 0.0 { -PI } else { PI };
    }
    let step = f64::from(1u32 << level);
    LineSegment2f {
        p1,
        p2,
        normal: Vec2f::new(-axis.y, axis.x),
        width: (rect.width() * step) as f32,
        nfa: nfa as f32,
        length: (rect.length() * step) as f32,
        angle: angle as f32,
    }
}
