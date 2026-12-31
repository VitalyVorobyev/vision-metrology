//! What a ribbon tracker looks for, how far each stage searches, and how hard it works.

use std::f32::consts::PI;
use std::num::NonZeroUsize;

use vm_primitives::{Error, ImageView, Pixel};

use super::cap_config::{RibbonCapConfig, validate_cap};
use super::coupling::{RibbonPairing, validate_pairing};
use crate::contrast::{Contrast, ImageScale};
use crate::fit::RobustLoss;
use crate::measure::caliper::check_strip;
pub(super) use crate::measure::stations::{non_negative, positive};
use crate::measure::strip::StripSpec;
use crate::measure::{
    Derivative, EdgeSelect, Locate, MeasureConfig, PolaritySelect, ProfileConfig,
};

/// Which way a ribbon differs from its background.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RibbonPolarity {
    /// Brighter than the background: along each scan (towards +n), a rising edge, then a
    /// falling one.
    #[default]
    Light,
    /// Darker than the background: a falling edge, then a rising one.
    Dark,
}

/// The caliper one stage of a [`RibbonTracker`](super::RibbonTracker) measures with.
///
/// The subset of [`MeasureConfig`] a ribbon stage can usefully set. Every strip keeps all
/// edges of both polarities (`select` [`EdgeSelect::All`], `polarity`
/// [`PolaritySelect::Any`]), because the tracker chooses the pair itself.
///
/// `Default` is the tracking stage's caliper: a wide, permissive search.
/// [`RibbonConfig::default`] measures with a stricter one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RibbonCaliper {
    /// The largest distance, in pixels, between a pair's midpoint and its station along
    /// the normal. It is the search range of the stage, and with
    /// [`RibbonConfig::max_width`] it sets the strip's length.
    pub max_offset: f32,
    /// Half-width of each strip along the curve, in pixels: how much of the ribbon each
    /// profile averages. Keep it small on a tight bend, where a straight strip averages
    /// across the curve.
    pub half_width: f32,
    /// Minimum `|derivative response|` for an edge, in pixel values per profile
    /// sample.
    pub threshold: Contrast,
    /// How each edge is located on the profile. [`Locate::MidpointCrossing`] finds one
    /// edge per profile and is rejected.
    pub locate: Locate,
    /// Maximum angle between the strip and the image gradient at an edge, in radians in
    /// `(0, π]`. `π` disables the check.
    pub max_obliquity: f32,
    /// How each profile is sampled and smoothed.
    pub profile: ProfileConfig,
}

impl Default for RibbonCaliper {
    fn default() -> Self {
        let m = MeasureConfig::default();
        Self {
            max_offset: 15.0,
            half_width: 2.0,
            threshold: m.threshold,
            locate: m.locate,
            max_obliquity: PI,
            profile: m.profile,
        }
    }
}

impl RibbonCaliper {
    /// The caliper config each strip of this stage measures with: every edge
    /// ([`EdgeSelect::All`]) of either polarity ([`PolaritySelect::Any`]).
    pub fn to_measure_config(&self) -> MeasureConfig {
        MeasureConfig {
            threshold: self.threshold,
            polarity: PolaritySelect::Any,
            select: EdgeSelect::All,
            locate: self.locate,
            max_obliquity: self.max_obliquity,
            profile: self.profile,
        }
    }
}

/// How hard the tracking loop works, and how stiff the curve's corrections are.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RibbonTuning {
    /// The most tracking passes: measure, solve, move, resample.
    pub passes: NonZeroUsize,
    /// The loop stops, [`RibbonStop::Converged`](super::RibbonStop::Converged), once a pass's
    /// solved correction is below this at every station, in pixels, and was applied in
    /// full.
    pub tol: f32,
    /// Trust in the prior, `λ0`: a penalty on the size of each correction, relative to a
    /// station's data weight of 1. Dimensionless; `0.0` lets data move the curve freely.
    pub damping: f32,
    /// Tension length `ℓ1`, in pixels: the penalty on a correction's slope along the curve.
    pub tension_px: f32,
    /// Bending length `ℓ2`, in pixels: the penalty on a correction's curvature. A
    /// correction whose wavelength is shorter than about `2π·ℓ2` is suppressed in one
    /// pass; a longer one passes. Every finite length is solved as accurately: the longest
    /// give, without damping and tension, the straight line nearest to the offsets. With
    /// damping, tension and bending all 0, a gap is bridged by a straight line between the
    /// corrections at its two sides.
    pub bending_px: f32,
    /// How each station's observation is weighted against the curve, with its constant in
    /// pixels. A robust loss keeps a wrong pair from pulling the curve.
    pub loss: RobustLoss,
    /// The most reweighted solves per pass, after the first, least-squares one. Tukey
    /// anneals over them from the largest residual down to its constant.
    pub irls_iters: NonZeroUsize,
    /// Half-length, in pixels of arc length, of the chord each tangent is taken over; it
    /// shrinks near the ends so the chord stays centred. Longer chords smooth a coarse
    /// prior's corners; on a curve whose curvature changes, they tilt the normal.
    pub tangent_window_px: f32,
    /// The fraction of stations, in `[0, 1]`, that must find the ribbon for a pass to move
    /// the curve.
    pub min_support: f32,
}

impl Default for RibbonTuning {
    fn default() -> Self {
        Self {
            passes: NonZeroUsize::new(3).expect("non-zero"),
            tol: 0.05,
            damping: 0.0,
            tension_px: 2.0,
            bending_px: 4.0,
            loss: RobustLoss::Huber { k: 1.0 },
            irls_iters: NonZeroUsize::new(5).expect("non-zero"),
            tangent_window_px: 10.0,
            min_support: 0.2,
        }
    }
}

/// What a [`RibbonTracker`](super::RibbonTracker) tracks and measures.
///
/// Widths, offsets, spacing and clearance are in pixels. The defaults describe a wide
/// light ribbon, 30 to 80 px across, whose prior is within 15 px.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RibbonConfig {
    /// Whether the ribbon is lighter or darker than its background.
    pub polarity: RibbonPolarity,
    /// The narrowest pair, in pixels, inclusive; positive.
    pub min_width: f32,
    /// The widest pair, in pixels, inclusive.
    pub max_width: f32,
    /// Arc length between stations, in pixels. The station count is fixed per call:
    /// `round(L / spacing) + 1`, at least 2, for a prior of length `L`.
    pub spacing: f32,
    /// When set, a pair is rejected if any other edge lies within this many pixels
    /// outside either of its edges. Edges between the pair (a highlight) are allowed.
    /// With [`RibbonPairing::Coupled`] it is a cost instead of a gate.
    pub clearance: Option<f32>,
    /// When set, a pair is rejected as ambiguous unless its margin over the best other
    /// pair, `1 − s₂/s₁` in scores, reaches this value, in `(0, 1)`.
    pub min_margin: Option<f32>,
    /// The tracking stage: evidence for where the ribbon is.
    pub track: RibbonCaliper,
    /// The final stage: the reported positions and widths.
    pub measure: RibbonCaliper,
    /// The loop's effort and the correction's stiffness.
    pub tuning: RibbonTuning,
    /// How each stage chooses the ribbon's walls at its stations.
    pub pairing: RibbonPairing,
    /// When set, each end of the ribbon is measured after the final stage, as a rim from
    /// the last station whose walls are the ribbon's own
    /// ([`TrackedRibbon::ends`](super::TrackedRibbon::ends)). The tracker moves its stations
    /// only across the curve, so where the ribbon starts and ends is otherwise unmeasured,
    /// and a station past the end can pair noise. Off by default.
    pub ends: Option<RibbonCapConfig>,
}

impl Default for RibbonConfig {
    fn default() -> Self {
        let track = RibbonCaliper::default();
        Self {
            polarity: RibbonPolarity::Light,
            min_width: 30.0,
            max_width: 80.0,
            spacing: 4.0,
            clearance: None,
            min_margin: None,
            track,
            measure: RibbonCaliper {
                max_offset: 3.0,
                half_width: 1.0,
                max_obliquity: 30f32.to_radians(),
                profile: ProfileConfig {
                    step: 0.5,
                    ..track.profile
                },
                ..track
            },
            tuning: RibbonTuning::default(),
            pairing: RibbonPairing::PerStation,
            ends: None,
        }
    }
}

impl RibbonConfig {
    /// The config with its thresholds as numbers for `img`, where `mask` is not 0.
    pub(super) fn resolved<P: Pixel>(
        &self,
        img: &ImageView<'_, P>,
        mask: Option<ImageView<'_, u8>>,
    ) -> Self {
        let (mut cfg, mut scale) = (*self, ImageScale::default());
        for c in [&mut cfg.track.threshold, &mut cfg.measure.threshold] {
            *c = Contrast::Raw(scale.slope(*c, img, mask));
        }
        if let RibbonPairing::Coupled(c) = &mut cfg.pairing {
            c.absent_level = Contrast::Raw(scale.slope(c.absent_level, img, mask));
            c.saturation = scale.saturation(c.saturation, img, mask);
        }
        if let Some(c) = &mut cfg.ends {
            c.saturation = scale.saturation(c.saturation, img, mask);
        }
        cfg
    }
}

/// The strips a stage measures with: long enough to hold a pair at the stage's offset
/// reach, its clearance and the smoothing kernel,
/// `max_offset + max_width/2 + clearance + 3σ + step` each side, rounded up so that the
/// length is a whole number of steps; about one line per pixel across.
pub(super) fn strip_spec(c: &RibbonCaliper, cfg: &RibbonConfig) -> StripSpec {
    let step = f64::from(c.profile.step);
    let reach = f64::from(c.max_offset)
        + 0.5 * f64::from(cfg.max_width)
        + f64::from(cfg.clearance.unwrap_or(0.0))
        + 3.0 * f64::from(c.profile.sigma)
        + step;
    StripSpec::new(reach, step, c.half_width)
}

/// Check every setting of `cfg`.
pub(super) fn validate(cfg: &RibbonConfig) -> Result<(), Error> {
    positive(
        cfg.min_width,
        "ribbon min_width must be finite and positive",
    )?;
    positive(
        cfg.max_width,
        "ribbon max_width must be finite and positive",
    )?;
    if cfg.min_width > cfg.max_width {
        return Err(Error::InvalidConfig("ribbon min_width exceeds max_width"));
    }
    positive(cfg.spacing, "ribbon spacing must be finite and positive")?;
    if let Some(c) = cfg.clearance {
        positive(c, "ribbon clearance must be finite and positive")?;
    }
    if let Some(m) = cfg.min_margin
        && !(m > 0.0 && m < 1.0)
    {
        return Err(Error::InvalidConfig("ribbon min_margin must be in (0, 1)"));
    }
    for c in [&cfg.track, &cfg.measure] {
        validate_caliper(c, cfg.min_width)?;
        if strip_spec(c, cfg).is_too_dense() {
            return Err(Error::InvalidConfig(
                "ribbon strips would average more than 2^22 samples: lower max_offset, \
                 max_width, clearance or half_width, or raise the step",
            ));
        }
        check_strip(strip_spec(c, cfg).sample(), &c.to_measure_config())?;
    }
    validate_tuning(&cfg.tuning)?;
    if let Some(c) = &cfg.ends {
        validate_cap(c)?;
    }
    validate_pairing(cfg)
}

fn validate_caliper(c: &RibbonCaliper, min_width: f32) -> Result<(), Error> {
    positive(
        c.max_offset,
        "ribbon max_offset must be finite and positive",
    )?;
    non_negative(
        c.half_width,
        "ribbon half_width must be finite and non-negative",
    )?;
    non_negative(
        c.threshold.checked_value()?,
        "ribbon threshold must be finite and non-negative",
    )?;
    if !(c.max_obliquity > 0.0 && c.max_obliquity <= PI) {
        return Err(Error::InvalidConfig(
            "ribbon max_obliquity must be in (0, pi] radians",
        ));
    }
    positive(
        c.profile.sigma,
        "ribbon profile sigma must be finite and positive",
    )?;
    positive(
        c.profile.step,
        "ribbon profile step must be finite and positive",
    )?;
    if let Derivative::SmoothThenCentral { radius_px } = c.profile.derivative {
        positive(
            radius_px,
            "ribbon smoothing radius must be finite and positive",
        )?;
    }
    match c.locate {
        Locate::GradientPeak { .. } => Ok(()),
        Locate::MidpointCrossing { .. } => Err(Error::InvalidConfig(
            "ribbon calipers need every edge; MidpointCrossing finds one per profile",
        )),
        Locate::HalfContrast {
            flank_near_px,
            flank_far_px,
            tol_px,
            min_contrast,
            ..
        } => {
            non_negative(flank_near_px, "ribbon half-contrast flanks must be finite")?;
            positive(flank_far_px, "ribbon half-contrast flanks must be finite")?;
            positive(tol_px, "ribbon half-contrast tolerance must be positive")?;
            non_negative(
                min_contrast,
                "ribbon half-contrast min_contrast must be finite",
            )?;
            if flank_near_px > flank_far_px {
                return Err(Error::InvalidConfig(
                    "ribbon half-contrast flank_near_px exceeds flank_far_px",
                ));
            }
            // Each edge's inner flank must stay on the ribbon, short of the opposite edge.
            if flank_far_px >= min_width {
                return Err(Error::InvalidConfig(
                    "ribbon half-contrast flanks reach the opposite edge (flank_far_px >= min_width)",
                ));
            }
            Ok(())
        }
    }
}

fn validate_tuning(t: &RibbonTuning) -> Result<(), Error> {
    positive(t.tol, "ribbon tol must be finite and positive")?;
    non_negative(t.damping, "ribbon damping must be finite and non-negative")?;
    non_negative(
        t.tension_px,
        "ribbon tension_px must be finite and non-negative",
    )?;
    non_negative(
        t.bending_px,
        "ribbon bending_px must be finite and non-negative",
    )?;
    positive(
        t.tangent_window_px,
        "ribbon tangent_window_px must be finite and positive",
    )?;
    if !(t.min_support >= 0.0 && t.min_support <= 1.0) {
        return Err(Error::InvalidConfig("ribbon min_support must be in [0, 1]"));
    }
    match t.loss {
        RobustLoss::None => Ok(()),
        RobustLoss::Huber { k: v } | RobustLoss::Tukey { c: v } => {
            positive(v, "ribbon loss constant must be finite and positive")
        }
    }
}
