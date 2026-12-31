//! What an edge tracker looks for, how far it searches, and how it chooses.

use std::f32::consts::PI;
use std::num::NonZeroUsize;

use vm_primitives::{Error, ImageView, Pixel};

use crate::contrast::{Contrast, ImageScale};
use crate::fit::RobustLoss;
use crate::measure::caliper::check_strip;
use crate::measure::stations::{non_negative, positive};
use crate::measure::strip::StripSpec;
use crate::measure::{
    Derivative, EdgeSelect, Locate, MeasureConfig, PolaritySelect, ProfileConfig,
};

/// The caliper every station of an [`EdgeTracker`](super::EdgeTracker) measures with.
///
/// The subset of [`MeasureConfig`] an edge tracker can usefully set. Every strip keeps all
/// its gradient-peak edges of the tracker's polarity, because the tracker chooses among
/// them itself.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EdgeCaliper {
    /// Half-width of each strip along the curve, in pixels: how much of the edge each
    /// profile averages. Keep it small on a tight bend, where a straight strip averages
    /// across the curve.
    pub half_width: f32,
    /// Minimum `|derivative response|` for an edge, in pixel values per pixel of
    /// scan, whatever the profile's step: as [`EdgeTrackConfig::saturation`] and
    /// [`EdgeCoupling::absent_level`] are.
    pub threshold: Contrast,
    /// Maximum angle between the strip and the image gradient at an edge, in radians in
    /// `(0, π]`. `π` disables the check.
    pub max_obliquity: f32,
    /// How each profile is sampled and smoothed. The default differentiates with
    /// [`Derivative::Continuous`], which samples the image's Gaussian derivative at each
    /// profile point and does not lock to the pixel grid.
    pub profile: ProfileConfig,
}

impl Default for EdgeCaliper {
    fn default() -> Self {
        let m = MeasureConfig::default();
        Self {
            half_width: 1.0,
            threshold: m.threshold,
            max_obliquity: PI,
            profile: ProfileConfig {
                derivative: Derivative::Continuous,
                ..m.profile
            },
        }
    }
}

impl EdgeCaliper {
    /// The caliper config each strip measures with: every gradient-peak edge
    /// ([`EdgeSelect::All`]) of `polarity`. The caliper's own threshold is per profile
    /// sample, so it is this one times the step.
    pub fn to_measure_config(&self, polarity: PolaritySelect) -> MeasureConfig {
        MeasureConfig {
            threshold: self.threshold.scaled(self.profile.step),
            polarity,
            select: EdgeSelect::All,
            locate: Locate::default(),
            max_obliquity: self.max_obliquity,
            profile: self.profile,
        }
    }
}

/// Where along the normal the edge is expected, and how much that counts.
///
/// A candidate at offset `o` loses `weight · (1 − exp(−z²/2))` of evidence, with
/// `z = (o − offset) / width`: nothing at the expected offset, `weight` far from it.
///
/// It is what separates the edge from a parallel one of the same polarity: the nearer to
/// the expectation wins unless the other is stronger by the difference in loss. It also
/// narrows the search. Absence loses nothing, so with [`EdgeSelection::Coupled`] an edge
/// whose evidence less its loss falls below the absent level's is called absent: with
/// the defaults, an edge at the saturation response beyond about 5 px from the
/// expectation, and a strong one beyond about 9 px. For a prior that may be further off
/// than that, widen `width`, lower `weight`, or track twice.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EdgeExpectation {
    /// The expected offset from the prior along `+n`, in pixels. `0.0` expects the edge
    /// on the prior.
    pub offset: f32,
    /// The scoring width, in pixels: the offset error at which the loss reaches about
    /// 40% of `weight`.
    pub width: f32,
    /// The most evidence a candidate loses for being away from the expected offset, on
    /// the evidence scale of [`EdgeTrackConfig::saturation`], where an edge's evidence
    /// lies in `[0, 1)`.
    pub weight: f32,
}

impl Default for EdgeExpectation {
    fn default() -> Self {
        Self {
            offset: 0.0,
            width: 7.0,
            weight: 1.0,
        }
    }
}

/// The costs of [`EdgeSelection::Coupled`]'s path.
///
/// At each station the path's state is the edge's offset on a grid of
/// [`bin_px`](Self::bin_px), or absence. Per pixel of curve a candidate edge costs `−e`,
/// its evidence (see [`EdgeTrackConfig::saturation`]) less any [`EdgeExpectation`] loss,
/// and absence costs `−e(absent_level)`. Between stations `h` px apart an offset change
/// `Δo` costs `stiffness · Δo²/h`, with `|Δo|` bounded by `max_slope · h` (at least one
/// bin), and each change between present and absent costs
/// [`switch_cost`](Self::switch_cost). Data per pixel and smoothness per unit slope make
/// the result independent of the station spacing. The absent state keeps an offset, so a
/// gap is bridged smoothly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EdgeCoupling {
    /// The response, in pixel values per pixel of scan, above which the path prefers
    /// measuring an edge to calling the station absent.
    pub absent_level: Contrast,
    /// The stiffness of the edge's offset along the curve; dimensionless.
    pub stiffness: f32,
    /// The largest change of the offset per pixel of curve.
    pub max_slope: f32,
    /// The cost of each change between the present and the absent state.
    pub switch_cost: f32,
    /// The offset grid, in pixels. A chosen state is a caliper edge, so the reported
    /// offset is sub-pixel whatever the grid.
    pub bin_px: f32,
}

impl Default for EdgeCoupling {
    fn default() -> Self {
        Self {
            absent_level: Contrast::gray_levels(4.0),
            stiffness: 0.2,
            max_slope: 1.0,
            switch_cost: 2.0,
            bin_px: 0.5,
        }
    }
}

/// How an [`EdgeTracker`](super::EdgeTracker) chooses each station's edge among its
/// candidates.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum EdgeSelection {
    /// Each station takes its own best candidate: the strongest edge, after any
    /// [`EdgeExpectation`] loss. A station with a candidate always reports one.
    Independent,
    /// One exact path chooses the edge at every station together, under continuity along
    /// the curve, with a state for absence.
    Coupled(EdgeCoupling),
}

impl Default for EdgeSelection {
    fn default() -> Self {
        Self::Coupled(EdgeCoupling::default())
    }
}

/// How stiff the refined curve is, and when a run is rejected.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EdgeTrackTuning {
    /// Tension length `ℓ1`, in pixels: the penalty on the slope of the refined curve's
    /// offset from the prior. Any tension pulls a prior that is rotated against the edge
    /// back towards itself near the two ends.
    pub tension_px: f32,
    /// Bending length `ℓ2`, in pixels: the penalty on the offset's curvature. A deviation
    /// from the prior whose wavelength is shorter than about `2π·ℓ2` is smoothed away; a
    /// longer one passes, and a constant or linear one passes exactly. Every finite length
    /// is solved as accurately: the longest give the straight line (a constant round a
    /// closed prior) nearest to the observed offsets. With tension and bending both 0, a
    /// gap is bridged by a straight line between the offsets at its two sides.
    pub bending_px: f32,
    /// How each observation is weighted against the refined curve, with its constant in
    /// pixels. A robust loss keeps a wrong edge from pulling the curve.
    pub loss: RobustLoss,
    /// The most reweighted solves, after the first, least-squares one.
    pub irls_iters: NonZeroUsize,
    /// Half-length, in pixels of arc length, of the chord each station's tangent is taken
    /// over; it shrinks near the ends of an open prior so the chord stays centred, and is
    /// at most a quarter of a closed prior's length.
    pub tangent_window_px: f32,
    /// The fraction of stations, in `[0, 1]`, that must observe the edge. Below it the
    /// run is rejected with
    /// [`EdgeTrackReject::TooFewObserved`](super::EdgeTrackReject::TooFewObserved) and
    /// the refined curve is the prior's stations, unmoved.
    pub min_support: f32,
    /// When set, a run whose longest stretch without an observation exceeds this many
    /// pixels of curve is rejected with
    /// [`EdgeTrackReject::GapTooLong`](super::EdgeTrackReject::GapTooLong). The refined
    /// curve is still returned.
    pub max_gap: Option<f32>,
    /// A different answer at a station is an edge further than this from the chosen one,
    /// in pixels, or absence. The station's margin is what the best such answer costs
    /// more than the chosen one.
    pub margin_tol_px: f32,
}

impl Default for EdgeTrackTuning {
    fn default() -> Self {
        Self {
            tension_px: 0.0,
            bending_px: 4.0,
            loss: RobustLoss::Huber { k: 1.0 },
            irls_iters: NonZeroUsize::new(5).expect("non-zero"),
            tangent_window_px: 10.0,
            min_support: 0.2,
            max_gap: None,
            margin_tol_px: 2.0,
        }
    }
}

/// What an [`EdgeTracker`](super::EdgeTracker) tracks.
///
/// Offsets and spacing are in pixels. There is no default: the polarity is the caller's
/// to state, and [`EdgeTrackConfig::new`] fills in the rest, which follows an edge within
/// 10 px of its prior and expects it on the prior.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EdgeTrackConfig {
    /// Which transition counts, along each station's scan from `−n` to `+n`:
    /// [`PolaritySelect::Rising`] is dark on the `−n` side and bright on the `+n` side.
    /// Reversing the prior reverses `n`, and with it the polarity to ask for.
    ///
    /// [`PolaritySelect::Any`] takes either. On a thin bar or a line, whose two walls
    /// both lie in the search window, which wall is followed is then arbitrary.
    pub polarity: PolaritySelect,
    /// Arc length between stations, in pixels. The station count is fixed per call:
    /// `round(L / spacing) + 1`, at least 2, for an open prior of length `L`; a closed
    /// one gets `round(L / spacing)`, at least 3.
    pub spacing: f32,
    /// The search half-width: the largest distance, in pixels, between an edge and its
    /// station along the normal.
    pub max_offset: f32,
    /// The caliper each station measures with.
    pub caliper: EdgeCaliper,
    /// `s`, the response at which an edge's evidence reaches half its ceiling, in pixel
    /// values per pixel of scan. An edge of response `g` has
    /// evidence `e(g) = (g/s)/(1 + g/s)`, so one very strong edge does not outweigh a run
    /// of ordinary ones.
    pub saturation: Contrast,
    /// Where the edge is expected: by default on the prior. Without it (`None`) nothing
    /// but strength and continuity separates the edge from a parallel one in the search
    /// window, and a parallel edge can take the whole curve with nothing in the result to
    /// show it.
    pub expected: Option<EdgeExpectation>,
    /// How each station's edge is chosen among its candidates.
    pub selection: EdgeSelection,
    /// The refined curve's stiffness and the run's rejection limits.
    pub tuning: EdgeTrackTuning,
}

impl EdgeTrackConfig {
    /// The default config for an edge of `polarity`.
    pub fn new(polarity: PolaritySelect) -> Self {
        Self {
            polarity,
            spacing: 4.0,
            max_offset: 10.0,
            caliper: EdgeCaliper::default(),
            saturation: Contrast::gray_levels(10.0),
            expected: Some(EdgeExpectation::default()),
            selection: EdgeSelection::default(),
            tuning: EdgeTrackTuning::default(),
        }
    }

    /// The config with its thresholds as numbers for `img`, where `mask` is not 0.
    pub(super) fn resolved<P: Pixel>(
        &self,
        img: &ImageView<'_, P>,
        mask: Option<ImageView<'_, u8>>,
    ) -> Self {
        let (mut cfg, mut scale) = (*self, ImageScale::default());
        let slope = &mut |c: &mut Contrast| *c = Contrast::Raw(scale.slope(*c, img, mask));
        slope(&mut cfg.caliper.threshold);
        if let EdgeSelection::Coupled(c) = &mut cfg.selection {
            slope(&mut c.absent_level);
        }
        cfg.saturation = scale.saturation(cfg.saturation, img, mask);
        cfg
    }
}

/// The most offset bins per station a coupled path may have.
const MAX_PATH_BINS: f64 = (1u64 << 16) as f64;

/// The strips a tracker measures with: long enough to hold an edge at the search
/// half-width and the smoothing kernel, `max_offset + 3σ + step` each side, rounded up so
/// that the length is a whole number of steps; about one line per pixel across.
pub(super) fn strip_spec(cfg: &EdgeTrackConfig) -> StripSpec {
    let c = &cfg.caliper;
    let step = f64::from(c.profile.step);
    let reach = f64::from(cfg.max_offset) + 3.0 * f64::from(c.profile.sigma) + step;
    StripSpec::new(reach, step, c.half_width)
}

/// Check every setting of `cfg`.
pub(super) fn validate(cfg: &EdgeTrackConfig) -> Result<(), Error> {
    positive(cfg.spacing, "edge spacing must be finite and positive")?;
    positive(
        cfg.max_offset,
        "edge max_offset must be finite and positive",
    )?;
    positive(
        cfg.saturation.checked_value()?,
        "edge saturation must be finite and positive",
    )?;
    validate_caliper(&cfg.caliper)?;
    if strip_spec(cfg).is_too_dense() {
        return Err(Error::InvalidConfig(
            "edge strips would average more than 2^22 samples: lower max_offset or \
             half_width, or raise the step",
        ));
    }
    check_strip(
        strip_spec(cfg).sample(),
        &cfg.caliper.to_measure_config(cfg.polarity),
    )?;
    if let Some(x) = &cfg.expected {
        if !x.offset.is_finite() {
            return Err(Error::InvalidConfig("edge expected offset must be finite"));
        }
        positive(x.width, "edge expected width must be finite and positive")?;
        non_negative(
            x.weight,
            "edge expected weight must be finite and non-negative",
        )?;
    }
    if let EdgeSelection::Coupled(c) = &cfg.selection {
        for (v, what) in [
            (
                c.absent_level.checked_value()?,
                "edge coupling absent_level must be finite and non-negative",
            ),
            (
                c.stiffness,
                "edge coupling stiffness must be finite and non-negative",
            ),
            (
                c.switch_cost,
                "edge coupling switch_cost must be finite and non-negative",
            ),
        ] {
            non_negative(v, what)?;
        }
        positive(
            c.max_slope,
            "edge coupling max_slope must be finite and positive",
        )?;
        positive(c.bin_px, "edge coupling bin_px must be finite and positive")?;
        if 2.0 * f64::from(cfg.max_offset) / f64::from(c.bin_px) + 1.0 > MAX_PATH_BINS {
            return Err(Error::InvalidConfig(
                "edge coupling grid exceeds 2^16 bins per station: raise bin_px or lower \
                 max_offset",
            ));
        }
    }
    validate_tuning(&cfg.tuning)
}

fn validate_caliper(c: &EdgeCaliper) -> Result<(), Error> {
    non_negative(
        c.half_width,
        "edge half_width must be finite and non-negative",
    )?;
    non_negative(
        c.threshold.checked_value()?,
        "edge threshold must be finite and non-negative",
    )?;
    if !(c.max_obliquity > 0.0 && c.max_obliquity <= PI) {
        return Err(Error::InvalidConfig(
            "edge max_obliquity must be in (0, pi] radians",
        ));
    }
    positive(
        c.profile.sigma,
        "edge profile sigma must be finite and positive",
    )?;
    positive(
        c.profile.step,
        "edge profile step must be finite and positive",
    )?;
    if let Derivative::SmoothThenCentral { radius_px } = c.profile.derivative {
        positive(
            radius_px,
            "edge smoothing radius must be finite and positive",
        )?;
    }
    Ok(())
}

fn validate_tuning(t: &EdgeTrackTuning) -> Result<(), Error> {
    non_negative(
        t.tension_px,
        "edge tension_px must be finite and non-negative",
    )?;
    non_negative(
        t.bending_px,
        "edge bending_px must be finite and non-negative",
    )?;
    positive(
        t.tangent_window_px,
        "edge tangent_window_px must be finite and positive",
    )?;
    positive(
        t.margin_tol_px,
        "edge margin_tol_px must be finite and positive",
    )?;
    if !(t.min_support >= 0.0 && t.min_support <= 1.0) {
        return Err(Error::InvalidConfig("edge min_support must be in [0, 1]"));
    }
    if let Some(g) = t.max_gap {
        non_negative(g, "edge max_gap must be finite and non-negative")?;
    }
    match t.loss {
        RobustLoss::None => Ok(()),
        RobustLoss::Huber { k: v } | RobustLoss::Tukey { c: v } => {
            positive(v, "edge loss constant must be finite and positive")
        }
    }
}
