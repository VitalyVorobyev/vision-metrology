//! What a ribbon-end measurement looks for, and how finely it searches.

use vm_primitives::Error;

use super::config::{non_negative, positive};
use crate::Contrast;

/// How a ribbon's end is measured: a rim swept by rays from the middle of the chord between
/// the walls' last points ([`RibbonCapper`](super::RibbonCapper)).
///
/// The rim's radius on each ray is chosen for all rays together, as one exact path that
/// maximises the ribbon's edge evidence under a smooth, bounded change of radius from ray
/// to ray, with its first and last rays held at the walls' last points. The evidence on a
/// ray is the derivative of Gaussian along it, signed so that the ribbon's own edge (ribbon to
/// background, outwards) is positive and softly saturated, `e(g) = (g/s)/(1 + |g|/s)` for
/// the [`saturation`](Self::saturation) `s`, so that one strong edge cannot carry the rim.
/// An edge the other way round counts against: a highlight inside the ribbon does on its
/// near flank, while its far flank has the ribbon's polarity and counts for. A sample is
/// evidence where its support lies on valid pixels and, where its response is above a
/// small dead zone, its edge's peak is seen to fall on both sides along the ray. Any
/// other sample, and positive evidence below [`min_evidence`](Self::min_evidence), costs
/// the path nothing, as featureless background does.
///
/// Lengths are in pixels, except [`reach`](Self::reach), which is in half chords.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RibbonCapConfig {
    /// Standard deviation of the derivative of Gaussian each ray is sampled with, in
    /// pixels. A sample whose support (`4σ`) leaves the image or the mask is not evidence.
    pub sigma: f32,
    /// `s`, the derivative at which an edge's evidence reaches half its ceiling, in pixel
    /// values per pixel of length.
    pub saturation: Contrast,
    /// How far each ray searches from the chord's midpoint, in half chords: the rim can
    /// reach `reach · h` for the half chord `h`. At least 1, so the walls' last points are
    /// on every ray's search.
    pub reach: f32,
    /// The least mean evidence, in `[0, 1)`, of a measured rim's points with evidence;
    /// below it the end is reported as [`RibbonCapReject::Weak`](super::RibbonCapReject::Weak).
    /// The front points, on the rays that the walls cannot reach within the search, must
    /// reach it too, or the end is [`RibbonCapReject::Open`](super::RibbonCapReject::Open).
    /// Positive evidence below it costs the rim's path nothing, as background does.
    pub min_evidence: f32,
    /// The rim is measured when at least this fraction of its points, in `(0, 1]`, and of
    /// its front points, has evidence; below it the end is reported as
    /// [`RibbonCapReject::Unobserved`](super::RibbonCapReject::Unobserved).
    pub min_coverage: f32,
    /// How finely and how stiffly the rim is searched.
    pub tuning: RibbonCapTuning,
}

impl Default for RibbonCapConfig {
    fn default() -> Self {
        Self {
            sigma: 1.0,
            saturation: Contrast::gray_levels(10.0),
            reach: 2.0,
            min_evidence: 0.3,
            min_coverage: 0.5,
            tuning: RibbonCapTuning::default(),
        }
    }
}

/// The rim's grid and stiffness ([`RibbonCapConfig::tuning`]).
///
/// With half chord `h` and rays `Δa = π/(rays − 1)` apart, the path pays per ray
/// `−h·Δa·e` for the evidence at its radius, and per step between rays
/// `κ·Δr²/(h·Δa)` for a change of radius `Δr`, bounded by `|Δr| ≤ max_slope·h·Δa` (at
/// least one radius step). Evidence per unit length of arc and stiffness per unit slope
/// keep the rim independent of the ray count and of the ribbon's width.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RibbonCapTuning {
    /// The number of rays over the half turn, both ends included; at least 3.
    pub rays: usize,
    /// The radius grid along each ray, in pixels.
    pub step_px: f32,
    /// `κ`, the stiffness of the radius from ray to ray; dimensionless, non-negative.
    pub stiffness: f32,
    /// The largest change of radius per pixel of arc on the half-chord circle. A square
    /// end close to the chord turns the radius fast near the walls, by about `h/d` per
    /// unit arc for an end `d` px past the chord.
    pub max_slope: f32,
}

impl Default for RibbonCapTuning {
    fn default() -> Self {
        Self {
            rays: 61,
            step_px: 0.25,
            stiffness: 0.05,
            max_slope: 8.0,
        }
    }
}

/// The most radius bins times rays one rim may search.
const MAX_CELLS: f64 = (1u64 << 24) as f64;

/// Check every setting of `cfg`.
pub(super) fn validate_cap(cfg: &RibbonCapConfig) -> Result<(), Error> {
    positive(cfg.sigma, "ribbon cap sigma must be finite and positive")?;
    positive(
        cfg.saturation.checked_value()?,
        "ribbon cap saturation must be finite and positive",
    )?;
    if !(cfg.reach.is_finite() && cfg.reach >= 1.0) {
        return Err(Error::InvalidConfig(
            "ribbon cap reach must be finite and at least 1",
        ));
    }
    if !(cfg.min_evidence >= 0.0 && cfg.min_evidence < 1.0) {
        return Err(Error::InvalidConfig(
            "ribbon cap min_evidence must be in [0, 1)",
        ));
    }
    if !(cfg.min_coverage > 0.0 && cfg.min_coverage <= 1.0) {
        return Err(Error::InvalidConfig(
            "ribbon cap min_coverage must be in (0, 1]",
        ));
    }
    let t = &cfg.tuning;
    if t.rays < 3 {
        return Err(Error::InvalidConfig("ribbon cap rays must be at least 3"));
    }
    positive(t.step_px, "ribbon cap step_px must be finite and positive")?;
    non_negative(
        t.stiffness,
        "ribbon cap stiffness must be finite and non-negative",
    )?;
    positive(
        t.max_slope,
        "ribbon cap max_slope must be finite and positive",
    )?;
    Ok(())
}

/// The radius bins of a rim on half chord `h`: `0, step, …` up to `reach · h`, rounded up
/// to a whole step; `None` when the grid would be too large to search.
pub(super) fn radius_bins(cfg: &RibbonCapConfig, h: f64) -> Option<usize> {
    let bins = (f64::from(cfg.reach) * h / f64::from(cfg.tuning.step_px)).ceil() + 1.0;
    let cells = bins * cfg.tuning.rays as f64;
    (bins.is_finite() && cells <= MAX_CELLS).then_some(bins as usize)
}
