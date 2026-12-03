//! The edge tracker: one boundary followed along a prior curve, open or closed.
//!
//! ## Conventions
//!
//! - **Stations.** The prior is resampled to `N` stations uniform in arc length,
//!   `round(L / spacing) + 1` of them (at least 2) for a prior of length `L`, in the
//!   prior's direction. The tracker measures once on them and does not move them: the
//!   refined curve has one vertex per station, displaced along that station's normal.
//! - **A closed prior** gets `round(L / spacing)` stations (at least 3), one per interval
//!   round the loop from its first vertex, and none repeated where the loop closes. The
//!   selection, the smoothing, the tangents and the longest gap all run round the loop,
//!   so the first vertex is only where the numbering starts: the result is the same
//!   curve wherever the prior begins.
//! - **Tangent and normal.** A station's tangent `t` is the chord over
//!   `±tangent_window_px` of arc length, pointing towards the prior's end; its normal is
//!   `n = t.perp() = (−t_y, t_x)`. With y down, that is to the right of travel as drawn on
//!   screen. Reversing the prior reverses `t` and `n`. A closed prior that runs clockwise
//!   on screen has `n` pointing into the loop.
//! - **Offsets** are signed distances along `+n`, in pixels.
//! - **Polarity.** Each strip scans from `−n` to `+n`, and
//!   [`PolaritySelect::Rising`](super::PolaritySelect::Rising) is dark to bright along
//!   that scan.
//! - **The mask.** A `u8` image the size of the input: 0 excludes a pixel. An edge is
//!   evidence only when no excluded pixel lies within the derivative kernel's reach of it,
//!   `4σ + 1` px, along the scan or beyond the strip's sides.

// Invariants 6 (scratch reused), 12 (no RNG; explicit tie-breaks), 20 (f64 sums) and
// 21 (residuals reported) shape this module. ADR-0024 records the design.

mod config;
mod path;
mod result;
mod run;
mod trace;

#[cfg(test)]
mod tests;

use vm_primitives::{AsImageView, Error, ImageView, Pixel, Point2f};

pub use config::{
    EdgeCaliper, EdgeCoupling, EdgeExpectation, EdgeSelection, EdgeTrackConfig, EdgeTrackTuning,
};
pub use result::{EdgeHit, EdgeReject, EdgeStation, EdgeSummary, EdgeTrackReject, TrackedEdge};
// Reached only through `measure::diagnostics` (invariant 17).
pub use trace::{EdgeStationTrace, EdgeTrace, explain_edge};

use super::{Caliper, MeasureStrip};
use crate::curve::Curve;

/// Follows one edge along a prior curve, open or closed: a part outline, a seam, a
/// step.
///
/// Every station of the prior places a strip caliper along its normal and keeps each edge
/// of the configured polarity as a candidate. The selection then chooses one candidate
/// per station, or none: with [`EdgeSelection::Coupled`], all stations together as one
/// exact path under continuity along the curve, so a weaker edge that continues the curve
/// beats a stronger one that does not; with [`EdgeSelection::Independent`], each station's
/// strongest on its own. A robust smoothing of the chosen offsets gives the refined curve.
///
/// An edge that is missing, partly or wholly, is still a result: those stations are
/// rejected with a reason, the curve is bridged across them, and [`EdgeSummary`] says how
/// much of it rests on observations.
///
/// The tracker measures once, on the prior's stations. For a prior far from the edge or
/// rotated against it, track again from the refined curve.
///
/// It owns its caliper and every buffer, so after the first call at a given size
/// [`track`](Self::track) allocates only its result.
///
/// # Example
/// ```
/// use vision_metrology::curve::Curve;
/// use vision_metrology::measure::{EdgeTrackConfig, EdgeTracker, PolaritySelect};
/// use vision_metrology::{Image, Point2f};
///
/// // A vertical step at x = 99.5: dark on the left, bright on the right.
/// let (w, h) = (200usize, 160usize);
/// let data: Vec<u8> = (0..w * h).map(|i| if i % w >= 100 { 200 } else { 40 }).collect();
/// let img = Image::from_vec(w, h, data).unwrap();
///
/// // A prior 4 px off the edge, running down the image: its normal points to −x, so the
/// // step falls from bright to dark along each scan.
/// let prior = Curve::open(vec![Point2f::new(96.0, 20.0), Point2f::new(96.0, 140.0)]).unwrap();
/// let cfg = EdgeTrackConfig::new(PolaritySelect::Falling);
/// let mut tracker = EdgeTracker::new(cfg).unwrap();
/// let edge = tracker.track(&img.as_view(), &prior, None).unwrap();
///
/// assert!(edge.curve.points().iter().all(|p| (p.x - 99.5).abs() < 0.05));
/// assert_eq!(edge.summary.support, 1.0);
/// assert!(edge.summary.residual_max < 0.05);
/// ```
#[derive(Debug, Clone)]
pub struct EdgeTracker {
    cfg: EdgeTrackConfig,
    caliper: Caliper,
    scratch: run::Scratch,
}

/// A strip to create the caliper on; every station replaces it.
fn placeholder_strip() -> MeasureStrip {
    MeasureStrip {
        start: Point2f::origin(),
        end: Point2f::new(1.0, 0.0),
        half_width: 0.0,
        samples: None,
        across: None,
    }
}

impl EdgeTracker {
    /// A tracker for `cfg`.
    ///
    /// Fails with [`Error::InvalidConfig`] when a setting is out of range: a non-positive
    /// spacing, search half-width, step, σ, saturation or grid, a negative cost or
    /// stiffness, or a support fraction outside `[0, 1]`.
    pub fn new(cfg: EdgeTrackConfig) -> Result<Self, Error> {
        config::validate(&cfg)?;
        Ok(Self {
            caliper: Caliper::strip(
                placeholder_strip(),
                cfg.caliper.to_measure_config(cfg.polarity),
            ),
            cfg,
            scratch: run::Scratch::default(),
        })
    }

    /// The current config.
    pub fn config(&self) -> &EdgeTrackConfig {
        &self.cfg
    }

    /// Replace the config, keeping the buffers. Validated as [`new`](Self::new) does; on
    /// an error the tracker keeps its old config.
    pub fn set_config(&mut self, cfg: EdgeTrackConfig) -> Result<(), Error> {
        config::validate(&cfg)?;
        self.caliper
            .set_config(cfg.caliper.to_measure_config(cfg.polarity));
        self.cfg = cfg;
        Ok(())
    }

    /// Track the edge on `img` along `prior`, an open or closed curve in image
    /// coordinates. With a `mask`, the pixels it holds 0 at carry no evidence. The
    /// refined curve is closed when the prior is.
    ///
    /// An edge that is missing, partly or wholly, is an `Ok` result with those stations
    /// rejected. An error means arguments that cannot be tracked:
    /// - [`Error::InvalidConfig`] for a prior so long it needs more than 2²² stations at
    ///   the configured spacing;
    /// - [`Error::SizeMismatch`] for a mask that is not the image's size;
    /// - [`Error::Degenerate`] for a prior whose stations all coincide.
    pub fn track<P: Pixel>(
        &mut self,
        img: impl AsImageView<Pixel = P>,
        prior: &Curve,
        mask: Option<&ImageView<'_, u8>>,
    ) -> Result<TrackedEdge, Error> {
        let img = img.as_view();
        self.run(&img, prior, mask, &mut run::Quiet)
    }

    /// The one run behind [`track`](Self::track) and
    /// [`explain_edge`](super::diagnostics::explain_edge): they differ only in `probe`.
    fn run<P: Pixel, R: run::Probe>(
        &mut self,
        img: &ImageView<'_, P>,
        prior: &Curve,
        mask: Option<&ImageView<'_, u8>>,
        probe: &mut R,
    ) -> Result<TrackedEdge, Error> {
        run::run(
            &self.cfg,
            &mut self.caliper,
            &mut self.scratch,
            img,
            prior,
            mask,
            probe,
        )
    }
}
