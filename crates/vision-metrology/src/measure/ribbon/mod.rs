//! The ribbon tracker: a curve refined from a prior by caliper evidence, then measured.
//!
//! ## Conventions
//!
//! - **Stations.** The prior is resampled to `N` stations uniform in arc length,
//!   `round(L / spacing) + 1` of them (at least 2) for a prior of length `L`. `N` is fixed
//!   for the call, so station `i` keeps its identity from pass to pass and in the result.
//!   Each pass moves every station, the two ends included, along its current normal: the
//!   tracker moves the curve sideways and does not find where the ribbon starts or ends.
//! - **Tangent and normal.** A station's tangent `t` is the chord over
//!   `±tangent_window_px` of arc length, pointing towards the curve's end. Near the ends
//!   the window shrinks so the chord stays centred on the station; the two end stations
//!   take the chord to their neighbour. Its normal is `n = t.perp() = (−t_y, t_x)`; with
//!   y down, that is to the right of travel as drawn on screen. Reversing the prior
//!   reverses `t` and `n`.
//! - **Offsets** are signed distances along `+n`, in pixels. A pair's `first` edge is on
//!   the `−n` side and its `second` on the `+n` side.
//! - **Polarity.** Each strip scans from `−n` to `+n`. A [`RibbonPolarity::Light`] ribbon is a
//!   rising edge then a falling one along that scan; a [`RibbonPolarity::Dark`] ribbon the
//!   reverse. Either way round the prior, the same ribbon gives the same pair.

// Invariants 6 (scratch reused), 12 (no RNG; explicit tie-breaks), 20 (f64 sums) and
// 21 (residuals reported) shape this module.

mod cap;
mod cap_config;
mod config;
mod coupled;
mod coupled_stage;
mod coupling;
mod curve;
mod ends;
mod pairing;
mod result;
mod run;
mod stats;
mod trace;

#[cfg(test)]
mod coupled_tests;
#[cfg(test)]
mod tests;

use vm_primitives::{AsImageView, Error, ImageView, Pixel};

pub use cap::{RibbonCap, RibbonCapReject, RibbonCapper};
pub use cap_config::{RibbonCapConfig, RibbonCapTuning};
pub use config::{RibbonCaliper, RibbonConfig, RibbonPolarity, RibbonTuning};
pub use coupling::{RibbonCoupling, RibbonPairing};
pub use ends::{RibbonEnd, RibbonEnds};
pub use result::{
    RibbonHit, RibbonPass, RibbonPathScore, RibbonReject, RibbonSample, RibbonSide, RibbonSolve,
    RibbonStats, RibbonStop, RibbonSummary, RibbonTrack, RibbonWall, TrackedRibbon,
};
// Reached only through `measure::diagnostics` (invariant 17).
pub use trace::{RibbonCapTrace, RibbonPassTrace, RibbonStationTrace, RibbonTrace, explain_ribbon};

use super::Caliper;
use crate::curve::Curve;

/// Tracks an elongated ribbon or stripe along a prior curve, and measures its position and
/// width at every station of the refined curve.
///
/// Each tracking pass places a strip caliper along every station's normal, picks the
/// ribbon's edge pair on it, solves one regularised, robust problem for the normal
/// corrections, and moves and resamples the curve. A final stage then measures along the
/// refined curve with a stricter caliper, without moving it. A ribbon that is not there is
/// still a result: every station is rejected with a reason, and the tracking stops with
/// [`RibbonStop::TooFewValid`].
///
/// With [`RibbonPairing::Coupled`] each stage chooses the walls of all its stations together,
/// as one exact path along the curve, instead of each station's pair on its own; see
/// [`RibbonCoupling`].
///
/// The tracker owns both stages' calipers and every buffer, so after the first call at a
/// given size [`track`](Self::track) allocates only its result.
///
/// # Example
/// ```
/// use vision_metrology::curve::Curve;
/// use vision_metrology::measure::{RibbonConfig, RibbonTracker};
/// use vision_metrology::{Image, Point2f};
///
/// // A vertical light ribbon 40 px wide, centred on x = 100, anti-aliased.
/// let (w, h) = (200usize, 160usize);
/// let data: Vec<u8> = (0..w * h)
///     .map(|i| {
///         let x = (i % w) as f32;
///         let cover = ((x + 0.5 - 80.0).clamp(0.0, 1.0) - (x + 0.5 - 120.0).clamp(0.0, 1.0));
///         (40.0 + 160.0 * cover).round() as u8
///     })
///     .collect();
/// let img = Image::from_vec(w, h, data).unwrap();
///
/// // A prior 6 px off the ribbon's centreline.
/// let prior = Curve::open(vec![Point2f::new(94.0, 20.0), Point2f::new(94.0, 140.0)]).unwrap();
/// let mut tracker = RibbonTracker::new(RibbonConfig::default()).unwrap();
/// let ribbon = tracker.track(&img.as_view(), &prior, None).unwrap();
///
/// assert!(ribbon.centerline.iter().all(|p| (p.x - 100.0).abs() < 0.05));
/// let stats = ribbon.summary.stats.expect("found");
/// assert!((stats.width_mean - 40.0).abs() < 0.05, "width {}", stats.width_mean);
/// assert_eq!(ribbon.summary.support, 1.0);
/// ```
#[derive(Debug, Clone)]
pub struct RibbonTracker {
    cfg: RibbonConfig,
    track: Caliper,
    measure: Caliper,
    scratch: run::Scratch,
}

impl RibbonTracker {
    /// A tracker for `cfg`.
    ///
    /// Fails with [`Error::InvalidConfig`] when a setting is out of range: a width range
    /// with `min_width > max_width`, a non-positive spacing, step, σ or reach, a margin
    /// outside `(0, 1)`, a stage that locates edges with
    /// [`Locate::MidpointCrossing`](super::Locate::MidpointCrossing), or
    /// [`Locate::HalfContrast`](super::Locate::HalfContrast) flanks that would reach the
    /// opposite edge (`flank_far_px >= min_width`).
    pub fn new(cfg: RibbonConfig) -> Result<Self, Error> {
        config::validate(&cfg)?;
        Ok(Self {
            track: stage(&cfg.track, &cfg),
            measure: stage(&cfg.measure, &cfg),
            cfg,
            scratch: run::Scratch::default(),
        })
    }

    /// The current config.
    pub fn config(&self) -> &RibbonConfig {
        &self.cfg
    }

    /// Replace the config, keeping the buffers. Validated as [`new`](Self::new) does; on
    /// an error the tracker keeps its old config.
    pub fn set_config(&mut self, cfg: RibbonConfig) -> Result<(), Error> {
        config::validate(&cfg)?;
        self.track.set_checked_config(cfg.track.to_measure_config());
        self.measure
            .set_checked_config(cfg.measure.to_measure_config());
        self.cfg = cfg;
        Ok(())
    }

    /// Track the ribbon on `img` from `prior`, an open curve in image coordinates, and
    /// measure it along the refined curve. With a `mask`, the pixels it holds 0 at carry no
    /// evidence in the tracking, the final measurement and the end caps; a profile that
    /// needs one follows its off-image policy.
    ///
    /// A ribbon that is missing, partly or wholly, is an `Ok` result with those stations
    /// rejected. An error means arguments that cannot be tracked:
    /// - [`Error::InvalidConfig`] for a closed prior, for one so long it needs more than 2²²
    ///   stations at the configured spacing, and for a mask without
    ///   [`Derivative::Continuous`](super::Derivative::Continuous) in both stages;
    /// - [`Error::SizeMismatch`] for a mask that is not the image's size.
    pub fn track<P: Pixel>(
        &mut self,
        img: impl AsImageView<Pixel = P>,
        prior: &Curve,
        mask: Option<ImageView<'_, u8>>,
    ) -> Result<TrackedRibbon, Error> {
        self.run(&img.as_view(), prior, mask, &mut run::Quiet)
    }

    /// The one run behind [`track`](Self::track) and
    /// [`explain_ribbon`](super::diagnostics::explain_ribbon): they differ only in `probe`.
    fn run<P: Pixel, R: run::Probe>(
        &mut self,
        img: &ImageView<'_, P>,
        prior: &Curve,
        mask: Option<ImageView<'_, u8>>,
        probe: &mut R,
    ) -> Result<TrackedRibbon, Error> {
        if prior.is_closed() {
            return Err(Error::InvalidConfig(
                "a ribbon's prior must be an open curve",
            ));
        }
        if let Some(m) = mask {
            if (m.width(), m.height()) != (img.width(), img.height()) {
                return Err(Error::SizeMismatch {
                    expected: img.width() * img.height(),
                    actual: m.width() * m.height(),
                });
            }
            if [
                self.cfg.track.profile.derivative,
                self.cfg.measure.profile.derivative,
            ]
            .iter()
            .any(|d| *d != super::Derivative::Continuous)
            {
                return Err(Error::InvalidConfig(
                    "masked ribbon tracking requires continuous derivatives in both stages",
                ));
            }
        }
        // Measured once here, not at every station.
        let cfg = self.cfg.resolved(img, mask);
        self.track.set_checked_config(cfg.track.to_measure_config());
        self.measure
            .set_checked_config(cfg.measure.to_measure_config());
        run::run(
            &cfg,
            &mut self.track,
            &mut self.measure,
            &mut self.scratch,
            super::caliper::Input { image: img, mask },
            prior.points(),
            probe,
        )
    }
}

/// The caliper of one stage of a checked config.
fn stage(caliper: &RibbonCaliper, cfg: &RibbonConfig) -> Caliper {
    let strip = config::strip_spec(caliper, cfg).sample();
    Caliper::on_checked_strip(strip, caliper.to_measure_config())
}
