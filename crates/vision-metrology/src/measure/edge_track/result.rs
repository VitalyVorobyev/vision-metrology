//! What an edge tracker returns: the refined curve, each station's native observation, and
//! the statistics that qualify both.

use vm_primitives::{Point2f, Vec2f};

use crate::curve::Curve;
use crate::measure::{MeasureEdge, RejectReason};

/// An edge tracked along a prior curve.
///
/// Two things, kept apart. [`curve`](Self::curve) is the refined curve: smooth, with one
/// vertex per station, and bridged across the stations that observed nothing.
/// [`stations`](Self::stations) holds what each station saw on the image itself: its
/// caliper edge, or the reason there is none. A station the curve was bridged across is
/// never reported as observed.
///
/// With the `serde` feature it serializes, with `curve` as its list of points; whether
/// the curve is closed is the prior's to say.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[non_exhaustive]
pub struct TrackedEdge {
    /// The refined curve, one vertex per station in the prior's direction: station `i`'s
    /// point moved by its [`smoothed`](EdgeStation::smoothed) offset along its normal.
    /// It is closed when the prior is.
    #[cfg_attr(feature = "serde", serde(serialize_with = "curve_points"))]
    pub curve: Curve,
    /// One entry per station, in order along the prior.
    pub stations: Vec<EdgeStation>,
    /// Arc length between stations along the prior, in pixels.
    pub spacing: f32,
    /// Support, gaps, residuals, ambiguity and the run's rejection.
    pub summary: EdgeSummary,
}

/// A curve as its points.
#[cfg(feature = "serde")]
fn curve_points<S: serde::Serializer>(curve: &Curve, s: S) -> Result<S::Ok, S::Error> {
    serde::Serialize::serialize(curve.points(), s)
}

/// One station of a [`TrackedEdge`]: where it measured and what it observed.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct EdgeStation {
    /// The station, on the prior.
    pub point: Point2f,
    /// The prior's unit tangent there, towards its end.
    pub tangent: Vec2f,
    /// The unit normal, `tangent.perp()`: the strip scans along it, and offsets are signed
    /// along it.
    pub normal: Vec2f,
    /// The observed edge, or why the station observed none.
    pub hit: Result<EdgeHit, EdgeReject>,
    /// The refined curve's offset from the station along the normal, in pixels: smoothed
    /// where the station observed, bridged where it did not.
    pub smoothed: f32,
    /// How much more the best different answer at this station costs than the chosen
    /// one: always finite, and low at an ambiguous station. A different answer is an edge
    /// further than [`margin_tol_px`](super::EdgeTrackTuning::margin_tol_px) from the
    /// chosen one, or, with [`EdgeSelection::Coupled`](super::EdgeSelection::Coupled),
    /// absence; the coupled margin compares whole paths that differ here.
    ///
    /// On a closed prior a coupled margin can be a lower bound on that difference: the
    /// tracker limits the work it spends on rivals of a closed path, and a rival it has
    /// not priced exactly counts as the least it could cost. A margin is never
    /// overstated, and the small ones, at the ambiguous stations, are exact.
    ///
    /// `None` at a station that observed nothing, and at one with no different answer:
    /// with [`EdgeSelection::Independent`](super::EdgeSelection::Independent), a station
    /// whose strip holds no other candidate. See [`EdgeSummary::margin`] for the scale.
    pub margin: Option<f32>,
}

/// An edge a station observed.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct EdgeHit {
    /// The caliper edge, as located on the image: `p` in image coordinates, `t` from the
    /// strip's start.
    pub edge: MeasureEdge,
    /// The edge's signed offset from the station along the normal, in pixels.
    pub offset: f32,
    /// The derivative response at the edge, in input units per pixel.
    pub strength: f32,
    /// `offset − smoothed`: the observation's residual to the refined curve, in pixels.
    pub residual: f32,
    /// The weight the observation carried in the last smoothing solve, in `[0, 1]`: 1
    /// under least squares, less where the robust loss took it for an outlier.
    pub weight: f32,
}

/// Why a station observed no edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum EdgeReject {
    /// The strip's caliper found no edge of the configured polarity, for this reason.
    /// [`RejectReason::OffImage`] also covers a strip whose only edges lie in border fill.
    Caliper(RejectReason),
    /// The mask excludes pixels in the station's search window, and the strip has no edge
    /// clear of them.
    Masked,
    /// The strip's edges all lie outside the search window: beyond `max_offset`, or past
    /// the centre of curvature on a bend's concave side.
    Offset,
    /// The strip has candidate edges, but the coupled path called the station absent:
    /// none of them continues the curve at a cost below absence.
    Absent,
}

impl EdgeReject {
    /// Every variant, in the order rejection counts are reported.
    pub(super) const ALL: [Self; 11] = [
        Self::Caliper(RejectReason::ProfileTooShort),
        Self::Caliper(RejectReason::NoEdge),
        Self::Caliper(RejectReason::WrongPolarity),
        Self::Caliper(RejectReason::TooOblique),
        Self::Caliper(RejectReason::OffImage),
        Self::Caliper(RejectReason::IncompleteSequence),
        Self::Caliper(RejectReason::LowContrast),
        Self::Caliper(RejectReason::NoCrossing),
        Self::Masked,
        Self::Offset,
        Self::Absent,
    ];

    pub(super) fn index(self) -> usize {
        match self {
            Self::Caliper(r) => match r {
                RejectReason::ProfileTooShort => 0,
                RejectReason::NoEdge => 1,
                RejectReason::WrongPolarity => 2,
                RejectReason::TooOblique => 3,
                RejectReason::OffImage => 4,
                RejectReason::IncompleteSequence => 5,
                RejectReason::LowContrast => 6,
                RejectReason::NoCrossing => 7,
            },
            Self::Masked => 8,
            Self::Offset => 9,
            Self::Absent => 10,
        }
    }

    /// A stable lowercase name, for logs and bindings.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Caliper(r) => match r {
                RejectReason::ProfileTooShort => "profile_too_short",
                RejectReason::NoEdge => "no_edge",
                RejectReason::WrongPolarity => "wrong_polarity",
                RejectReason::TooOblique => "too_oblique",
                RejectReason::OffImage => "off_image",
                RejectReason::IncompleteSequence => "incomplete_sequence",
                RejectReason::LowContrast => "low_contrast",
                RejectReason::NoCrossing => "no_crossing",
            },
            Self::Masked => "masked",
            Self::Offset => "offset",
            Self::Absent => "absent",
        }
    }
}

/// Why a whole run is not to be trusted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum EdgeTrackReject {
    /// Fewer stations observed the edge than
    /// [`EdgeTrackTuning::min_support`](super::EdgeTrackTuning::min_support) asks for.
    /// The refined curve is the prior's stations, unmoved.
    TooFewObserved,
    /// The longest stretch without an observation exceeds
    /// [`EdgeTrackTuning::max_gap`](super::EdgeTrackTuning::max_gap). The refined curve
    /// is returned as solved, bridged across that stretch.
    GapTooLong,
}

impl EdgeTrackReject {
    /// A stable lowercase name, for logs and bindings.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TooFewObserved => "too_few_observed",
            Self::GapTooLong => "gap_too_long",
        }
    }
}

/// What qualifies a [`TrackedEdge`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct EdgeSummary {
    /// Stations that observed the edge.
    pub n_observed: usize,
    /// `n_observed` over the station count, in `[0, 1]`.
    pub support: f32,
    /// The longest stretch of stations without an observation, in pixels of curve. On a
    /// closed curve a stretch may run through the first station.
    pub longest_gap: f32,
    /// RMS of the observed stations' residuals to the refined curve, in pixels; 0 without
    /// an observation.
    pub residual_rms: f32,
    /// The largest `|residual|` among the observed stations, in pixels.
    pub residual_max: f32,
    /// The lower quartile of the stations' margins: the run's ambiguity measure. `None`
    /// when no station has a margin: nothing was observed, or, with independent
    /// selection, no station had a second candidate.
    ///
    /// A margin is a difference of costs: evidence (in `[0, 1)` per pixel of curve) times
    /// the station spacing. A competitor as good as the chosen edge scores about 0. With
    /// the coupled path, a clear edge alone in its window scores about the spacing times
    /// its evidence above absence. On a closed prior the stations' margins can be lower
    /// bounds ([`EdgeStation::margin`]), and so can this.
    pub margin: Option<f32>,
    /// Reweighted smoothing solves run after the first, least-squares one.
    pub irls_iters: usize,
    /// Stations without an observation, counted by reason; reasons with no station are
    /// left out.
    pub rejects: Vec<(EdgeReject, usize)>,
    /// Why the run as a whole is rejected, if it is.
    pub reject: Option<EdgeTrackReject>,
}

/// Stations rejected, counted by reason, indexed by [`EdgeReject::index`].
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Tally([usize; EdgeReject::ALL.len()]);

impl Tally {
    pub(super) fn add(&mut self, r: EdgeReject) {
        self.0[r.index()] += 1;
    }

    /// The non-zero counts, in [`EdgeReject::ALL`] order.
    pub(super) fn to_vec(self) -> Vec<(EdgeReject, usize)> {
        EdgeReject::ALL
            .iter()
            .zip(self.0)
            .filter(|&(_, n)| n > 0)
            .map(|(&r, n)| (r, n))
            .collect()
    }
}
