//! Seeing why an edge tracker measured what it did: [`explain_edge`] runs the tracker once
//! through a probe that keeps every station's evidence.

use vm_primitives::{AsImageView, Error, ImageView, Pixel};

use super::EdgeTracker;
use super::result::{EdgeStation, TrackedEdge};
use super::run::Probe;
use crate::curve::Curve;
use crate::measure::diagnostics::{CaliperTrace, explain};
use crate::measure::{Caliper, MeasureEdge, MeasureStrip, RejectReason};

/// An edge tracker's run, explained: its result, and each station's evidence.
///
/// Built by [`explain_edge`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[non_exhaustive]
pub struct EdgeTrace {
    /// What [`EdgeTracker::track`] returns for the same config, image, prior and mask, to
    /// the bit.
    pub result: TrackedEdge,
    /// One entry per station, parallel to `result.stations`.
    pub stations: Vec<EdgeStationTrace>,
}

/// One station's measurement, explained: where its strip lay and everything the strip's
/// caliper computed. The station's point, frame and hit are the same entry of
/// [`TrackedEdge::stations`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[non_exhaustive]
pub struct EdgeStationTrace {
    /// The offsets `(lo, hi)`, in pixels along the normal, that an edge had to fall in:
    /// `±max_offset`, stopped short of the centre of curvature on a bend's concave side.
    pub window: (f32, f32),
    /// The strip the caliper measured: through the station, along its normal, from `−n`
    /// to `+n`. An edge's offset is its `t` less half the strip's length.
    pub strip: MeasureStrip,
    /// Everything the strip's caliper computed. Its `edges` are the edges of the
    /// configured polarity, before the tracker drops those in border fill, outside the
    /// window or under the mask; its `reject` is the reason in
    /// [`EdgeReject::Caliper`](super::EdgeReject::Caliper).
    pub caliper: CaliperTrace,
}

/// Track the edge on `img` along `prior` as [`EdgeTracker::track`] does, and keep each
/// station's evidence: its strip, its window and its caliper's trace.
///
/// It runs the tracker once, through the same code as `track`, and measures each strip
/// through [`explain`], whose edges and rejection are [`Caliper::measure`]'s to the bit.
/// Its `result` is therefore what `track` returns for the same arguments, and the
/// tracker's later results are unchanged. It fails as `track` does. It allocates a
/// [`CaliperTrace`] per station, so it belongs in a tool that shows why an edge measured
/// what it did, not in the inspection loop.
///
/// # Example
/// ```
/// use vision_metrology::curve::Curve;
/// use vision_metrology::measure::diagnostics::explain_edge;
/// use vision_metrology::measure::{
///     EdgeReject, EdgeTrackConfig, EdgeTracker, PolaritySelect, RejectReason,
/// };
/// use vision_metrology::{Image, Point2f};
///
/// // A vertical step at x = 99.5, dark on the left, that ends at y = 100.
/// let (w, h) = (200usize, 160usize);
/// let data: Vec<u8> = (0..w * h)
///     .map(|i| if i % w >= 100 && i / w < 100 { 200 } else { 40 })
///     .collect();
/// let img = Image::from_vec(w, h, data).unwrap();
/// let prior = Curve::open(vec![Point2f::new(96.0, 20.0), Point2f::new(96.0, 140.0)]).unwrap();
///
/// let mut tracker = EdgeTracker::new(EdgeTrackConfig::new(PolaritySelect::Falling)).unwrap();
/// let trace = explain_edge(&mut tracker, &img.as_view(), &prior, None).unwrap();
/// assert_eq!(trace.result, tracker.track(&img.as_view(), &prior, None).unwrap());
///
/// // Past the step's end, the last station's strip found no edge at all.
/// let last = trace.result.stations.last().unwrap();
/// assert_eq!(last.hit, Err(EdgeReject::Caliper(RejectReason::NoEdge)));
/// assert_eq!(trace.stations.last().unwrap().caliper.reject, Some(RejectReason::NoEdge));
/// ```
pub fn explain_edge<P: Pixel>(
    tracker: &mut EdgeTracker,
    img: impl AsImageView<Pixel = P>,
    prior: &Curve,
    mask: Option<&ImageView<'_, u8>>,
) -> Result<EdgeTrace, Error> {
    let img = img.as_view();
    let mut tracer = Tracer::default();
    let result = tracker.run(&img, prior, mask, &mut tracer)?;
    Ok(EdgeTrace {
        result,
        stations: tracer.stations,
    })
}

/// The probe [`explain_edge`] runs with: it measures through [`explain`] and keeps what
/// every station saw.
#[derive(Debug, Default)]
struct Tracer {
    stations: Vec<EdgeStationTrace>,
}

impl Probe for Tracer {
    type Seen = CaliperTrace;

    fn measure<P: Pixel>(
        &mut self,
        cal: &mut Caliper,
        img: &ImageView<'_, P>,
        edges: &mut Vec<MeasureEdge>,
    ) -> (Result<(), RejectReason>, CaliperTrace) {
        let trace = explain(cal, img);
        edges.clear();
        edges.extend_from_slice(&trace.edges);
        (trace.reject.map_or(Ok(()), Err), trace)
    }

    fn station(
        &mut self,
        strip: &MeasureStrip,
        window: (f64, f64),
        seen: CaliperTrace,
        _station: &EdgeStation,
    ) {
        self.stations.push(EdgeStationTrace {
            window: (window.0 as f32, window.1 as f32),
            strip: *strip,
            caliper: seen,
        });
    }
}
