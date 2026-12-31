//! Seeing why a ribbon tracker measured what it did: [`explain_ribbon`] runs the tracker once
//! through a probe that keeps every station's evidence.

use vm_primitives::{AsImageView, Error, ImageView, Pixel, Point2f, Vec2f};

use super::RibbonTracker;
use super::cap::{CapCore, RibbonCap, RibbonCapReject};
use super::ends::Side;
use super::result::{RibbonHit, RibbonReject, RibbonWall, TrackedRibbon};
use super::run::{Outcome, Pose, Probe};
use crate::curve::Curve;
use crate::measure::caliper::Input;
use crate::measure::diagnostics::{CaliperTrace, explain_input};
use crate::measure::{Caliper, MeasureEdge, MeasureStrip, RejectReason};

/// A ribbon tracker's run, explained: its result, and each station's evidence in every
/// tracking pass and in the final stage.
///
/// Built by [`explain_ribbon`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[non_exhaustive]
pub struct RibbonTrace {
    /// What [`RibbonTracker::track`] returns for the same config, image and prior, to the
    /// bit.
    pub result: TrackedRibbon,
    /// One entry per tracking pass, parallel to `result.track.passes`.
    pub passes: Vec<RibbonPassTrace>,
    /// The final stage's stations, parallel to `result.samples`: the same points, normals
    /// and hits, with each station's window, strip and caliper trace beside them.
    pub measure: Vec<RibbonStationTrace>,
    /// The start's rim search, when [`RibbonConfig::ends`](super::RibbonConfig::ends) is set
    /// and the start had an end station: its rays' evidence beside
    /// `result.ends`' start.
    pub start_cap: Option<RibbonCapTrace>,
    /// The end's rim search, as `start_cap`.
    pub end_cap: Option<RibbonCapTrace>,
}

/// One end's rim search, explained: the rays it swept and the evidence on each.
///
/// The rays leave `center`; ray `k` of `rays` is at angle `a = πk/(rays − 1)`, in
/// direction `−cos(a)·u + sin(a)·outward`, where `u` runs along the chord from the
/// station's `−n` wall to its `+n` wall. When the walls' geometry was rejected
/// ([`RibbonCapReject::Geometry`]) the geometry is zero and the arrays are empty.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[non_exhaustive]
pub struct RibbonCapTrace {
    /// The final-stage station whose walls the rim starts from.
    pub station: usize,
    /// The middle of the chord between the walls' points.
    pub center: Point2f,
    /// The unit normal of the chord on the ribbon's outward side.
    pub outward: Vec2f,
    /// Half the chord's length, in pixels.
    pub half_chord: f32,
    /// The number of rays.
    pub rays: usize,
    /// Each ray's sample radii from `center`, in pixels.
    pub radii: Vec<f32>,
    /// Ray-major, `rays × radii.len()`: the derivative along each ray, in input units per
    /// pixel, signed so that the ribbon's edge is positive; 0 where `evidence` is false.
    pub response: Vec<f32>,
    /// Whether each sample was evidence: valid, and, where positive, on the slope of a
    /// peak the invalid samples do not hide.
    pub evidence: Vec<bool>,
    /// What the end stage made of it, as in [`RibbonEnd::cap`](super::RibbonEnd::cap).
    pub cap: Result<RibbonCap, RibbonCapReject>,
}

/// One tracking pass, explained: what each station saw, and what the solve made of it.
///
/// Every vector has one entry per station, in station order. The pass's support,
/// rejections and [`RibbonSolve`](super::RibbonSolve) are the same entry of
/// `result.track.passes`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[non_exhaustive]
pub struct RibbonPassTrace {
    /// Each station where the pass measured it, before the pass moved it. A hit's
    /// `offset` is the station's observation.
    pub stations: Vec<RibbonStationTrace>,
    /// The weight each observation carried in the pass's last solve, after the robust
    /// loss: 0 at a rejected station, and at every station when the pass found too few
    /// pairs to solve.
    pub weights: Vec<f32>,
    /// The correction the pass applied to each station, in pixels along its normal; 0
    /// everywhere when it did not solve. It is the solved correction times
    /// [`RibbonSolve::step_scale`](super::RibbonSolve::step_scale), so its largest magnitude
    /// is [`RibbonSolve::correction_max`](super::RibbonSolve::correction_max).
    pub corrections: Vec<f32>,
}

/// One station's measurement, explained: where its strip lay, everything the strip's
/// caliper computed, and the pair or the gate that rejected every pair.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[non_exhaustive]
pub struct RibbonStationTrace {
    /// The station.
    pub point: Point2f,
    /// The unit tangent there, towards the curve's end.
    pub tangent: Vec2f,
    /// The unit normal, `tangent.perp()`: the strip scans along it, and offsets are signed
    /// along it.
    pub normal: Vec2f,
    /// The offsets `(lo, hi)`, in pixels along the normal, that a pair's midpoint had to
    /// fall in: the stage's `±max_offset`, stopped short of the centre of curvature on a
    /// bend's concave side.
    pub window: (f32, f32),
    /// The strip the caliper measured: through the station, along its normal, from `−n`
    /// to `+n`.
    pub strip: MeasureStrip,
    /// Everything the strip's caliper computed. Its `edges` are the edges, of either
    /// polarity, that the gates paired, together with any in border fill, which the
    /// tracker drops before pairing; its `reject` is the reason in
    /// [`RibbonReject::Caliper`].
    pub caliper: CaliperTrace,
    /// The ribbon's pair, or the gate that rejected every pair.
    pub hit: Result<RibbonHit, RibbonReject>,
    /// The one wall of a [`RibbonReject::OneSided`] station, as in
    /// [`RibbonSample::wall`](super::RibbonSample::wall).
    pub wall: Option<RibbonWall>,
    /// The coupled path's margin at the station, as in
    /// [`RibbonSample::margin`](super::RibbonSample::margin): with coupled pairing, at a
    /// station with a wall; `None` otherwise.
    pub margin: Option<f32>,
}

/// Track the ribbon on `img` from `prior` as [`RibbonTracker::track`] does, and keep each
/// station's evidence: its strip, its caliper's trace and its pair or rejection, in every
/// tracking pass and in the final stage, with each pass's robust weights and corrections.
///
/// It runs the tracker once, through the same code as `track`, and measures each strip
/// through the diagnostic caliper, whose edges and rejection are
/// [`Caliper::measure`]'s to the bit. Its `result` is therefore what `track` returns for
/// the same arguments, and the tracker's later results are unchanged. It
/// fails as `track` does. It allocates a [`CaliperTrace`] per station and pass, so it
/// belongs in a tool that shows why a ribbon measured what it did, not in the inspection
/// loop.
///
/// # Example
/// ```
/// use vision_metrology::curve::Curve;
/// use vision_metrology::measure::diagnostics::explain_ribbon;
/// use vision_metrology::measure::{RibbonConfig, RibbonReject, RibbonTracker, RejectReason};
/// use vision_metrology::{Image, Point2f};
///
/// // A vertical light ribbon 40 px wide, centred on x = 100, that ends at y = 100.
/// let (w, h) = (200usize, 160usize);
/// let data: Vec<u8> = (0..w * h)
///     .map(|i| {
///         let (x, y) = ((i % w) as f32, (i / w) as f32);
///         let across = (x + 0.5 - 80.0).clamp(0.0, 1.0) - (x + 0.5 - 120.0).clamp(0.0, 1.0);
///         let cover = if y < 100.0 { across } else { 0.0 };
///         (40.0 + 160.0 * cover).round() as u8
///     })
///     .collect();
/// let img = Image::from_vec(w, h, data).unwrap();
/// let prior = Curve::open(vec![Point2f::new(94.0, 20.0), Point2f::new(94.0, 140.0)]).unwrap();
///
/// let mut tracker = RibbonTracker::new(RibbonConfig::default()).unwrap();
/// let trace = explain_ribbon(&mut tracker, &img.as_view(), &prior, None).unwrap();
/// assert_eq!(trace.result, tracker.track(&img.as_view(), &prior, None).unwrap());
///
/// // Past the ribbon's end, the last station's strip found no edge at all...
/// let last = trace.measure.last().unwrap();
/// assert_eq!(last.hit, Err(RibbonReject::Caliper(RejectReason::NoEdge)));
/// assert_eq!(last.caliper.reject, Some(RejectReason::NoEdge));
/// // ...and in the first pass it carried no weight in the solve.
/// assert_eq!(trace.passes[0].weights.last(), Some(&0.0));
/// ```
pub fn explain_ribbon<P: Pixel>(
    tracker: &mut RibbonTracker,
    img: impl AsImageView<Pixel = P>,
    prior: &Curve,
    mask: Option<&ImageView<'_, u8>>,
) -> Result<RibbonTrace, Error> {
    let img = img.as_view();
    let mut tracer = Tracer::default();
    let result = tracker.run(&img, prior, mask, &mut tracer)?;
    Ok(RibbonTrace {
        result,
        passes: tracer.passes,
        measure: tracer.measure,
        start_cap: tracer.start_cap,
        end_cap: tracer.end_cap,
    })
}

/// The probe [`explain_ribbon`] runs with: it measures through the diagnostic caliper and keeps
/// what every station and pass did.
#[derive(Debug, Default)]
struct Tracer {
    passes: Vec<RibbonPassTrace>,
    measure: Vec<RibbonStationTrace>,
    start_cap: Option<RibbonCapTrace>,
    end_cap: Option<RibbonCapTrace>,
}

impl Probe for Tracer {
    type Seen = CaliperTrace;

    fn measure<P: Pixel>(
        &mut self,
        cal: &mut Caliper,
        img: Input<'_, P>,
        edges: &mut Vec<MeasureEdge>,
    ) -> (Result<(), RejectReason>, CaliperTrace) {
        let trace = explain_input(cal, img);
        edges.clear();
        edges.extend_from_slice(&trace.edges);
        (trace.reject.map_or(Ok(()), Err), trace)
    }

    fn station(
        &mut self,
        pass: Option<usize>,
        _i: usize,
        pose: &Pose,
        strip: &MeasureStrip,
        seen: CaliperTrace,
        out: &Outcome,
    ) {
        let v = |[x, y]: [f64; 2]| Vec2f::new(x as f32, y as f32);
        let station = RibbonStationTrace {
            point: Point2f::new(pose.point[0] as f32, pose.point[1] as f32),
            tangent: v(pose.tangent),
            normal: v(pose.normal),
            window: (pose.window.0 as f32, pose.window.1 as f32),
            strip: *strip,
            caliper: seen,
            hit: out.hit,
            wall: out.wall,
            margin: out.margin,
        };
        let Some(pass) = pass else {
            self.measure.push(station);
            return;
        };
        // Passes run in order, and each reports its stations before it solves.
        if pass == self.passes.len() {
            self.passes.push(RibbonPassTrace {
                stations: Vec::new(),
                weights: Vec::new(),
                corrections: Vec::new(),
            });
        }
        if let Some(p) = self.passes.get_mut(pass) {
            p.stations.push(station);
        }
    }

    fn cap(
        &mut self,
        side: Side,
        station: usize,
        core: &CapCore,
        cap: &Result<RibbonCap, RibbonCapReject>,
    ) {
        let fan = core.fan.unwrap_or_default();
        let p = |[x, y]: [f64; 2]| (x as f32, y as f32);
        let ((cx, cy), (ox, oy)) = (p(fan.center), p(fan.outward));
        let traced = RibbonCapTrace {
            station,
            center: Point2f::new(cx, cy),
            outward: Vec2f::new(ox, oy),
            half_chord: fan.half_chord as f32,
            rays: fan.rays,
            radii: (0..fan.bins)
                .map(|j| (j as f64 * fan.step) as f32)
                .collect(),
            response: if core.fan.is_some() {
                core.resp.clone()
            } else {
                Vec::new()
            },
            evidence: if core.fan.is_some() {
                core.valid.clone()
            } else {
                Vec::new()
            },
            cap: cap.clone(),
        };
        match side {
            Side::Start => self.start_cap = Some(traced),
            Side::End => self.end_cap = Some(traced),
        }
    }

    fn solved(&mut self, pass: usize, weights: &[f64], corrections: &[f64]) {
        if let Some(p) = self.passes.get_mut(pass) {
            p.weights = weights.iter().map(|&w| w as f32).collect();
            p.corrections = corrections.iter().map(|&c| c as f32).collect();
        }
    }
}
