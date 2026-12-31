//! Seeing what a caliper did: [`explain`] traces one measurement, [`explain_model`] traces
//! every caliper of a [`MetrologyModel`] along with its fits, [`explain_ribbon`] traces every
//! station of a [`RibbonTracker`](super::RibbonTracker) run, [`explain_edge`] every station of
//! an [`EdgeTracker`](super::EdgeTracker) run, and [`layout`] places a model's calipers at
//! a fixture pose without measuring.
//!
//! ## Caliper layout
//!
//! [`layout`] returns exactly the placements [`MetrologyModel::apply`] measures at.
//! An overlay can draw each [`Caliper`] from them before an image is available, or for
//! calipers that found no edge.

use vm_primitives::{AsImageView, Error, LevelEdge, Pixel, Similarity2f};

use crate::contrast::ImageScale;

use super::below::AllBelow;
pub use super::edge_track::{EdgeStationTrace, EdgeTrace, explain_edge};
use super::layout::caliper_placements;
pub use super::model::CaliperShape;
use super::model::{measure_placed, on_image};
pub use super::ribbon::{
    RibbonCapTrace, RibbonPassTrace, RibbonStationTrace, RibbonTrace, explain_ribbon,
};
use super::{BelowThreshold, Caliper, MeasureEdge, MetrologyModel, MetrologyResult, RejectReason};

/// Everything one caliper measurement computed, from the sampled profile to the result.
///
/// Built by [`explain`]. The edges carry image coordinates and `t` in pixels; a level's
/// `x` is a profile index in samples, which `spacing` converts to pixels.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[non_exhaustive]
pub struct CaliperTrace {
    /// Distance between profile samples, in pixels, as [`Caliper::spacing`] reports it:
    /// a level's `x · spacing` is its distance along the scan from the first sample.
    pub spacing: f32,
    /// Number of profile samples.
    pub samples: usize,
    /// Number of lines averaged across the scan into each sample.
    pub across: usize,
    /// The response an edge needed to be a candidate, in the unit of `response`:
    /// [`MeasureConfig::threshold`](super::MeasureConfig::threshold) on this image.
    pub threshold: f32,
    /// The averaged profile.
    pub profile: Vec<f32>,
    /// The profile after the Gaussian of
    /// [`ProfileConfig::sigma`](super::ProfileConfig::sigma), which the level methods read.
    pub smoothed: Vec<f32>,
    /// The derivative response, whose peaks are the gradient candidates.
    pub response: Vec<f32>,
    /// The edges that passed threshold, polarity and the obliquity gate, before
    /// [`MeasureConfig::select`](super::MeasureConfig::select); the one crossing of a
    /// [`Locate::MidpointCrossing`](super::Locate::MidpointCrossing).
    pub candidates: Vec<MeasureEdge>,
    /// The level crossings behind the edges, as [`Caliper::levels`] reports them.
    pub levels: Vec<LevelEdge>,
    /// The edges [`Caliper::measure`] returned; empty when it rejected.
    pub edges: Vec<MeasureEdge>,
    /// Why [`Caliper::measure`] rejected, if it did.
    pub reject: Option<RejectReason>,
    /// [`Caliper::below_threshold`]: no edge could pass `threshold` in what was read.
    pub below_threshold: Option<BelowThreshold>,
}

/// Measure with `cal` and keep every intermediate: the profile, its smoothed version and
/// derivative, the candidates, the level crossings, the edges and the rejection.
///
/// The edges and the rejection are exactly what [`Caliper::measure`] returns for the same
/// caliper and image, and the call leaves the caliper's later measurements unchanged.
/// It allocates the trace and recomputes the smoothed profile and response, so it
/// belongs off the hot path: in a tool that shows why a caliper failed, not in the loop
/// that measures.
///
/// # Example
/// ```
/// use vision_metrology::measure::diagnostics::explain;
/// use vision_metrology::measure::{Caliper, MeasureConfig, MeasureRect, RejectReason};
/// use vision_metrology::{Image, Point2f};
///
/// let flat = Image::from_vec(64, 64, vec![128u8; 64 * 64]).unwrap();
/// let rect = MeasureRect {
///     center: Point2f::new(32.0, 32.0),
///     angle: 0.0,
///     half_len: 20.0,
///     half_width: 4.0,
/// };
/// let mut cal = Caliper::rect(rect, MeasureConfig::default())?;
/// let trace = explain(&mut cal, &flat.as_view());
/// assert_eq!(trace.reject, Some(RejectReason::NoEdge));
/// assert_eq!(trace.samples, 41);
/// // Nothing anywhere near the threshold: the response is flat.
/// assert!(trace.response.iter().all(|r| r.abs() < trace.threshold));
/// # Ok::<(), vision_metrology::Error>(())
/// ```
pub fn explain<P: Pixel>(cal: &mut Caliper, img: impl AsImageView<Pixel = P>) -> CaliperTrace {
    let img = img.as_view();
    explain_input(
        cal,
        super::caliper::Input {
            image: &img,
            mask: None,
        },
    )
}

pub(super) fn explain_input<P: Pixel>(
    cal: &mut Caliper,
    img: super::caliper::Input<'_, P>,
) -> CaliperTrace {
    let (edges, reject) = match cal.measure_input(img) {
        Ok(edges) => (edges.to_vec(), None),
        Err(reason) => (Vec::new(), Some(reason)),
    };
    let below_threshold = cal.below_threshold();
    let (smoothed, response) = cal.smoothed_and_response();
    CaliperTrace {
        spacing: cal.spacing(),
        samples: cal.profile().len(),
        across: cal.across(),
        threshold: cal.threshold(),
        profile: cal.profile().to_vec(),
        smoothed,
        response,
        candidates: cal.candidates().collect(),
        levels: cal.levels().to_vec(),
        edges,
        reject,
        below_threshold,
    }
}

/// One object of a [`MetrologyModel`], measured and explained: its fit and, for each of
/// its calipers, where the caliper sat and what it computed.
///
/// Built by [`explain_model`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ObjectTrace {
    /// What [`MetrologyModel::apply`] returns for this object: the fit and its hits, or
    /// why it could not be measured.
    pub result: Result<MetrologyResult, Error>,
    /// Each caliper, in caliper order: where it sat and what it computed. Empty when
    /// the object cannot be measured on any image: fewer than 2 calipers, a shape or a
    /// caliper without a length, or settings that [`Caliper::set_config`] refuses.
    pub calipers: Vec<CaliperDiagnostics>,
    /// [`MetrologyModel::below_threshold`] of this object.
    pub below_threshold: Option<BelowThreshold>,
}

/// One caliper of an [`ObjectTrace`]: its placement and its trace.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CaliperDiagnostics {
    /// Where the caliper sat: the entry [`layout`] returns for it.
    pub placement: CaliperShape,
    /// What it computed. The caliper hit when the trace has edges; its first edge is
    /// the one the fit used.
    pub trace: CaliperTrace,
}

/// Measure every object of `model` at `fixture` and keep each caliper's trace: one entry
/// per object, in [`MetrologyModel::objects`] order.
///
/// It is [`MetrologyModel::apply`] and [`explain`] in one pass. Each caliper is placed by
/// the same code and measured once, through [`explain`]; its first edge goes to the fit
/// exactly as in `apply`, so `result` is what `apply` returns for the same model, image
/// and fixture. Like `explain`, it allocates every trace, so it belongs in a tool that
/// shows why a model measured what it did, not in the inspection loop.
///
/// # Example
/// ```
/// use vision_metrology::measure::diagnostics::explain_model;
/// use vision_metrology::measure::{MetrologyModel, MetrologyObject, MetrologyShape};
/// use vision_metrology::{Image, Point2f, Similarity2f};
///
/// // A bright disc of radius 30, anti-aliased, on a dark 128 × 128 image.
/// let data: Vec<u8> = (0..128 * 128)
///     .map(|i| {
///         let (x, y) = ((i % 128) as f32 - 64.0, (i / 128) as f32 - 64.0);
///         let cover = (30.5 - (x * x + y * y).sqrt()).clamp(0.0, 1.0);
///         (20.0 + 180.0 * cover).round() as u8
///     })
///     .collect();
/// let img = Image::from_vec(128, 128, data).unwrap();
///
/// let mut model = MetrologyModel::new();
/// model.add(MetrologyObject::new(MetrologyShape::Circle {
///     center: Point2f::new(64.0, 64.0),
///     radius: 30.0,
///     arc: None,
/// })).expect("an object that can be measured");
/// let traces = explain_model(&model, &img.as_view(), &Similarity2f::identity());
/// let object = &traces[0];
/// assert_eq!(object.calipers.len(), 32);
/// let hits = object.calipers.iter().filter(|c| c.trace.reject.is_none()).count();
/// assert_eq!(hits, object.result.as_ref().unwrap().hits.len());
/// ```
pub fn explain_model<P: Pixel>(
    model: &MetrologyModel,
    img: impl AsImageView<Pixel = P>,
    fixture: &Similarity2f,
) -> Vec<ObjectTrace> {
    let img = img.as_view();
    let mut cal: Option<Caliper> = None;
    let mut points = Vec::new();
    let mut scale = ImageScale::default();
    model
        .objects()
        .iter()
        .map(|obj| {
            let obj = &on_image(obj, &img, &mut scale);
            let placements = match caliper_placements(obj, fixture) {
                Ok(placements) => placements,
                Err(e) => {
                    return ObjectTrace {
                        result: Err(e),
                        calipers: Vec::new(),
                        below_threshold: None,
                    };
                }
            };
            let cal = cal.get_or_insert_with(Caliper::idle);
            let mut traces = Vec::with_capacity(placements.len());
            let mut below = AllBelow::default();
            let result = measure_placed(cal, obj, &placements, &mut points, &mut below, |cal| {
                let trace = explain(cal, img);
                let hit = trace.edges.first().copied();
                traces.push(trace);
                hit
            });
            let calipers = placements
                .into_iter()
                .zip(traces)
                .map(|(placement, trace)| CaliperDiagnostics { placement, trace })
                .collect();
            ObjectTrace {
                result,
                calipers,
                below_threshold: below.get(),
            }
        })
        .collect()
}

/// One caliper's placement, addressed by which object and which caliper within
/// it produced it.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct CaliperPlacement {
    /// Index into [`MetrologyModel::objects`] — matches [`MetrologyModel::apply`]'s
    /// result order.
    pub object_index: usize,
    /// Index of this caliper within its object, `0..object.n_calipers`.
    pub caliper_index: usize,
    /// The placed geometry — a rectangle (lines and straight sides) or a radial caliper
    /// (circles, ellipses and round ends).
    pub shape: CaliperShape,
}

/// Every caliper placement for `model`'s objects, mapped through `fixture`.
///
/// `fixture` is normally `ShapeMatch::reference_pose` — the same value
/// [`MetrologyModel::apply`] takes. There is one entry per object, in the order of
/// [`MetrologyModel::objects`], with its placements in caliper order.
/// `layout(..).into_iter().flatten().flatten()` runs over the calipers of all objects that
/// have a place.
///
/// # Errors
/// An entry is an [`Error::InvalidConfig`] when its object cannot be placed: it has too few
/// calipers, a shape or a caliper without a length, or no room between the corners.
/// [`MetrologyModel::apply`] returns the same error for it.
///
/// # Example
/// ```
/// use vision_metrology::measure::diagnostics::{layout, CaliperShape};
/// use vision_metrology::measure::{MetrologyModel, MetrologyObject, MetrologyShape};
/// use vision_metrology::{Point2f, Similarity2f};
///
/// let mut model = MetrologyModel::new();
/// model.add(MetrologyObject::new(MetrologyShape::Circle {
///     center: Point2f::new(0.0, 0.0),
///     radius: 20.0,
///     arc: None,
/// })).expect("an object that can be measured");
///
/// let placements = layout(&model, &Similarity2f::identity());
/// assert_eq!(placements.len(), 1);
/// let circle = placements[0].as_ref().expect("a circle has a place for its calipers");
/// assert_eq!(circle.len(), 32); // MetrologyObject::new's default n_calipers
/// assert!(matches!(circle[0].shape, CaliperShape::Radial(_)));
/// ```
pub fn layout(
    model: &MetrologyModel,
    fixture: &Similarity2f,
) -> Vec<Result<Vec<CaliperPlacement>, Error>> {
    let place = |(object_index, obj)| {
        let shapes = caliper_placements(obj, fixture)?.into_iter().enumerate();
        Ok(shapes
            .map(|(caliper_index, shape)| CaliperPlacement {
                object_index,
                caliper_index,
                shape,
            })
            .collect())
    };
    model.objects().iter().enumerate().map(place).collect()
}

#[cfg(test)]
mod explain_tests {
    use std::num::NonZeroUsize;

    use super::{CaliperTrace, explain};
    use crate::measure::{
        Caliper, Derivative, Locate, MeasureArc, MeasureConfig, MeasureEdge, MeasureRadial,
        MeasureRect, MeasureStrip, OffImage, ProfileConfig, RejectReason,
    };
    use vm_primitives::{EdgePolarity, Image, ImageView, Point2f, SubpixRefine};

    /// A bright bar on columns 30..60 and an anti-aliased disc of radius 25 centred at
    /// (140, 48), on a dark 192 × 96 image.
    fn scene() -> Image<u8> {
        let (w, h) = (192usize, 96usize);
        let data = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32, (i / w) as f32);
                let disc = (25.5 - (x - 140.0).hypot(y - 48.0)).clamp(0.0, 1.0);
                let bar = if (30.0..60.0).contains(&x) { 1.0 } else { 0.0 };
                (20.0 + 180.0 * f32::max(disc, bar)).round() as u8
            })
            .collect();
        Image::from_vec(w, h, data).expect("valid image")
    }

    /// Every placement, each over the scene's features, and two that reject.
    fn calipers(cfg: MeasureConfig) -> Vec<Caliper> {
        let strip = |start: (f32, f32), end: (f32, f32), samples, across| MeasureStrip {
            start: Point2f::new(start.0, start.1),
            end: Point2f::new(end.0, end.1),
            half_width: 3.0,
            samples: NonZeroUsize::new(samples),
            across: NonZeroUsize::new(across),
        };
        let rect = |cx, half_len| MeasureRect {
            center: Point2f::new(cx, 48.0),
            angle: 0.1,
            half_len,
            half_width: 6.0,
        };
        vec![
            Caliper::rect(rect(45.0, 30.0), cfg).expect("a valid caliper"),
            Caliper::rect(rect(32.0, 12.0), cfg).expect("a valid caliper"),
            Caliper::strip(strip((8.0, 40.0), (88.0, 44.0), 161, 7), cfg).expect("a valid caliper"),
            Caliper::strip(strip((-4.0, 40.0), (50.0, 40.0), 55, 1), cfg).expect("a valid caliper"),
            Caliper::radial(
                MeasureRadial {
                    center: Point2f::new(140.0, 48.0),
                    radius: 25.0,
                    angle: 0.7,
                    half_len: 12.0,
                    half_width: 4.0,
                },
                cfg,
            )
            .expect("a valid caliper"),
            Caliper::arc(
                MeasureArc {
                    center: Point2f::new(45.0, 48.0),
                    radius: 30.0,
                    angle_start: -0.6,
                    angle_extent: 1.2,
                    half_width: 3.0,
                },
                cfg,
            )
            .expect("a valid caliper"),
            Caliper::rect(rect(100.0, 8.0), cfg).expect("a valid caliper"),
        ]
    }

    /// Every way of locating an edge, on the default profile and on another.
    fn configs() -> Vec<MeasureConfig> {
        let nz = |n| NonZeroUsize::new(n).expect("nonzero");
        let central = MeasureConfig {
            max_obliquity: 40f32.to_radians(),
            profile: ProfileConfig {
                derivative: Derivative::SmoothThenCentral { radius_px: 3.0 },
                off_image: OffImage::Reject,
                step: 0.5,
                ..ProfileConfig::default()
            },
            ..MeasureConfig::default()
        };
        [
            Locate::default(),
            Locate::GradientPeak {
                refine: SubpixRefine::Centroid { radius: 2 },
            },
            Locate::MidpointCrossing {
                endpoint_samples: nz(3),
                min_contrast: 5.0,
            },
            HALF_CONTRAST,
        ]
        .into_iter()
        .flat_map(|locate| {
            [MeasureConfig::default(), central].map(|cfg| MeasureConfig { locate, ..cfg })
        })
        .collect()
    }

    const HALF_CONTRAST: Locate = Locate::HalfContrast {
        flank_near_px: 3.0,
        flank_far_px: 8.0,
        tol_px: 0.01,
        max_iter: NonZeroUsize::new(5).unwrap(),
        min_contrast: 0.0,
    };

    type Bits = (u32, u32, u32, u32, EdgePolarity);

    fn bits(edges: &[MeasureEdge]) -> Vec<Bits> {
        edges
            .iter()
            .map(|e| {
                let f = f32::to_bits;
                (f(e.p.x), f(e.p.y), f(e.t), f(e.amplitude), e.polarity)
            })
            .collect()
    }

    fn measured(cal: &mut Caliper, img: &ImageView<'_, u8>) -> Result<Vec<Bits>, RejectReason> {
        cal.measure(img).map(bits)
    }

    /// The trace's edges and rejection are `measure`'s, to the bit, for every placement
    /// and every way of locating an edge; and explaining changes no later measurement.
    #[test]
    fn the_trace_is_what_measure_returns() {
        let img = scene();
        let view = img.as_view();
        let (mut found, mut rejected) = (0, 0);
        for cfg in configs() {
            let fresh = calipers(cfg);
            let traced = calipers(cfg);
            for (mut a, mut b) in fresh.into_iter().zip(traced) {
                let want = measured(&mut a, &view);
                let trace = explain(&mut b, view);
                let got = match trace.reject {
                    None => Ok(bits(&trace.edges)),
                    Some(reason) => Err(reason),
                };
                assert_eq!(got, want, "{cfg:?}");
                assert!(trace.reject.is_some() || !trace.edges.is_empty());
                assert_eq!(measured(&mut b, &view), want, "after explain: {cfg:?}");
                assert_eq!(explain(&mut b, view), trace, "explaining twice: {cfg:?}");
                match want {
                    Ok(_) => found += 1,
                    Err(_) => rejected += 1,
                }
            }
        }
        assert!(
            found > 25 && rejected > 10,
            "found {found}, rejected {rejected}"
        );
    }

    fn rect_on_the_bar(locate: Locate) -> Caliper {
        Caliper::rect(
            MeasureRect {
                center: Point2f::new(45.0, 48.0),
                angle: 0.0,
                half_len: 30.0,
                half_width: 6.0,
            },
            MeasureConfig {
                locate,
                ..MeasureConfig::default()
            },
        )
        .expect("a valid caliper")
    }

    /// Scanning x = 15..75 across the bar (columns 30..60): the response peaks at both
    /// sides, the candidates are those peaks, and nothing is level-located.
    #[test]
    fn the_trace_holds_the_profile_response_and_candidates() {
        let img = scene();
        let mut cal = rect_on_the_bar(Locate::default());
        let t: CaliperTrace = explain(&mut cal, img.as_view());
        assert_eq!((t.samples, t.across, t.spacing), (61, 13, 1.0));
        assert_eq!(t.threshold, 5.0);
        assert_eq!(t.profile.len(), 61);
        assert_eq!(t.smoothed.len(), 61);
        assert_eq!(t.response.len(), 61);
        assert_eq!(t.profile[0], 20.0);
        assert_eq!(t.profile[30], 200.0);
        // Sample i is at x = 15 + i: the edges at 29.5 and 59.5 are samples 14.5 and 44.5.
        let (imax, _) = t
            .response
            .iter()
            .enumerate()
            .fold((0, f32::MIN), |b, (i, &r)| if r > b.1 { (i, r) } else { b });
        assert!(imax == 14 || imax == 15, "rising peak at {imax}");
        assert_eq!(t.candidates.len(), 2);
        assert_eq!(t.candidates, t.edges, "`All` keeps every candidate");
        assert!((t.edges[0].p.x - 29.5).abs() < 0.05 && (t.edges[1].p.x - 59.5).abs() < 0.05);
        assert!(t.levels.is_empty());
        assert_eq!(t.reject, None);

        let mut half = rect_on_the_bar(HALF_CONTRAST);
        let t = explain(&mut half, img.as_view());
        assert_eq!(t.levels.len(), 2);
        assert_eq!(t.levels[0].x * t.spacing + 15.0, t.edges[0].p.x);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn a_trace_serializes() {
        let img = scene();
        let mut cal = rect_on_the_bar(Locate::default());
        let t = explain(&mut cal, img.as_view());
        let v = serde_json::to_value(&t).expect("serializable");
        assert_eq!(v["samples"], 61);
        assert_eq!(v["edges"][0]["polarity"], "Rising");
        assert_eq!(v["reject"], serde_json::Value::Null);
        assert_eq!(v["profile"].as_array().map(Vec::len), Some(61));

        let flat = Image::from_vec(96, 96, vec![128u8; 96 * 96]).expect("valid");
        let t = explain(&mut cal, flat.as_view());
        assert_eq!(
            serde_json::to_value(&t).expect("serializable")["reject"],
            "NoEdge"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{CaliperShape, explain, explain_model, layout};
    use crate::measure::{Caliper, MetrologyModel, MetrologyObject, MetrologyShape};
    use core::f32::consts::{FRAC_PI_2, TAU};
    use vm_primitives::{Image, Point2f, Similarity2f, Vec2f};

    fn placed(shape: MetrologyShape, n_calipers: usize, at: &Similarity2f) -> Vec<CaliperShape> {
        let mut model = MetrologyModel::new();
        model
            .add(MetrologyObject {
                n_calipers,
                ..MetrologyObject::new(shape)
            })
            .expect("an object that can be measured");
        let calipers = layout(&model, at).remove(0).expect("a place");
        calipers.into_iter().map(|c| c.shape).collect()
    }

    /// `(center, radius, angle, half_len, half_width)`, the radius 0 for a rect.
    fn numbers(c: &CaliperShape) -> (Point2f, f32, f32, f32, f32) {
        match *c {
            CaliperShape::Rect(r) => (r.center, 0.0, r.angle, r.half_len, r.half_width),
            CaliperShape::Radial(r) => (r.center, r.radius, r.angle, r.half_len, r.half_width),
        }
    }

    #[test]
    fn calipers_stand_across_the_nominal_outline() {
        let still = Similarity2f::identity();
        let line = MetrologyShape::Line {
            a: Point2f::new(0.0, 0.0),
            b: Point2f::new(10.0, 0.0),
        };
        for (i, c) in placed(line, 3, &still).iter().enumerate() {
            let (center, _, angle, half_len, half_width) = numbers(c);
            assert!((center - Point2f::new(5.0 * i as f32, 0.0)).norm() < 1e-4);
            assert!((angle.abs() - FRAC_PI_2).abs() < 1e-4, "across the line");
            assert_eq!((half_len, half_width), (10.0, 5.0), "the defaults");
        }
        let center = Point2f::new(50.0, 50.0);
        let circle = MetrologyShape::Circle {
            center,
            radius: 20.0,
            arc: None,
        };
        // Radial calipers about the circle's own centre; the last does not repeat the first.
        for (i, c) in placed(circle, 4, &still).iter().enumerate() {
            let (at, radius, angle, ..) = numbers(c);
            assert_eq!((at, radius), (center, 20.0));
            assert!((angle - TAU * i as f32 / 4.0).abs() < 1e-4);
        }
        // At equal arc length on an ellipse: 200 short chords between them differ by little.
        let ellipse = MetrologyShape::Ellipse {
            center,
            semi_axes: Vec2f::new(40.0, 20.0),
            angle: 0.0,
        };
        let on: Vec<Point2f> = placed(ellipse, 200, &still)
            .iter()
            .map(numbers)
            .map(|(c, r, a, ..)| c + Vec2f::new(a.cos(), a.sin()) * r)
            .collect();
        assert!(
            (on[0] - Point2f::new(90.0, 50.0)).norm() < 1e-3,
            "{:?}",
            on[0]
        );
        for (i, p) in on.iter().enumerate() {
            let (x, y) = ((p.x - 50.0) / 40.0, (p.y - 50.0) / 20.0);
            assert!(
                (x.hypot(y) - 1.0).abs() < 1e-5,
                "{p:?} is not on the ellipse"
            );
            // Its perimeter is 193.769 px (Ramanujan's second formula).
            let chord = (on[(i + 1) % 200] - p).norm();
            assert!(
                (chord - 193.769 / 200.0).abs() < 1e-3,
                "chord {i} is {chord}"
            );
        }
    }

    /// A fixture moves, turns and scales each caliper with the part, its reach included.
    #[test]
    fn a_fixture_carries_the_calipers_of_every_shape() {
        let center = Point2f::new(30.0, -10.0);
        let (angle, turn, scale) = (0.3, 0.7f32, 1.5f32);
        let fixture = Similarity2f::new(Vec2f::new(100.0, 200.0), turn, scale);
        for shape in [
            MetrologyShape::Line {
                a: center,
                b: Point2f::new(80.0, 40.0),
            },
            MetrologyShape::Circle {
                center,
                radius: 30.0,
                arc: Some((0.5, 1.0)),
            },
            MetrologyShape::Ellipse {
                center,
                semi_axes: Vec2f::new(60.0, 40.0),
                angle,
            },
            MetrologyShape::Rectangle {
                center,
                half_size: Vec2f::new(60.0, 40.0),
                angle,
            },
            MetrologyShape::Slot {
                center,
                half_length: 40.0,
                radius: 30.0,
                angle,
            },
        ] {
            let nominal = placed(shape, 13, &Similarity2f::identity());
            for (a, b) in nominal.iter().zip(&placed(shape, 13, &fixture)) {
                let ((c0, r0, a0, l0, w0), (c1, r1, a1, l1, w1)) = (numbers(a), numbers(b));
                let turned = (a1 - a0 - turn).sin().abs() + 1.0 - (a1 - a0 - turn).cos();
                let grown = [(r0, r1), (l0, l1), (w0, w1)].map(|(a, b)| (b - scale * a).abs());
                assert!(
                    (c1 - fixture * c0).norm() < 1e-3 && turned < 1e-5 && grown < [1e-3; 3],
                    "{a:?} at the fixture is {b:?}"
                );
            }
        }
    }

    /// The traced model is `apply`'s, object by object, failures included. Each caliper's trace
    /// is `explain` of a caliper where `layout` puts it, and the hits are the first edges.
    #[test]
    fn explain_model_is_apply_with_every_caliper_traced() {
        // A disc of radius 25 centred at (60, 60) and a bar on columns 130..160.
        let img = Image::from_fn(192, 128, |x, y| {
            let disc = 25.5 - (x as f32 - 60.0).hypot(y as f32 - 60.0);
            let bar = if (130..160).contains(&x) { 1.0 } else { 0.0 };
            (20.0 + 180.0 * disc.clamp(bar, 1.0)).round() as u8
        });
        let fixture = Similarity2f::new(Vec2f::new(10.0, 10.0), 0.0, 1.0);
        let object = |shape, n_calipers| MetrologyObject {
            n_calipers,
            caliper_half_len: 6.0,
            ..MetrologyObject::new(shape)
        };
        let circle = MetrologyShape::Circle {
            center: Point2f::new(50.0, 50.0),
            radius: 25.0,
            arc: None,
        };
        let upright = |x| MetrologyShape::Line {
            a: Point2f::new(x, 20.0),
            b: Point2f::new(x, 90.0),
        };
        // The disc's rim; the bar's left edge; and flat ground, where nothing can be fitted.
        let mut model = MetrologyModel::new();
        for obj in [
            object(circle, 24),
            object(upright(119.5), 8),
            object(upright(168.0), 2),
        ] {
            model.add(obj).expect("an object that can be measured");
        }
        let traces = explain_model(&model, img.as_view(), &fixture);
        let applied = model.apply(img.as_view(), &fixture);
        let places = layout(&model, &fixture);
        for (i, trace) in traces.iter().enumerate() {
            assert_eq!(trace.result, applied[i], "object {i}");
            let at: Vec<_> = trace.calipers.iter().map(|c| c.placement).collect();
            let want = places[i].iter().flatten().map(|p| p.shape);
            assert_eq!(at, want.collect::<Vec<_>>(), "object {i}");
            let cfg = model.objects()[i].measure;
            for caliper in &trace.calipers {
                let alone = match caliper.placement {
                    CaliperShape::Rect(r) => Caliper::rect(r, cfg),
                    CaliperShape::Radial(r) => Caliper::radial(r, cfg),
                };
                let alone = explain(&mut alone.expect("a valid caliper"), img.as_view());
                assert_eq!(caliper.trace, alone);
            }
            if let Ok(result) = &trace.result {
                let firsts = trace.calipers.iter().filter_map(|c| c.trace.edges.first());
                assert_eq!(result.hits, firsts.copied().collect::<Vec<_>>());
            }
        }
        let hits = |i: usize| traces[i].result.as_ref().ok().map(|r| r.hits.len());
        assert_eq!([0, 1, 2].map(hits), [Some(24), Some(8), None]);
        assert!(traces[2].calipers.iter().all(|c| c.trace.reject.is_some()));
        assert_eq!(traces[2].calipers.len(), 2);
    }
}
