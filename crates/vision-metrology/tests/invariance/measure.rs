//! Calipers, metrology models, and the edge and bead trackers.

use std::num::NonZeroUsize;

use vision_metrology::curve::Curve;
use vision_metrology::fit::RobustLoss;
use vision_metrology::measure::diagnostics::{
    CaliperShape, explain, explain_bead, explain_bead_with_mask, explain_edge, explain_model,
    layout,
};
use vision_metrology::measure::*;
use vision_metrology::{EdgePolarity, Image, Isometry2f, Point2f, Similarity2f, Vec2f};

use crate::relations::*;
use crate::scenes::{BEAD, BEAD_ENDS, BEAD_WIDTH, PART, bead_line};

const PIXELS: Claim =
    No("its kernel and its reach are numbers of pixels, whatever the scene's size");

// Placements on the scenes. The part's upright and its hole: see `scenes.rs`.
const ACROSS: ((f32, f32), (f32, f32)) = ((24.0, 40.0), (60.0, 47.25));
const HOLE: ((f32, f32), f32) = ((61.375, 62.125), 5.0);

fn angle(d: Vec2f) -> f32 {
    d.y.atan2(d.x)
}

fn config(f: &Frame) -> MeasureConfig {
    MeasureConfig {
        threshold: f.contrast(5.0),
        ..Default::default()
    }
}

fn edges(out: Result<&[MeasureEdge], RejectReason>) -> Reading {
    out.map_or_else(Reading::refused, |all| {
        Reading::of(all.iter().map(|e| {
            Feature::at(e.p)
                .with(Unit::Length, e.t)
                .with(Unit::Contrast, e.amplitude)
        }))
    })
}

fn rect(f: &Frame) -> MeasureRect {
    let (a, b) = ACROSS;
    let d = f.dir(b.0 - a.0, b.1 - a.1);
    MeasureRect {
        center: f.at((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0),
        angle: angle(d),
        half_len: 18.0,
        half_width: 3.0,
    }
}
fn strip(f: &Frame) -> MeasureStrip {
    let (a, b) = ACROSS;
    MeasureStrip {
        start: f.at(a.0, a.1),
        end: f.at(b.0, b.1),
        half_width: 3.0,
        samples: None,
        across: None,
    }
}
/// Across the upright on a circle about a point below it. A mirror image is swept backwards.
fn arc(f: &Frame) -> MeasureArc {
    let start = angle(f.dir(-0.5, -0.86));
    let extent = if f.turn == Turn::Transpose { -1.0 } else { 1.0 };
    MeasureArc {
        center: f.at(44.0, 90.0),
        radius: 45.0,
        angle_start: start,
        angle_extent: extent,
        half_width: 2.0,
    }
}
/// Out of the hole.
fn radial(f: &Frame) -> MeasureRadial {
    let ((x, y), r) = HOLE;
    MeasureRadial {
        center: f.at(x, y),
        radius: r,
        angle: angle(f.dir(0.6, 0.8)),
        half_len: 4.0,
        half_width: 1.5,
    }
}

fn caliper(i: &Raster, mut cal: Caliper) -> Reading {
    on_any_depth!(i, |v| edges(cal.measure(v)))
}

fn by_rect(i: &Raster, f: &Frame) -> Reading {
    caliper(i, Caliper::rect(rect(f), config(f)))
}
fn by_strip(i: &Raster, f: &Frame) -> Reading {
    caliper(i, Caliper::strip(strip(f), config(f)))
}
fn by_radial(i: &Raster, f: &Frame) -> Reading {
    caliper(i, Caliper::radial(radial(f), config(f)))
}
fn by_arc(i: &Raster, f: &Frame) -> Reading {
    caliper(i, Caliper::arc(arc(f), config(f)))
}
fn continuous(i: &Raster, f: &Frame) -> Reading {
    let profile = ProfileConfig {
        derivative: Derivative::Continuous,
        ..Default::default()
    };
    caliper(
        i,
        Caliper::strip(
            strip(f),
            MeasureConfig {
                profile,
                ..config(f)
            },
        ),
    )
}
fn midpoint(i: &Raster, f: &Frame) -> Reading {
    let locate = Locate::MidpointCrossing {
        endpoint_samples: NonZeroUsize::new(3).expect("not 0"),
        min_contrast: f.contrast(20.0),
    };
    // From the background into the part: one edge.
    let half = MeasureStrip {
        end: f.at(40.0, 43.25),
        ..strip(f)
    };
    caliper(
        i,
        Caliper::strip(
            half,
            MeasureConfig {
                locate,
                ..config(f)
            },
        ),
    )
}
fn half_contrast(i: &Raster, f: &Frame) -> Reading {
    let locate = Locate::HalfContrast {
        flank_near_px: 2.5,
        flank_far_px: 4.5,
        tol_px: 1e-3,
        max_iter: NonZeroUsize::new(20).expect("not 0"),
        min_contrast: f.contrast(20.0),
    };
    caliper(
        i,
        Caliper::strip(
            strip(f),
            MeasureConfig {
                locate,
                ..config(f)
            },
        ),
    )
}
fn pairs(i: &Raster, f: &Frame) -> Reading {
    let mut cal = Caliper::rect(rect(f), config(f));
    let all = on_any_depth!(i, |v| cal.measure_pairs(v));
    Reading::of(
        all.iter()
            .map(|p| Feature::at(p.center).with(Unit::Length, p.width)),
    )
}

/// `explain` returns what `measure` does; the trace's levels follow the light.
fn explained(i: &Raster, f: &Frame) -> Reading {
    let mut cal = Caliper::rect(rect(f), config(f));
    let trace = on_any_depth!(i, |v| explain(&mut cal, v));
    let measured = by_rect(i, f);
    let same = edges(trace.reject.map_or(Ok(&trace.edges), Err));
    assert_eq!(
        format!("{same:?}"),
        format!("{measured:?}"),
        "the trace is not the measurement"
    );
    same
}

/// The upright's long side and the hole, in the part's frame.
fn model(f: &Frame) -> (MetrologyModel, Similarity2f) {
    let ((x, y), radius) = HOLE;
    // A mirror image is no pose: the nominal shapes are turned instead, and shifted by it.
    let still = Frame {
        shift: [0.0, 0.0],
        ..*f
    };
    let mut m = MetrologyModel::new();
    let object = |shape, half: f32| MetrologyObject {
        n_calipers: 12,
        caliper_len: half,
        caliper_width: 1.5,
        measure: MeasureConfig {
            select: EdgeSelect::Strongest,
            ..config(f)
        },
        ..MetrologyObject::new(shape)
    };
    m.add(object(
        MetrologyShape::Line {
            a: still.at(30.5, 31.0),
            b: still.at(25.0, 58.0),
        },
        6.0,
    ));
    m.add(object(
        MetrologyShape::Circle {
            center: still.at(x, y),
            radius,
            arc: None,
        },
        3.5,
    ));
    let t = Isometry2f::translation(f.shift[0] as f32, f.shift[1] as f32);
    (m, Similarity2f::from_isometry(t, 1.0))
}

fn fits<'a>(
    all: impl IntoIterator<Item = &'a Result<MetrologyResult, vision_metrology::Error>>,
    f: &Frame,
) -> Reading {
    Reading::of(all.into_iter().filter_map(|r| r.as_ref().ok()).map(|r| {
        let feature = match &r.fit {
            MetrologyFit::Line(l) => {
                let (q, d) = (f.at(27.0, 45.0), l.model.dir);
                Feature::at(l.model.p + d * (q - l.model.p).dot(&d))
            }
            MetrologyFit::Circle(c) => {
                Feature::at(c.model.center).with(Unit::Length, c.model.radius)
            }
            _ => unreachable!("lines and circles"),
        };
        feature
            .with(Unit::Length, r.rms())
            .with(Unit::Plain, r.hits.len() as f64)
    }))
}

fn metrology(i: &Raster, f: &Frame) -> Reading {
    let (mut m, pose) = model(f);
    let out = on_any_depth!(i, |v| m.apply(v, &pose));
    fits(&out, f)
}
fn metrology_explained(i: &Raster, f: &Frame) -> Reading {
    let (m, pose) = model(f);
    let out = on_any_depth!(i, |v| explain_model(&m, v, &pose));
    fits(out.iter().map(|o| &o.result), f)
}
/// The centres of the calipers: they do not depend on the image.
fn placements(_: &Raster, f: &Frame) -> Reading {
    let (m, pose) = model(f);
    Reading::of(layout(&m, &pose).iter().map(|p| match p.shape {
        CaliperShape::Rect(r) => Feature::at(r.center),
        CaliperShape::Radial(r) => {
            Feature::at(r.center + Vec2f::new(r.angle.cos(), r.angle.sin()) * r.radius)
        }
        _ => unreachable!("rectangles and radial calipers"),
    }))
}

/// The line along the bead, 1 px off, and one of its walls.
fn along(f: &Frame, off: f32) -> Vec<Point2f> {
    let (a, b) = (BEAD_ENDS.0 as i32 + 4, BEAD_ENDS.1 as i32 - 4);
    (a..=b)
        .step_by(4)
        .map(|x| x as f32)
        .map(|x| f.at(x, bead_line(x) + off))
        .collect()
}

fn edge_config(f: &Frame) -> EdgeTrackConfig {
    let d = EdgeTrackConfig::new(PolaritySelect::Any);
    EdgeTrackConfig {
        max_offset: 5.0,
        saturation: f.contrast(d.saturation),
        caliper: EdgeCaliper {
            threshold: f.contrast(d.caliper.threshold),
            ..d.caliper
        },
        selection: EdgeSelection::Coupled(EdgeCoupling {
            absent_level: f.contrast(4.0),
            ..Default::default()
        }),
        ..d
    }
}
fn tracked_edge(e: &TrackedEdge) -> Reading {
    let hits = e
        .stations
        .iter()
        .filter_map(|s| s.hit.as_ref().ok())
        .map(|h| Feature::at(h.edge.p));
    let curve = e
        .curve
        .points()
        .iter()
        .filter(|_| e.summary.n_observed > 0)
        .map(|&p| Feature::at(p));
    Reading::of(curve.chain(hits))
}
fn edge_tracker(i: &Raster, f: &Frame) -> Reading {
    let prior = Curve::open(along(f, 1.0 - BEAD_WIDTH / 2.0)).expect("a line");
    let mut t = EdgeTracker::new(edge_config(f)).expect("valid");
    on_any_depth!(i, |v| t.track(v, &prior, None))
        .map_or_else(Reading::refused, |e| tracked_edge(&e))
}
fn edge_explained(i: &Raster, f: &Frame) -> Reading {
    let prior = Curve::open(along(f, 1.0 - BEAD_WIDTH / 2.0)).expect("a line");
    let mut t = EdgeTracker::new(edge_config(f)).expect("valid");
    on_any_depth!(i, |v| explain_edge(&mut t, v, &prior, None))
        .map_or_else(Reading::refused, |e| tracked_edge(&e.result))
}

fn bead_config(f: &Frame) -> BeadConfig {
    let d = BeadConfig {
        min_width: 8.0,
        max_width: 22.0,
        ..Default::default()
    };
    let lit = |c: BeadCaliper, max_offset| BeadCaliper {
        threshold: f.contrast(c.threshold),
        max_offset,
        ..c
    };
    BeadConfig {
        track: lit(d.track, 5.0),
        measure: lit(d.measure, 3.0),
        ..d
    }
}
fn tracked_bead(b: &TrackedBead) -> Reading {
    let hits = b.samples.iter().filter_map(|s| s.hit.as_ref().ok());
    let hits: Vec<Feature> = hits
        .map(|h| Feature::at(h.pair.center).with(Unit::Length, h.pair.width))
        .collect();
    let line = b
        .centerline
        .iter()
        .filter(|_| !hits.is_empty())
        .map(|&p| Feature::at(p));
    Reading::of(
        line.collect::<Vec<_>>()
            .into_iter()
            .chain(hits.iter().cloned()),
    )
}
fn bead_tracker(i: &Raster, f: &Frame) -> Reading {
    let mut t = BeadTracker::new(bead_config(f)).expect("valid");
    on_any_depth!(i, |v| t.track(v, &along(f, 1.0)))
        .map_or_else(Reading::refused, |b| tracked_bead(&b))
}
fn bead_explained(i: &Raster, f: &Frame) -> Reading {
    let mut t = BeadTracker::new(bead_config(f)).expect("valid");
    on_any_depth!(i, |v| explain_bead(&mut t, v, &along(f, 1.0)))
        .map_or_else(Reading::refused, |b| tracked_bead(&b.result))
}
/// A mask that hides nothing changes nothing.
fn bead_masked(i: &Raster, f: &Frame) -> Reading {
    // A mask needs the derivative that reads whole pixels.
    let mut cfg = bead_config(f);
    for stage in [&mut cfg.track, &mut cfg.measure] {
        stage.profile.derivative = Derivative::Continuous;
    }
    let mut t = BeadTracker::new(cfg).expect("valid");
    let mask = Image::new_fill(i.w, i.h, 255u8);
    let mask = vision_metrology::AsImageView::as_view(&mask);
    on_any_depth!(i, |v| explain_bead_with_mask(
        &mut t,
        v,
        &along(f, 1.0),
        Some(&mask)
    ))
    .map_or_else(Reading::refused, |b| tracked_bead(&b.result))
}
fn bead_cap(i: &Raster, f: &Frame) -> Reading {
    let x = BEAD_ENDS.0 + 6.0;
    let walls = [-1.0, 1.0].map(|s| f.at(x, bead_line(x) + s * BEAD_WIDTH / 2.0));
    let cfg = BeadCapConfig {
        saturation: f.contrast(10.0),
        ..Default::default()
    };
    let mut c = BeadCapper::new(cfg).expect("valid");
    on_any_depth!(i, |v| c.measure(
        v,
        None,
        walls,
        f.dir(-1.0, 0.0),
        BeadPolarity::Light
    ))
    .map_or_else(Reading::refused, |c| {
        Reading::of(
            c.rim
                .iter()
                .map(|&p| Feature::at(p))
                .chain([Feature::at(c.center).with(Unit::Length, c.extent)]),
        )
    })
}

/// A sample's position is rounded at up to 1950 px, by 6e-5 px, before the image is read
/// there. An edge moves no further than its samples: half a step for the placement, half for
/// the sample, half for the result, twice where a direction takes part. The 8-bit values of
/// the scene are exact, and an offset of 1000 leaves them 3e-5 levels, against 40 per px.
#[rustfmt::skip]
pub const TABLE: &[OnImage] = &[
    //       operator                                      scene  reach run                  shift    scale   turn     gain   offset   depth  stride tiny   poison
    OnImage("measure::Caliper::rect",                      &PART, 12, by_rect,               [Ulps(4), PIXELS, Ulps(4), Exact, Ulps(4), Exact, Exact, Exact, Exact]),
    OnImage("measure::Caliper::strip",                     &PART, 12, by_strip,              [Ulps(4), PIXELS, Ulps(4), Exact, Ulps(4), Exact, Exact, Exact, Exact]),
    OnImage("measure::Caliper::radial",                    &PART, 12, by_radial,             [Ulps(4), PIXELS, Ulps(4), Exact, Ulps(4), Exact, Exact, Exact, Exact]),
    OnImage("measure::Caliper::arc",                       &PART, 12, by_arc,                [Ulps(4), PIXELS, SWEPT, Exact, Ulps(4), Exact, Exact, Exact, Exact]),
    OnImage("measure::Caliper (Continuous)",               &PART, 12, continuous,            [Ulps(4), PIXELS, Ulps(4), Exact, Ulps(4), Exact, Exact, Exact, Exact]),
    OnImage("measure::Caliper (MidpointCrossing)",         &PART, 12, midpoint,              [Ulps(4), PIXELS, Ulps(4), Exact, Ulps(4), Exact, Exact, Exact, Exact]),
    OnImage("measure::Caliper (HalfContrast)",             &PART, 12, half_contrast,         [Ulps(4), PIXELS, Ulps(4), Exact, Ulps(4), Exact, Exact, Exact, Exact]),
    OnImage("measure::Caliper::measure_pairs",             &PART, 12, pairs,                 [Ulps(4), PIXELS, Ulps(4), Exact, Ulps(4), Exact, Exact, Exact, Exact]),
    OnImage("measure::diagnostics::explain",               &PART, 12, explained,             [Ulps(4), PIXELS, Ulps(4), Exact, Ulps(4), Exact, Exact, Exact, Exact]),
    OnImage("measure::MetrologyModel::apply",              &PART, 12, metrology,             [Ulps(4), PIXELS, Ulps(4), Exact, Ulps(4), Exact, Exact, Exact, Exact]),
    OnImage("measure::diagnostics::explain_model",         &PART, 12, metrology_explained,   [Ulps(4), PIXELS, Ulps(4), Exact, Ulps(4), Exact, Exact, Exact, Exact]),
    OnImage("measure::diagnostics::layout",                &PART, 12, placements,            [Ulps(4), PIXELS, Ulps(4), Exact, Exact,   Exact, Exact, Exact, Exact]),
    OnImage("measure::EdgeTracker::track",                 &BEAD, 12, edge_tracker,          [Ulps(8), PIXELS, Ulps(8), Exact, Ulps(8), Exact, Exact, Exact, Exact]),
    OnImage("measure::diagnostics::explain_edge",          &BEAD, 12, edge_explained,        [Ulps(8), PIXELS, Ulps(8), Exact, Ulps(8), Exact, Exact, Exact, Exact]),
    OnImage("measure::BeadTracker::track",                 &BEAD, 16, bead_tracker,          [Ulps(8), PIXELS, Ulps(8), Exact, Ulps(8), Exact, Exact, Exact, Exact]),
    OnImage("measure::diagnostics::explain_bead",          &BEAD, 16, bead_explained,        [Ulps(8), PIXELS, Ulps(8), Exact, Ulps(8), Exact, Exact, Exact, Exact]),
    OnImage("measure::diagnostics::explain_bead_with_mask", &BEAD, 16, bead_masked,          [Ulps(8), PIXELS, Ulps(8), Exact, Ulps(8), Exact, Exact, Exact, Exact]),
    OnImage("measure::BeadCapper::measure",                &BEAD, 12, bead_cap,              [Ulps(4), PIXELS, Ulps(4), Exact, Ulps(4), Exact, Exact, Exact, Exact]),
];

#[test]
fn the_table_holds() {
    image_table(TABLE);
}

const SWEPT: Claim = Defect("t runs backwards when the extent is negative");

#[test]
#[ignore = "defect: t runs backwards along an arc of negative extent; #213 fixes it"]
fn an_arc_in_a_mirror() {
    image_defect(TABLE, "measure::Caliper::arc", I::Turn, Ulps(4));
}

/// An arc swept backwards passes the same edges: as far from the other end, in reverse.
#[test]
#[ignore = "defect: t is measured from the wrong end when the extent is negative; #213 fixes it"]
fn an_arc_swept_backwards_reads_the_same_edges() {
    let image = PART.render(&STILL, PART.w, PART.h);
    let there = arc(&STILL);
    let back = MeasureArc {
        angle_start: there.angle_start + there.angle_extent,
        angle_extent: -there.angle_extent,
        ..there
    };
    let read = |a: MeasureArc| {
        let mut cal = Caliper::arc(a, config(&STILL));
        let edges = cal.measure(&image).expect("edges").to_vec();
        (edges, cal.measure_pairs(&image).to_vec())
    };
    let ((edges, pairs), (mut back_edges, back_pairs)) = (read(there), read(back));
    back_edges.reverse();
    let length = there.radius * there.angle_extent;
    // Angles are rounded at up to 4 rad on a radius of 45 px.
    let tol = 4.0 * 45.0 * f32::EPSILON * 4.0;
    assert_eq!(
        (edges.len(), pairs.len()),
        (back_edges.len(), back_pairs.len())
    );
    for (a, b) in edges.iter().zip(&back_edges) {
        assert!((a.p - b.p).norm() < tol, "{:?} and {:?}", a.p, b.p);
        assert_ne!(a.polarity, b.polarity);
        assert!(
            (a.t + b.t - length).abs() < tol,
            "t is {} there and {} back, of {length}",
            a.t,
            b.t
        );
    }
    for (a, b) in pairs.iter().zip(&back_pairs) {
        assert!(
            (a.width - b.width).abs() < tol,
            "width {} and {}",
            a.width,
            b.width
        );
    }
}

/// A straight wall 2 px from its prior: a constant offset, which no stiffness holds back.
#[test]
#[ignore = "defect: from about 100 px of bending length the offset is wrong; #213 fixes it"]
fn a_constant_offset_passes_at_any_stiffness() {
    let image = Image::from_fn(
        400,
        60,
        |_, y| if (20..40).contains(&y) { 120u8 } else { 20 },
    );
    let mut worst = Vec::new();
    for bending_px in [0.0f32, 4.0, 30.0, 300.0, 3000.0] {
        let d = EdgeTrackConfig::new(PolaritySelect::Any);
        let tuning = EdgeTrackTuning {
            bending_px,
            loss: RobustLoss::None,
            ..d.tuning
        };
        let prior =
            Curve::open(vec![Point2f::new(20.0, 21.5), Point2f::new(380.0, 21.5)]).expect("a line");
        let edge = EdgeTracker::new(EdgeTrackConfig { tuning, ..d })
            .expect("valid")
            .track(&image, &prior, None)
            .expect("a wall");
        let off = edge
            .curve
            .points()
            .iter()
            .map(|p| (p.y - 19.5).abs())
            .fold(0.0, f32::max);

        let d = BeadConfig {
            min_width: 10.0,
            max_width: 30.0,
            ..Default::default()
        };
        let tuning = BeadTuning {
            bending_px,
            loss: RobustLoss::None,
            ..d.tuning
        };
        let prior = [Point2f::new(20.0, 31.5), Point2f::new(380.0, 31.5)];
        let bead = BeadTracker::new(BeadConfig { tuning, ..d })
            .expect("valid")
            .track(&image, &prior)
            .expect("a bead");
        let bead_off = bead
            .centerline
            .iter()
            .map(|p| (p.y - 29.5).abs())
            .fold(0.0, f32::max);
        worst.push((bending_px, off, bead_off));
    }
    // Every station reads the same profile, to a few steps of `f32` at 40 px.
    assert!(
        worst.iter().all(|w| w.1 < 1e-4 && w.2 < 1e-4),
        "(bending, edge, bead) off by {worst:?}"
    );
}

/// The caliper across the upright with one setting changed.
fn measured(cfg: MeasureConfig) -> Reading {
    edges(Caliper::rect(rect(&STILL), cfg).measure(PART.render(&STILL, PART.w, PART.h)))
}
fn profiled(profile: ProfileConfig) -> Reading {
    measured(MeasureConfig {
        profile,
        ..Default::default()
    })
}
fn at_rect(r: MeasureRect) -> Reading {
    edges(Caliper::rect(r, MeasureConfig::default()).measure(PART.render(&STILL, PART.w, PART.h)))
}
fn half(near: f32, far: f32, tol_px: f32, min_contrast: f32) -> Reading {
    let max_iter = NonZeroUsize::new(20).expect("not 0");
    measured(MeasureConfig {
        locate: Locate::HalfContrast {
            flank_near_px: near,
            flank_far_px: far,
            tol_px,
            max_iter,
            min_contrast,
        },
        ..Default::default()
    })
}
fn edge_with(change: impl Fn(&mut EdgeTrackConfig)) -> Reading {
    let mut cfg = edge_config(&STILL);
    change(&mut cfg);
    let prior = Curve::open(along(&STILL, 1.0 - BEAD_WIDTH / 2.0)).expect("a line");
    let image = BEAD.render(&STILL, BEAD.w, BEAD.h);
    EdgeTracker::new(cfg)
        .and_then(|mut t| t.track(&image, &prior, None))
        .map_or_else(Reading::refused, |e| tracked_edge(&e))
}
fn bead_with(change: impl Fn(&mut BeadConfig)) -> Reading {
    let mut cfg = bead_config(&STILL);
    change(&mut cfg);
    let image = BEAD.render(&STILL, BEAD.w, BEAD.h);
    BeadTracker::new(cfg)
        .and_then(|mut t| t.track(&image, &along(&STILL, 1.0)))
        .map_or_else(Reading::refused, |b| tracked_bead(&b))
}
fn cap_with(change: impl Fn(&mut BeadCapConfig)) -> Reading {
    let mut cfg = BeadCapConfig::default();
    change(&mut cfg);
    BeadCapper::new(cfg).map_or_else(Reading::refused, |_| Reading::of([Feature::default()]))
}

/// The bead tracker, the edge tracker and the capper refuse a bad config when it is set.
#[rustfmt::skip]
const SETTINGS: &[Setting] = &[
    //       setting                            run                                                                         NaN    +inf   −1
    Setting("MeasureConfig::threshold",         |v| measured(MeasureConfig { threshold: v, ..Default::default() }),            [Exact, Exact, FLOOR]),
    Setting("MeasureConfig::max_obliquity_deg", |v| measured(MeasureConfig { max_obliquity_deg: v, ..Default::default() }),    [GATE, FLOOR, Exact]),
    Setting("ProfileConfig::sigma",             |v| profiled(ProfileConfig { sigma: v, ..Default::default() }),                [Exact, PANIC, Exact]),
    Setting("ProfileConfig::step",              |v| profiled(ProfileConfig { step: v, ..Default::default() }),                 [Exact, Exact, Exact]),
    Setting("MeasureRect::center",              |v| at_rect(MeasureRect { center: Point2f::new(v, 40.0), ..rect(&STILL) }),    [Exact, PANIC, Exact]),
    Setting("MeasureRect::angle",               |v| at_rect(MeasureRect { angle: v, ..rect(&STILL) }),                         [Exact, Exact, No("an angle has a sign")]),
    Setting("MeasureRect::half_len",            |v| at_rect(MeasureRect { half_len: v, ..rect(&STILL) }),                      [Exact, PANIC, Exact]),
    Setting("MeasureRect::half_width",          |v| at_rect(MeasureRect { half_width: v, ..rect(&STILL) }),                    [LINE, PANIC, LINE]),
    Setting("Locate::HalfContrast flank_near",  |v| half(v, 4.5, 1e-3, 5.0),                                                   [Exact, Exact, Exact]),
    Setting("Locate::HalfContrast flank_far",   |v| half(2.0, v, 1e-3, 5.0),                                                   [Exact, FLOOR, Exact]),
    Setting("Locate::HalfContrast tol",         |v| half(2.0, 4.5, v, 5.0),                                                    [EFFORT, EFFORT, EFFORT]),
    Setting("Locate::HalfContrast contrast",    |v| half(2.0, 4.5, 1e-3, v),                                                   [GATE, Exact, FLOOR]),
    Setting("EdgeTrackConfig::spacing",         |v| edge_with(|c| c.spacing = v),                                              [Exact, Exact, Exact]),
    Setting("EdgeTrackConfig::max_offset",      |v| edge_with(|c| c.max_offset = v),                                           [Exact, Exact, Exact]),
    Setting("EdgeTrackConfig::saturation",      |v| edge_with(|c| c.saturation = v),                                           [Exact, Exact, Exact]),
    Setting("EdgeTrackTuning::bending_px",      |v| edge_with(|c| c.tuning.bending_px = v),                                    [Exact, Exact, Exact]),
    Setting("EdgeTrackTuning::tension_px",      |v| edge_with(|c| c.tuning.tension_px = v),                                    [Exact, Exact, Exact]),
    Setting("EdgeTrackTuning::loss",            |v| edge_with(|c| c.tuning.loss = RobustLoss::Huber { k: v }),                 [Exact, Exact, Exact]),
    Setting("BeadConfig::spacing",              |v| bead_with(|c| c.spacing = v),                                              [Exact, Exact, Exact]),
    Setting("BeadConfig::min_width",            |v| bead_with(|c| c.min_width = v),                                            [Exact, Exact, Exact]),
    Setting("BeadConfig::max_width",            |v| bead_with(|c| c.max_width = v),                                            [Exact, Exact, Exact]),
    Setting("BeadConfig::clearance",            |v| bead_with(|c| c.clearance = Some(v)),                                      [Exact, Exact, Exact]),
    Setting("BeadTuning::bending_px",           |v| bead_with(|c| c.tuning.bending_px = v),                                    [Exact, Exact, Exact]),
    Setting("BeadTuning::damping",              |v| bead_with(|c| c.tuning.damping = v),                                       [Exact, Exact, Exact]),
    Setting("BeadCapConfig::sigma",             |v| cap_with(|c| c.sigma = v),                                                 [Exact, Exact, Exact]),
    Setting("BeadCapConfig::saturation",        |v| cap_with(|c| c.saturation = v),                                            [Exact, Exact, Exact]),
    Setting("BeadCapConfig::reach",             |v| cap_with(|c| c.reach = v),                                                 [Exact, Exact, Exact]),
];
const FLOOR: Claim = No("a gate that every edge passes, or a window cut to the profile");
const LINE: Claim = No("taken as 0: a single line");
const GATE: Claim = Defect("a NaN gate lets everything pass");
const PANIC: Claim = Defect("a caliper checks nothing: a panic, for lengths in a debug build");
const EFFORT: Claim = No("it only decides when to stop, and `max_iter` still does");

#[test]
fn bad_settings() {
    settings(SETTINGS);
}

#[test]
#[ignore = "defect: a caliper with an infinite length or sigma panics, and a NaN gate lets everything pass"]
fn a_caliper_with_settings_that_are_not_finite() {
    setting_defects(SETTINGS);
}

/// The polarity of an edge is the direction's: a caliper turned round reads the same places.
#[test]
fn a_caliper_turned_round_reads_the_same_places() {
    let image = PART.render(&STILL, PART.w, PART.h);
    let s = strip(&STILL);
    let there = Caliper::strip(s, config(&STILL))
        .measure(&image)
        .expect("edges")
        .to_vec();
    let mut back = Caliper::strip(
        MeasureStrip {
            start: s.end,
            end: s.start,
            ..s
        },
        config(&STILL),
    )
    .measure(&image)
    .expect("edges")
    .to_vec();
    back.reverse();
    assert_eq!(there.len(), back.len());
    for (a, b) in there.iter().zip(&back) {
        assert!(
            f64::from((a.p - b.p).norm()) <= 8.0 * ulp(60.0),
            "{:?} and {:?}",
            a.p,
            b.p
        );
        assert_eq!(
            a.polarity == EdgePolarity::Rising,
            b.polarity == EdgePolarity::Falling
        );
    }
}
