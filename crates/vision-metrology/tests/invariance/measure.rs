//! Calipers, metrology models, and the edge and ribbon trackers.

use std::num::NonZeroUsize;

use vision_metrology::curve::Curve;
use vision_metrology::fit::RobustLoss;
use vision_metrology::measure::diagnostics::{
    CaliperShape, explain, explain_edge, explain_model, explain_ribbon, layout,
};
use vision_metrology::measure::*;
use vision_metrology::{Contrast, Image, Isometry2f, Pixel, Point2f, Similarity2f, Vec2f};

use crate::relations::*;
use crate::scenes::{PART, RIBBON, RIBBON_ENDS, RIBBON_WIDTH, ribbon_line};

const PIXELS: Claim =
    No("its kernel and its reach are numbers of pixels, whatever the scene's size");

// Placements on the scenes. The part's upright and its hole: see `scenes.rs`.
const ACROSS: ((f32, f32), (f32, f32)) = ((24.0, 40.0), (60.0, 47.25));
const HOLE: ((f32, f32), f32) = ((61.375, 62.125), 5.0);

fn angle(d: Vec2f) -> f32 {
    d.y.atan2(d.x)
}

/// The default of 5 or so grey levels, under the light of `f`.
fn raw(f: &Frame, levels: f32) -> Contrast {
    Contrast::Raw(f.contrast(levels))
}

fn config(f: &Frame) -> MeasureConfig {
    MeasureConfig {
        threshold: raw(f, 5.0),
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
    caliper(
        i,
        Caliper::rect(rect(f), config(f)).expect("a valid caliper"),
    )
}
fn by_strip(i: &Raster, f: &Frame) -> Reading {
    caliper(
        i,
        Caliper::strip(strip(f), config(f)).expect("a valid caliper"),
    )
}
fn by_radial(i: &Raster, f: &Frame) -> Reading {
    caliper(
        i,
        Caliper::radial(radial(f), config(f)).expect("a valid caliper"),
    )
}
fn by_arc(i: &Raster, f: &Frame) -> Reading {
    caliper(i, Caliper::arc(arc(f), config(f)).expect("a valid caliper"))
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
        )
        .expect("a valid caliper"),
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
        )
        .expect("a valid caliper"),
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
        )
        .expect("a valid caliper"),
    )
}
fn pairs(i: &Raster, f: &Frame) -> Reading {
    let mut cal = Caliper::rect(rect(f), config(f)).expect("a valid caliper");
    on_any_depth!(i, |v| cal.measure_pairs(v)).map_or_else(Reading::refused, |all| {
        Reading::of(
            all.iter()
                .map(|p| Feature::at(p.center).with(Unit::Length, p.width)),
        )
    })
}

/// `explain` returns what `measure` does; the trace's levels follow the light.
fn explained(i: &Raster, f: &Frame) -> Reading {
    let mut cal = Caliper::rect(rect(f), config(f)).expect("a valid caliper");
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
        caliper_half_len: half,
        caliper_half_width: 1.5,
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
    ))
    .expect("an object that can be measured");
    m.add(object(
        MetrologyShape::Circle {
            center: still.at(x, y),
            radius,
            arc: None,
        },
        3.5,
    ))
    .expect("an object that can be measured");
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
    let placed = layout(&m, &pose).into_iter().flatten().flatten();
    Reading::of(placed.map(|p| match p.shape {
        CaliperShape::Rect(r) => Feature::at(r.center),
        CaliperShape::Radial(r) => {
            Feature::at(r.center + Vec2f::new(r.angle.cos(), r.angle.sin()) * r.radius)
        }
        _ => unreachable!("rectangles and radial calipers"),
    }))
}

/// The line along the ribbon, 1 px off, and one of its walls.
fn along(f: &Frame, off: f32) -> Curve {
    let (a, b) = (RIBBON_ENDS.0 as i32 + 4, RIBBON_ENDS.1 as i32 - 4);
    let points = (a..=b)
        .step_by(4)
        .map(|x| x as f32)
        .map(|x| f.at(x, ribbon_line(x) + off))
        .collect();
    Curve::open(points).expect("a line")
}

fn edge_config(f: &Frame) -> EdgeTrackConfig {
    let d = EdgeTrackConfig::new(PolaritySelect::Any);
    EdgeTrackConfig {
        max_offset: 5.0,
        saturation: raw(f, 10.0),
        caliper: EdgeCaliper {
            threshold: raw(f, 5.0),
            ..d.caliper
        },
        selection: EdgeSelection::Coupled(EdgeCoupling {
            absent_level: raw(f, 4.0),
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
    let prior = along(f, 1.0 - RIBBON_WIDTH / 2.0);
    let mut t = EdgeTracker::new(edge_config(f)).expect("valid");
    on_any_depth!(i, |v| t.track(v, &prior, None))
        .map_or_else(Reading::refused, |e| tracked_edge(&e))
}
fn edge_explained(i: &Raster, f: &Frame) -> Reading {
    let prior = along(f, 1.0 - RIBBON_WIDTH / 2.0);
    let mut t = EdgeTracker::new(edge_config(f)).expect("valid");
    on_any_depth!(i, |v| explain_edge(&mut t, v, &prior, None))
        .map_or_else(Reading::refused, |e| tracked_edge(&e.result))
}

fn ribbon_config(f: &Frame) -> RibbonConfig {
    let d = RibbonConfig {
        min_width: 8.0,
        max_width: 22.0,
        ..Default::default()
    };
    let lit = |c: RibbonCaliper, max_offset| RibbonCaliper {
        threshold: raw(f, 5.0),
        max_offset,
        ..c
    };
    RibbonConfig {
        track: lit(d.track, 5.0),
        measure: lit(d.measure, 3.0),
        ..d
    }
}
fn tracked_ribbon(b: &TrackedRibbon) -> Reading {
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
fn ribbon_tracker(i: &Raster, f: &Frame) -> Reading {
    let mut t = RibbonTracker::new(ribbon_config(f)).expect("valid");
    on_any_depth!(i, |v| t.track(v, &along(f, 1.0), None))
        .map_or_else(Reading::refused, |b| tracked_ribbon(&b))
}
fn ribbon_explained(i: &Raster, f: &Frame) -> Reading {
    let mut t = RibbonTracker::new(ribbon_config(f)).expect("valid");
    on_any_depth!(i, |v| explain_ribbon(&mut t, v, &along(f, 1.0), None))
        .map_or_else(Reading::refused, |b| tracked_ribbon(&b.result))
}
/// A mask that hides nothing changes nothing.
fn ribbon_masked(i: &Raster, f: &Frame) -> Reading {
    // A mask needs the derivative that reads whole pixels.
    let mut cfg = ribbon_config(f);
    for stage in [&mut cfg.track, &mut cfg.measure] {
        stage.profile.derivative = Derivative::Continuous;
    }
    let mut t = RibbonTracker::new(cfg).expect("valid");
    let mask = Image::new_fill(i.w, i.h, 255u8);
    let mask = vision_metrology::AsImageView::as_view(&mask);
    on_any_depth!(i, |v| explain_ribbon(&mut t, v, &along(f, 1.0), Some(mask)))
        .map_or_else(Reading::refused, |b| tracked_ribbon(&b.result))
}
fn ribbon_cap(i: &Raster, f: &Frame) -> Reading {
    let x = RIBBON_ENDS.0 + 6.0;
    let walls = [-1.0, 1.0].map(|s| f.at(x, ribbon_line(x) + s * RIBBON_WIDTH / 2.0));
    let cfg = RibbonCapConfig {
        saturation: raw(f, 10.0),
        ..Default::default()
    };
    let mut c = RibbonCapper::new(cfg).expect("valid");
    on_any_depth!(i, |v| c.measure(
        v,
        None,
        walls,
        f.dir(-1.0, 0.0),
        RibbonPolarity::Light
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
    OnImage("measure::Caliper::arc",                       &PART, 12, by_arc,                [Ulps(4), PIXELS, Ulps(4), Exact, Ulps(4), Exact, Exact, Exact, Exact]),
    OnImage("measure::Caliper (Continuous)",               &PART, 12, continuous,            [Ulps(4), PIXELS, Ulps(4), Exact, Ulps(4), Exact, Exact, Exact, Exact]),
    OnImage("measure::Caliper (MidpointCrossing)",         &PART, 12, midpoint,              [Ulps(4), PIXELS, Ulps(4), Exact, Ulps(4), Exact, Exact, Exact, Exact]),
    OnImage("measure::Caliper (HalfContrast)",             &PART, 12, half_contrast,         [Ulps(4), PIXELS, Ulps(4), Exact, Ulps(4), Exact, Exact, Exact, Exact]),
    OnImage("measure::Caliper::measure_pairs",             &PART, 12, pairs,                 [Ulps(4), PIXELS, Ulps(4), Exact, Ulps(4), Exact, Exact, Exact, Exact]),
    OnImage("measure::diagnostics::explain",               &PART, 12, explained,             [Ulps(4), PIXELS, Ulps(4), Exact, Ulps(4), Exact, Exact, Exact, Exact]),
    OnImage("measure::MetrologyModel::apply",              &PART, 12, metrology,             [Ulps(4), PIXELS, Ulps(4), Exact, Ulps(4), Exact, Exact, Exact, Exact]),
    OnImage("measure::diagnostics::explain_model",         &PART, 12, metrology_explained,   [Ulps(4), PIXELS, Ulps(4), Exact, Ulps(4), Exact, Exact, Exact, Exact]),
    OnImage("measure::diagnostics::layout",                &PART, 12, placements,            [Ulps(4), PIXELS, Ulps(4), Exact, Exact,   Exact, Exact, Exact, Exact]),
    OnImage("measure::EdgeTracker::track",                 &RIBBON, 12, edge_tracker,        [Ulps(8), PIXELS, Ulps(8), Exact, Ulps(8), Exact, Exact, Exact, Exact]),
    OnImage("measure::diagnostics::explain_edge",          &RIBBON, 12, edge_explained,      [Ulps(8), PIXELS, Ulps(8), Exact, Ulps(8), Exact, Exact, Exact, Exact]),
    OnImage("measure::RibbonTracker::track",               &RIBBON, 16, ribbon_tracker,      [Ulps(8), PIXELS, Ulps(8), Exact, Ulps(8), Exact, Exact, Exact, Exact]),
    OnImage("measure::diagnostics::explain_ribbon",        &RIBBON, 16, ribbon_explained,    [Ulps(8), PIXELS, Ulps(8), Exact, Ulps(8), Exact, Exact, Exact, Exact]),
    OnImage("measure::diagnostics::explain_ribbon, mask",  &RIBBON, 16, ribbon_masked,       [Ulps(8), PIXELS, Ulps(8), Exact, Ulps(8), Exact, Exact, Exact, Exact]),
    OnImage("measure::RibbonCapper::measure",              &RIBBON, 12, ribbon_cap,          [Ulps(4), PIXELS, Ulps(4), Exact, Ulps(4), Exact, Exact, Exact, Exact]),
];

#[test]
fn the_table_holds() {
    image_table(TABLE);
}

/// With its full scale stated, the same scene has the same edges in every depth, and a hot pixel
/// far away moves no bit of them. At the default full scale a scene of 0 to 1 has none, and each
/// result says why.
#[test]
fn a_threshold_follows_the_stated_full_scale_and_nothing_else() {
    fn read<P: Pixel>(part: &Image<P>, ribbon: &Image<P>, full_scale: f32) -> [Vec<Point2f>; 5] {
        let f = &STILL;
        let gray = |levels| Contrast::GrayLevels { levels, full_scale };
        let threshold = gray(5.0);
        let cfg = MeasureConfig {
            threshold,
            ..Default::default()
        };
        let mut caliper = Caliper::rect(rect(f), cfg).expect("valid");
        let (taught, pose) = model(f);
        let mut model = MetrologyModel::new();
        for o in taught.objects() {
            let measure = MeasureConfig {
                threshold,
                ..MetrologyObject::new(o.shape).measure
            };
            model
                .add(MetrologyObject { measure, ..*o })
                .expect("an object that can be measured");
        }
        let selection = EdgeSelection::Coupled(EdgeCoupling {
            absent_level: gray(4.0),
            ..Default::default()
        });
        let mut edge = EdgeTracker::new(EdgeTrackConfig {
            selection,
            saturation: gray(10.0),
            caliper: EdgeCaliper {
                threshold,
                ..Default::default()
            },
            ..EdgeTrackConfig::new(PolaritySelect::Any)
        })
        .expect("valid");
        let d = RibbonConfig::default();
        let mut coupled = RibbonTracker::new(RibbonConfig {
            min_width: 8.0,
            max_width: 22.0,
            track: RibbonCaliper {
                threshold,
                ..d.track
            },
            measure: RibbonCaliper {
                threshold,
                ..d.measure
            },
            pairing: RibbonPairing::Coupled(RibbonCoupling {
                absent_level: gray(4.0),
                ..Default::default()
            }),
            ends: Some(RibbonCapConfig {
                saturation: gray(10.0),
                ..Default::default()
            }),
            ..d
        })
        .expect("valid");
        let stripe = coupled
            .track(ribbon, &along(f, 1.0), None)
            .expect("tracked");
        let ends = stripe.ends.expect("measured");
        let rims = [ends.start.cap, ends.end.cap].into_iter().flatten();
        let wall = edge.track(ribbon, &along(f, 1.0 - RIBBON_WIDTH / 2.0), None);
        [
            caliper
                .measure(part)
                .expect("edges")
                .iter()
                .map(|e| e.p)
                .collect(),
            model
                .apply(part, &pose)
                .iter()
                .flatten()
                .flat_map(|r| &r.hits)
                .map(|e| e.p)
                .collect(),
            wall.expect("tracked").curve.points().to_vec(),
            stripe.centerline,
            rims.flat_map(|c| c.rim).collect(),
        ]
    }
    fn scene<P: Pixel>(gain: f32, hot: Option<P>) -> [Image<P>; 2] {
        [&PART, &RIBBON].map(|s| {
            let levels = s.render(&STILL, s.w, s.h);
            let mut pixels: Vec<P> = levels
                .data()
                .iter()
                .map(|v| P::from_f32_sat(v * gain))
                .collect();
            if let Some(hot) = hot {
                pixels[0] = hot;
            }
            Image::from_vec(s.w, s.h, pixels).expect("valid image")
        })
    }
    fn at<P: Pixel>(full_scale: f32, gain: f32, hot: P) -> [Vec<Point2f>; 5] {
        let [clean, hot] = [None, Some(hot)].map(|hot| {
            let [part, ribbon] = scene(gain, hot);
            read(&part, &ribbon, full_scale)
        });
        assert_eq!(clean, hot, "a hot pixel, full scale {full_scale}");
        clean
    }
    // The gains are whole numbers, so that rounding adds no noise of its own.
    let base = at::<f32>(1.0, 1.0 / 255.0, 2.01);
    assert!(base.iter().all(|points| points.len() > 1), "{base:?}");
    for (name, got) in [
        ("8 bit", at::<u8>(255.0, 1.0, 255)),
        ("10 bit", at::<u16>(1023.0, 4.0, 1024)),
        ("12 bit", at::<u16>(4095.0, 16.0, 65_535)),
        ("16 bit", at::<u16>(65_535.0, 257.0, 65_535)),
    ] {
        for (k, (want, got)) in base.iter().zip(&got).enumerate() {
            assert_eq!(want.len(), got.len(), "{name}, operator {k}");
            let off = want
                .iter()
                .zip(got)
                .map(|(a, b)| (a - b).norm())
                .fold(0.0, f32::max);
            assert!(off < 1e-3, "{name}, operator {k}: {off} px");
        }
    }

    let [part, ribbon] = scene::<f32>(1.0 / 255.0, None);
    let f = &STILL;
    let mut caliper = Caliper::rect(rect(f), MeasureConfig::default()).expect("valid");
    assert_eq!(caliper.measure(&part), Err(RejectReason::NoEdge));
    let (mut model, pose) = model(f);
    let missed = model.apply(&part, &pose);
    let edge = EdgeTracker::new(EdgeTrackConfig::new(PolaritySelect::Any)).expect("valid");
    let edge = { edge }
        .track(&ribbon, &along(f, 1.0), None)
        .expect("tracked");
    let mut config = RibbonConfig::default();
    config.track.profile.derivative = Derivative::Continuous;
    config.measure.profile.derivative = Derivative::Continuous;
    let stripe = RibbonTracker::new(config).expect("valid");
    // Stations under the mask read nothing, and say nothing about the others.
    let (w, h) = (ribbon.width(), ribbon.height());
    let mask = Image::from_fn(w, h, |x, _| u8::from(x < w / 2));
    let stripe = { stripe }
        .track(&ribbon, &along(f, 1.0), Some(mask.as_view()))
        .expect("tracked");
    let why = [
        caliper.below_threshold(),
        edge.summary.below_threshold,
        stripe.summary.below_threshold,
    ];
    let why = why.into_iter().chain((0..missed.len()).map(|i| {
        assert!(missed[i].is_err());
        model.below_threshold(i)
    }));
    for why in why {
        let why = why.expect("a diagnosis");
        assert!(why.range <= 1.0 && why.threshold == 5.0, "{why:?}");
        assert!(why.to_string().contains("full_scale"));
    }
}

/// A straight wall 2 px from its prior: a constant offset, which no stiffness holds back.
#[test]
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

        let d = RibbonConfig {
            min_width: 10.0,
            max_width: 30.0,
            ..Default::default()
        };
        let tuning = RibbonTuning {
            bending_px,
            loss: RobustLoss::None,
            ..d.tuning
        };
        let prior = Curve::open(vec![Point2f::new(20.0, 31.5), Point2f::new(380.0, 31.5)]);
        let prior = prior.expect("a line");
        let ribbon = RibbonTracker::new(RibbonConfig { tuning, ..d })
            .expect("valid")
            .track(&image, &prior, None)
            .expect("a ribbon");
        let ribbon_off = ribbon
            .centerline
            .iter()
            .map(|p| (p.y - 29.5).abs())
            .fold(0.0, f32::max);
        worst.push((bending_px, off, ribbon_off));
    }
    // Every station reads the same profile, to a few steps of `f32` at 40 px.
    assert!(
        worst.iter().all(|w| w.1 < 1e-4 && w.2 < 1e-4),
        "(bending, edge, ribbon) off by {worst:?}"
    );
}

/// The caliper across the upright with one setting changed.
fn measured(cfg: MeasureConfig) -> Reading {
    Caliper::rect(rect(&STILL), cfg).map_or_else(Reading::refused, |mut cal| {
        edges(cal.measure(PART.render(&STILL, PART.w, PART.h)))
    })
}
fn profiled(profile: ProfileConfig) -> Reading {
    measured(MeasureConfig {
        profile,
        ..Default::default()
    })
}
fn at_rect(r: MeasureRect) -> Reading {
    Caliper::rect(r, MeasureConfig::default()).map_or_else(Reading::refused, |mut cal| {
        edges(cal.measure(PART.render(&STILL, PART.w, PART.h)))
    })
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
    let prior = along(&STILL, 1.0 - RIBBON_WIDTH / 2.0);
    let image = RIBBON.render(&STILL, RIBBON.w, RIBBON.h);
    EdgeTracker::new(cfg)
        .and_then(|mut t| t.track(&image, &prior, None))
        .map_or_else(Reading::refused, |e| tracked_edge(&e))
}
fn ribbon_with(change: impl Fn(&mut RibbonConfig)) -> Reading {
    let mut cfg = ribbon_config(&STILL);
    change(&mut cfg);
    let image = RIBBON.render(&STILL, RIBBON.w, RIBBON.h);
    RibbonTracker::new(cfg)
        .and_then(|mut t| t.track(&image, &along(&STILL, 1.0), None))
        .map_or_else(Reading::refused, |b| tracked_ribbon(&b))
}
fn cap_with(change: impl Fn(&mut RibbonCapConfig)) -> Reading {
    let mut cfg = RibbonCapConfig::default();
    change(&mut cfg);
    RibbonCapper::new(cfg).map_or_else(Reading::refused, |_| Reading::of([Feature::default()]))
}

/// The ribbon tracker, the edge tracker and the capper refuse a bad config when it is set.
#[rustfmt::skip]
const SETTINGS: &[Setting] = &[
    //       setting                            run                                                                         NaN    +inf   −1
    Setting("MeasureConfig::threshold",         |v| measured(MeasureConfig { threshold: Contrast::Raw(v), ..Default::default() }),            [Exact, Exact, FLOOR]),
    Setting("MeasureConfig::max_obliquity",     |v| measured(MeasureConfig { max_obliquity: v, ..Default::default() }),        [Exact, Exact, Exact]),
    Setting("ProfileConfig::sigma",             |v| profiled(ProfileConfig { sigma: v, ..Default::default() }),                [Exact, Exact, Exact]),
    Setting("ProfileConfig::step",              |v| profiled(ProfileConfig { step: v, ..Default::default() }),                 [Exact, Exact, Exact]),
    Setting("MeasureRect::center",              |v| at_rect(MeasureRect { center: Point2f::new(v, 40.0), ..rect(&STILL) }),    [Exact, Exact, Exact]),
    Setting("MeasureRect::angle",               |v| at_rect(MeasureRect { angle: v, ..rect(&STILL) }),                         [Exact, Exact, No("an angle has a sign")]),
    Setting("MeasureRect::half_len",            |v| at_rect(MeasureRect { half_len: v, ..rect(&STILL) }),                      [Exact, Exact, Exact]),
    Setting("MeasureRect::half_width",          |v| at_rect(MeasureRect { half_width: v, ..rect(&STILL) }),                    [Exact, Exact, Exact]),
    Setting("Locate::HalfContrast flank_near",  |v| half(v, 4.5, 1e-3, 5.0),                                                   [Exact, Exact, Exact]),
    Setting("Locate::HalfContrast flank_far",   |v| half(2.0, v, 1e-3, 5.0),                                                   [Exact, FLOOR, Exact]),
    Setting("Locate::HalfContrast tol",         |v| half(2.0, 4.5, v, 5.0),                                                    [Exact, FIRST, Exact]),
    Setting("Locate::HalfContrast contrast",    |v| half(2.0, 4.5, 1e-3, v),                                                   [Exact, Exact, Exact]),
    Setting("EdgeTrackConfig::spacing",         |v| edge_with(|c| c.spacing = v),                                              [Exact, Exact, Exact]),
    Setting("EdgeTrackConfig::max_offset",      |v| edge_with(|c| c.max_offset = v),                                           [Exact, Exact, Exact]),
    Setting("EdgeTrackConfig::saturation",      |v| edge_with(|c| c.saturation = Contrast::Raw(v)),                                           [Exact, Exact, Exact]),
    Setting("EdgeTrackTuning::bending_px",      |v| edge_with(|c| c.tuning.bending_px = v),                                    [Exact, Exact, Exact]),
    Setting("EdgeTrackTuning::tension_px",      |v| edge_with(|c| c.tuning.tension_px = v),                                    [Exact, Exact, Exact]),
    Setting("EdgeTrackTuning::loss",            |v| edge_with(|c| c.tuning.loss = RobustLoss::Huber { k: v }),                 [Exact, Exact, Exact]),
    Setting("RibbonConfig::spacing",            |v| ribbon_with(|c| c.spacing = v),                                            [Exact, Exact, Exact]),
    Setting("RibbonConfig::min_width",          |v| ribbon_with(|c| c.min_width = v),                                          [Exact, Exact, Exact]),
    Setting("RibbonConfig::max_width",          |v| ribbon_with(|c| c.max_width = v),                                          [Exact, Exact, Exact]),
    Setting("RibbonConfig::clearance",          |v| ribbon_with(|c| c.clearance = Some(v)),                                    [Exact, Exact, Exact]),
    Setting("RibbonTuning::bending_px",         |v| ribbon_with(|c| c.tuning.bending_px = v),                                  [Exact, Exact, Exact]),
    Setting("RibbonTuning::damping",            |v| ribbon_with(|c| c.tuning.damping = v),                                     [Exact, Exact, Exact]),
    Setting("RibbonCapConfig::sigma",           |v| cap_with(|c| c.sigma = v),                                                 [Exact, Exact, Exact]),
    Setting("RibbonCapConfig::saturation",      |v| cap_with(|c| c.saturation = Contrast::Raw(v)),                                            [Exact, Exact, Exact]),
    Setting("RibbonCapConfig::reach",           |v| cap_with(|c| c.reach = v),                                                 [Exact, Exact, Exact]),
];
const FLOOR: Claim = No("a gate that every edge passes, or a window cut to the profile");
const FIRST: Claim = No("every move is within it: one iteration, as documented");

#[test]
fn bad_settings() {
    settings(SETTINGS);
}
