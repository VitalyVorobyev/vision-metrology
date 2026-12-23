//! Contour graphs, and polylines smoothed, thinned out and cut into lines and arcs.

use vision_metrology::contour::*;
use vision_metrology::{Edge2DConfig, Edge2DDetector, Point2f};

use crate::relations::*;
use crate::scenes::PART;

/// Two straight sides, a corner between them and a quarter circle of 40 px, tangent to the
/// second: a point per 1.5 px or so, up to 0.1 px off.
fn outline() -> Vec<Point2f> {
    let first = (0..30).map(|i| (1.5 * i as f32 - 45.0, -30.0));
    let second = (1..30).map(|i| (-1.5, -30.0 + 1.5 * i as f32));
    let arc = (1..42)
        .map(|i| (i as f32 * 1.5 / 40.0).sin_cos())
        .map(|(s, c)| (38.5 - 40.0 * c, 13.5 + 40.0 * s));
    let all = first.chain(second).chain(arc).enumerate();
    all.map(|(i, (x, y))| {
        Point2f::new(
            x + 0.07 * (i as f32 * 12.9).sin(),
            y + 0.07 * (i as f32 * 78.2).cos(),
        )
    })
    .collect()
}

fn config(unit: f32) -> ContourSegmentConfig {
    let d = ContourSegmentConfig::default();
    ContourSegmentConfig {
        max_line_dev: d.max_line_dev * unit,
        max_arc_dev: d.max_arc_dev * unit,
        max_arc_radius: d.max_arc_radius * unit,
        ..d
    }
}

fn points(p: impl IntoIterator<Item = Point2f>) -> Reading {
    Reading::of(p.into_iter().map(Feature::at))
}

/// The ends of every primitive, with an arc's radius and centre.
fn primitives(p: &[Point2f], cfg: &ContourSegmentConfig) -> Reading {
    Reading::of(
        segment_polyline(p, false, cfg)
            .iter()
            .flat_map(|s| match s {
                ContourPrimitive::Line(l) => [l.start, l.end].map(|p| {
                    Feature::at(p)
                        .with(Unit::Length, l.rms)
                        .with(Unit::Length, 0.0)
                }),
                ContourPrimitive::Arc(a) => [a.start, a.end].map(|p| {
                    Feature::at(p)
                        .with(Unit::Length, a.rms)
                        .with(Unit::Length, a.circle.radius)
                }),
                _ => unreachable!("lines and arcs"),
            }),
    )
}

/// Thinning out returns points as they are. Smoothing averages 13 neighbours in `f32`: up to
/// half a step at the coordinate's size for each sum, one for the weights, one to store. A
/// primitive's end is a projection on a fitted line or circle: a few roundings of the result.
#[rustfmt::skip]
pub const TABLE: &[OnPoints] = &[
    //        operator                            points   run                                                                 shift    unit   size     turn     reverse  poison
    OnPoints("contour::smooth_polyline",          outline, |p, u| points(smooth_polyline(p, 3.0 * u)),                         [Ulps(12), Exact, SCALED, Ulps(12), Ulps(12), SMOOTHED]),
    OnPoints("contour::simplify_polyline_rdp",    outline, |p, u| points(simplify_polyline_rdp(p, 0.7 * u).iter().map(|&i| p[i])), [Exact, Exact, SCALED, Exact, Exact, KEPT]),
    OnPoints("contour::segment_polyline",         outline, |p, u| primitives(p, &config(u)),                                   [Ulps(4), PIXELS, SCALED, Ulps(4), Ulps(4), OMITTED]),
];
const SCALED: Claim = No("its lengths must grow with the points: `unit`");
const PIXELS: Claim =
    No("it looks for corners at a tolerance of 0.15 to 0.75 px, whatever the config");
const SMOOTHED: Claim =
    No("it cuts the polyline there, as documented: see `smoothing_with_a_bad_point`");
const KEPT: Claim =
    No("it is kept, as documented, and parts two runs: see `thinning_out_with_a_bad_point`");
const OMITTED: Claim =
    No("a span with such a point is omitted, as documented, and the others stay: see below");

const GAP: Claim =
    No("a bad pixel on an edge leaves a gap, as documented for the detector: see below");
const KERNEL: Claim = No("the edge detector's kernel is a number of pixels");
const THINNED: Claim =
    No("thinning peels the south-east side first, so a tie leaves another pixel");

/// Every vertex of the graph, and the totals.
fn graph(i: &Raster, _: &Frame) -> Reading {
    let mut detector = Edge2DDetector::new();
    let g = on_any_depth!(i, |v| build_graph_from_detector_output(
        v,
        &mut detector,
        &Edge2DConfig::default(),
        &ContourBuildConfig::default()
    ));
    let total: f32 = g.edges.iter().map(|e| e.length).sum();
    let vertices = g
        .edges
        .iter()
        .flat_map(|e| e.points.iter().map(|&p| Feature::at(p)));
    let totals = Feature::default()
        .with(Unit::Length, total)
        .with(Unit::Plain, g.edges.len() as f64)
        .with(Unit::Plain, g.num_junctions() as f64);
    Reading::of(vertices.chain((!g.edges.is_empty()).then_some(totals)))
}

/// The lines and arcs of every edge of the graph.
fn edge_primitives(i: &Raster, f: &Frame) -> Reading {
    let edgels = on_any_depth!(i, |v| Edge2DDetector::new()
        .detect(v, &Edge2DConfig::default()));
    let g = build_graph_from_edgels(i.w, i.h, &edgels, &ContourBuildConfig::default());
    let all = g
        .iter_edges()
        .flat_map(|e| segment_contour_edge(e, &config(f.len(1.0))));
    Reading::of(all.map(|s| match s {
        ContourPrimitive::Line(l) => Feature::at(l.start).and(l.end),
        ContourPrimitive::Arc(a) => Feature::at(a.start).and(a.end).and(a.circle.center),
        _ => unreachable!("lines and arcs"),
    }))
}

/// The edgels move with the image to within a rounding of the sum. A length sums a chord per
/// vertex, 200 of them, each off by up to 2 steps with either sign.
#[rustfmt::skip]
pub const IMAGES: &[OnImage] = &[
    //       operator                                     scene  reach run              shift     scale   turn     gain   offset depth  stride tiny   poison
    OnImage("contour::build_graph_from_detector_output",  &PART, 3, graph,              [Ulps(30), KERNEL, THINNED, Exact, Exact, Exact, Exact, Exact, Exact]),
    OnImage("contour::build_graph_from_edgels",           &PART, 3, edge_primitives,    [Ulps(8), KERNEL, THINNED, Exact, Exact, Exact, Exact, Exact, GAP]),
    OnImage("contour::segment_contour_edge",              &PART, 3, edge_primitives,    [Ulps(8), KERNEL, THINNED, Exact, Exact, Exact, Exact, Exact, GAP]),
];

#[test]
fn the_table_holds() {
    point_table(TABLE);
    image_table(IMAGES);
}

/// A bad pixel away from the edges changes nothing.
#[test]
fn primitives_with_a_bad_pixel_elsewhere() {
    let clean = PART.render(&STILL, PART.w, PART.h);
    let ends = |image: &vision_metrology::Image<f32>| {
        let found = edge_primitives(&Raster::new(image, Depth::F32, 0), &STILL).features;
        found.into_iter().map(|f| f.points).collect::<Vec<_>>()
    };
    let want = ends(&clean);
    assert!(!want.is_empty());
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut image = clean.clone();
        image.data_mut()[5 * PART.w + 5] = bad;
        assert_eq!(ends(&image), want, "{bad}");
    }
}

/// A straight run is a fixed point of smoothing, ends included, however densely sampled.
#[test]
fn a_straight_polyline_smooths_to_itself() {
    for count in [31usize, 601, 20_001] {
        let line: Vec<Point2f> = (0..count)
            .map(|i| Point2f::new(60.0 * i as f32 / (count - 1) as f32, 5.0))
            .collect();
        let out = smooth_polyline(&line, 5.0);
        let worst = line
            .iter()
            .zip(&out)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0, f32::max);
        // Rounding puts one vertex in or out at the end of a window of 3 sigma. Its weight is
        // e^-4.5, its distance 3 sigma, and the weights add up to 2.5 sigma over the spacing.
        let tol = 0.0134 * 60.0 / (count - 1) as f32 + 60.0 * f32::EPSILON * 4.0;
        assert!(
            worst < tol,
            "{count} points: moved by {worst} px, allowed {tol}"
        );
    }
}

/// An arc is an arc, whatever its size, and whatever comes before it.
#[test]
fn an_arc_alone_is_the_arc_after_a_line() {
    for (radius, degrees) in [(92.0f32, 20.0f32), (30.0, 60.0), (3000.0, 12.0)] {
        let steps = (radius * degrees.to_radians()) as usize;
        let arc = (0..=steps)
            .map(|i| i as f32 / steps as f32 * degrees.to_radians())
            .map(|a| Point2f::new(radius * a.sin(), radius * (1.0 - a.cos())));
        let arc: Vec<Point2f> = arc.collect();
        let run: Vec<Point2f> = (1..60)
            .rev()
            .map(|i| Point2f::new(-(i as f32), 0.0))
            .chain(arc.iter().copied())
            .collect();
        let cfg = ContourSegmentConfig::default();
        let last_is_arc = |p: &[Point2f]| {
            matches!(
                segment_polyline(p, false, &cfg).last(),
                Some(ContourPrimitive::Arc(_))
            )
        };
        assert!(
            last_is_arc(&run),
            "{degrees} degrees at {radius} px after a line"
        );
        assert!(last_is_arc(&arc), "{degrees} degrees at {radius} px alone");
    }
}

#[rustfmt::skip]
const SETTINGS: &[Setting] = &[
    //       setting                                    run                                                             NaN    +inf   −1
    Setting("smooth_polyline sigma",                    |v| points(smooth_polyline(&outline(), v)),                      [COPY, CHORD, COPY]),
    Setting("simplify_polyline_rdp epsilon",            |v| points(simplify_polyline_rdp(&outline(), v).iter().map(|&i| outline()[i])), [EVERY, EVERY, EVERY]),
    Setting("ContourSegmentConfig::max_line_dev",       |v| primitives(&outline(), &ContourSegmentConfig { max_line_dev: v, ..Default::default() }), [Exact, WIDE, NONE]),
    Setting("ContourSegmentConfig::max_arc_dev",        |v| primitives(&outline(), &ContourSegmentConfig { max_arc_dev: v, ..Default::default() }), [NONE, WIDE, NONE]),
    Setting("ContourSegmentConfig::smooth_sigma",       |v| primitives(&outline(), &ContourSegmentConfig { smooth_sigma: v, ..Default::default() }), [LEAST, WIDEST, LEAST]),
    Setting("ContourSegmentConfig::corner_angle_rad",   |v| primitives(&outline(), &ContourSegmentConfig { corner_angle_rad: v, ..Default::default() }), [CORNERS, CORNERS, CORNERS]),
];
const COPY: Claim =
    No("no smoothing: a copy of the input, as documented for a sigma that is not positive");
const CHORD: Claim = No("only the chord between the ends is left, as documented");
const LEAST: Claim = No("the narrowest stride, as documented");
const EVERY: Claim = No("every vertex is kept, as documented");
const WIDE: Claim = No("an endless tolerance takes every point");
const NONE: Claim = No("no fit of that kind meets it, so only the other kind is left");
const CORNERS: Claim = No("no corner is that sharp, or every one is");
const WIDEST: Claim = No("the widest stride that the contour allows, as documented");

#[test]
fn smoothing_with_a_bad_point() {
    let clean = outline();
    let mut dirty = clean.clone();
    dirty[50].y = f32::NAN;
    let (want, got) = (smooth_polyline(&clean, 3.0), smooth_polyline(&dirty, 3.0));
    // Either nothing is smoothed, or everything but the neighbours of the bad point: 9 px of
    // arc length are 7 points.
    let kept = got
        .iter()
        .zip(&dirty)
        .enumerate()
        .all(|(i, (a, b))| i == 50 || a == b);
    let worst = (60..want.len())
        .map(|i| (want[i] - got[i]).norm())
        .fold(0.0, f32::max);
    assert!(
        kept || worst < 1e-3,
        "smoothed before the bad point, and {worst} px off after it"
    );
}

#[test]
fn thinning_out_with_a_bad_point() {
    let points = outline();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for at in [0, 1, 50, 98, 99] {
            let mut dirty = points.clone();
            dirty[at].y = bad;
            let thin = |from: usize, run: &[Point2f]| -> Vec<usize> {
                let kept = simplify_polyline_rdp(run, 0.7);
                kept.into_iter().map(|i| i + from).collect()
            };
            let (before, after) = (thin(0, &points[..at]), thin(at + 1, &points[at + 1..]));
            assert_eq!(
                simplify_polyline_rdp(&dirty, 0.7),
                [before, vec![at], after].concat(),
                "{bad} in point {at}"
            );
        }
    }
}

#[test]
fn no_primitive_comes_out_of_a_bad_point() {
    for bad in [f32::NAN, f32::INFINITY] {
        let mut points = outline();
        points[50].y = bad;
        let found = primitives(&points, &ContourSegmentConfig::default());
        let finite = found
            .features
            .iter()
            .all(|f| f.points.iter().flatten().all(|v| v.is_finite()));
        assert!(finite, "{found:?}");
    }
}

#[test]
fn bad_settings() {
    settings(SETTINGS);
}
