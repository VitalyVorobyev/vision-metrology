//! Dimensions between fitted features.

use vision_metrology::curve::Curve;
use vision_metrology::fit::{Fit, FitConfig, fit_circle, fit_line};
use vision_metrology::relate::*;
use vision_metrology::{Circle2f, Line2f, Point2f, Vec2f};

use crate::relations::*;

const N: usize = 16;

/// Point `i` of a run is off its place by up to 0.2 px.
fn jitter(i: usize) -> Vec2f {
    let k = i as f32;
    Vec2f::new((k * 12.9).sin(), (k * 78.2).cos()) * 0.14
}

/// Two edges 40 px apart and 3° off parallel, one across them, and two circles.
fn features() -> Vec<Point2f> {
    let edge = |x: f32, y: f32, dx: f32, dy: f32| {
        (0..N).map(move |i| Point2f::new(x + dx * i as f32, y + dy * i as f32) + jitter(i))
    };
    let ring = |x: f32, y: f32, r: f32| {
        (0..N).map(move |i| {
            let (s, c) = (i as f32 * std::f32::consts::TAU / N as f32).sin_cos();
            Point2f::new(x + r * c, y + r * s) + jitter(i + 5)
        })
    };
    edge(-60.0, -20.0, 6.0, 0.0)
        .chain(edge(-40.0, 20.0, 6.0, 0.3))
        .chain(edge(-70.0, -15.0, 0.4, 5.0))
        .chain(ring(10.0, 90.0, 20.0))
        .chain(ring(90.0, 70.0, 12.0))
        .collect()
}

struct Fits {
    edges: [Fit<Line2f>; 3],
    circles: [Fit<Circle2f>; 2],
}

type Numbers = Vec<(Measured, Unit)>;

/// The features of the points, handed to `run`. The first point names the reading.
fn on_fits(p: &[Point2f], unit: f32, run: fn(&Fits) -> Numbers) -> Reading {
    let cfg = FitConfig {
        tol: 1e-4 * unit,
        ..Default::default()
    };
    let part = |k: usize| &p[k * N..(k + 1) * N];
    let (line, circle) = (|k| fit_line(part(k), &cfg), |k| fit_circle(part(k), &cfg));
    let fits = || -> Result<Fits, vision_metrology::Error> {
        Ok(Fits {
            edges: [line(0)?, line(1)?, line(2)?],
            circles: [circle(3)?, circle(4)?],
        })
    };
    fits().map_or_else(Reading::refused, |f| {
        let numbers = run(&f).into_iter().flat_map(|(m, unit)| {
            let sigma = m.sigma.expect("a sigma");
            [(m.value, unit), (sigma, unit)]
        });
        Reading::of([numbers.fold(Feature::at(p[0]), |f, (v, unit)| f.with(unit, v))])
    })
}

fn length(m: Measured) -> Numbers {
    vec![(m, Unit::Length)]
}

fn width(f: &Fits) -> Numbers {
    let g = gap(&f.edges[0], &f.edges[1], GapReference::Mean, 0.1).expect("a limit");
    let w = g.width.expect("a width");
    vec![
        (w.smallest, Unit::Length),
        (w.middle, Unit::Length),
        (w.largest, Unit::Length),
        (g.angle, Unit::Plain),
    ]
}

/// The length of an edge between its points.
fn over(edge: &Fit<Line2f>) -> f64 {
    let (lo, hi) = edge.extent();
    hi - lo
}

/// The sign of the angle follows a mirror, so it is left out.
fn oriented(o: Result<Orientation, vision_metrology::Error>) -> Numbers {
    length(o.expect("a positive length").zone)
}

fn corner(f: &Fits) -> Numbers {
    let p = line_line_intersection(&f.edges[0], &f.edges[2]).expect("a corner");
    // From the first circle, whose centre moves with it.
    length(point_point_distance(p, &f.circles[0]))
}

/// A closed nominal contour, and after it the edge found at each of its points.
fn outline() -> Vec<Point2f> {
    let ring = |r: f32| {
        (0..48).map(move |i| {
            let (s, c) = (i as f32 * std::f32::consts::TAU / 48.0).sin_cos();
            Point2f::new(7.0 + (r + 15.0) * c, -12.0 + r * s)
        })
    };
    let found = ring(35.5).enumerate().map(|(i, p)| p + jitter(i));
    ring(35.0).chain(found).collect()
}

fn deviations(p: &[Point2f], unit: f32, alignment: ContourAlignment) -> Reading {
    let (nominal, edges) = p.split_at(48);
    let cfg = ContourDeviationConfig {
        alignment,
        ..ContourDeviationConfig::new(30.0 * f64::from(unit))
    };
    let found = Curve::closed(nominal.to_vec()).and_then(|c| {
        let edges: Vec<_> = edges.iter().copied().map(Some).collect();
        contour_deviation(&c, nominal, &edges, &cfg)
    });
    found.map_or_else(Reading::refused, |found| {
        Reading::of(edges.iter().zip(&found.stations).map(|(&p, station)| {
            let d = station.deviation.expect("an edge");
            Feature::at(p).with(Unit::Turned, d)
        }))
    })
}

/// The fits run in `f64` and return `f32`: a dimension carries the rounding of the features it
/// stands on, seen over the lever between them.
#[rustfmt::skip]
pub const TABLE: &[OnPoints] = &[
    //       operator                           points    run                                                                                                   shift    unit   size     turn     reverse poison
    OnPoints("relate::point_point_distance",    features, |p, u| on_fits(p, u, |f| length(point_point_distance(&f.circles[0], &f.circles[1]))),                        [Ulps(4), Exact, Ulps(4), Ulps(4), PARTS, Exact]),
    OnPoints("relate::point_line_distance",     features, |p, u| on_fits(p, u, |f| length(point_line_distance(&f.circles[0], &f.edges[0]))),                           [Ulps(4), Exact, Ulps(4), Ulps(4), PARTS, Exact]),
    OnPoints("relate::line_circle_distance",    features, |p, u| on_fits(p, u, |f| length(line_circle_distance(&f.edges[0], &f.circles[0]))),                          [Ulps(4), Exact, Ulps(4), Ulps(4), PARTS, Exact]),
    OnPoints("relate::circle_circle_distance",  features, |p, u| on_fits(p, u, |f| length(circle_circle_distance(&f.circles[0], &f.circles[1]))),                      [Ulps(4), Exact, Ulps(4), Ulps(4), PARTS, Exact]),
    OnPoints("relate::concentricity",           features, |p, u| on_fits(p, u, |f| length(concentricity(&f.circles[0], &f.circles[1]).zone_diameter)),                 [Ulps(4), Exact, Ulps(4), Ulps(4), PARTS, Exact]),
    OnPoints("relate::diameter",                features, |p, u| on_fits(p, u, |f| length(diameter(&f.circles[0]))),                                                   [Ulps(4), Exact, Ulps(4), Ulps(4), PARTS, Exact]),
    OnPoints("relate::line_line_intersection",  features, |p, u| on_fits(p, u, corner),                                                                                [Ulps(4), Exact, Ulps(4), Ulps(4), PARTS, Exact]),
    OnPoints("relate::line_line_angle",         features, |p, u| on_fits(p, u, |f| vec![(line_line_angle(&f.edges[0], &f.edges[2]), Unit::Plain)]),                    [Ulps(4), Exact, Ulps(4), Ulps(4), PARTS, Exact]),
    OnPoints("relate::gap",                     features, |p, u| on_fits(p, u, width),                                                                                 [Ulps(4), Exact, Ulps(4), Ulps(4), PARTS, Exact]),
    OnPoints("relate::parallelism",             features, |p, u| on_fits(p, u, |f| oriented(parallelism(&f.edges[1], &f.edges[0], over(&f.edges[1])))),                                   [Ulps(4), Exact, Ulps(4), Ulps(4), PARTS, Exact]),
    OnPoints("relate::perpendicularity",        features, |p, u| on_fits(p, u, |f| oriented(perpendicularity(&f.edges[2], &f.edges[0], over(&f.edges[2])))),                              [Ulps(4), Exact, Ulps(4), Ulps(4), PARTS, Exact]),
    OnPoints("relate::contour_deviation",       outline,  |p, u| deviations(p, u, ContourAlignment::AsPlaced),                                                                                           [Ulps(4), Exact, Ulps(4), Ulps(4), PARTS, UNSEEN]),
    OnPoints("relate::contour_deviation (best fit)", outline, |p, u| deviations(p, u, ContourAlignment::BestFit),                                                                                        [Ulps(4), Exact, Ulps(4), Ulps(4), PARTS, UNSEEN]),
];
const UNSEEN: Claim = No("a NaN point is one that was not seen");
const PARTS: Claim = No("the points of a feature are told by their place in the list");

#[test]
fn the_table_holds() {
    point_table(TABLE);
}
