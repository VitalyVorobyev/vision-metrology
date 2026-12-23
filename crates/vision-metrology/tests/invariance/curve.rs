//! Planar curves.

use vision_metrology::curve::{Curve, OffsetConfig, Side};
use vision_metrology::{Error, Point2f};

use crate::relations::*;

/// A closed curve with radii of curvature from 25 to 90, unevenly sampled.
fn loop_points() -> Vec<Point2f> {
    (0..60)
        .map(|i| {
            let a = core::f32::consts::TAU * (i as f32 + 0.2 * (i as f32 * 1.7).sin()) / 60.0;
            let r = 50.0 + 5.0 * (2.0 * a).cos();
            Point2f::new(7.0 + r * a.cos(), -12.0 + r * a.sin())
        })
        .collect()
}

/// Half of it, open.
fn open_points() -> Vec<Point2f> {
    loop_points().into_iter().take(31).collect()
}

/// A sharp-cornered polygon and, after it, the point to ask about: beside a side, near a
/// corner on the outside, near one on the inside.
fn corner_query(q: [f32; 2]) -> Vec<Point2f> {
    [
        [0.0, 0.0],
        [40.0, 0.0],
        [40.0, 40.0],
        [20.0, 12.0],
        [0.0, 40.0],
        q,
    ]
    .map(|p| Point2f::new(p[0], p[1]))
    .to_vec()
}

fn read(
    curve: Result<Curve, Error>,
    f: impl FnOnce(Curve) -> Result<Vec<Feature>, Error>,
) -> Reading {
    curve.and_then(f).map_or_else(Reading::refused, Reading::of)
}
fn open(p: &[Point2f], f: impl FnOnce(Curve) -> Result<Vec<Feature>, Error>) -> Reading {
    read(Curve::open(p.to_vec()), f)
}
fn closed(p: &[Point2f], f: impl FnOnce(Curve) -> Result<Vec<Feature>, Error>) -> Reading {
    read(Curve::closed(p.to_vec()), f)
}

fn length_and_area(c: Curve) -> Result<Vec<Feature>, Error> {
    let area = c.signed_area().unwrap_or(0.0);
    let root = area.abs().sqrt().copysign(area);
    Ok(vec![
        Feature::default()
            .with(Unit::Length, c.length())
            .with(Unit::Turned, root),
    ])
}

fn vertices(c: Curve) -> Result<Vec<Feature>, Error> {
    Ok(c.points().iter().map(|&p| Feature::at(p)).collect())
}

/// The centre of curvature at every vertex: tangent, normal and curvature in one point.
fn centres(c: Curve, window: f32) -> Result<Vec<Feature>, Error> {
    let f = c.frames(window)?;
    Ok((0..c.points().len())
        .map(|i| {
            let (p, n) = (c.points()[i].cast::<f64>(), f.normals[i].cast::<f64>());
            let centre = p + n / f64::from(f.curvature[i]);
            Feature {
                points: vec![[p.x, p.y], [centre.x, centre.y]],
                numbers: vec![],
            }
        })
        .collect())
}

/// The point a quarter of the way along, from either end.
fn quarters(c: Curve) -> Result<Vec<Feature>, Error> {
    let l = c.length();
    Ok([0.25 * l, 0.75 * l]
        .iter()
        .filter_map(|&s| c.at(s))
        .map(|p| Feature::at(p.point))
        .collect())
}

fn nearest(p: &[Point2f], unit: f32) -> Reading {
    let (&query, polygon) = p.split_last().expect("a query");
    closed(polygon, |c| {
        let n = c.nearest(query, 0.01 * unit)?;
        let side = if n.side == Side::On { 0.0 } else { 1.0 };
        Ok(vec![
            Feature::at(n.point)
                .with(Unit::Turned, n.signed_distance())
                .with(Unit::Plain, side),
        ])
    })
}

/// The offset to the outside, whichever way the curve runs.
fn outside(c: Curve, unit: f32) -> Result<Vec<Feature>, Error> {
    let d = -10.0 * unit * c.signed_area().expect("closed").signum();
    let o = c.offset(d, &OffsetConfig::default())?;
    Ok(o.points
        .iter()
        .map(|&p| Feature::at(p).with(Unit::Plain, o.defects.len() as f64))
        .collect())
}

/// The points are exact in every frame and lengths are summed in `f64`, so a result is off by
/// its own rounding. A centre of curvature is up to 90 px away along a normal and a quotient
/// that are rounded to `f32`: 8 more steps at that distance.
#[rustfmt::skip]
pub const TABLE: &[OnPoints] = &[
    //        operator                          points       run                                          shift     unit   size     turn     reverse  poison
    OnPoints("curve::Curve::length",            loop_points, |p, _| closed(p, length_and_area),           [Ulps(1), Exact, Exact,   Ulps(1), Ulps(1), Exact]),
    OnPoints("curve::Curve::resample",          open_points, |p, u| open(p, |c| vertices(c.resample(3.0 * u)?)), [Ulps(1), Exact, SPACED, Ulps(1), Ulps(1), Exact]),
    OnPoints("curve::Curve::resample_count",    loop_points, |p, _| closed(p, |c| vertices(c.resample_count(77)?)), [Ulps(1), Exact, Exact, Ulps(1), SEAM, Exact]),
    OnPoints("curve::Curve::at",                open_points, |p, _| open(p, quarters),                    [Ulps(4), Exact, Exact,   Ulps(4), Ulps(4), Exact]),
    OnPoints("curve::Curve::frames",            loop_points, |p, u| closed(p, |c| centres(c, 9.0 * u)),   [Ulps(8), Exact, SPACED,  Ulps(8), Ulps(8), Exact]),
    OnPoints("curve::Curve::frames (open)",     open_points, |p, u| open(p, |c| centres(c, 9.0 * u)),     [Ulps(8), Exact, SPACED,  Ulps(8), Ulps(8), Exact]),
    OnPoints("curve::Curve::nearest (side)",    || corner_query([30.0, -9.0]), nearest,                   [Ulps(1), Exact, SPACED,  Ulps(1), LAST,   Exact]),
    OnPoints("curve::Curve::nearest (corner)",  || corner_query([47.0, 45.0]), nearest,                   [Ulps(1), Exact, SPACED,  Ulps(1), LAST,   Exact]),
    OnPoints("curve::Curve::offset",            loop_points, |p, u| closed(p, |c| outside(c, u)),         [CORNER,  Exact, SPACED,  CORNER, CORNER, Exact]),
    OnPoints("curve::Curve::reversed",          open_points, |p, _| open(p, |c| vertices(c.reversed())),  [Exact,   Exact, Exact,   Exact,   Exact,   Exact]),
];
const SPACED: Claim = No("its length parameter must grow with the curve: `unit`");
const SEAM: Claim = No("the seam moves to another vertex, and the samples with it");
const LAST: Claim = No("the last point is the query");
const CORNER: Claim = Ulps(4);

#[test]
fn the_table_holds() {
    point_table(TABLE);
}

/// Every vertex of a uniformly sampled arc is like every other one, the ends included.
#[test]
#[ignore = "defect: curvature is 1/2 and 3/4 of the truth at the first two vertices; #213 fixes it"]
fn an_arc_has_one_curvature_from_end_to_end() {
    for radius in [5.0f32, 60.0, 3000.0] {
        let points = (0..=40)
            .map(|i| (i as f32 * 0.05).sin_cos())
            .map(|(s, c)| Point2f::new(radius * c, radius * s));
        let curve = Curve::open(points.collect()).expect("an arc");
        let k = curve
            .frames(0.15 * radius)
            .expect("a valid window")
            .curvature;
        for (i, k) in k.iter().enumerate() {
            // Points rounded at `radius` turn a chord of 0.05·radius by 2 steps over 0.05.
            let tol = 2.0 * f32::EPSILON / 0.05 / 0.05 * 2.0;
            assert!(
                (k * radius - 1.0).abs() < tol,
                "radius {radius}, vertex {i}: curvature times radius is {}",
                k * radius
            );
        }
    }
}

/// The side of a point agrees with the inside of the polygon, also where the nearest point is
/// a corner and the point lies in line with one of its sides.
#[test]
#[ignore = "defect: beside a corner the side is `On` or wrong; #213 fixes it"]
fn the_side_is_the_inside_of_the_polygon() {
    let polygon = corner_query([0.0, 0.0])[..5].to_vec();
    let inside = |q: Point2f| {
        (0..5)
            .filter(|&i| {
                let (a, b) = (polygon[i], polygon[(i + 1) % 5]);
                (a.y > q.y) != (b.y > q.y) && q.x < a.x + (b.x - a.x) * (q.y - a.y) / (b.y - a.y)
            })
            .count()
            % 2
            == 1
    };
    let curve = Curve::closed(polygon.clone()).expect("a polygon");
    let mut wrong = Vec::new();
    for k in 0..60 * 60 {
        // Never on the outline: every coordinate of a corner is even.
        let q = Point2f::new((k % 60) as f32 - 9.5, (k / 60) as f32 - 9.5);
        let near = curve.nearest(q, 0.0).expect("a finite query");
        let want = if inside(q) {
            Side::Positive
        } else {
            Side::Negative
        };
        if near.distance > 1e-3 && near.side != want {
            wrong.push((q.x, q.y, near.side));
        }
    }
    assert!(
        wrong.is_empty(),
        "{} of 3600 are wrong, first {:?}",
        wrong.len(),
        wrong[0]
    );
}

#[rustfmt::skip]
const SETTINGS: &[Setting] = &[
    //       setting                       run                                                            NaN    +inf   −1
    Setting("Curve::resample spacing",     |v| open(&open_points(), |c| vertices(c.resample(v)?)),          [Exact, Exact, Exact]),
    Setting("Curve::frames window",        |v| closed(&loop_points(), |c| centres(c, v)),                   [Exact, Exact, Exact]),
    Setting("Curve::at",                   |v| open(&open_points(), |c| Ok(c.at(v).map(|p| Feature::at(p.point)).into_iter().collect())), [Exact, Exact, Exact]),
    Setting("Curve::nearest tolerance",    |v| closed(&loop_points(), |c| c.nearest(Point2f::new(1.0, 1.0), v).map(|n| vec![Feature::at(n.point)])), [Exact, Exact, Exact]),
    Setting("Curve::nearest query",        |v| closed(&loop_points(), |c| c.nearest(Point2f::new(1.0, v), 0.1).map(|n| vec![Feature::at(n.point)])), [Exact, Exact, No("a coordinate has a sign")]),
    Setting("Curve::offset distance",      |v| closed(&loop_points(), |c| outside(c, v)),                   [Exact, Exact, No("a distance has a side")]),
];

#[test]
fn bad_settings() {
    settings(SETTINGS);
}
