//! Features of laser profiles, and planes of height maps.

use std::ops::Range;

use vision_metrology::fit::{Fit, FitConfig, PlaneFit, fit_plane};
use vision_metrology::profile::*;
use vision_metrology::{Error, Line2f, Point2f, Point3f, Vec2f};

use crate::relations::*;

const N: usize = 20;

/// Point `i` of a run is off its height by up to 0.2.
fn jitter(i: usize) -> Vec2f {
    Vec2f::new(0.0, (i as f32 * 78.2).cos() * 0.2)
}

/// Two levels 10 apart, a slope, and an arch, side by side with 5 between two points.
fn section() -> Vec<Point2f> {
    let run = |x: f32, y: &dyn Fn(f32) -> f32| -> Vec<Point2f> {
        let at = |i: usize| 5.0 * i as f32;
        (0..N)
            .map(|i| Point2f::new(x + at(i), y(at(i))) + jitter(i))
            .collect()
    };
    let arch = |x: f32| 30.0 - 0.012 * (x - 47.5).powi(2);
    [
        run(-200.0, &|_| 0.0),
        run(-90.0, &|_| 10.0),
        run(20.0, &|x| 10.0 + 0.6 * x),
        run(130.0, &arch),
    ]
    .concat()
}

struct Section<'a> {
    points: &'a [Point2f],
    profile: Profile,
    cfg: PieceConfig,
}

impl Section<'_> {
    /// The range of run `k`, which ends a quarter of a sample past its points.
    fn range(&self, k: usize) -> Range<f32> {
        let xs = self.points[k * N..(k + 1) * N].iter().map(|p| p.x);
        let (lo, hi) = xs.fold((f32::MAX, f32::MIN), |(a, b), x| (a.min(x), b.max(x)));
        let slack = 0.25 * (hi - lo) / (N - 1) as f32;
        lo - slack..hi + slack
    }

    /// The distance between two samples.
    fn pitch(&self) -> f32 {
        (self.points[N - 1].x - self.points[0].x).abs() / (N - 1) as f32
    }

    fn line(&self, k: usize) -> Fit<Line2f> {
        let piece = self.profile.line(self.range(k), &self.cfg);
        piece.expect("a config").fit.expect("a line")
    }

    fn end(&self, face: &Fit<Line2f>, end: FaceEnd) -> SheetEdge {
        let found = self.profile.end_of_face(face, end, self.pitch());
        SheetEdge::Point(found.expect("a drop").expect("an end"))
    }
}

type Numbers = Vec<(vision_metrology::relate::Measured, Unit)>;

fn on_section(p: &[Point2f], unit: f32, run: fn(&Section) -> Numbers) -> Reading {
    let section = Section {
        points: p,
        profile: Profile::new(p.iter().copied().map(Some).collect()),
        cfg: PieceConfig {
            fit: FitConfig {
                tol: 1e-4 * unit,
                ..FitConfig::default()
            },
            ..PieceConfig::default()
        },
    };
    let numbers = run(&section).into_iter().flat_map(|(m, unit)| {
        let sigma = m.sigma.expect("a sigma");
        [(m.value, unit), (sigma, unit)]
    });
    Reading::of([numbers.fold(Feature::at(p[0]), |f, (v, unit)| f.with(unit, v))])
}

fn a_step(s: &Section) -> Numbers {
    let step = step(&s.line(0), &s.line(1), 0.1).expect("a limit");
    let height = step.height.expect("a height");
    vec![(height, Unit::Length), (step.angle, Unit::Plain)]
}

fn a_seam(s: &Section) -> Numbers {
    let (left, right) = (s.line(0), s.line(1));
    let datum = Sheet {
        edge: s.end(&left, FaceEnd::Right),
        face: left,
    };
    let other = Sheet {
        edge: s.end(&right, FaceEnd::Left),
        face: right,
    };
    let seam = seam(&datum, &other, 0.1).expect("a limit");
    let flush = seam.flush.height.expect("a flush");
    vec![
        (seam.gap.expect("a gap"), Unit::Length),
        (flush, Unit::Length),
    ]
}

fn a_corner(s: &Section) -> Numbers {
    let level = s.line(1);
    let corner = corner(&level, &s.line(2)).expect("a corner");
    // From the level, where the corner lies.
    let off = vision_metrology::relate::point_line_distance(corner.point, &level);
    vec![(off, Unit::Length), (corner.angle, Unit::Plain)]
}

fn a_crown(s: &Section) -> Numbers {
    let base = s.line(0);
    let width = 11.5 * s.pitch();
    let top = s
        .profile
        .extremum(s.range(3), Extreme::Highest, Some(&base), width);
    vec![(top.expect("a range").expect("a top").height, Unit::Length)]
}

/// The area over the length, which is a length.
fn an_area(s: &Section) -> Numbers {
    let base = s.line(0);
    let hole = 2.0 * s.pitch();
    let mut area = s.profile.area(s.range(3), &base, hole).expect("a range");
    area.net.value /= area.length;
    area.net.sigma = area.net.sigma.map(|v| v / area.length);
    vec![(area.net, Unit::Length)]
}

/// A cloud whose height is the distance from its middle, less that of a tilted plane.
fn plate() -> Vec<Point2f> {
    (0..2 * N)
        .map(|i| {
            let (sin, cos) = (i as f32 * 2.4).sin_cos();
            Point2f::new(cos, sin) * (4.0 + i as f32)
        })
        .collect()
}

fn plane(p: &[Point2f], unit: f32) -> Result<PlaneFit, Error> {
    let cfg = FitConfig {
        tol: 1e-4 * unit,
        ..FitConfig::default()
    };
    let middle = p.iter().fold([0.0f64; 2], |m, p| {
        [m[0] + f64::from(p.x), m[1] + f64::from(p.y)]
    });
    let middle = middle.map(|m| m / p.len() as f64);
    let height = |p: &Point2f| 0.1 * (f64::from(p.x) - middle[0]).hypot(f64::from(p.y) - middle[1]);
    let points: Vec<Point3f> = (p.iter())
        .map(|p| Point3f::new(p.x, p.y, height(p) as f32))
        .collect();
    fit_plane(&points, &cfg)
}

fn a_plane(p: &[Point2f], unit: f32) -> Reading {
    plane(p, unit).map_or_else(Reading::refused, |f| {
        let center = Point2f::new(f.center[0] as f32, f.center[1] as f32);
        Reading::of([Feature::at(center)
            .with(Unit::Length, f.height)
            .with(Unit::Length, f.rms)
            .with(Unit::Length, f.max_dev)
            .with(Unit::Plain, f.cosine())
            .with(Unit::Length, f.point_sigma().expect("more than 3 points"))])
    })
}

fn two_planes(p: &[Point2f], unit: f32) -> Reading {
    let fits = plane(&p[..N], unit).and_then(|a| Ok((a, plane(&p[N..], unit)?)));
    fits.map_or_else(Reading::refused, |(a, b)| {
        let step = plane_step(&a, &b);
        Reading::of([Feature::at(p[0])
            .with(Unit::Length, step.height.value)
            .with(Unit::Length, step.height.sigma.expect("a sigma"))
            .with(Unit::Plain, step.angle)])
    })
}

const UP: Claim = No("a profile has an up");
const MISSING: Claim = No("a point that is not finite is a missing one");
const RUNS: Claim = No("the runs are told by their place in the list");

#[rustfmt::skip]
pub const TABLE: &[OnPoints] = &[
    //       operator                          points   run                                     shift    unit   size     turn     reverse  poison
    OnPoints("profile::step",                  section, |p, u| on_section(p, u, a_step),       [Ulps(4), Exact, Ulps(4), UP,      RUNS,    MISSING]),
    OnPoints("profile::seam",                  section, |p, u| on_section(p, u, a_seam),       [Ulps(4), Exact, Ulps(4), UP,      RUNS,    MISSING]),
    OnPoints("profile::corner",                section, |p, u| on_section(p, u, a_corner),     [Ulps(4), Exact, Ulps(4), UP,      RUNS,    MISSING]),
    OnPoints("profile::Profile::extremum",     section, |p, u| on_section(p, u, a_crown),      [Ulps(4), Exact, Ulps(4), UP,      RUNS,    MISSING]),
    OnPoints("profile::Profile::area",         section, |p, u| on_section(p, u, an_area),      [Ulps(4), Exact, Ulps(4), UP,      RUNS,    MISSING]),
    OnPoints("profile::plane_step",            plate,   two_planes,                            [Ulps(4), Exact, Ulps(4), Ulps(4), RUNS,    Exact]),
    OnPoints("fit::fit_plane",                 plate,   a_plane,                               [Ulps(4), Exact, Ulps(4), Ulps(4), Ulps(4), Exact]),
];

#[test]
fn the_table_holds() {
    point_table(TABLE);
}
