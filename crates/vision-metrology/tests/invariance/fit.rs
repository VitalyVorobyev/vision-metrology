//! Fits of lines, circles, ellipses and transforms.

use vision_metrology::fit::*;
use vision_metrology::{OrientedRect2f, Point2f, Slot2f, Vec2f};

use crate::relations::*;

/// Point `i` of a run, off its place by up to 0.2 px: a fit must have a residual to report.
fn jitter(i: usize) -> Vec2f {
    let k = i as f32;
    Vec2f::new((k * 12.9).sin(), (k * 78.2).cos()) * 0.14
}

fn line() -> Vec<Point2f> {
    (0..40)
        .map(|i| Point2f::new(-40.0 + 2.0 * i as f32, 10.0 + 1.1 * i as f32) + jitter(i))
        .collect()
}

/// 200 degrees of a circle, or of an ellipse.
fn arc(a: f32, b: f32) -> Vec<Point2f> {
    let at = |i: usize| (i as f32 * 5.0).to_radians().sin_cos();
    (0..41)
        .map(|i| Point2f::new(9.0 + a * at(i).1, -4.0 + b * at(i).0) + jitter(i))
        .collect()
}

/// Twelve points and, after them, where a turn by 0.3 rad and a scale of 1.02 took them.
fn pairs() -> Vec<Point2f> {
    let src: Vec<Point2f> = (0..12)
        .map(|i| Point2f::new((i % 4) as f32 * 30.0 - 40.0, (i / 4) as f32 * 45.0 - 50.0))
        .collect();
    let (s, c) = (1.02 * 0.3f32.sin(), 1.02 * 0.3f32.cos());
    let dst = src
        .iter()
        .enumerate()
        .map(|(i, p)| Point2f::new(c * p.x - s * p.y + 5.0, s * p.x + c * p.y - 3.0) + jitter(i));
    src.iter().copied().chain(dst).collect()
}

fn plain(unit: f32) -> FitConfig {
    FitConfig {
        tol: 1e-4 * unit,
        ..Default::default()
    }
}

/// A consensus stage and a robust loss, with their lengths in the unit of the points.
fn robust(unit: f32) -> FitConfig {
    let ransac = RansacConfig {
        inlier_tol: unit,
        ..Default::default()
    };
    FitConfig {
        loss: RobustLoss::Tukey { c: unit },
        ransac: Some(ransac),
        ..plain(unit)
    }
}

fn quality<M>(f: Feature, fit: &Fit<M>) -> Feature {
    f.with(Unit::Length, fit.rms)
        .with(Unit::Length, fit.max_dev)
        .with(Unit::Plain, fit.n_used as f64)
}

/// The feet of the first and the last point on the fitted line, and the residuals.
fn line_reading(p: &[Point2f], cfg: &FitConfig) -> Reading {
    match fit_line(p, cfg) {
        Err(e) => Reading::refused(e),
        Ok(fit) => Reading::of([p[0], p[p.len() - 1]].map(|q| {
            let (c, d) = (fit.model.p.cast::<f64>(), fit.model.dir.cast::<f64>());
            let foot = c + d * (q.cast::<f64>() - c).dot(&d);
            quality(
                Feature {
                    points: vec![[foot.x, foot.y]],
                    numbers: vec![],
                },
                &fit,
            )
        })),
    }
}

fn circle_reading(p: &[Point2f], cfg: &FitConfig) -> Reading {
    fit_circle(p, cfg).map_or_else(Reading::refused, |fit| {
        Reading::of([quality(
            Feature::at(fit.model.center).with(Unit::Size, fit.model.radius),
            &fit,
        )])
    })
}

/// The centre and both ends of both axes.
fn ellipse_reading(p: &[Point2f], cfg: &FitConfig) -> Reading {
    use core::f32::consts::FRAC_PI_2;
    fit_ellipse(p, cfg).map_or_else(Reading::refused, |fit| {
        let ends = (0..4).map(|k| Feature::at(fit.model.point_at(k as f32 * FRAC_PI_2)));
        Reading::of(ends.chain([quality(Feature::at(fit.model.center), &fit)]))
    })
}

/// Where the transform takes the first and last source point, and how well it knows that.
fn rigid_reading(p: &[Point2f], cfg: &FitConfig) -> Reading {
    let (src, dst) = p.split_at(p.len() / 2);
    fit_rigid(src, dst, None, cfg).map_or_else(Reading::refused, |r| {
        Reading::of([src[0], src[src.len() - 1]].map(|q| {
            let sigma = r.point_covariance(q).expect("spare pairs").trace().sqrt();
            quality(Feature::at(r.fit.model * q), &r.fit).with(Unit::Length, sigma)
        }))
    })
}

fn similarity_reading(p: &[Point2f], cfg: &FitConfig) -> Reading {
    let (src, dst) = p.split_at(p.len() / 2);
    fit_similarity(src, dst, None, cfg).map_or_else(Reading::refused, |r| {
        Reading::of([src[0], src[src.len() - 1]].map(|q| {
            let sigma = r
                .point_covariance(q)
                .expect("more than two pairs")
                .trace()
                .sqrt();
            quality(Feature::at(r.fit.model * q), &r.fit).with(Unit::Length, sigma)
        }))
    })
}

/// Ten points on each side of a rectangle, side after side.
fn rect() -> Vec<Point2f> {
    let corners = OrientedRect2f {
        center: Point2f::new(9.0, -4.0),
        half_size: Vec2f::new(60.0, 25.0),
        angle: 0.3,
    }
    .corners();
    let side = |k: usize| {
        let (a, b) = (corners[(k + 3) % 4], corners[k]);
        (0..10).map(move |i| a + (b - a) * (0.05 + 0.1 * i as f32) + jitter(10 * k + i))
    };
    (0..4).flat_map(side).collect()
}

/// Ten points on each side of a slot, and on each end.
fn slot() -> Vec<Point2f> {
    let (u, v) = (Vec2f::new(0.96, 0.28), Vec2f::new(-0.28, 0.96));
    let center = Point2f::new(9.0, -4.0);
    let side = |k: usize| {
        let sign = [1.0, -1.0][k % 2];
        (0..10).map(move |i| {
            let t = (i as f32 - 4.5) / 5.0;
            let (x, y) = if k < 2 {
                (40.0 * t, sign * 20.0)
            } else {
                let (s, c) = (1.5 * t).sin_cos();
                (sign * (45.0 + 20.0 * c), 20.0 * s)
            };
            center + u * x + v * y + jitter(10 * k + i)
        })
    };
    (0..4).flat_map(side).collect()
}

/// The parts as [`rect`] and [`slot`] list them. A mirror turns the order around: the sides at
/// ±90° change places, and the operator is told so, as a caller would.
fn parts(
    p: &[Point2f],
    swapped: impl Fn(&[&[Point2f]; 4]) -> bool,
    at: [usize; 2],
) -> [&[Point2f]; 4] {
    let mut parts: [&[Point2f]; 4] = std::array::from_fn(|k| &p[10 * k..10 * (k + 1)]);
    if swapped(&parts) {
        parts.swap(at[0], at[1]);
    }
    parts
}

fn middle(p: &[Point2f]) -> Point2f {
    Point2f::from(p.iter().map(|p| p.coords).sum::<Vec2f>() / p.len() as f32)
}

/// The corner between sides 0 and 1, the centre, and the sizes.
fn rect_reading(p: &[Point2f], cfg: &FitConfig) -> Reading {
    let mirrored = |s: &[&[Point2f]; 4]| {
        let [a, b, c, d] = s.map(middle);
        (a - c).perp(&(b - d)) < 0.0
    };
    let parts = parts(p, mirrored, [1, 3]);
    fit_rect(parts, cfg)
        .and_then(|r| r.rect)
        .map_or_else(Reading::refused, |fit| {
            let h = fit.model.half_size;
            Reading::of([quality(
                Feature::at(fit.model.center)
                    .with(Unit::Size, h.x)
                    .with(Unit::Size, h.y),
                &fit,
            )])
        })
}

/// The centres of both ends, and the radius.
fn slot_reading(p: &[Point2f], cfg: &FitConfig) -> Reading {
    let mirrored = |s: &[&[Point2f]; 4]| {
        let [a, b, c, d] = s.map(middle);
        (c - d).perp(&(a - b)) < 0.0
    };
    let [a, b, c, d] = parts(p, mirrored, [0, 1]);
    fit_slot([a, b], [c, d], cfg)
        .and_then(|r| r.slot)
        .map_or_else(Reading::refused, |fit| {
            let Slot2f { radius, .. } = fit.model;
            Reading::of(
                fit.model
                    .end_centers()
                    .map(|p| quality(Feature::at(p).with(Unit::Size, radius), &fit)),
            )
        })
}

/// Points that are exactly on a line, in every frame.
fn collinear() -> Vec<Point2f> {
    (0..12)
        .map(|i| Point2f::new(-20.0 + 4.0 * i as f32, 10.0 + 3.0 * i as f32))
        .collect()
}
/// A fit that says that the points are on a line reads as the first of them.
fn says_degenerate<M>(p: &[Point2f], fit: Result<Fit<M>, vision_metrology::Error>) -> Reading {
    match fit {
        Err(vision_metrology::Error::Degenerate(_))
            if p.iter().all(|p| p.x.is_finite() && p.y.is_finite()) =>
        {
            Reading::of([Feature::at(p[0])])
        }
        Err(e) => Reading::refused(e),
        Ok(_) => panic!("a fit to points on a line"),
    }
}

/// The points are exact in every frame and the sums run in `f64`, so what is left is the
/// `f32` rounding of the result: of a centre and a radius, of a centroid and a direction
/// (a foot is 100 px along it), or of an angle and a translation (applied in `f32`: four
/// more roundings at the coordinate's size). `Size` stops at `tol`, 1e-4 px from the end of
/// a quadratically converging iteration.
#[rustfmt::skip]
pub const TABLE: &[OnPoints] = &[
    //        operator                 points              run                                       shift    unit     size     turn     reverse  poison
    OnPoints("fit::fit_line",          line,               |p, u| line_reading(p, &plain(u)),        [Ulps(2), Exact,  Exact,   Ulps(2), Ulps(2), Exact]),
    OnPoints("fit::fit_line (robust)", line,               |p, u| line_reading(p, &robust(u)),       [Ulps(2), Ulps(1), LENGTHS, Ulps(2), DRAWS,   Exact]),
    OnPoints("fit::fit_circle",        || arc(60.0, 60.0), |p, u| circle_reading(p, &plain(u)),      [Ulps(1), Exact,  Ulps(1), Ulps(1), Ulps(1), Exact]),
    OnPoints("fit::fit_circle (robust)", || arc(60.0, 60.0), |p, u| circle_reading(p, &robust(u)),   [Ulps(1), Exact,  LENGTHS, Ulps(1), DRAWS,   Exact]),
    OnPoints("fit::fit_ellipse",       || arc(80.0, 50.0), |p, u| ellipse_reading(p, &plain(u)),     [Ulps(4), Ulps(4), Ulps(4), Ulps(4), Ulps(4), Exact]),
    OnPoints("fit::fit_ellipse (robust)", || arc(80.0, 50.0), |p, u| ellipse_reading(p, &robust(u)), [Ulps(4), Ulps(4), LENGTHS, Ulps(4), DRAWS,  Exact]),
    OnPoints("fit::fit_circle (a line)", collinear,        |p, u| says_degenerate(p, fit_circle(p, &plain(u))),   [ON_LINE, ON_LINE, ON_LINE, ON_LINE, ENDS, Exact]),
    OnPoints("fit::fit_ellipse (a line)", collinear,       |p, u| says_degenerate(p, fit_ellipse(p, &plain(u))),  [ON_LINE, ON_LINE, ON_LINE, ON_LINE, ENDS, Exact]),
    OnPoints("fit::fit_rect",          rect,               |p, u| rect_reading(p, &plain(u)),        [Ulps(2), Exact,  Ulps(2), Ulps(2), SIDES,   Exact]),
    OnPoints("fit::fit_rect (robust)", rect,               |p, u| rect_reading(p, &robust(u)),       [Ulps(2), Ulps(2), LENGTHS, Ulps(2), SIDES,  Exact]),
    OnPoints("fit::fit_slot",          slot,               |p, u| slot_reading(p, &plain(u)),        [Ulps(2), Exact,  Ulps(2), Ulps(2), SIDES,   Exact]),
    OnPoints("fit::fit_slot (robust)", slot,               |p, u| slot_reading(p, &robust(u)),       [Ulps(2), Ulps(2), LENGTHS, Ulps(2), SIDES,  Exact]),
    OnPoints("fit::fit_rigid",         pairs,              |p, u| rigid_reading(p, &plain(u)),       [Ulps(4), Ulps(4), Ulps(4), Ulps(4), PAIRS, Exact]),
    OnPoints("fit::fit_rigid (robust)", pairs,             |p, u| rigid_reading(p, &robust(u)),      [Ulps(4), Ulps(4), LENGTHS, Ulps(4), PAIRS, Exact]),
    OnPoints("fit::fit_similarity",    pairs,              |p, u| similarity_reading(p, &plain(u)),  [Ulps(4), Ulps(4), Ulps(4), Ulps(4), PAIRS, Exact]),
    OnPoints("fit::fit_similarity (robust)", pairs,        |p, u| similarity_reading(p, &robust(u)), [Ulps(4), Ulps(4), LENGTHS, Ulps(4), PAIRS, Exact]),
];
/// Lines whose points are rounded: `points_on_a_line_are_no_curve`.
const ON_LINE: Claim = Exact;
const ENDS: Claim = No("the reading is the first point");
const LENGTHS: Claim =
    No("the loss and the inlier distance are lengths, so they must grow with the points: `unit`");
const DRAWS: Claim = No("the consensus stage draws points by index");
const SIDES: Claim = No("the side of a point is told by its place in the list");
const PAIRS: Claim = No("the first half are sources and the second destinations");

#[test]
fn the_table_holds() {
    point_table(TABLE);
}

/// Points on a line fix no circle and no ellipse, at any slope, size and distance from the
/// origin: what bends them is the rounding of their coordinates. A real arc still fits.
#[test]
fn points_on_a_line_are_no_curve() {
    let cfg = FitConfig::default();
    let mut wrong = Vec::new();
    for exponent in [-10, -3, 0, 5, 10] {
        let size = 2f64.powi(exponent);
        for distance in [0.0, 10.0, 1000.0, 1e6] {
            for degrees in (0..180).step_by(7) {
                let (sin, cos) = f64::from(degrees).to_radians().sin_cos();
                let (x0, y0) = (distance * size, -0.7 * distance * size);
                // The k-th point, off the line by `bend` at the middle.
                let run = |bend: f64| -> Vec<Point2f> {
                    (-10..=10)
                        .map(|k| f64::from(k) * 5.0)
                        .map(|t| (t * size, bend * size * (1.0 - t * t / 2500.0)))
                        .map(|(u, v)| (x0 + u * cos - v * sin, y0 + u * sin + v * cos))
                        .map(|(x, y)| Point2f::new(x as f32, y as f32))
                        .collect()
                };
                let straight = run(0.0);
                let fits = [
                    fit_circle(&straight, &cfg).is_ok(),
                    fit_ellipse(&straight, &cfg).is_ok(),
                    // 10 px over a chord of 100 px, seen through rounding steps of 0.06 px.
                    fit_circle(&run(10.0), &cfg).is_err(),
                ];
                if fits.contains(&true) {
                    wrong.push((exponent, distance, degrees, fits));
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} cases, first {:?}: a circle and an ellipse on a line, no circle on an arc",
        wrong.len(),
        wrong[0]
    );
}

/// How well a pose is known depends on its points, not on how far from the origin they are.
/// The points lie within 12 px, on a grid of 2⁻⁶ px that `f32` holds at every distance here.
#[test]
fn a_pose_is_known_as_well_far_from_the_origin() {
    let grid = |v: f32| (v * 8.0).round() / 64.0;
    let sigmas = |shift: f32| {
        let p: Vec<Point2f> = pairs()
            .iter()
            .map(|p| Point2f::new(grid(p.x) + shift, grid(p.y) - shift))
            .collect();
        let (src, dst) = p.split_at(p.len() / 2);
        let cfg = FitConfig::default();
        let rigid = fit_rigid(src, dst, None, &cfg)
            .expect("a pose")
            .point_covariance(src[0])
            .expect("spare pairs");
        let similar = fit_similarity(src, dst, None, &cfg)
            .expect("a pose")
            .point_covariance(src[0])
            .expect("spare pairs");
        [rigid.trace(), similar.trace()]
    };
    let near = sigmas(0.0);
    for shift in [1000.0, 8000.0, 50_000.0, 100_000.0] {
        // The pose's angle and scale are rounded to f32, which moves the point by half a step
        // at its distance, seen against points about 4 px apart, in both factors.
        let tol = 1e-6 + f64::from(shift * f32::EPSILON);
        for (a, b) in near.into_iter().zip(sigmas(shift)) {
            assert!(
                (a - b).abs() <= tol * a,
                "a variance of {a} px² at the origin and {b} px² at {shift}"
            );
        }
    }
}

fn bad_loss(p: &[Point2f], loss: RobustLoss) -> [Reading; 2] {
    let cfg = FitConfig {
        loss,
        ..Default::default()
    };
    [line_reading(p, &cfg), circle_reading(p, &cfg)]
}
fn ransac(cfg: RansacConfig) -> Reading {
    circle_reading(
        &arc(60.0, 60.0),
        &FitConfig {
            ransac: Some(cfg),
            ..Default::default()
        },
    )
}
fn weighted(w: f32) -> Reading {
    let p = pairs();
    let mut weights = [1.0; 12];
    weights[3] = w;
    fit_rigid(&p[..12], &p[12..], Some(&weights), &FitConfig::default())
        .map_or_else(Reading::refused, |r| {
            Reading::of([Feature::at(r.fit.model * p[0])])
        })
}

#[rustfmt::skip]
const SETTINGS: &[Setting] = &[
    //       setting                        run                                                                   NaN    +inf   −1
    Setting("fit_line, Huber k",            |v| bad_loss(&line(), RobustLoss::Huber { k: v })[0].clone(),          [Exact, WIDE, Exact]),
    Setting("fit_line, Tukey c",            |v| bad_loss(&line(), RobustLoss::Tukey { c: v })[0].clone(),          [Exact, WIDE, Exact]),
    Setting("fit_circle, Huber k",          |v| bad_loss(&arc(60.0, 60.0), RobustLoss::Huber { k: v })[1].clone(), [Exact, WIDE, Exact]),
    Setting("fit_circle, Tukey c",          |v| bad_loss(&arc(60.0, 60.0), RobustLoss::Tukey { c: v })[1].clone(), [Exact, WIDE,  Exact]),
    Setting("RansacConfig::inlier_tol",     |v| ransac(RansacConfig { inlier_tol: v, ..Default::default() }),      [Exact, WIDE,  Exact]),
    Setting("FitConfig::tol",               |v| circle_reading(&arc(60.0, 60.0), &FitConfig { tol: v, ..Default::default() }), [Exact, FIRST, LAST]),
    Setting("fit_rigid, a weight",          weighted,                                                              [Exact, Exact, Exact]),
];
const WIDE: Claim = No("an endless reach takes every point in full");
const LAST: Claim = No("no update is below it: every iteration, as documented");
const FIRST: Claim = No("every update is below it: one iteration, as documented");

#[test]
fn bad_settings() {
    settings(SETTINGS);
}
