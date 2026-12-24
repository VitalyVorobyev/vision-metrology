//! Sampling, and the shapes that have an operator of their own.

use vm_primitives::geom::*;
use vm_primitives::{BorderMode, sample_bicubic, sample_bilinear, sample_nearest};

use crate::relations::*;
use crate::scenes::TEXTURE;

const SAMPLES: [(f32, f32); 6] = [
    (30.25, 41.5),
    (52.0, 37.0),
    (61.75, 29.125),
    (45.5, 45.5),
    (33.0, 50.25),
    (70.0, 60.875),
];

fn sampled(f: &Frame, read: impl Fn(Point2f) -> f32) -> Reading {
    Reading::of(SAMPLES.map(|(x, y)| {
        let p = f.at(x, y);
        Feature::at(p).with(Unit::Level, read(p))
    }))
}

/// A sample at a dyadic fraction blends small integers, which `f32` holds exactly.
#[rustfmt::skip]
pub const SAMPLING: &[OnImage] = &[
    //       operator                     scene     reach run        shift  scale  turn   gain   offset depth  stride tiny   poison
    OnImage("raster::sample_nearest",     &TEXTURE, 1, nearest,      [Exact, DRAWN, TIES,  Exact, Exact, Exact, Exact, EMPTY, Exact]),
    OnImage("raster::sample_bilinear",    &TEXTURE, 1, bilinear,     [Exact, DRAWN, Exact, Exact, Exact, Exact, Exact, EMPTY, Exact]),
    OnImage("raster::sample_bicubic",     &TEXTURE, 2, bicubic,      [Exact, DRAWN, Ulps(4), Exact, Ulps(4), Exact, Exact, EMPTY, Exact]),
    OnImage("geom::sample_bilinear_at",   &TEXTURE, 1, bilinear_at,  [Exact, DRAWN, Exact, Exact, Exact, Exact, Exact, EMPTY, Exact]),
];
const DRAWN: Claim = No("it reads pixels, and the scene is drawn anew at each size");
const TIES: Claim = No("a tie rounds away from zero, so to the other side after a quarter turn");
const EMPTY: Claim =
    No("an empty image panics without a constant border, as documented: see below");

fn nearest(i: &Raster, f: &Frame) -> Reading {
    on_any_depth!(i, |v| sampled(f, |p| vm_primitives::Pixel::to_f32(
        sample_nearest(&v, p.x, p.y, BorderMode::Clamp)
    )))
}
fn bicubic(i: &Raster, f: &Frame) -> Reading {
    on_any_depth!(i, |v| sampled(f, |p| sample_bicubic(
        &v,
        p.x,
        p.y,
        BorderMode::Clamp
    )))
}
fn bilinear(i: &Raster, f: &Frame) -> Reading {
    on_any_depth!(i, |v| sampled(f, |p| sample_bilinear(
        &v,
        p.x,
        p.y,
        BorderMode::Clamp
    )))
}
fn bilinear_at(i: &Raster, f: &Frame) -> Reading {
    on_any_depth!(i, |v| sampled(f, |p| sample_bilinear_at(
        &v,
        p,
        BorderMode::Clamp
    )))
}

/// The ellipse through the ends of its axes, taken to a conic and back.
fn conic(p: &[Point2f], _unit: f32) -> Reading {
    let axis = p[1] - p[0];
    let ellipse = Ellipse2f {
        center: p[0],
        semi_axes: Vec2f::new(axis.norm(), (p[2] - p[0]).norm()),
        angle: axis.y.atan2(axis.x),
    };
    match ellipse.to_conic().and_then(|c| c.to_ellipse()) {
        Err(e) => Reading::refused(e),
        Ok(e) => Reading::of([Feature::at(e.center)
            .with(Unit::Length, e.semi_major())
            .with(Unit::Length, e.semi_minor())]),
    }
}

fn circle_distance(p: &[Point2f], _unit: f32) -> Reading {
    let circle = Circle2f {
        center: p[0],
        radius: (p[1] - p[0]).norm(),
    };
    let d = circle.signed_distance(p[2]);
    if !d.is_finite() {
        return Reading::refused("not finite");
    }
    Reading::of([Feature::at(p[0]).with(Unit::Length, d)])
}

fn axes() -> Vec<Point2f> {
    vec![
        Point2f::new(12.0, -7.0),
        Point2f::new(92.0, 53.0),
        Point2f::new(-18.0, 33.0),
    ]
}

/// The same axes, then points on the ellipse and up to 3 px off it, along the axes.
fn near_an_ellipse() -> Vec<Point2f> {
    let along = |axis: usize, off: f32| {
        let (c, p) = (axes()[0], axes()[axis]);
        p + (p - c).normalize() * off
    };
    let mut points = axes();
    points.extend([0.0, 0.4, -0.4, 0.7, -0.7, 3.0].map(|off| along(1, off)));
    points.extend([0.0, 0.4, -0.4, 0.7, -0.7, 3.0].map(|off| along(2, off)));
    points
}
fn on_the_ellipse(p: &[Point2f], unit: f32) -> Reading {
    if p[..3].iter().any(|p| !p.x.is_finite() || !p.y.is_finite()) {
        // The shape is the caller's: only the points asked about are the operator's input.
        return Reading::refused("no ellipse");
    }
    let axis = p[1] - p[0];
    let ellipse = Ellipse2f {
        center: p[0],
        semi_axes: Vec2f::new(axis.norm(), (p[2] - p[0]).norm()),
        angle: axis.y.atan2(axis.x),
    };
    let near: Vec<bool> = p[3..]
        .iter()
        .map(|&p| ellipse.is_near_boundary(p, 0.5 * unit))
        .collect();
    if p[3..]
        .iter()
        .zip(&near)
        .any(|(p, near)| !(p.x.is_finite() && p.y.is_finite()) && !near)
    {
        return Reading::refused("a point that is not finite is not near");
    }
    let expected = [true, true, true, false, false, false];
    assert_eq!(
        near,
        [expected, expected].concat(),
        "within 0.5 of the ellipse"
    );
    Reading::of(p[3..].iter().map(|&p| Feature::at(p)))
}

/// The conic's coefficients are `f32` and it is solved through products of them, about the
/// origin. Here the centre is 14 px from it and the semi-axes 100 and 50: ten rounded
/// operations, times (100/50)² for the smaller eigenvalue, times the 100 px.
#[rustfmt::skip]
pub const TABLE: &[OnPoints] = &[
    //        operator                       points run              shift    unit      size      turn      reverse  poison
    OnPoints("geom::Ellipse2f::to_conic",    axes, conic,            [ORIGIN, Ulps(40), Ulps(40), Ulps(40), ROLES,   Exact]),
    OnPoints("geom::Ellipse2f::contains",    near_an_ellipse, on_the_ellipse, [Exact, Exact, BAND, Exact, ROLES, Exact]),
    OnPoints("geom::Circle2f",               axes, circle_distance,  [Ulps(1), Exact,   Exact,    Exact,    ROLES,   Exact]),
];
const ORIGIN: Claim =
    No("f32 coefficients about the origin lose the size of a far ellipse, as documented");
const BAND: Claim = No("its tolerance is a length that must grow with the ellipse: `unit`");
const ROLES: Claim = No("each point has its own role");

/// Public functions that the tables do not cover, and why.
pub const NOT_IN_A_TABLE: &[(&str, &str)] = &[
    (
        "geom::parabolic_peak_offset",
        "a formula on three numbers; `peak_offset_ignores_gain_and_offset`",
    ),
    (
        "geom::similarity_from_parts",
        "builds a transform; `a_similarity_survives_its_parts`",
    ),
    ("geom::similarity_parts", "the inverse of the one above"),
    (
        "geom::transform_point",
        "applies a transform; `a_similarity_survives_its_parts`",
    ),
    (
        "geom::transform_vec",
        "applies a transform; `a_similarity_survives_its_parts`",
    ),
    (
        "geom::wrap_angle",
        "a formula on one number; `wrapped_angles_stay_in_range`",
    ),
    (
        "pyr::base_to_level",
        "a formula on one number, used by the `Pyramid` row",
    ),
    (
        "pyr::level_to_base",
        "its inverse; `level_coordinates_are_inverse`",
    ),
];

#[test]
fn the_sampling_table_holds() {
    image_table(SAMPLING);
}

#[test]
fn the_table_holds() {
    point_table(TABLE);
}

#[test]
fn one_pixel_is_sampled_everywhere() {
    let img = vm_primitives::Image::new_fill(1, 1, 42u8);
    for border in [
        BorderMode::Clamp,
        BorderMode::Reflect101,
        BorderMode::Constant(42),
    ] {
        for (x, y) in [(0.0, 0.0), (-3.5, 9.0), (8e3, -8e3), (f32::NAN, 0.0)] {
            assert_eq!(
                sample_nearest(&img.as_view(), x, y, border),
                42,
                "nearest at ({x}, {y}), {border:?}"
            );
            let v = sample_bilinear(&img.as_view(), x, y, border);
            // A position that is no place gives no number.
            assert!(
                v == 42.0 || x.is_nan(),
                "bilinear at ({x}, {y}), {border:?}: {v}"
            );
        }
    }
}

#[test]
fn a_sample_from_very_far_away_is_the_border() {
    let img = vm_primitives::Image::new_fill(3, 3, 42u8);
    for x in [1e19, -1e19, f32::MAX] {
        assert_eq!(
            sample_nearest(&img.as_view(), x, 1.0, BorderMode::Clamp),
            42,
            "nearest at {x}"
        );
        assert_eq!(
            sample_bilinear(&img.as_view(), x, 1.0, BorderMode::Clamp),
            42.0,
            "bilinear at {x}"
        );
    }
}

#[test]
fn peak_offset_ignores_gain_and_offset() {
    let at = |g: f32, o: f32| parabolic_peak_offset(3.0 * g + o, 9.0 * g + o, 7.0 * g + o);
    for (g, o) in [
        (1.0, 0.0),
        (1024.0, 0.0),
        (1.0 / 1024.0, 0.0),
        (2f32.powi(-50), 0.0),
        (1.0, 4096.0),
        (-1.0, 0.0),
    ] {
        assert_eq!(at(g, o), Some(0.25), "gain {g}, offset {o}");
    }
    // A flat bracket has no vertex, and one outside the bracket is not clamped.
    assert_eq!(parabolic_peak_offset(1.0, 1.0, 1.0), None);
    assert_eq!(parabolic_peak_offset(0.0, 1.0, 2.0), None);
    assert_eq!(parabolic_peak_offset(-16.0, -9.0, -4.0), Some(3.0));
    for bad in [f32::NAN, f32::INFINITY] {
        assert_eq!(parabolic_peak_offset(bad, 1.0, 0.0), None);
        assert_eq!(parabolic_peak_offset(0.0, 1.0, bad), None);
    }
}

#[test]
fn a_similarity_survives_its_parts() {
    for scale in [1e-3f32, 1.0, 1e3] {
        for angle in [-3.0f32, 0.0, 1.5] {
            let t = Vec2f::new(8000.0, -8000.0);
            let sim = similarity_from_parts(t, angle, scale);
            let (t2, a2, s2) = similarity_parts(&sim);
            assert_eq!((t2, s2), (t, scale));
            // The angle comes back through a sine, a cosine and an arctangent.
            assert!(
                (a2 - angle).abs() <= 4.0 * f32::EPSILON * angle.abs().max(1.0),
                "{a2} instead of {angle}"
            );
            let (p, q) = (Point2f::new(30.0, 4.0), Point2f::new(29.0, 6.0));
            let moved = transform_point(&sim, p) - transform_point(&sim, q);
            // Each point is rounded twice at up to 8000 + 31·scale.
            let tol = 4.0 * f32::EPSILON * (8000.0 + 31.0 * scale);
            assert!(
                (moved - transform_vec(&sim, p - q)).norm() <= tol,
                "scale {scale}, angle {angle}"
            );
        }
    }
}

#[test]
fn wrapped_angles_stay_in_range() {
    use core::f32::consts::PI;
    for k in -40..=40 {
        for a in [-3.1f32, -PI, 0.0, 1.0, PI] {
            let turned = a + k as f32 * core::f32::consts::TAU;
            let w = wrap_angle(turned);
            assert!(w > -PI && w <= PI, "{turned} wraps to {w}");
        }
    }
}

#[test]
fn level_coordinates_are_inverse() {
    use vm_primitives::{base_to_level, level_to_base};
    // The centre of the block that a pixel of the level stands for.
    let first = [0, 1, 2, 3].map(|level| level_to_base(0.0, level));
    assert_eq!(first, [0.0, 0.5, 1.5, 3.5]);
    for level in 0..6 {
        for v in [0.0f32, 0.25, 17.5, 999.0] {
            assert_eq!(
                base_to_level(level_to_base(v, level), level),
                v,
                "level {level}"
            );
        }
    }
}
