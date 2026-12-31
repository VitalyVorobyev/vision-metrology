//! Distances and angles between points, lines and circles.

use nalgebra::{Matrix2, Matrix3, RowVector2, RowVector3, Vector2};
use vm_primitives::{Circle2f, Line2f};

use super::edge::Edge;
use super::{Measured, MeasuredPoint};
use crate::fit::Fit;
use crate::fit::uncertainty::is_covariance;

/// Below this sine two `f32` directions are parallel to within their rounding.
const PARALLEL: f64 = 1e-6;

fn add(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    Some(a? + b?)
}

fn position(p: MeasuredPoint) -> Vector2<f64> {
    Vector2::new(p.x, p.y)
}

/// Distance and unit vector from `a` to `b`. For two points in one place it is the direction in
/// which their distance is known worst.
fn between(a: MeasuredPoint, b: MeasuredPoint) -> (f64, Vector2<f64>) {
    let d = position(b) - position(a);
    let length = d.norm();
    if length > 0.0 {
        return (length, d / length);
    }
    let Some((a, b)) = a.covariance.zip(b.covariance) else {
        return (length, Vector2::x());
    };
    let c = a + b;
    let turn = 0.5 * (2.0 * c[(0, 1)]).atan2(c[(0, 0)] - c[(1, 1)]);
    (length, Vector2::new(turn.cos(), turn.sin()))
}

/// NaN for a matrix that is no covariance.
fn variance_along(p: MeasuredPoint, u: Vector2<f64>) -> Option<f64> {
    p.covariance.map(|c: Matrix2<f64>| {
        if is_covariance(&c) {
            u.dot(&(c * u))
        } else {
            f64::NAN
        }
    })
}

/// Distance between two points: circle centres, ellipse centres, corners or plain points.
///
/// A distance of a few standard deviations reads too large on average, see the
/// [module](super).
pub fn point_point_distance(a: impl Into<MeasuredPoint>, b: impl Into<MeasuredPoint>) -> Measured {
    let (a, b) = (a.into(), b.into());
    let (distance, u) = between(a, b);
    let variance = add(variance_along(a, u), variance_along(b, u));
    Measured::new(distance, variance, a.status.and(b.status))
}

/// Distance of a point from a line, never negative.
///
/// The line is infinite: a point beyond the end of the edge is measured from its extension, and
/// the error of the angle grows with the distance from the middle of the edge.
pub fn point_line_distance(point: impl Into<MeasuredPoint>, line: &Fit<Line2f>) -> Measured {
    let (point, line) = (point.into(), Edge::from(line));
    let (along, off) = line.coordinates(position(point));
    let variance = add(
        variance_along(point, line.normal()),
        line.variance(along, 1.0),
    );
    Measured::new(off.abs(), variance, point.status.and(line.status))
}

/// Where two lines cross, with the covariance of the corner. Both lines are infinite.
///
/// `None` for parallel lines. The corner of two nearly parallel ones is badly determined, and
/// its covariance says so.
pub fn line_line_intersection(a: &Fit<Line2f>, b: &Fit<Line2f>) -> Option<MeasuredPoint> {
    let (a, b) = (Edge::from(a), Edge::from(b));
    let sin = a.dir.perp(&b.dir);
    if sin.is_nan() || sin.abs() <= PARALLEL {
        return None;
    }
    // From the point of `a`, so that a distant origin costs no digits.
    let t = (b.p - a.p).perp(&b.dir) / sin;
    let x = a.p + a.dir * t;
    let cov = a.variance(t, 1.0).zip(b.variance(b.coordinates(x).0, 1.0));
    let cov = cov.map(|(va, vb)| {
        // `n · δx` is the displacement of each line where they cross.
        let (na, nb) = (a.normal(), b.normal());
        let inverse = Matrix2::new(nb.y, -na.y, -nb.x, na.x) / na.perp(&nb);
        inverse * Matrix2::from_diagonal(&Vector2::new(va, vb)) * inverse.transpose()
    });
    Some(MeasuredPoint {
        x: x.x,
        y: x.y,
        covariance: cov,
        status: a.status.and(b.status),
    })
}

/// The smaller angle between two lines, in radians, 0 to π/2.
///
/// The lines have no direction, so 100° reads as 80°. Within a few standard deviations of 0 or of
/// π/2 the value is folded back and its spread is smaller than stated. For edges that should be
/// parallel or square use [`parallelism`](super::parallelism) or
/// [`perpendicularity`](super::perpendicularity), whose angle has a sign.
pub fn line_line_angle(a: &Fit<Line2f>, b: &Fit<Line2f>) -> Measured {
    let (a, b) = (Edge::from(a), Edge::from(b));
    let angle = a.dir.perp(&b.dir).abs().atan2(a.dir.dot(&b.dir).abs());
    let variance = add(a.variance(1.0, 0.0), b.variance(1.0, 0.0));
    Measured::new(angle, variance, a.status.and(b.status))
}

/// Distance from a line to the outline of a circle: that of the centre less the radius.
///
/// Negative when the line cuts the circle, by how far it reaches in. The line is infinite.
pub fn line_circle_distance(line: &Fit<Line2f>, circle: &Fit<Circle2f>) -> Measured {
    let line = Edge::from(line);
    let center = MeasuredPoint::from(circle);
    let (along, off) = line.coordinates(position(center));
    let n = line.normal() * if off < 0.0 { -1.0 } else { 1.0 };
    let of_circle = circle
        .covariance()
        .map(|c| quadratic(&c, RowVector3::new(n.x, n.y, -1.0)));
    Measured::new(
        off.abs() - f64::from(circle.model.radius),
        add(of_circle, line.variance(along, 1.0)),
        line.status.and(circle.status),
    )
}

fn quadratic(c: &Matrix3<f64>, g: RowVector3<f64>) -> f64 {
    (g * c * g.transpose())[(0, 0)]
}

/// Smallest distance between the outlines of two circles, not between their centres.
///
/// - Apart: the clearance between them.
/// - One inside the other: the thinnest wall of the ring.
/// - Crossing: negative, by how far one has to move until they only touch.
pub fn circle_circle_distance(a: &Fit<Circle2f>, b: &Fit<Circle2f>) -> Measured {
    let (big, small) = if a.model.radius >= b.model.radius {
        (a, b)
    } else {
        (b, a)
    };
    let (distance, u) = between(big.into(), small.into());
    let (r, s) = (f64::from(big.model.radius), f64::from(small.model.radius));
    let (outside, inside) = (distance - r - s, r - s - distance);
    let u: RowVector2<f64> = u.transpose();
    // Derivatives by the centre and the radius of each circle.
    let (value, g, h) = if outside >= inside {
        (outside, (-u, -1.0), (u, -1.0))
    } else {
        (inside, (u, 1.0), (-u, -1.0))
    };
    let of = |fit: &Fit<Circle2f>, (n, r): (RowVector2<f64>, f64)| {
        fit.covariance()
            .map(|c| quadratic(&c, RowVector3::new(n.x, n.y, r)))
    };
    Measured::new(value, add(of(big, g), of(small, h)), a.status.and(b.status))
}

/// How far a circle is off a reference circle, from [`concentricity`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Concentricity {
    /// Distance between the centres.
    pub distance: Measured,
    /// Diameter of the smallest zone around the reference centre that holds the other centre:
    /// twice the distance. A concentricity on a drawing limits this one.
    pub zone_diameter: Measured,
}

/// How far the centre of `feature` is from that of `reference`.
///
/// A distance of a few standard deviations reads too large on average, see the
/// [module](super): two circles with one centre never measure 0.
pub fn concentricity(feature: &Fit<Circle2f>, reference: &Fit<Circle2f>) -> Concentricity {
    let distance = point_point_distance(feature, reference);
    Concentricity {
        distance,
        zone_diameter: Measured {
            value: 2.0 * distance.value,
            sigma: distance.sigma.map(|s| 2.0 * s),
            ..distance
        },
    }
}

/// Diameter of a fitted circle.
pub fn diameter(circle: &Fit<Circle2f>) -> Measured {
    Measured::new(
        2.0 * f64::from(circle.model.radius),
        circle.covariance().map(|c| 4.0 * c[(2, 2)]),
        circle.status,
    )
}
