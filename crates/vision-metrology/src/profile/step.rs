//! Steps and corners between two straight pieces.

use nalgebra::Vector2;
use vm_primitives::{Error, Line2f};

use crate::fit::Fit;
use crate::relate::edge::Edge;
use crate::relate::{Measured, MeasuredPoint, line_line_intersection};

/// Why a [`Step`] has no height.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum StepReject {
    /// The angle between the pieces is above the limit of the caller.
    TooOblique,
    /// The pieces lie over each other along the datum, so there is no step between them.
    Overlap,
}

impl StepReject {
    /// A short name for logs, the same as in Python.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TooOblique => "too_oblique",
            Self::Overlap => "overlap",
        }
    }
}

/// The step from one straight piece of a profile to another, from [`step`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Step {
    /// Height of the other piece over the datum, positive above it, or why there is none.
    pub height: Result<Measured, StepReject>,
    /// Angle from the datum to the other piece in radians, positive when the other one rises more.
    pub angle: Measured,
}

/// `fit` with its direction towards positive `x`, and so with its normal up. A vertical one points
/// up.
pub(super) fn rightward(fit: &Fit<Line2f>) -> Edge {
    let edge = Edge::from(fit);
    let back = edge.dir.x < 0.0 || (edge.dir.x == 0.0 && edge.dir.y < 0.0);
    if back { edge.reversed() } else { edge }
}

/// Stations of the ends of `edge` along `datum`, in ascending order.
fn span(datum: &Edge, edge: &Edge) -> (f64, f64) {
    let at = |t: f64| datum.coordinates(edge.p + edge.dir * t).0;
    let (a, b) = (at(edge.lo), at(edge.hi));
    (a.min(b), a.max(b))
}

/// Height of `other` over `datum` at the station `s` of the datum.
pub(super) fn height_at(datum: &Edge, other: &Edge, s: f64) -> Measured {
    let (along, up) = (datum.dir, datum.normal());
    let d = other.p - datum.p;
    let (sin, cos) = (datum.dir.perp(&other.dir), datum.dir.dot(&other.dir));
    let run = s - along.dot(&d);
    let height = up.dot(&d) + run * sin / cos;
    // The other line, met along the normal of the datum: an error across it is longer by `1 / cos`.
    let of_other = other.variance(run / (cos * cos), 1.0 / cos);
    // A turn of the datum moves the place as well as the height.
    let of_datum = datum.variance(s + height * sin / cos, 1.0);
    let variance = of_other.zip(of_datum).map(|(a, b)| a + b);
    Measured::new(height, variance, datum.status.and(other.status))
}

pub(super) fn check_angle(max_angle: f64) -> Result<(), Error> {
    if (0.0..std::f64::consts::FRAC_PI_2).contains(&max_angle) {
        Ok(())
    } else {
        Err(Error::InvalidConfig(
            "profile: max_angle must be at least 0 and below a right angle",
        ))
    }
}

/// The step from the piece `datum` to the piece `other` beside it, such as the thickness of a sheet
/// that lies on another, or the flush of two sheets.
///
/// It is measured square to `datum`, midway between the ends of the two pieces that face each
/// other. Both lines are extended to there, so a tilt between them does not shift it as it would at
/// the middle of a piece. It is positive when `other` is above, along the second coordinate of the
/// profile.
///
/// `max_angle`, in radians, is the largest angle between the two that still makes a step.
///
/// # Errors
/// [`Error::InvalidConfig`] when `max_angle` is not in the range from 0 to below π/2. Pieces at a
/// larger angle, or over each other, are a result: see [`StepReject`].
pub fn step(datum: &Fit<Line2f>, other: &Fit<Line2f>, max_angle: f64) -> Result<Step, Error> {
    check_angle(max_angle)?;
    let a = rightward(datum);
    let b = Edge::from(other).along(a.dir);
    let angle = Measured::new(
        a.angle_to(&b),
        a.variance(1.0, 0.0)
            .zip(b.variance(1.0, 0.0))
            .map(|(a, b)| a + b),
        a.status.and(b.status),
    );
    let height = if angle.value.abs() <= max_angle {
        between(&a, &b)
            .map(|s| height_at(&a, &b, s))
            .ok_or(StepReject::Overlap)
    } else {
        Err(StepReject::TooOblique)
    };
    Ok(Step { height, angle })
}

/// The station of `a` midway between the facing ends of the two. `None` when they overlap.
fn between(a: &Edge, b: &Edge) -> Option<f64> {
    let (lo, hi) = span(a, b);
    if lo >= a.hi {
        Some(0.5 * (lo + a.hi))
    } else if hi <= a.lo {
        Some(0.5 * (hi + a.lo))
    } else {
        None
    }
}

/// Two straight pieces and the corner between them, from [`corner`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Corner {
    /// Where the two lines cross. A rounded corner has no point there.
    pub point: MeasuredPoint,
    /// The angle of the corner in radians, 0 to π: between the directions from the point to the two
    /// pieces. A flat sheet has π.
    pub angle: Measured,
}

/// The corner of two straight pieces: a bend, a chamfer or the edge of a groove.
///
/// `None` for parallel pieces. Two that are nearly parallel have a corner that is badly determined,
/// and its covariance says so.
pub fn corner(a: &Fit<Line2f>, b: &Fit<Line2f>) -> Option<Corner> {
    let point = line_line_intersection(a, b)?;
    let (a, b) = (Edge::from(a), Edge::from(b));
    let to = |e: &Edge| {
        let middle = e.p + e.dir * (0.5 * (e.lo + e.hi));
        e.along(middle - Vector2::new(point.x, point.y))
    };
    let angle = to(&a).angle_to(&to(&b)).abs();
    let variance = a
        .variance(1.0, 0.0)
        .zip(b.variance(1.0, 0.0))
        .map(|(a, b)| a + b);
    Some(Corner {
        point,
        angle: Measured::new(angle, variance, a.status.and(b.status)),
    })
}
