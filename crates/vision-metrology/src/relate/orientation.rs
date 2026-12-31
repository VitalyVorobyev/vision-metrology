//! Parallelism and perpendicularity of an edge.

use std::f64::consts::{FRAC_PI_2, PI};

use vm_primitives::{Error, Line2f};

use super::Measured;
use super::edge::Edge;
use crate::fit::Fit;

/// The orientation of an edge, from [`parallelism`] or [`perpendicularity`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Orientation {
    /// Width of the zone, parallel or square to the reference, that holds a straight edge of the
    /// given length at the fitted angle: `length · |sin(angle)|`. A drawing limits this one.
    ///
    /// The form of the edge is not in it. Its largest deviation from straight is `max_dev` of the
    /// fit, and the zone that holds the points is at most twice that wider.
    pub zone: Measured,
    /// Deviation from parallel or from square, in radians, -π/2 to π/2, positive from +x to +y.
    pub angle: Measured,
}

/// How far `measured` is from parallel to `reference`.
///
/// `length` is the length over which the drawing asks for the zone, in the units of the fits:
/// **the whole side, not the stretch between the outermost calipers**. Calipers keep clear of the
/// corners, so [`Fit::extent`] is shorter, and a zone over it lets a bad part pass.
///
/// The two edges may lie anywhere, and the reference counts as infinite. A zone of a few
/// standard deviations reads too large on average, see the [module](super).
///
/// # Errors
/// [`Error::InvalidConfig`] when `length` is not positive and finite.
pub fn parallelism(
    measured: &Fit<Line2f>,
    reference: &Fit<Line2f>,
    length: f64,
) -> Result<Orientation, Error> {
    orientation(measured, reference, length, 0.0)
}

/// How far `measured` is from square to `reference`. Otherwise as [`parallelism`].
///
/// # Errors
/// As [`parallelism`].
pub fn perpendicularity(
    measured: &Fit<Line2f>,
    reference: &Fit<Line2f>,
    length: f64,
) -> Result<Orientation, Error> {
    orientation(measured, reference, length, FRAC_PI_2)
}

fn orientation(
    measured: &Fit<Line2f>,
    reference: &Fit<Line2f>,
    length: f64,
    nominal: f64,
) -> Result<Orientation, Error> {
    if !(length.is_finite() && length > 0.0) {
        return Err(Error::InvalidConfig(
            "orientation: length must be positive and finite",
        ));
    }
    let (edge, datum) = (Edge::from(measured), Edge::from(reference));
    // Lines have no direction: the deviation from the nearest multiple of π.
    let turn = datum.angle_to(&edge) - nominal;
    let turn = turn - PI * (turn / PI).round();
    let variance = edge.variance(1.0, 0.0).zip(datum.variance(1.0, 0.0));
    let variance = variance.map(|(a, b)| a + b);
    let status = edge.status.and(datum.status);
    let lever = length * turn.cos();
    Ok(Orientation {
        zone: Measured::new(
            length * turn.sin().abs(),
            variance.map(|v| lever * lever * v),
            status,
        ),
        angle: Measured::new(turn, variance, status),
    })
}
