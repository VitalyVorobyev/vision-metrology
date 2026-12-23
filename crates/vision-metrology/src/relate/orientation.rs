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
    /// Width of the zone, parallel or square to the reference, that holds the fitted edge over
    /// its own length: `length · |sin(angle)|`. A drawing limits this one.
    ///
    /// The form of the edge is not in it. Its largest deviation from straight is `max_dev` of the
    /// fit, and the zone that holds the points is at most twice that wider.
    pub zone: Measured,
    /// Deviation from parallel or from square, in radians, -π/2 to π/2, positive from +x to +y.
    pub angle: Measured,
    /// Length of the measured edge, between its outermost points.
    pub length: f64,
}

/// How far `measured` is from parallel to `reference`.
///
/// The result belongs to the length of the measured edge: a longer one has a wider zone at the
/// same angle. The two edges may lie anywhere, and the reference counts as infinite.
///
/// A zone of a few standard deviations reads too large on average, see the [module](super).
///
/// # Errors
/// [`Error::Degenerate`] when the measured edge has no length, which only a line from
/// `Fit::known` can have.
pub fn parallelism(measured: &Fit<Line2f>, reference: &Fit<Line2f>) -> Result<Orientation, Error> {
    orientation(measured, reference, 0.0)
}

/// How far `measured` is from square to `reference`. Otherwise as [`parallelism`].
///
/// # Errors
/// As [`parallelism`].
pub fn perpendicularity(
    measured: &Fit<Line2f>,
    reference: &Fit<Line2f>,
) -> Result<Orientation, Error> {
    orientation(measured, reference, FRAC_PI_2)
}

fn orientation(
    measured: &Fit<Line2f>,
    reference: &Fit<Line2f>,
    nominal: f64,
) -> Result<Orientation, Error> {
    let (edge, datum) = (Edge::from(measured), Edge::from(reference));
    let length = edge.hi - edge.lo;
    if length.is_nan() || length <= 0.0 {
        return Err(Error::Degenerate(
            "an orientation needs a measured edge with a length",
        ));
    }
    // Lines have no direction: the deviation from the nearest multiple of π.
    let turn = datum.angle_to(&edge) - nominal;
    let turn = turn - PI * (turn / PI).round();
    let variance = edge.variance(1.0, 0.0).zip(datum.variance(1.0, 0.0));
    let variance = variance.map(|(a, b)| a + b);
    let lever = length * turn.cos();
    Ok(Orientation {
        zone: Measured::new(
            length * turn.sin().abs(),
            variance.map(|v| lever * lever * v),
        ),
        angle: Measured::new(turn, variance),
        length,
    })
}
