//! The width between two nearly parallel edges.

use nalgebra::Vector2;
use vm_primitives::{Error, Line2f};

use super::Measured;
use super::edge::Edge;
use crate::fit::Fit;

/// The direction that a [`gap`] is measured perpendicular to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum GapReference {
    /// The mean direction of the two edges. Neither edge is preferred.
    #[default]
    Mean,
    /// The first edge, when a drawing names it as the datum.
    First,
    /// The second edge.
    Second,
}

/// Why a [`Gap`] has no width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum GapReject {
    /// The edges do not face each other anywhere along the reference direction.
    NoCommonExtent,
    /// The angle between the edges is above the limit of the caller.
    TooOblique,
}

impl GapReject {
    /// A short name for logs, the same as in Python.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NoCommonExtent => "no_common_extent",
            Self::TooOblique => "too_oblique",
        }
    }
}

/// The width of a [`Gap`] over the stretch where both edges have points.
///
/// The width of two straight edges changes evenly, so its extremes are at the ends.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct GapWidth {
    /// In the middle of the common stretch. Not negative.
    pub middle: Measured,
    /// The smaller width at the two ends. Negative when the edges cross within the stretch.
    ///
    /// For edges parallel to within the noise it is below `middle` and `largest` above it, by
    /// chance alone: the smaller of two ends that differ by noise.
    pub smallest: Measured,
    /// The larger width at the two ends.
    pub largest: Measured,
    /// Length of the common stretch, along the reference direction.
    pub length: f64,
}

/// Two edges measured against each other, from [`gap`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Gap {
    /// The angle between the edges in radians, 0 to π/2, also when there is no width.
    pub angle: Measured,
    /// The width, or why there is none.
    pub width: Result<GapWidth, GapReject>,
}

/// The height of an edge over the reference direction.
struct Height {
    edge: Edge,
    /// Station and height of the point of the edge.
    s: f64,
    y: f64,
    /// Angle of the edge from the reference direction.
    turn: f64,
}

impl Height {
    fn new(edge: Edge, origin: Vector2<f64>, along: Vector2<f64>) -> Self {
        let d = edge.p - origin;
        Self {
            edge,
            s: along.dot(&d),
            y: along.perp(&d),
            turn: along.perp(&edge.dir).atan2(along.dot(&edge.dir)),
        }
    }

    fn ends(&self) -> (f64, f64) {
        let c = self.turn.cos();
        (self.s + self.edge.lo * c, self.s + self.edge.hi * c)
    }

    fn at(&self, s: f64) -> f64 {
        self.y + (s - self.s) * self.turn.tan()
    }

    /// Variance of [`at`](Self::at), and of `extra` times the angle with it.
    fn variance(&self, s: f64, extra: f64) -> Option<f64> {
        let c = self.turn.cos();
        // An error across the edge is longer along the height.
        let lever = (s - self.s) / c;
        self.edge.variance(lever / c + extra, 1.0 / c)
    }
}

/// The width between two nearly parallel edges, such as a slot, a tab or a seam.
///
/// It is measured perpendicular to the reference direction, and only over the stretch where
/// both edges have points ([`Fit::extent`]): in its middle, and at its two ends. The
/// distance of two infinite lines would depend on a point that nobody chose. Calipers keep clear
/// of the corners, so a tapered gap is narrower at its corner than `smallest`, and wider at the
/// other than `largest`, by the angle times the distance from the last caliper to the corner.
/// Allow for it before checking a limit.
///
/// `max_angle`, in radians, is the largest angle between the edges at which they still count
/// as the two sides of one gap. Two sides that meet at a larger one have no width.
///
/// # Errors
/// [`Error::InvalidConfig`] when `max_angle` is not in the range from 0 to below π/2. Edges
/// without a common stretch, or at too large an angle, are a result: see [`GapReject`].
pub fn gap(
    first: &Fit<Line2f>,
    second: &Fit<Line2f>,
    reference: GapReference,
    max_angle: f64,
) -> Result<Gap, Error> {
    if !(0.0..std::f64::consts::FRAC_PI_2).contains(&max_angle) {
        return Err(Error::InvalidConfig(
            "gap: max_angle must be at least 0 and below a right angle",
        ));
    }
    let a = Edge::from(first);
    let b = Edge::from(second).along(a.dir);
    let angle = super::line_line_angle(first, second);
    let width = if angle.value <= max_angle {
        width(a, b, reference).ok_or(GapReject::NoCommonExtent)
    } else {
        Err(GapReject::TooOblique)
    };
    Ok(Gap { angle, width })
}

fn width(a: Edge, b: Edge, reference: GapReference) -> Option<GapWidth> {
    let along = match reference {
        GapReference::Mean => (a.dir + b.dir).normalize(),
        GapReference::First => a.dir,
        GapReference::Second => b.dir,
    };
    let origin = a.p;
    let status = a.status.and(b.status);
    let (a, b) = (Height::new(a, origin, along), Height::new(b, origin, along));
    let (ends_a, ends_b) = (a.ends(), b.ends());
    let lo = ends_a.0.max(ends_b.0);
    let hi = ends_a.1.min(ends_b.1);
    let length = hi - lo;
    if length.is_nan() || length <= 0.0 {
        return None;
    }
    let middle = 0.5 * (lo + hi);
    let sign = if b.at(middle) < a.at(middle) {
        -1.0
    } else {
        1.0
    };
    let at = |s: f64| {
        let g = sign * (b.at(s) - a.at(s));
        // Turning the reference turns the direction of measurement. For the mean direction the
        // effect on the two edges cancels.
        let turned = -0.5 * g * (a.turn.tan() + b.turn.tan());
        let (of_a, of_b) = match reference {
            GapReference::Mean => (0.0, 0.0),
            GapReference::First => (-sign * turned, 0.0),
            GapReference::Second => (0.0, sign * turned),
        };
        let variance = a.variance(s, of_a).zip(b.variance(s, of_b));
        Measured::new(g, variance.map(|(a, b)| a + b), status)
    };
    let (one, two) = (at(lo), at(hi));
    let (smallest, largest) = if one.value <= two.value {
        (one, two)
    } else {
        (two, one)
    };
    Some(GapWidth {
        middle: at(middle),
        smallest,
        largest,
        length,
    })
}
