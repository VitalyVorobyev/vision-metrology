//! Planar curve geometry: arc length, resampling, tangent frames, curvature and
//! nearest-point queries on an ordered run of points.
//!
//! A [`Curve`] is a polyline with an explicit closed flag. It answers the questions a
//! measured contour is asked downstream:
//! - how long it is, and where each vertex sits along it ([`Curve::length`],
//!   [`Curve::arc_lengths`]);
//! - the same curve at uniform spacing ([`Curve::resample`], [`Curve::resample_count`]);
//! - the tangent, normal and signed curvature at every vertex, over a stated window
//!   ([`Curve::frames`]);
//! - the point, tangent and normal at an arc length ([`Curve::at`]);
//! - the point nearest to a query, with its arc length, distance, side and whether a
//!   second branch is as near ([`Curve::nearest`]);
//! - the signed area of a closed curve and the curve run backwards
//!   ([`Curve::signed_area`], [`Curve::reversed`]);
//! - the curve offset by a signed distance, with every stretch where the offset folds or
//!   runs nearer than that distance to the curve reported, not repaired
//!   ([`Curve::offset`]).
//!
//! # Units and conventions
//!
//! A curve has the units of its points: pixels (pixel centres at integer coordinates) for
//! a curve measured in an image, millimetres for one on a calibrated plane. Lengths and
//! distances come back in that unit and curvature in its inverse. Nothing here converts
//! between the two; with the `metric` feature, `Curve::to_plane` maps a pixel curve onto
//! a plane point by point, and every derivative is then taken in the plane.
//!
//! The normal is the tangent turned a quarter turn, `n = (−t_y, t_x)`. Curvature is
//! positive where the curve turns towards `+n`, so the centre of curvature is on the
//! `+n` side. A closed curve with a positive [`Curve::signed_area`] has `+n` pointing
//! inwards. In an image, where `y` points down, such a curve runs clockwise on screen.
//!
//! # Tangents at corners
//!
//! Two tangents are on offer, and neither hides a corner:
//! - [`Curve::at`] returns the polyline's own tangent: the direction of the segment the
//!   arc length falls in. It is piecewise constant and jumps at a vertex, where it takes
//!   the segment that starts there (the last vertex of an open curve takes the one that
//!   ends there).
//! - [`Curve::frames`] returns, per vertex, the direction of the chord from arc length
//!   `s − w` to `s + w`. At a corner that is the bisector of the two sides, and a vertex
//!   more than `w` from the corner is unaffected by it. The window `w` is the caller's:
//!   it sets how much of the curve a tangent averages, and no smoothing happens beyond it.
//!
//! Curvature compares the tangents of a vertex's two neighbours, so it needs vertices
//! closer together than the features it should resolve. Resample a polygon that is given
//! by its corners alone before asking for its curvature.
//!
//! # Example
//!
//! ```
//! use vision_metrology::curve::{Curve, Side};
//! use vision_metrology::Point2f;
//!
//! // A 40 × 20 rectangle, closed.
//! let corners = [(0.0, 0.0), (40.0, 0.0), (40.0, 20.0), (0.0, 20.0)];
//! let rect = Curve::closed(corners.iter().map(|&(x, y)| Point2f::new(x, y)).collect())?;
//! assert_eq!(rect.length(), 120.0);
//! assert_eq!(rect.signed_area(), Some(800.0));
//!
//! // Halfway along the second side.
//! let mid = rect.at(50.0).expect("a closed curve has every arc length");
//! assert_eq!(mid.point, Point2f::new(40.0, 10.0));
//!
//! // A point inside, nearest to the first side: on the +n side of it.
//! let hit = rect.nearest(Point2f::new(10.0, 3.0), 0.5)?;
//! assert_eq!((hit.s, hit.distance, hit.side), (10.0, 3.0, Side::Positive));
//! assert!(!hit.ambiguous);
//! # Ok::<(), vision_metrology::Error>(())
//! ```

mod frames;
mod nearest;
mod offset;
#[cfg(feature = "metric")]
mod plane;
pub(crate) mod stations;

// The slice-level entries have one caller, the ribbon tracker.
#[cfg(feature = "measure")]
pub(crate) mod uniform;

use vm_primitives::{Error, Point2f};

pub use frames::{CurveFrames, CurvePoint};
#[cfg(feature = "relate")]
pub(crate) use nearest::Foot;
pub use nearest::{NearestPoint, Side};
pub use offset::{Join, OffsetConfig, OffsetCurve, OffsetDefect, OffsetDefectKind};
use stations::{MAX_STATIONS, Stations, V2, lerp, resample_by, station_count, sub};

#[inline]
fn v2(p: Point2f) -> V2 {
    [f64::from(p.x), f64::from(p.y)]
}

#[inline]
fn point(p: V2) -> Point2f {
    Point2f::new(p[0] as f32, p[1] as f32)
}

/// An ordered run of points in a plane, open or closed.
///
/// Points are stored in `f32` in the caller's unit (pixels or millimetres); lengths are
/// accumulated in `f64`. A closed curve joins its last point to its first and does not
/// store the first point twice. Consecutive duplicate points are kept: they add no
/// length, and every query skips them.
///
/// The [module documentation](self) gives the conventions.
#[derive(Debug, Clone, PartialEq)]
pub struct Curve {
    points: Vec<Point2f>,
    closed: bool,
    /// Cumulative chord length at the start of each segment, then the total: one entry
    /// more than there are segments.
    cum: Vec<f64>,
}

impl Curve {
    /// An open curve through `points`, in order.
    ///
    /// # Errors
    /// - [`Error::InsufficientData`] for fewer than two points.
    /// - [`Error::Degenerate`] for a non-finite point, or when every point is the same.
    pub fn open(points: Vec<Point2f>) -> Result<Self, Error> {
        Self::build(points, false)
    }

    /// A closed curve through `points`, in order, the last joined to the first.
    ///
    /// A last point equal to the first is taken as the closing repeat and dropped.
    ///
    /// # Errors
    /// - [`Error::InsufficientData`] for fewer than three points after that.
    /// - [`Error::Degenerate`] for a non-finite point, or when every point is the same.
    pub fn closed(mut points: Vec<Point2f>) -> Result<Self, Error> {
        if points.len() >= 2 && points[0] == points[points.len() - 1] {
            points.pop();
        }
        Self::build(points, true)
    }

    /// Validate `points` as they are: no closing repeat is dropped here.
    fn build(points: Vec<Point2f>, closed: bool) -> Result<Self, Error> {
        if points.iter().any(|p| !(p.x.is_finite() && p.y.is_finite())) {
            return Err(Error::Degenerate("curve has a non-finite point"));
        }
        let need = if closed { 3 } else { 2 };
        if points.len() < need {
            return Err(Error::InsufficientData {
                need,
                got: points.len(),
            });
        }
        let n = points.len();
        let segments = if closed { n } else { n - 1 };
        let mut cum = Vec::with_capacity(segments + 1);
        let mut acc = 0.0f64;
        cum.push(acc);
        for k in 0..segments {
            let d = sub(v2(points[(k + 1) % n]), v2(points[k]));
            acc += d[0].hypot(d[1]);
            cum.push(acc);
        }
        if acc <= 0.0 {
            return Err(Error::Degenerate("curve has zero length"));
        }
        Ok(Self {
            points,
            closed,
            cum,
        })
    }

    /// The vertices, in order. A closed curve's first point is not repeated at the end.
    pub fn points(&self) -> &[Point2f] {
        &self.points
    }

    /// The vertices, by value.
    pub fn into_points(self) -> Vec<Point2f> {
        self.points
    }

    /// Whether the last point joins the first.
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// The total length: the sum of the chords, the closing one included on a closed
    /// curve.
    pub fn length(&self) -> f32 {
        self.total() as f32
    }

    /// Each vertex's arc length from the first vertex, which is at 0. On a closed curve
    /// the seam is at the first vertex, and [`Curve::length`] is where it comes round.
    pub fn arc_lengths(&self) -> Vec<f32> {
        self.cum[..self.points.len()]
            .iter()
            .map(|&s| s as f32)
            .collect()
    }

    /// The curve resampled at about `spacing` along its length.
    ///
    /// An open curve gets `round(L / spacing) + 1` points, at least two, and keeps both
    /// ends exactly. A closed curve gets `round(L / spacing)` points, at least three,
    /// uniform around the loop from the first vertex, which is kept exactly. The points
    /// are uniform along *this* curve's length, so the actual spacing is `L` over the
    /// number of intervals, and the new chords are shorter than that where the curve
    /// bends between them.
    ///
    /// # Errors
    /// - [`Error::InvalidConfig`] when `spacing` is not positive and finite, or asks for
    ///   more than 2^22 points.
    /// - [`Error::Degenerate`] when the result has no length: an open curve whose ends
    ///   coincide, sampled at two points.
    pub fn resample(&self, spacing: f32) -> Result<Curve, Error> {
        if !(spacing.is_finite() && spacing > 0.0) {
            return Err(Error::InvalidConfig(
                "curve resampling spacing must be positive and finite",
            ));
        }
        let count = station_count(self.total(), f64::from(spacing)).ok_or(TOO_MANY)?;
        // `station_count` counts interval ends; a closed curve has one point per interval.
        self.resample_count(if self.closed {
            (count - 1).max(3)
        } else {
            count
        })
    }

    /// The curve resampled to `count` points uniform along its length: both ends kept
    /// exactly when open, the first vertex kept exactly when closed.
    ///
    /// # Errors
    /// - [`Error::InvalidConfig`] when `count` is under two (three when closed) or over
    ///   2^22.
    /// - [`Error::Degenerate`] when the result has no length.
    pub fn resample_count(&self, count: usize) -> Result<Curve, Error> {
        let need = if self.closed { 3 } else { 2 };
        if count < need {
            return Err(Error::InvalidConfig(
                "curve resampling needs at least 2 points, 3 when closed",
            ));
        }
        if count > MAX_STATIONS {
            return Err(TOO_MANY);
        }
        // A closed curve is walked once round to its first vertex, which is then dropped.
        let stations = if self.closed { count + 1 } else { count };
        let mut out = Vec::with_capacity(stations);
        resample_by(
            self.cum.len(),
            |i| self.vertex(i),
            &self.cum,
            stations,
            |p| out.push(point(p)),
        );
        if self.closed {
            out.pop();
        }
        Self::build(out, self.closed)
    }

    /// The signed area a closed curve encloses, in squared units; `None` for an open one.
    ///
    /// Positive when the curve turns towards its normal `+n`, so that `+n` points
    /// inwards: counter-clockwise with `y` up, clockwise on screen with `y` down.
    /// Reversing the curve flips the sign.
    pub fn signed_area(&self) -> Option<f32> {
        if !self.closed {
            return None;
        }
        // Shoelace about the first vertex, which keeps the products small.
        let o = v2(self.points[0]);
        let mut twice = 0.0f64;
        for w in self.points[1..].windows(2) {
            twice += stations::cross(sub(v2(w[0]), o), sub(v2(w[1]), o));
        }
        Some((0.5 * twice) as f32)
    }

    /// The same curve run the other way: tangents and normals flip, and so do the signs
    /// of curvature, side and area. A closed curve keeps its first vertex, so the seam
    /// stays where it was.
    pub fn reversed(&self) -> Curve {
        let mut points = self.points.clone();
        if self.closed {
            points[1..].reverse();
        } else {
            points.reverse();
        }
        Self::build(points, self.closed).expect("a valid curve reversed is valid")
    }

    /// [`length`](Self::length) before it is rounded.
    #[inline]
    pub(crate) fn total(&self) -> f64 {
        self.cum[self.cum.len() - 1]
    }

    #[inline]
    fn segments(&self) -> usize {
        self.cum.len() - 1
    }

    /// Vertex `i`, where a closed curve's vertex `n` is its first again.
    #[inline]
    fn vertex(&self, i: usize) -> V2 {
        v2(self.points[i % self.points.len()])
    }

    /// The segment that holds arc length `s ∈ [0, L]` and the fraction along it. The
    /// segment has length unless `s = L` and the curve ends in duplicates.
    fn locate(&self, s: f64) -> (usize, f64) {
        self.locate_from(self.cum.partition_point(|&c| c <= s), s)
    }

    /// [`locate`](Self::locate), given the first entry of `cum` past `s`.
    #[inline]
    fn locate_from(&self, after: usize, s: f64) -> (usize, f64) {
        let seg = after.saturating_sub(1).min(self.segments() - 1);
        let span = self.cum[seg + 1] - self.cum[seg];
        let f = if span > 0.0 {
            ((s - self.cum[seg]) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (seg, f)
    }

    /// `s` brought into `[0, L]`: wrapped when closed, clamped when open.
    #[inline]
    fn wrap(&self, s: f64) -> f64 {
        let total = self.total();
        if self.closed {
            s.rem_euclid(total).min(total)
        } else {
            s.clamp(0.0, total)
        }
    }
}

const TOO_MANY: Error = Error::InvalidConfig("curve resampling is limited to 2^22 points");

impl Stations for Curve {
    #[inline]
    fn len(&self) -> usize {
        self.points.len()
    }
    #[inline]
    fn closed(&self) -> bool {
        self.closed
    }
    #[inline]
    fn length(&self) -> f64 {
        self.total()
    }
    #[inline]
    fn s(&self, i: usize) -> f64 {
        self.cum[i]
    }
    fn end_chords(&self) -> [(V2, V2); 2] {
        // The first and the last segment that has length: an end may be duplicated.
        let last = self.segments() - 1;
        let first = (0..=last)
            .find(|&k| self.cum[k + 1] > self.cum[k])
            .unwrap_or(0);
        let last = (0..=last)
            .rev()
            .find(|&k| self.cum[k + 1] > self.cum[k])
            .unwrap_or(last);
        [
            (self.vertex(first), self.vertex(first + 1)),
            (self.vertex(last), self.vertex(last + 1)),
        ]
    }
    #[inline]
    fn at(&self, s: f64, near: &mut usize) -> (V2, f64) {
        let s = self.wrap(s);
        // A few steps on from the last call's segment, or a search from scratch.
        let reached = |k: usize| self.cum.get(k).is_some_and(|&c| c <= s);
        let steps = if reached(*near) { 1..9 } else { 0..0 };
        let after = steps.map(|k| *near + k).find(|&k| !reached(k));
        let after = after.unwrap_or_else(|| self.cum.partition_point(|&c| c <= s));
        let (seg, f) = self.locate_from(after, s);
        *near = seg;
        let length = self.cum[seg + 1] - self.cum[seg];
        (
            lerp(self.vertex(seg), self.vertex(seg + 1), f),
            f * (1.0 - f) * length.powi(2),
        )
    }
}
