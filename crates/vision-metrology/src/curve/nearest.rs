//! The point of a curve nearest to a query, and whether another branch is as near.

use vm_primitives::{Error, Point2f};

use super::stations::{V2, cross, dot, lerp, sub};
use super::{Curve, point, v2};

/// Which side of a [`Curve`] a point is on, by the curve's normal `n = (−t_y, t_x)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Side {
    /// The side `+n` points to: where the centre of curvature is when curvature is
    /// positive, and the inside of a closed curve of positive area.
    Positive,
    /// The side `−n` points to.
    Negative,
    /// On the curve, or on the line of the nearest segment beyond the curve (past an
    /// open end, along its tangent).
    On,
}

/// The point of a [`Curve`] nearest to a query, from [`Curve::nearest`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NearestPoint {
    /// The nearest point's arc length from the first vertex.
    pub s: f32,
    /// The nearest point, on the polyline.
    pub point: Point2f,
    /// The distance from the query to it, not negative.
    pub distance: f32,
    /// The side of the curve the query is on.
    pub side: Side,
    /// Whether the nearest point is one of several: the curve within the query's
    /// tolerance of this distance is in more than one piece (another branch is as near)
    /// or is the whole curve. [`Curve::nearest`] gives the rule.
    pub ambiguous: bool,
}

impl NearestPoint {
    /// The distance with the side's sign: positive on the `+n` side, negative on the
    /// `−n` side, and zero when the side is [`Side::On`].
    pub fn signed_distance(&self) -> f32 {
        match self.side {
            Side::Positive => self.distance,
            Side::Negative => -self.distance,
            Side::On => 0.0,
        }
    }
}

impl Curve {
    /// The point of the curve nearest to `p`.
    ///
    /// The search is exact on the polyline and linear in its vertex count. Between
    /// equally near points the one with the smaller arc length is returned.
    ///
    /// `tolerance` is a distance, in the curve's unit, and decides
    /// [`NearestPoint::ambiguous`]. Take the part of the curve no more than `tolerance`
    /// further from `p` than the nearest point. When that part is one stretch around the
    /// nearest point, the answer is unambiguous. The flag is set when it is
    /// - in several pieces: another branch of the curve has a minimum of its own within
    ///   the tolerance, as midway between two branches; or
    /// - the whole curve: every point is as near, as at the centre of a circle.
    ///
    /// Choose a tolerance above the curve's own roughness: its noise, and the sagitta
    /// `h²κ/8` of its chords, since a query on the inner side of a sampled arc is nearest
    /// to two neighbouring chords at once. With `tolerance = 0` only exact ties are
    /// flagged, such chord pairs included.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] when `p` is not finite, or `tolerance` is negative or
    /// not finite.
    pub fn nearest(&self, p: Point2f, tolerance: f32) -> Result<NearestPoint, Error> {
        if !(p.x.is_finite() && p.y.is_finite()) {
            return Err(Error::InvalidConfig("curve query point must be finite"));
        }
        if !(tolerance.is_finite() && tolerance >= 0.0) {
            return Err(Error::InvalidConfig(
                "curve nearest-point tolerance must be finite and not negative",
            ));
        }
        let q = v2(p);
        let segments = self.segments();
        // Squared distance from `q` to the point a fraction `f` along segment `a + f·ab`.
        let dist2 = |a: V2, ab: V2, f: f64| {
            let d = [q[0] - (a[0] + f * ab[0]), q[1] - (a[1] + f * ab[1])];
            dot(d, d)
        };
        // A segment with length: its start, its vector and the unclamped foot of `q`.
        let project = |k: usize| -> Option<(V2, V2, f64)> {
            let a = self.vertex(k);
            let ab = sub(self.vertex(k + 1), a);
            let len2 = dot(ab, ab);
            (len2 > 0.0).then(|| (a, ab, dot(sub(q, a), ab) / len2))
        };

        // (squared distance, segment, fraction) of the nearest point.
        let mut best: Option<(f64, usize, f64)> = None;
        for k in 0..segments {
            let Some((a, ab, t)) = project(k) else {
                continue;
            };
            let f = t.clamp(0.0, 1.0);
            let d2 = dist2(a, ab, f);
            if best.is_none_or(|(b, ..)| d2 < b) {
                best = Some((d2, k, f));
            }
        }
        let (d2, seg, f) = best.expect("a curve has length, so one segment has length");
        let distance = d2.sqrt();

        // The pieces of the curve inside the disc of radius `distance + tolerance`. A
        // piece starts where the curve enters the disc at a vertex, or dips into it
        // between two vertices that are outside.
        let reach = distance + f64::from(tolerance);
        let reach2 = (reach * reach).max(d2);
        let inside = |v: V2| {
            let d = sub(q, v);
            dot(d, d) <= reach2
        };
        let first_in = inside(self.vertex(0));
        let mut pieces = usize::from(first_in && !self.closed);
        let mut all_in = first_in;
        let mut was_in = first_in;
        for k in 0..segments {
            let now_in = inside(self.vertex(k + 1));
            all_in &= now_in;
            let dips = || {
                project(k).is_some_and(|(a, ab, t)| t > 0.0 && t < 1.0 && dist2(a, ab, t) <= reach2)
            };
            if !was_in && (now_in || dips()) {
                pieces += 1;
            }
            was_in = now_in;
        }
        let ambiguous = pieces >= 2 || all_in;

        let (a, b) = (self.vertex(seg), self.vertex(seg + 1));
        let nearest = lerp(a, b, f);
        let turn = cross(sub(b, a), sub(q, nearest));
        let side = if d2 > 0.0 && turn > 0.0 {
            Side::Positive
        } else if d2 > 0.0 && turn < 0.0 {
            Side::Negative
        } else {
            Side::On
        };
        Ok(NearestPoint {
            s: (self.cum[seg] + f * (self.cum[seg + 1] - self.cum[seg])) as f32,
            point: point(nearest),
            distance: distance as f32,
            side,
            ambiguous,
        })
    }
}
