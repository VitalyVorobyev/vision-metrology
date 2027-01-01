//! The point of a curve nearest to a query, and whether another branch is as near.

use vm_primitives::{Error, Point2f};

use super::stations::{V2, cross, dot, lerp, sub};
use super::{Curve, point, v2};

/// Which side of a [`Curve`] a point is on, by the curve's normal `n = (−t_y, t_x)`.
///
/// For a closed curve that does not cross itself, one side is the inside and the other
/// the outside, at its corners too. Two places are on neither side and get one by
/// convention:
/// - past an open end, exactly in line with the end segment: `Positive` past the last
///   vertex, `Negative` before the first;
/// - beyond a vertex where the curve turns back exactly onto itself: `Positive`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Side {
    /// The side `+n` points to: where the centre of curvature is when curvature is
    /// positive, and the inside of a closed curve of positive area.
    Positive,
    /// The side `−n` points to.
    Negative,
    /// On the curve: the distance is zero.
    On,
}

/// The point of a [`Curve`] nearest to a query among those near a given arc length.
#[cfg(feature = "relate")]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Foot {
    /// The distance, positive on the `+n` side.
    pub signed: f64,
    /// The unit vector along which `signed` grows: the curve's normal, except at a vertex.
    pub normal: V2,
}

/// The point of a [`Curve`] nearest to a query, from [`Curve::nearest`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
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
        let turn = if d2 > 0.0 {
            self.turn_towards(q, seg, f)
        } else {
            0.0
        };
        // Exactly on the line of the segment under it, `q` is on the curve, and `d2` was
        // the rounding of the nearest point.
        let (distance, side) = if turn > 0.0 {
            (distance, Side::Positive)
        } else if turn < 0.0 {
            (distance, Side::Negative)
        } else {
            (0.0, Side::On)
        };
        Ok(NearestPoint {
            s: (self.cum[seg] + f * (self.cum[seg + 1] - self.cum[seg])) as f32,
            point: point(nearest),
            distance: distance as f32,
            side,
            ambiguous,
        })
    }

    /// The point nearest to `q` that lies no further along the curve from arc length `s` than twice
    /// the distance from there to `q`.
    ///
    /// Twice reaches the other side of a right-angled corner whenever that is nearer, for a `q`
    /// that is no nearer to the corner than the point at `s`.
    #[cfg(feature = "relate")]
    pub(crate) fn foot_near(&self, q: V2, s: f64) -> Foot {
        let segments = self.segments();
        let (first, at) = self.locate(self.wrap(s));
        let from = lerp(self.vertex(first), self.vertex(first + 1), at);
        let d = sub(q, from);
        let reach = 2.0 * d[0].hypot(d[1]);
        // (squared distance, segment, fraction) of the nearest point.
        let mut best = (f64::INFINITY, first, at);
        for forward in [true, false] {
            let (mut k, mut from, mut left) = (first, at, reach);
            // Once round a closed curve passes its first segment twice.
            for _ in 0..=segments {
                let length = self.cum[k + 1] - self.cum[k];
                if length > 0.0 {
                    let a = self.vertex(k);
                    let ab = sub(self.vertex(k + 1), a);
                    let (lo, hi) = if forward {
                        (from, (from + left / length).min(1.0))
                    } else {
                        ((from - left / length).max(0.0), from)
                    };
                    let f = (dot(sub(q, a), ab) / dot(ab, ab)).clamp(lo, hi);
                    let d = sub(q, lerp(a, self.vertex(k + 1), f));
                    if dot(d, d) < best.0 {
                        best = (dot(d, d), k, f);
                    }
                    left -= length * if forward { 1.0 - from } else { from };
                    if left <= 0.0 {
                        break;
                    }
                }
                let end = if forward { segments - 1 } else { 0 };
                if k == end && !self.closed {
                    break;
                }
                (k, from) = if forward {
                    ((k + 1) % segments, 0.0)
                } else {
                    ((k + segments - 1) % segments, 1.0)
                };
            }
        }
        let (d2, seg, f) = best;
        let (a, b) = (self.vertex(seg), self.vertex(seg + 1));
        let turn = if d2 > 0.0 {
            self.turn_towards(q, seg, f)
        } else {
            0.0
        };
        if turn == 0.0 {
            let (ab, length) = (sub(b, a), self.cum[seg + 1] - self.cum[seg]);
            let normal = [-ab[1] / length, ab[0] / length];
            return Foot {
                signed: 0.0,
                normal,
            };
        }
        let signed = d2.sqrt().copysign(turn);
        let away = sub(q, lerp(a, b, f));
        Foot {
            signed,
            normal: [away[0] / signed, away[1] / signed],
        }
    }

    /// A number with the sign of the side `q` is on, given that the point nearest to it
    /// is the fraction `f` along segment `seg`, which has length, and is not `q`. Zero
    /// only when `q` is on that segment.
    fn turn_towards(&self, q: V2, seg: usize, f: f64) -> f64 {
        let (a, b) = (self.vertex(seg), self.vertex(seg + 1));
        let along = sub(b, a);
        if f > 0.0 && f < 1.0 {
            return cross(along, sub(q, a));
        }
        // A vertex: the segments with length that end and start there.
        let n = self.segments();
        let with_length = |k: usize| {
            let d = sub(self.vertex(k % n + 1), self.vertex(k % n));
            (dot(d, d) > 0.0).then_some(d)
        };
        let (vertex, before, after) = if f > 0.0 {
            let mut next = (seg + 1..seg + n).take_while(|&k| self.closed || k < n);
            (b, Some(along), next.find_map(with_length))
        } else {
            let mut back = (seg + 1..seg + n)
                .rev()
                .take_while(|&k| self.closed || k >= n);
            (a, back.find_map(with_length), Some(along))
        };
        let away = sub(q, vertex);
        let unit = |d: V2| {
            let len = d[0].hypot(d[1]);
            [d[0] / len, d[1] / len]
        };
        match (before, after) {
            (Some(t), Some(u)) => {
                let (t, u) = (unit(t), unit(u));
                if dot(t, u) >= 0.0 {
                    // Up to a quarter turn, the sum of the two normals is within 45° of
                    // the direction to `q` or of its opposite.
                    return cross([t[0] + u[0], t[1] + u[1]], away);
                }
                // A sharper corner is nearest only to points outside its turn. The sum
                // of the normals vanishes as it closes, but the turn keeps its sign.
                if cross(t, u) > 0.0 { -1.0 } else { 1.0 }
            }
            (Some(t), None) => match cross(t, away) {
                0.0 => 1.0,
                turn => turn,
            },
            (None, u) => match cross(u.unwrap_or(along), away) {
                0.0 => -1.0,
                turn => turn,
            },
        }
    }
}
