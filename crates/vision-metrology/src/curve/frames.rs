//! Tangent frames: per vertex over a window, and at an arc length on the polyline.

use vm_primitives::{Error, Point2f, Vec2f};

use super::stations::{Stations, V2, chord_tangents_on, curvature_by, half_chord, lerp, perp, sub};
use super::{Curve, point};

/// The tangent, normal and curvature at every vertex of a [`Curve`], from
/// [`Curve::frames`]. Each vector has one entry per vertex, in vertex order.
#[derive(Debug, Clone, PartialEq)]
pub struct CurveFrames {
    /// Unit tangents, pointing along the curve's direction of travel.
    pub tangents: Vec<Vec2f>,
    /// Unit normals, `n = (−t_y, t_x)`.
    pub normals: Vec<Vec2f>,
    /// Signed curvature, in the inverse of the curve's unit: positive where the curve
    /// turns towards `+n`.
    pub curvature: Vec<f32>,
}

/// A point of a [`Curve`] with the polyline's own frame there, from [`Curve::at`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CurvePoint {
    /// The arc length, in `[0, L]`: a closed curve's is wrapped into that range.
    pub s: f32,
    /// The point, linear between the two vertices around `s`.
    pub point: Point2f,
    /// The unit direction of the segment `s` falls in.
    pub tangent: Vec2f,
    /// The unit normal, `n = (−t_y, t_x)`.
    pub normal: Vec2f,
}

#[inline]
fn vector(v: V2) -> Vec2f {
    Vec2f::new(v[0] as f32, v[1] as f32)
}

impl Curve {
    /// The tangent, normal and signed curvature at every vertex, over the half-window
    /// `window`, in the curve's unit.
    ///
    /// - **Tangent.** The direction of the chord from arc length `s − r` to `s + r`. On
    ///   an open curve `r = min(window, s, L − s)`, so the chord stays symmetric near the
    ///   ends, and the two end vertices take the chord to their neighbour. On a closed
    ///   curve the chord runs across the seam and `r = min(window, L/4)`. A symmetric
    ///   chord is exact on a circle. At a corner it is the bisector of the two sides; a
    ///   vertex further than `window` from a corner does not see it.
    /// - **Curvature.** The turn between the tangents of the two neighbouring vertices
    ///   (at an end of an open curve, its own and its neighbour's), divided by the arc
    ///   length between the points where the curve has those directions: the middle of
    ///   the end segment for an end vertex. On a circular arc it is `1/R` at every vertex,
    ///   the ends included, for even and uneven spacing. It therefore draws on the curve up to `window` plus one vertex spacing
    ///   to either side, and averages the turn at a vertex with its neighbours'. On a
    ///   finely sampled curve a corner shows as a peak of that width whose integral is
    ///   the corner's turn. On a polygon given by its corners alone it is not the
    ///   corner's own turn: [`resample`](Curve::resample) such a curve first.
    ///
    /// A window of a few vertex spacings averages sampling noise at the cost of rounding
    /// features shorter than the window. A vertex whose chord has no length (duplicate
    /// points around it) takes the tangent of the nearest vertex before it that has one,
    /// and a curvature is carried over in the same way.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] when `window` is not positive and finite.
    pub fn frames(&self, window: f32) -> Result<CurveFrames, Error> {
        if !(window.is_finite() && window > 0.0) {
            return Err(Error::InvalidConfig(
                "curve frame window must be positive and finite",
            ));
        }
        // Tangents and curvature stay in `f64` until both are done (invariant 20): the
        // turn between two `f32` tangents would lose the curvature of a gentle curve.
        let mut tan = Vec::with_capacity(self.points.len());
        chord_tangents_on(self, f64::from(window), &mut tan);
        let at: Vec<f64> = (0..tan.len())
            .map(|i| self.chord_station(f64::from(window), i))
            .collect();
        let mut kappa = Vec::with_capacity(tan.len());
        let total = self.total();
        curvature_by(
            &tan,
            self.closed,
            |a, b| {
                let span = at[b] - at[a];
                if self.closed {
                    span.rem_euclid(total)
                } else {
                    span
                }
            },
            &mut kappa,
        );
        Ok(CurveFrames {
            tangents: tan.iter().map(|&t| vector(t)).collect(),
            normals: tan.iter().map(|&t| vector(perp(t))).collect(),
            curvature: kappa.iter().map(|&k| k as f32).collect(),
        })
    }

    /// The arc length at which vertex `i`'s tangent chord has the direction of the curve
    /// the polyline samples. Exact on a circle while the turn between vertices is small.
    ///
    /// A chord of a circle is parallel to the tangent halfway along its arc, so an end
    /// segment's chord belongs to the segment's middle. A symmetric chord belongs to its
    /// vertex if both its ends are on the circle. But between vertices `p` and `q` the
    /// polyline runs inside the circle by `κ/2·(s − p)(q − s)`: where that differs between
    /// the ends the chord is tilted, by `κ·Δ/(4r)` for the difference `Δ` of the products.
    fn chord_station(&self, window: f64, i: usize) -> f64 {
        let s = self.cum[i];
        let Some(r) = half_chord(self, window, i) else {
            let [first, last] = self.end_chords();
            let half = |(a, b): (V2, V2)| 0.5 * (b[0] - a[0]).hypot(b[1] - a[1]);
            return if i == 0 || s <= 0.0 {
                half(first)
            } else {
                self.total() - half(last)
            };
        };
        let inside = |s: f64| {
            let (seg, f) = self.locate(self.wrap(s));
            f * (1.0 - f) * (self.cum[seg + 1] - self.cum[seg]).powi(2)
        };
        s + (inside(s + r) - inside(s - r)) / (4.0 * r)
    }

    /// The point at arc length `s` from the first vertex, with the polyline's tangent
    /// and normal there.
    ///
    /// The tangent is the direction of the segment `s` falls in, so it is constant along
    /// a segment and jumps at a vertex: at a vertex it is the direction of the segment
    /// that starts there, and at the last vertex of an open curve the direction of the
    /// one that ends there. [`Curve::frames`] gives tangents averaged over a window.
    ///
    /// An open curve has arc lengths `0 ..= length()` and returns `None` outside them. A
    /// closed curve wraps: any finite `s` is taken modulo its length. `None` for a
    /// non-finite `s`.
    pub fn at(&self, s: f32) -> Option<CurvePoint> {
        if !s.is_finite() || (!self.closed && !(0.0..=self.length()).contains(&s)) {
            return None;
        }
        let s = self.wrap(f64::from(s));
        let (seg, f) = self.locate(s);
        let p = lerp(self.vertex(seg), self.vertex(seg + 1), f);
        let t = self.direction(seg);
        Some(CurvePoint {
            s: s as f32,
            point: point(p),
            tangent: vector(t),
            normal: vector(perp(t)),
        })
    }

    /// The unit direction of segment `seg`, or of the nearest segment before it that has
    /// length (around the seam when closed, else the first one after it).
    pub(super) fn direction(&self, seg: usize) -> V2 {
        let segments = self.segments();
        let unit = |k: usize| {
            let d = sub(self.vertex(k + 1), self.vertex(k));
            let norm = d[0].hypot(d[1]);
            (norm > 0.0).then(|| [d[0] / norm, d[1] / norm])
        };
        let before = (0..=seg).rev();
        let after = seg + 1..segments;
        let found = if self.closed {
            before.chain(after.rev()).find_map(unit)
        } else {
            before.chain(after).find_map(unit)
        };
        found.expect("a curve has length, so one segment has a direction")
    }
}
