//! The offset polyline as built: every segment shifted along its normal, inner corners
//! cut, outer corners joined, and each span tagged with what it is the offset of.

use std::f64::consts::PI;

use vm_primitives::Error;

use super::Join;
use crate::curve::stations::{MAX_STATIONS, V2, cross, dot, perp, sub};
use crate::curve::{Curve, v2};

/// What an offset span is the offset of.
#[derive(Debug, Clone, Copy)]
pub(super) enum Origin {
    /// Source segment `k`, shifted along its normal.
    Segment(usize),
    /// The join at source vertex `i`.
    Corner(usize),
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Span {
    pub(super) from: Origin,
    /// The span reverses its source segment, or is the chord of an inner corner too sharp
    /// to cut.
    pub(super) fold: bool,
}

/// The source with consecutive duplicate vertices merged: vertices, their arc lengths and
/// the unit direction and length of each segment.
pub(super) struct Source {
    pub(super) v: Vec<V2>,
    pub(super) s: Vec<f64>,
    pub(super) t: Vec<V2>,
    pub(super) len: Vec<f64>,
    pub(super) closed: bool,
    pub(super) total: f64,
    /// Rounding margin, in the curve's unit: a span shorter than this along its segment
    /// has no length, and a point this close to the boundary of the swept region is
    /// outside it.
    pub(super) margin: f64,
}

impl Source {
    pub(super) fn of(curve: &Curve, d: f64) -> Self {
        let mut v: Vec<V2> = Vec::with_capacity(curve.points.len());
        let mut s = Vec::with_capacity(curve.points.len());
        for (i, &p) in curve.points.iter().enumerate() {
            let p = v2(p);
            if v.last() != Some(&p) {
                v.push(p);
                s.push(curve.cum[i]);
            }
        }
        if curve.closed && v.len() > 1 && v[0] == v[v.len() - 1] {
            v.pop();
            s.pop();
        }
        let scale = v
            .iter()
            .fold(0.0f64, |m, p| m.max(p[0].abs()).max(p[1].abs()));
        let m = v.len();
        let segments = if curve.closed { m } else { m - 1 };
        let (mut t, mut len) = (Vec::with_capacity(segments), Vec::with_capacity(segments));
        for k in 0..segments {
            let d = sub(v[(k + 1) % m], v[k]);
            let l = d[0].hypot(d[1]);
            t.push([d[0] / l, d[1] / l]);
            len.push(l);
        }
        Self {
            v,
            s,
            t,
            len,
            closed: curve.closed,
            total: curve.total(),
            margin: 1e-9 * d.abs() + 1e-12 * scale,
        }
    }

    pub(super) fn segments(&self) -> usize {
        self.t.len()
    }

    /// The segments either side of vertex `i`.
    pub(super) fn around(&self, i: usize) -> (usize, usize) {
        let before = if i == 0 { self.segments() - 1 } else { i - 1 };
        (before, i)
    }
}

#[inline]
fn add(a: V2, b: V2, f: f64) -> V2 {
    [a[0] + f * b[0], a[1] + f * b[1]]
}

#[inline]
fn rotate(v: V2, angle: f64) -> V2 {
    let (sin, cos) = angle.sin_cos();
    [v[0] * cos - v[1] * sin, v[0] * sin + v[1] * cos]
}

/// The offset polyline as built, before validity: points, their source arc lengths, and
/// one span per pair of consecutive points (round the seam when closed).
#[derive(Default)]
pub(super) struct Raw {
    pub(super) pts: Vec<V2>,
    pub(super) s: Vec<f64>,
    pub(super) spans: Vec<Span>,
    /// Mitred corners: (vertex, kite).
    pub(super) kites: Vec<(usize, [V2; 4])>,
}

const TOO_MANY: Error = Error::InvalidConfig("curve offset is limited to 2^22 points");

impl Raw {
    /// Add a point, and the span to it from the last one. A span along a source segment
    /// folds when it runs against the segment's direction or has no length.
    fn push(&mut self, src: &Source, p: V2, s: f64, from: Origin, fold: bool) -> Result<(), Error> {
        if self.pts.len() >= MAX_STATIONS {
            return Err(TOO_MANY);
        }
        if let Some(&last) = self.pts.last() {
            let fold = match from {
                Origin::Segment(k) => dot(sub(p, last), src.t[k]) <= src.margin,
                Origin::Corner(_) => fold,
            };
            self.spans.push(Span { from, fold });
        }
        self.pts.push(p);
        self.s.push(s);
        Ok(())
    }

    /// The points of the corner at vertex `i`: the span into the first is along the
    /// segment before it, the spans between them are the corner's.
    fn corner(&mut self, src: &Source, i: usize, d: f64, join: Join) -> Result<(), Error> {
        let (k0, k1) = src.around(i);
        let (p, s) = (src.v[i], src.s[i]);
        let (t0, t1) = (src.t[k0], src.t[k1]);
        let (n0, n1) = (perp(t0), perp(t1));
        let (a, b) = (add(p, n0, d), add(p, n1, d));
        let (c, cos) = (cross(t0, t1), dot(t0, t1));
        let theta = c.atan2(cos);
        let back = c == 0.0 && cos < 0.0;
        let along = Origin::Segment(k0);
        let here = Origin::Corner(i);
        if !back && d * theta >= 0.0 {
            // Inner corner, or none: the two offset lines meet `d·tan(θ/2)` before the
            // vertex along the incoming one.
            if theta == 0.0 {
                return self.push(src, a, s, along, false);
            }
            let cut = d * (0.5 * theta).tan();
            if cut.is_finite() && cut.abs() <= src.len[k0] + src.len[k1] {
                return self.push(src, add(a, t0, -cut), s, along, false);
            }
            // Too sharp to cut within both segments: both fold anyway. Keep the two
            // offset points and mark the chord between them.
            self.push(src, a, s, along, false)?;
            return self.push(src, b, s, here, true);
        }
        match join {
            Join::Miter { limit } => {
                if !back && (0.5 * theta).cos() * f64::from(limit) >= 1.0 {
                    let m = add(p, [n0[0] + n1[0], n0[1] + n1[1]], d / (1.0 + dot(n0, n1)));
                    self.kites.push((i, [p, a, m, b]));
                    return self.push(src, m, s, along, false);
                }
                self.push(src, a, s, along, false)?;
                self.push(src, b, s, here, false)
            }
            Join::Round { max_angle } => {
                // A full reversal goes round the end, the side away from the curve.
                let turn = if back { -PI * d.signum() } else { theta };
                // A turn that is a whole number of steps, up to rounding, takes that many.
                let steps = (turn.abs() / f64::from(max_angle) * (1.0 - 1e-6))
                    .ceil()
                    .max(1.0);
                if self.pts.len() as f64 + steps >= MAX_STATIONS as f64 {
                    return Err(TOO_MANY);
                }
                let steps = steps as usize;
                self.push(src, a, s, along, false)?;
                for j in 1..steps {
                    let n = rotate(n0, turn * j as f64 / steps as f64);
                    self.push(src, add(p, n, d), s, here, false)?;
                }
                self.push(src, b, s, here, false)
            }
        }
    }

    pub(super) fn build(src: &Source, d: f64, join: Join) -> Result<Self, Error> {
        let mut raw = Raw::default();
        let m = src.v.len();
        let last = src.segments() - 1;
        if src.closed {
            for i in 0..m {
                raw.corner(src, i, d, join)?;
            }
            // The closing span, from the last corner back to the first.
            let (p, q) = (raw.pts[raw.pts.len() - 1], raw.pts[0]);
            raw.spans.push(Span {
                from: Origin::Segment(last),
                fold: dot(sub(q, p), src.t[last]) <= src.margin,
            });
        } else {
            raw.push(
                src,
                add(src.v[0], perp(src.t[0]), d),
                0.0,
                Origin::Segment(0),
                false,
            )?;
            for i in 1..m - 1 {
                raw.corner(src, i, d, join)?;
            }
            let end = add(src.v[m - 1], perp(src.t[last]), d);
            raw.push(src, end, src.total, Origin::Segment(last), false)?;
        }
        Ok(raw)
    }
}
