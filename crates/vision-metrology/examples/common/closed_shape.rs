//! Closed synthetic parts with an exact outline, for the edge tracker's closed priors.
//!
//! A [`Shape`] is a filled region whose signed distance is closed-form: a disc, or a
//! kidney (every point within a half-width of a circular arc: an outer arc, a concave
//! inner arc and two round ends, joined with a continuous tangent). A [`Part`] renders it
//! as `bg + (fg − bg) · Φ(−d/σ)` of the signed distance `d`, so along any normal the
//! profile is a blurred step whose steepest point is the outline itself. That is the
//! truth: [`Shape::nearest`] gives a point's distance from the outline and its arc length
//! there, and [`Shape::at`] the outline's point and outward normal at an arc length.
//!
//! The outline runs counter-clockwise in `(x, y)` as numbers, from arc length 0. A prior
//! built in that order has `n = t.perp()` pointing into the part, so a scan from `−n` to
//! `+n` goes from the background into it, and an offset along `+n` is inward.
//!
//! A gap ([`Part::gap`]) removes the part's contrast wherever the nearest outline point
//! falls in a stretch of arc length: the edge is absent there, cut square at both ends.
//!
//! Include this file beside `ribbon_scene.rs`, whose `P2`, `Raster` and `phi` it uses.

#![allow(dead_code)]

use std::f64::consts::{PI, TAU};

use super::ribbon_scene::{P2, Raster, phi};

/// A filled region with a closed-form signed distance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shape {
    Disc {
        center: P2,
        radius: f64,
    },
    /// Every point within `half_width` of the arc of `radius` about `center` that spans
    /// `±half_angle` around the direction `heading`.
    Kidney {
        center: P2,
        radius: f64,
        half_width: f64,
        half_angle: f64,
        heading: f64,
    },
}

/// An angle brought into `[0, 2π)`.
fn turn(a: f64) -> f64 {
    a.rem_euclid(TAU)
}

impl Shape {
    /// The outline's length.
    pub fn length(&self) -> f64 {
        self.pieces().iter().sum()
    }

    /// The lengths of the outline's pieces, in order. A disc has one; a kidney has its
    /// outer arc, the end at `+half_angle`, the inner arc and the end at `−half_angle`.
    fn pieces(&self) -> [f64; 4] {
        match *self {
            Self::Disc { radius, .. } => [TAU * radius, 0.0, 0.0, 0.0],
            Self::Kidney {
                radius,
                half_width,
                half_angle,
                ..
            } => [
                2.0 * half_angle * (radius + half_width),
                PI * half_width,
                2.0 * half_angle * (radius - half_width),
                PI * half_width,
            ],
        }
    }

    /// The outline's point at arc length `s` (wrapped) and the unit outward normal there.
    pub fn at(&self, s: f64) -> (P2, P2) {
        let s = s.rem_euclid(self.length());
        match *self {
            Self::Disc { center, radius } => {
                let n = P2::polar(s / radius);
                (center + n * radius, n)
            }
            Self::Kidney {
                center,
                radius,
                half_width: w,
                half_angle: phi,
                heading,
            } => {
                let [outer, end, inner, _] = self.pieces();
                let tip = |sign: f64| center + P2::polar(heading + sign * phi) * radius;
                if s < outer {
                    let n = P2::polar(heading - phi + s / (radius + w));
                    (center + n * (radius + w), n)
                } else if s < outer + end {
                    let n = P2::polar(heading + phi + (s - outer) / w);
                    (tip(1.0) + n * w, n)
                } else if s < outer + end + inner {
                    let r = P2::polar(heading + phi - (s - outer - end) / (radius - w));
                    (center + r * (radius - w), r * -1.0)
                } else {
                    let n = P2::polar(heading - phi + PI + (s - outer - end - inner) / w);
                    (tip(-1.0) + n * w, n)
                }
            }
        }
    }

    /// The arc length of the outline point nearest `p`, and `p`'s signed distance from
    /// the outline: negative inside the part.
    pub fn nearest(&self, p: P2) -> (f64, f64) {
        match *self {
            Self::Disc { center, radius } => {
                let v = p - center;
                (radius * turn(v.y.atan2(v.x)), v.norm() - radius)
            }
            Self::Kidney {
                center,
                radius,
                half_width: w,
                half_angle: phi,
                heading,
            } => {
                let [outer, end, inner, _] = self.pieces();
                let v = p - center;
                // The angle from the arc's middle, in (−π, π].
                let a = turn(v.y.atan2(v.x) - heading + PI) - PI;
                let r = v.norm();
                if a.abs() <= phi {
                    if r >= radius {
                        ((a + phi) * (radius + w), r - radius - w)
                    } else {
                        (outer + end + (phi - a) * (radius - w), radius - r - w)
                    }
                } else if a > 0.0 {
                    let e = p - (center + P2::polar(heading + phi) * radius);
                    let b = turn(e.y.atan2(e.x) - heading - phi).min(PI);
                    (outer + b * w, e.norm() - w)
                } else {
                    let e = p - (center + P2::polar(heading - phi) * radius);
                    let b = turn(e.y.atan2(e.x) - heading + phi - PI).min(PI);
                    (outer + end + inner + b * w, e.norm() - w)
                }
            }
        }
    }

    /// `count` outline points, uniform in arc length from `s0`, each moved `off(s)` px
    /// along the outward normal: a prior, in the outline's counter-clockwise order.
    pub fn outline(&self, count: usize, s0: f64, off: impl Fn(f64) -> f64) -> Vec<P2> {
        let len = self.length();
        (0..count)
            .map(|k| {
                let s = s0 + len * k as f64 / count as f64;
                let (p, n) = self.at(s);
                p + n * off(s.rem_euclid(len))
            })
            .collect()
    }
}

/// A [`Shape`] as an image: `fg` inside, `bg` outside, blurred by `sigma` px.
#[derive(Debug, Clone, PartialEq)]
pub struct Part {
    pub width: usize,
    pub height: usize,
    pub shape: Shape,
    pub bg: f64,
    pub fg: f64,
    pub sigma: f64,
    /// Stretches of arc length `(from, to)` where the outline has no contrast; `to` may
    /// exceed the outline's length, for a gap across arc length 0.
    pub gaps: Vec<(f64, f64)>,
}

impl Part {
    pub fn new(width: usize, height: usize, shape: Shape, bg: f64, fg: f64, sigma: f64) -> Self {
        Self {
            width,
            height,
            shape,
            bg,
            fg,
            sigma,
            gaps: Vec::new(),
        }
    }

    /// Remove the edge from arc length `from` to `to`.
    pub fn gap(mut self, from: f64, to: f64) -> Self {
        self.gaps.push((from, to));
        self
    }

    /// Whether arc length `s` lies in a gap.
    pub fn in_gap(&self, s: f64) -> bool {
        self.gap_depth(s) > 0.0
    }

    /// How far inside a gap arc length `s` is: positive inside one, by the distance to
    /// its nearer end; negative outside every gap, by the distance to the nearest end.
    /// `−∞` without gaps.
    pub fn gap_depth(&self, s: f64) -> f64 {
        let len = self.shape.length();
        self.gaps
            .iter()
            .map(|&(a, b)| {
                // `s` relative to the gap's start, in [0, len).
                let u = (s - a).rem_euclid(len);
                let span = b - a;
                if u <= span {
                    u.min(span - u)
                } else {
                    -(u - span).min(len - u)
                }
            })
            .fold(f64::NEG_INFINITY, f64::max)
    }

    pub fn render(&self) -> Raster {
        let mut data = Vec::with_capacity(self.width * self.height);
        for y in 0..self.height {
            for x in 0..self.width {
                let (s, d) = self.shape.nearest(P2::new(x as f64, y as f64));
                let cover = if self.in_gap(s) {
                    0.0
                } else {
                    phi(-d / self.sigma)
                };
                data.push(self.bg + (self.fg - self.bg) * cover);
            }
        }
        Raster {
            width: self.width,
            height: self.height,
            data,
        }
    }
}
