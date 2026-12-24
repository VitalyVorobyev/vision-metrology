//! The ellipse the fitter works on: `f64`, by centre and axes, never through conic
//! coefficients in absolute coordinates.
//!
//! Those coefficients cancel far from the origin. For a 10 px ellipse at (8000, 6000) the
//! terms of `F(p)` reach 10⁶ and their sum is of order 1. Here every length is taken from
//! the centre first.

use nalgebra::{Matrix2, Vector2};
use vm_primitives::{Ellipse2f, Point2f, Vec2f};

/// Cap on the Newton steps of [`EllipseF64::foot`]. Two to four are usual.
const FOOT_ITERS: usize = 24;

#[inline]
pub(super) fn wide(p: Point2f) -> Vector2<f64> {
    Vector2::new(p.x as f64, p.y as f64)
}

/// An ellipse with `axes.x ≥ axes.y > 0` and `major` the unit direction of the major axis.
#[derive(Debug, Clone, Copy)]
pub(super) struct EllipseF64 {
    pub(super) center: Vector2<f64>,
    pub(super) axes: Vector2<f64>,
    pub(super) major: Vector2<f64>,
}

/// The nearest point of the ellipse to some point.
#[derive(Debug, Clone, Copy)]
pub(super) struct Foot {
    /// Signed orthogonal distance, positive outside.
    pub(super) dist: f64,
    /// The foot, relative to the ellipse's centre.
    pub(super) at: Vector2<f64>,
}

impl EllipseF64 {
    /// The ellipse `{center + S·w : ‖w‖ = 1}` for a symmetric `shape` matrix `S`, or `None`
    /// unless `S` is positive definite beyond rounding.
    pub(super) fn from_shape(center: Vector2<f64>, shape: Matrix2<f64>) -> Option<Self> {
        if !(center.iter().chain(shape.iter()).all(|v| v.is_finite())) {
            return None;
        }
        let eig = shape.symmetric_eigen();
        let (hi, lo) = if eig.eigenvalues[0] >= eig.eigenvalues[1] {
            (0, 1)
        } else {
            (1, 0)
        };
        let axes = Vector2::new(eig.eigenvalues[hi], eig.eigenvalues[lo]);
        // An axis below one `f32` step of the other cannot come from `f32` points.
        let proper = axes.y > axes.x * f32::EPSILON as f64;
        if !proper {
            return None;
        }
        let v = eig.eigenvectors.column(hi).into_owned();
        // The axis has no sign; this half-plane is the one `Ellipse2f::from_conic` uses.
        let flip = v.y > 0.0 || (v.y == 0.0 && v.x < 0.0);
        Some(Self {
            center,
            axes,
            major: if flip { -v } else { v },
        })
    }

    /// The matrix of [`from_shape`](Self::from_shape).
    pub(super) fn shape(&self) -> Matrix2<f64> {
        let u = self.major * self.major.transpose();
        u * (self.axes.x - self.axes.y) + Matrix2::identity() * self.axes.y
    }

    pub(super) fn to_f32(self) -> Ellipse2f {
        Ellipse2f {
            center: Point2f::new(self.center.x as f32, self.center.y as f32),
            semi_axes: Vec2f::new(self.axes.x as f32, self.axes.y as f32),
            angle: self.major.y.atan2(self.major.x) as f32,
        }
    }

    /// `p` in the frame of the centre and the axes.
    #[inline]
    fn local(&self, p: Point2f) -> Vector2<f64> {
        let d = wide(p) - self.center;
        Vector2::new(d.dot(&self.major), self.major.perp(&d))
    }

    /// The first-order distance `F / ‖∇F‖` of `p`: right near the curve, and half the distance
    /// far outside it.
    ///
    /// Free of root finding and of branches, for scoring many ellipses.
    #[inline]
    pub(super) fn first_order(&self, p: Point2f) -> f64 {
        let d = self.local(p);
        let (inv_a2, inv_b2) = (
            1.0 / (self.axes.x * self.axes.x),
            1.0 / (self.axes.y * self.axes.y),
        );
        let (gx, gy) = (d.x * inv_a2, d.y * inv_b2);
        let f = d.x * gx + d.y * gy - 1.0;
        let slope = 2.0 * (gx * gx + gy * gy).sqrt();
        // At the centre there is no direction, and the curve is a semi-axis away.
        if slope > 0.0 { f / slope } else { -self.axes.y }
    }

    #[inline]
    pub(super) fn distance(&self, p: Point2f) -> f64 {
        self.foot(p).dist
    }

    /// The nearest point of the ellipse to `p`.
    ///
    /// By symmetry take `(u, v) = |p|` in the frame of the axes. The foot is
    /// `(a·cos t, b·sin t)` with `cos t = a·u / (s + a² − b²)` and `sin t = b·v / s`, where
    /// `s` is the root of `cos² t + sin² t = 1`. That sum is convex and decreasing in `s`,
    /// so Newton from the left of the root converges without a safeguard, and one step from
    /// the right lands on the left.
    pub(super) fn foot(&self, p: Point2f) -> Foot {
        let d = self.local(p);
        let (u, v) = (d.x.abs(), d.y.abs());
        let (a, b) = (self.axes.x, self.axes.y);
        let c2 = (a - b) * (a + b);
        // At this `s` one of the two terms is 1, so it is never right of the root.
        let floor = (b * v).max(a * u - c2);
        let (cos, sin) = if floor > 0.0 {
            // On the curve `s = b²`.
            let mut s = b * b;
            for _ in 0..FOOT_ITERS {
                let (x, y) = (a * u / (s + c2), b * v / s);
                let slope = 2.0 * (x * x / (s + c2) + y * y / s);
                let next = (s + (x * x + y * y - 1.0) / slope).max(floor);
                let step = (next - s).abs();
                s = next;
                // The error is squared by the step just taken.
                if step <= 1e-8 * s {
                    break;
                }
            }
            (a * u / (s + c2), b * v / s)
        } else {
            // On the major axis between the centres of curvature of its ends, where the two
            // feet are mirror images. The centre of a circle has every foot; take one.
            let x = if c2 > 0.0 { a * u / c2 } else { 0.0 };
            (x, (1.0 - x * x).max(0.0).sqrt())
        };
        let n = Vector2::new(b * cos, a * sin);
        let n = n / n.norm();
        let dist = (u - a * cos) * n.x + (v - b * sin) * n.y;
        let (x, y) = ((a * cos).copysign(d.x), (b * sin).copysign(d.y));
        let e = self.major;
        Foot {
            dist,
            at: Vector2::new(e.x * x - e.y * y, e.y * x + e.x * y),
        }
    }
}

#[cfg(test)]
impl From<&Ellipse2f> for EllipseF64 {
    fn from(e: &Ellipse2f) -> Self {
        let (sin, cos) = (e.angle as f64).sin_cos();
        Self {
            center: wide(e.center),
            axes: Vector2::new(e.semi_axes.x as f64, e.semi_axes.y as f64),
            major: Vector2::new(cos, sin),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::EllipseF64;
    use vm_primitives::{Ellipse2f, Point2f, Vec2f};

    /// Against a dense scan of the parameter, over the plane: outside, inside, on both axes,
    /// at the centre, and for ratios from a circle to 200:1.
    #[test]
    fn the_foot_is_the_nearest_point() {
        for (a, b) in [
            (10.0f32, 10.0f32),
            (10.0, 9.999),
            (10.0, 5.0),
            (10.0, 2.0),
            (10.0, 0.05),
        ] {
            let e = EllipseF64::from(&Ellipse2f {
                center: Point2f::new(3.0, -2.0),
                semi_axes: Vec2f::new(a, b),
                angle: 0.0,
            });
            let (a, b) = (a as f64, b as f64);
            for (x, y) in (-10..=10).flat_map(|i| (-10..=10).map(move |j| (i, j))) {
                let (u, v) = (x as f64 * 1.5, y as f64 * 1.5);
                let foot = e.foot(Point2f::new(3.0 + u as f32, -2.0 + v as f32));
                let scan = (0..10_000)
                    .map(|i| (i as f64 * core::f64::consts::TAU / 10_000.0).sin_cos())
                    .map(|(s, c)| (a * c - u).hypot(b * s - v))
                    .fold(f64::INFINITY, f64::min);
                let what = format!("{a}x{b} at ({u}, {v})");
                // The scan steps by up to 6.3e-3 px, so it overestimates by at most half that.
                assert!(foot.dist.abs() <= scan + 1e-6, "{what}: {foot:?} vs {scan}");
                assert!(foot.dist.abs() >= scan - 4e-3, "{what}: {foot:?} vs {scan}");
                let outside = (u / a).powi(2) + (v / b).powi(2) > 1.0;
                assert!(
                    foot.dist.abs() < 1e-9 || (foot.dist > 0.0) == outside,
                    "{what}"
                );
                // The foot is on the curve, at that distance from the point.
                let on = (foot.at.x / a).powi(2) + (foot.at.y / b).powi(2);
                assert!((on - 1.0).abs() < 1e-9, "{what}: {foot:?}");
                let gap = (foot.at.x - u).hypot(foot.at.y - v);
                assert!((gap - foot.dist.abs()).abs() < 1e-6, "{what}: {foot:?}");
            }
        }
    }
}
