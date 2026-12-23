//! Geometric primitives: [`Circle2f`], [`Ellipse2f`] and the algebraic
//! [`Conic2f`] they convert through, [`OrientedRect2f`] and [`Slot2f`].
//!
//! A conic is represented by the general equation
//!
//! ```text
//! A x² + B x y + C y² + D x + E y + F = 0
//! ```
//!
//! stored as `coeffs = [A, B, C, D, E, F]`.
//!
//! # Ellipse condition
//! A conic is an ellipse when its discriminant `B² - 4AC < 0`.
//!
//! # Coordinate convention
//! Pixel centers at integer coordinates. Conic coefficients are dimensionless
//! ratios; scale invariance is maintained by the fitting constraint (Bookstein
//! or Fitzgibbon) applied during fitting.

use super::transform::{Point2f, Vec2f};
use crate::raster::Error;

// ---------------------------------------------------------------------------
// Conic2f
// ---------------------------------------------------------------------------

/// General conic section `A x² + B x y + C y² + D x + E y + F = 0`.
///
/// Coefficients `[A, B, C, D, E, F]` define the conic up to a non-zero scalar
/// multiple. Fitting routines normalise the coefficients according to their
/// chosen constraint (Bookstein: `‖c‖ = 1`; Fitzgibbon: `4AC − B² = 1`).
///
/// # Precision
/// The coefficients are `f32` and refer to the image origin, so their terms cancel
/// for a small curve far away: the size of an ellipse is lost once its distance from
/// the origin is a few thousand times its semi-minor axis. Prefer [`Ellipse2f`] for
/// geometry, or move the origin near the curve first.
#[derive(Debug, Clone, PartialEq)]
pub struct Conic2f {
    /// Coefficients `[A, B, C, D, E, F]`.
    pub coeffs: [f32; 6],
}

impl Conic2f {
    /// Evaluate the conic polynomial at point `p`.
    ///
    /// Returns `A x² + B x y + C y² + D x + E y + F`. A point lies on the
    /// conic when `eval(p) == 0`.
    #[inline]
    pub fn eval(&self, p: Point2f) -> f32 {
        let [a, b, c, d, e, f] = self.coeffs;
        let x = p.x;
        let y = p.y;
        a * x * x + b * x * y + c * y * y + d * x + e * y + f
    }

    /// Discriminant `B² − 4AC`.
    ///
    /// - `< 0` → ellipse (or circle)
    /// - `= 0` → parabola
    /// - `> 0` → hyperbola
    #[inline]
    pub fn discriminant(&self) -> f32 {
        let [a, b, c, _, _, _] = self.coeffs;
        b * b - 4.0 * a * c
    }

    /// Returns `true` when the conic is an ellipse (`discriminant < 0`).
    #[inline]
    pub fn is_ellipse(&self) -> bool {
        self.discriminant() < 0.0
    }

    /// Attempt to convert the conic to geometric ellipse form.
    ///
    /// Fails with [`Error::Degenerate`] when:
    /// - The conic is not an ellipse (`discriminant ≥ 0`).
    /// - The matrix `M = [[A, B/2], [B/2, C]]` is singular to `f32` precision.
    /// - It has no real point, or only one.
    ///
    /// The tests compare the coefficients with each other, so neither the size of the
    /// ellipse nor a common factor changes the outcome.
    ///
    /// # Returns
    /// `Ok(Ellipse2f)` on success.
    pub fn to_ellipse(&self) -> Result<Ellipse2f, Error> {
        Ellipse2f::from_conic(self)
    }

    /// Approximate algebraic gradient norm at point `p`.
    ///
    /// `‖∇F(p)‖ = ‖(2Ax + By + D, Bx + 2Cy + E)‖`.
    /// Used by RANSAC to compute normalised algebraic distance.
    #[inline]
    pub fn grad_norm(&self, p: Point2f) -> f32 {
        let [a, b, c, d, e, _] = self.coeffs;
        let x = p.x;
        let y = p.y;
        let gx = 2.0 * a * x + b * y + d;
        let gy = b * x + 2.0 * c * y + e;
        (gx * gx + gy * gy).sqrt()
    }
}

// ---------------------------------------------------------------------------
// Circle2f
// ---------------------------------------------------------------------------

/// A circle in pixel coordinates.
///
/// The most-measured primitive in industrial metrology — hole diameters, boss
/// positions, rim fits — and one this crate had no type for until now.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Circle2f {
    /// Centre in pixel coordinates.
    pub center: Point2f,
    /// Radius in pixels.
    pub radius: f32,
}

impl Circle2f {
    /// Point on the circle at parameter `t` radians.
    #[inline]
    pub fn point_at(&self, t: f32) -> Point2f {
        Point2f::new(
            self.center.x + self.radius * t.cos(),
            self.center.y + self.radius * t.sin(),
        )
    }

    /// Signed distance from `p` to the circle: positive outside, negative inside.
    ///
    /// This is the residual a geometric (orthogonal-distance) fit minimises, so
    /// it is what such a fit's `rms` is computed from.
    #[inline]
    pub fn signed_distance(&self, p: Point2f) -> f32 {
        (p - self.center).norm() - self.radius
    }

    /// Circumference `2πr`.
    #[inline]
    pub fn circumference(&self) -> f32 {
        2.0 * core::f32::consts::PI * self.radius
    }

    /// Area `πr²`.
    #[inline]
    pub fn area(&self) -> f32 {
        core::f32::consts::PI * self.radius * self.radius
    }
}

// ---------------------------------------------------------------------------
// Ellipse2f
// ---------------------------------------------------------------------------

/// Geometric ellipse in pixel coordinates.
///
/// The ellipse is parameterised as:
/// ```text
/// x(t) = cx + a·cos(t)·cos(θ) − b·sin(t)·sin(θ)
/// y(t) = cy + a·cos(t)·sin(θ) + b·sin(t)·cos(θ)
/// ```
/// where `a = semi_major`, `b = semi_minor`, `θ = angle` (rotation of major
/// axis relative to the positive x-axis), and `t ∈ [0, 2π)`.
///
/// Convention: `semi_major ≥ semi_minor > 0`.
#[derive(Debug, Clone, PartialEq)]
pub struct Ellipse2f {
    /// Centre in pixel coordinates.
    pub center: Point2f,
    /// Semi-axes: `x = semi_major ≥ semi_minor = y > 0`.
    pub semi_axes: Vec2f,
    /// Rotation of the major axis relative to the positive x-axis, in radians.
    pub angle: f32,
}

impl Ellipse2f {
    /// Semi-major axis length (≥ semi-minor).
    #[inline]
    pub fn semi_major(&self) -> f32 {
        self.semi_axes.x
    }

    /// Semi-minor axis length.
    #[inline]
    pub fn semi_minor(&self) -> f32 {
        self.semi_axes.y
    }

    /// Parametric point at angle `t ∈ [0, 2π)`.
    pub fn point_at(&self, t: f32) -> Point2f {
        let (ct, st) = (t.cos(), t.sin());
        let (ca, sa) = (self.angle.cos(), self.angle.sin());
        let a = self.semi_major();
        let b = self.semi_minor();
        Point2f::new(
            self.center.x + a * ct * ca - b * st * sa,
            self.center.y + a * ct * sa + b * st * ca,
        )
    }

    /// Whether `p` is inside the ellipse or on its boundary.
    ///
    /// `false` when a semi-axis is not positive, or for a NaN.
    pub fn contains(&self, p: Point2f) -> bool {
        self.level_at(p).is_some_and(|(f, _)| f <= 0.0)
    }

    /// Whether `p` is within `tol` pixels of the ellipse's boundary, inside or outside.
    ///
    /// The distance is the Sampson approximation: accurate to a fraction of a pixel within a
    /// few pixels of the curve. `false` when a semi-axis is not positive, or for a NaN.
    pub fn is_near_boundary(&self, p: Point2f, tol: f32) -> bool {
        self.level_at(p)
            .is_some_and(|(f, gradient)| f.abs() < tol as f64 * gradient)
    }

    /// `(u/a)² + (v/b)² − 1` at `p` in the ellipse's own frame, and the length of its
    /// gradient. `None` when a semi-axis is not positive.
    fn level_at(&self, p: Point2f) -> Option<(f64, f64)> {
        let (a, b) = (self.semi_major() as f64, self.semi_minor() as f64);
        if a <= 0.0 || b <= 0.0 {
            return None;
        }
        // From the centre and along the axes: conic coefficients would cancel far from the
        // origin.
        let (sa, ca) = (self.angle as f64).sin_cos();
        let dx = p.x as f64 - self.center.x as f64;
        let dy = p.y as f64 - self.center.y as f64;
        let (u, v) = (dx * ca + dy * sa, dy * ca - dx * sa);
        let (gu, gv) = (u / (a * a), v / (b * b));
        Some((u * gu + v * gv - 1.0, 2.0 * gu.hypot(gv)))
    }

    /// Convert the geometric ellipse back to algebraic conic form.
    ///
    /// The returned coefficients satisfy the Fitzgibbon `4AC − B² = 1`
    /// normalisation to one decimal degree of freedom.
    pub fn to_conic(&self) -> Result<Conic2f, Error> {
        let a = self.semi_major() as f64;
        let b = self.semi_minor() as f64;
        if a <= 0.0 || b <= 0.0 {
            return Err(Error::Degenerate("ellipse has non-positive semi-axis"));
        }
        let ca = self.angle.cos() as f64;
        let sa = self.angle.sin() as f64;
        let cx = self.center.x as f64;
        let cy = self.center.y as f64;

        // Standard algebraic coefficients for a rotated, translated ellipse:
        // F(x,y) = A(x-cx)^2 + B(x-cx)(y-cy) + C(y-cy)^2 - 1 = 0
        // where A = (ca/a)^2 + (sa/b)^2, B = 2*ca*sa*(1/a^2 - 1/b^2), C = (sa/a)^2 + (ca/b)^2
        let a2 = a * a;
        let b2 = b * b;
        let aa = ca * ca / a2 + sa * sa / b2;
        let bb = 2.0 * ca * sa * (1.0 / a2 - 1.0 / b2);
        let cc = sa * sa / a2 + ca * ca / b2;

        // Expand (x - cx), (y - cy):
        // F = aa*x^2 + bb*x*y + cc*y^2 + dd*x + ee*y + ff = 0
        let dd = -2.0 * (aa * cx + bb / 2.0 * cy);
        let ee = -2.0 * (bb / 2.0 * cx + cc * cy);
        let ff = aa * cx * cx + bb * cx * cy + cc * cy * cy - 1.0;

        Ok(Conic2f {
            coeffs: [
                aa as f32, bb as f32, cc as f32, dd as f32, ee as f32, ff as f32,
            ],
        })
    }

    /// Construct from algebraic conic coefficients.
    ///
    /// Returns `Err(Error::Degenerate)` when the conic is not an ellipse or is
    /// numerically degenerate.
    pub fn from_conic(c: &Conic2f) -> Result<Self, Error> {
        let [a, b, cc, d, e, f] = c.coeffs.map(|v| v as f64);
        // Half a step of rounding per coefficient, relative to its term. A difference below
        // the sum of those is not a value; an absolute threshold would depend on the size
        // of the ellipse and on the factor of the coefficients.
        const HALF_STEP: f64 = 0.5 * f32::EPSILON as f64;

        // Centre: solve 2Ax + By + D = 0, Bx + 2Cy + E = 0
        // Determinant of [[2A, B], [B, 2C]], the negated discriminant.
        let (ac4, b_sq) = (4.0 * a * cc, b * b);
        let det_m = ac4 - b_sq;
        if ac4 <= b_sq {
            return Err(Error::Degenerate("conic discriminant ≥ 0: not an ellipse"));
        }
        if det_m <= 2.0 * HALF_STEP * b_sq {
            return Err(Error::Degenerate("conic matrix is singular"));
        }
        let cx = (-2.0 * cc * d + b * e) / det_m;
        let cy = (-2.0 * a * e + b * d) / det_m;

        // Value at centre: F(cx, cy). For an ellipse, F(centre) ≠ 0.
        // Dividing all coefficients by −F(centre) turns the centred quadratic form into
        // A'u² + B'uv + C'v² = 1 where (u,v) = (x−cx, y−cy). Its matrix must be
        // positive-definite, which fails when F(centre) has the sign of A and C: then no
        // real point satisfies the equation.
        let terms = [a * cx * cx, b * cx * cy, cc * cy * cy, d * cx, e * cy, f];
        let f0: f64 = terms.iter().sum();
        let rounding = HALF_STEP * terms.iter().map(|t| t.abs()).sum::<f64>();
        // A NaN fails this test too.
        let resolved = f0.abs() > rounding;
        if !resolved {
            return Err(Error::Degenerate(
                "conic value at centre is zero: degenerate ellipse",
            ));
        }
        let inv_f0 = -1.0 / f0;
        let (an, bn, cn) = (a * inv_f0, b * inv_f0, cc * inv_f0);

        // Eigendecomposition of [[an, bn/2], [bn/2, cn]]
        // Eigenvalues: λ = ((an + cn) ± sqrt((an - cn)^2 + bn^2)) / 2
        let sum = an + cn;
        let diff = an - cn;
        let disc = (diff * diff + bn * bn).sqrt();
        let lam1 = (sum + disc) / 2.0; // larger eigenvalue
        let lam2 = (sum - disc) / 2.0; // smaller eigenvalue

        if lam1 <= 0.0 || lam2 <= 0.0 {
            return Err(Error::Degenerate(
                "ellipse eigenvalues non-positive: imaginary axes",
            ));
        }

        // Semi-axes: a = 1/√λ_min, b = 1/√λ_max (larger axis = smaller eigenvalue)
        let semi_major = (1.0 / lam2).sqrt();
        let semi_minor = (1.0 / lam1).sqrt();

        // Rotation angle: eigenvector of lam2 (smaller eigenvalue = major axis direction)
        // For [[an, bn/2], [bn/2, cn]] with eigenvalue lam2:
        //   (an - lam2) * v.x + (bn/2) * v.y = 0
        let vx = bn / 2.0;
        let vy = lam2 - an;
        let angle = f64::atan2(vy, vx) as f32;

        Ok(Ellipse2f {
            center: Point2f::new(cx as f32, cy as f32),
            semi_axes: Vec2f::new(semi_major as f32, semi_minor as f32),
            angle,
        })
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// OrientedRect2f
// ---------------------------------------------------------------------------

/// A rectangle at any angle.
///
/// Its sides are numbered from the one that faces the direction `angle`, and on in the sense
/// from +x to +y: 0 and 2 are `half_size.x` from the centre, 1 and 3 are `half_size.y`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OrientedRect2f {
    /// Centre, in pixels.
    pub center: Point2f,
    /// Half the size along the direction `angle` (`x`) and across it (`y`), in pixels.
    pub half_size: Vec2f,
    /// Direction of `half_size.x` in radians, from +x towards +y.
    pub angle: f32,
}

impl OrientedRect2f {
    /// The corners. Corner `k` is the end of side `k`, where side `k + 1` begins.
    pub fn corners(&self) -> [Point2f; 4] {
        let (s, c) = self.angle.sin_cos();
        let (h, u, v) = (self.half_size, Vec2f::new(c, s), Vec2f::new(-s, c));
        [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)]
            .map(|(i, j)| self.center + u * (i * h.x) + v * (j * h.y))
    }

    /// Signed distance from `p` to the outline: positive outside, negative inside.
    pub fn signed_distance(&self, p: Point2f) -> f32 {
        let (s, c) = self.angle.sin_cos();
        let d = p - self.center;
        let x = (d.x * c + d.y * s).abs() - self.half_size.x;
        let y = (d.y * c - d.x * s).abs() - self.half_size.y;
        x.max(0.0).hypot(y.max(0.0)) + x.max(y).min(0.0)
    }
}

// ---------------------------------------------------------------------------
// Slot2f
// ---------------------------------------------------------------------------

/// A slot: two parallel sides closed by two half circles.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Slot2f {
    /// Centre, in pixels.
    pub center: Point2f,
    /// Distance from the centre to the centre of either half circle, in pixels. It is also
    /// half the length of a side; the slot reaches `half_length + radius` from its centre.
    pub half_length: f32,
    /// Radius of the half circles and half the width of the slot, in pixels.
    pub radius: f32,
    /// Direction of the length in radians, from +x towards +y.
    pub angle: f32,
}

impl Slot2f {
    /// The centres of the half circles, first the one in the direction `angle`.
    pub fn end_centers(&self) -> [Point2f; 2] {
        let (s, c) = self.angle.sin_cos();
        let d = Vec2f::new(c, s) * self.half_length;
        [self.center + d, self.center - d]
    }

    /// Signed distance from `p` to the outline: positive outside, negative inside.
    pub fn signed_distance(&self, p: Point2f) -> f32 {
        let (s, c) = self.angle.sin_cos();
        let d = p - self.center;
        let along = (d.x * c + d.y * s).abs() - self.half_length;
        along.max(0.0).hypot(d.y * c - d.x * s) - self.radius
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f32::consts::PI;

    fn make_circle(cx: f32, cy: f32, r: f32) -> Ellipse2f {
        Ellipse2f {
            center: Point2f::new(cx, cy),
            semi_axes: Vec2f::new(r, r),
            angle: 0.0,
        }
    }

    #[test]
    fn circle_roundtrip_conic() {
        // A unit circle centred at (5, 3) should survive conic conversion.
        let ell = make_circle(5.0, 3.0, 10.0);
        let conic = ell.to_conic().expect("to_conic");
        assert!(
            conic.is_ellipse(),
            "discriminant must be negative for circle"
        );

        let ell2 = conic.to_ellipse().expect("from_conic");
        assert!((ell2.center.x - ell.center.x).abs() < 1e-3, "cx");
        assert!((ell2.center.y - ell.center.y).abs() < 1e-3, "cy");
        assert!((ell2.semi_major() - 10.0).abs() < 1e-2, "semi_major");
        assert!((ell2.semi_minor() - 10.0).abs() < 1e-2, "semi_minor");
    }

    #[test]
    fn ellipse_roundtrip_rotated() {
        // An ellipse with semi-axes (20, 8), rotated 30°, centred at (50, 40).
        let ell = Ellipse2f {
            center: Point2f::new(50.0, 40.0),
            semi_axes: Vec2f::new(20.0, 8.0),
            angle: PI / 6.0,
        };
        let conic = ell.to_conic().expect("to_conic");
        assert!(conic.is_ellipse());
        let ell2 = conic.to_ellipse().expect("from_conic");

        assert!((ell2.center.x - 50.0).abs() < 0.1, "cx: {}", ell2.center.x);
        assert!((ell2.center.y - 40.0).abs() < 0.1, "cy: {}", ell2.center.y);
        assert!(
            (ell2.semi_major() - 20.0).abs() < 0.05,
            "a: {}",
            ell2.semi_major()
        );
        assert!(
            (ell2.semi_minor() - 8.0).abs() < 0.05,
            "b: {}",
            ell2.semi_minor()
        );
    }

    #[test]
    fn conic_eval_on_ellipse_boundary() {
        // Points exactly on the ellipse boundary should evaluate to near zero.
        let ell = Ellipse2f {
            center: Point2f::new(10.0, 10.0),
            semi_axes: Vec2f::new(5.0, 3.0),
            angle: 0.0,
        };
        let conic = ell.to_conic().expect("to_conic");
        for i in 0..8 {
            let t = (i as f32) * PI / 4.0;
            let p = ell.point_at(t);
            let v = conic.eval(p);
            assert!(v.abs() < 1e-4, "eval at t={t:.2}: {v}");
        }
    }

    #[test]
    fn non_ellipse_conic_to_ellipse_fails() {
        // A hyperbola x^2 - y^2 = 1: A=1, B=0, C=-1, D=0, E=0, F=-1
        let c = Conic2f {
            coeffs: [1.0, 0.0, -1.0, 0.0, 0.0, -1.0],
        };
        assert!(!c.is_ellipse(), "hyperbola should not be ellipse");
        assert!(
            c.to_ellipse().is_err(),
            "to_ellipse should fail for hyperbola"
        );
    }

    /// Degeneracy is a property of the shape, not of its size: the same ellipse in other
    /// units, and the same conic times any factor, convert alike.
    #[test]
    fn conic_conversion_does_not_depend_on_scale() {
        for a in [1e-3f32, 0.1, 5.0, 1000.0, 3000.0, 1e5] {
            for ratio in [1.0f32, 5.0] {
                let ell = Ellipse2f {
                    center: Point2f::new(0.5 * a, -0.25 * a),
                    semi_axes: Vec2f::new(a, a / ratio),
                    angle: -0.6,
                };
                let conic = ell.to_conic().expect("to_conic");
                for k in [1.0f32, -1.0, 1e-4, 1e4] {
                    let c = Conic2f {
                        coeffs: conic.coeffs.map(|v| v * k),
                    };
                    let back = c
                        .to_ellipse()
                        .unwrap_or_else(|e| panic!("a={a} ratio={ratio} k={k}: {e}"));
                    let err = (back.center - ell.center)
                        .norm()
                        .max((back.semi_axes - ell.semi_axes).norm());
                    assert!(
                        err < 1e-5 * a,
                        "a={a} ratio={ratio} k={k}: off by {err}, {back:?}"
                    );
                }
            }
        }
    }

    /// `x² + y² + 1 = 0` has no real point.
    #[test]
    fn an_imaginary_conic_is_not_an_ellipse() {
        for k in [1.0f32, -1.0, 1e-6] {
            let c = Conic2f {
                coeffs: [k, 0.0, k, 0.0, 0.0, k],
            };
            assert!(c.to_ellipse().is_err(), "k={k}: {:?}", c.to_ellipse());
        }
        // A single point: zero axes.
        let point = Conic2f {
            coeffs: [1.0, 0.0, 1.0, -20.0, -10.0, 125.0],
        };
        assert!(point.to_ellipse().is_err());
    }

    /// Fails with a boundary test in absolute coordinates, where the terms cancel.
    #[test]
    fn the_boundary_is_found_far_from_the_origin() {
        let ell = Ellipse2f {
            center: Point2f::new(8000.0, 6000.0),
            semi_axes: Vec2f::new(10.0, 8.0),
            angle: 0.3,
        };
        for i in 0..64 {
            let p = ell.point_at(i as f32 * PI / 32.0);
            assert!(ell.is_near_boundary(p, 0.01), "{p:?} is on the ellipse");
            let out = ell.center + (p - ell.center) * 1.1;
            assert!(
                !ell.is_near_boundary(out, 0.5),
                "{out:?} is about 0.9 px outside"
            );
            let within = ell.center + (p - ell.center) * 0.9;
            assert!(ell.contains(within) && !ell.contains(out));
        }
        assert!(!ell.is_near_boundary(ell.center, 1.0));
        assert!(ell.contains(ell.center));
    }

    #[test]
    fn points_on_the_boundary_are_near_it() {
        let ell = Ellipse2f {
            center: Point2f::new(0.0, 0.0),
            semi_axes: Vec2f::new(8.0, 4.0),
            angle: 0.0,
        };
        // Points on the boundary (t = 0, π/2, π, 3π/2) should be within 0.5 px.
        for i in 0..4 {
            let t = (i as f32) * PI / 2.0;
            let p = ell.point_at(t);
            assert!(
                ell.is_near_boundary(p, 0.5),
                "boundary point t={t:.2} not near it"
            );
        }
        // A point far away is not near it.
        assert!(!ell.is_near_boundary(Point2f::new(100.0, 100.0), 0.5));
    }
    #[test]
    fn an_ellipse_contains_its_inside() {
        let ell = Ellipse2f {
            center: Point2f::new(50.0, 40.0),
            semi_axes: Vec2f::new(8.0, 2.0),
            angle: PI / 2.0,
        };
        // Turned upright: 7 px up the major axis is inside, 7 px along the minor is not.
        assert!(ell.contains(Point2f::new(50.0, 47.0)));
        assert!(!ell.contains(Point2f::new(57.0, 40.0)));
        assert!(!ell.contains(Point2f::new(f32::NAN, 40.0)));
        let flat = Ellipse2f {
            semi_axes: Vec2f::new(8.0, 0.0),
            ..ell.clone()
        };
        assert!(!flat.contains(ell.center) && !flat.is_near_boundary(ell.center, 1.0));
    }

    #[test]
    fn an_oriented_rectangle_has_its_corners_on_its_outline() {
        let r = OrientedRect2f {
            center: Point2f::new(10.0, 20.0),
            half_size: Vec2f::new(4.0, 2.0),
            angle: core::f32::consts::FRAC_PI_2,
        };
        let c = r.corners();
        assert!((c[0] - Point2f::new(8.0, 24.0)).norm() < 1e-5, "{c:?}");
        assert!((c[1] - Point2f::new(8.0, 16.0)).norm() < 1e-5, "{c:?}");
        assert!(c.iter().all(|&p| r.signed_distance(p).abs() < 1e-5));
        assert!((r.signed_distance(r.center) + 2.0).abs() < 1e-5);
        // 3 and 4 past a corner.
        let d = r.signed_distance(Point2f::new(5.0, 28.0));
        assert!((d - 5.0).abs() < 1e-5, "{d}");
    }

    #[test]
    fn a_slot_is_measured_from_its_sides_and_ends() {
        let s = Slot2f {
            center: Point2f::new(10.0, 20.0),
            half_length: 6.0,
            radius: 2.0,
            angle: 0.0,
        };
        assert_eq!(
            s.end_centers(),
            [Point2f::new(16.0, 20.0), Point2f::new(4.0, 20.0)]
        );
        for (x, y, want) in [
            (10.0, 22.0, 0.0),
            (13.0, 15.0, 3.0),
            (18.0, 20.0, 0.0),
            (10.0, 20.0, -2.0),
            (1.0, 24.0, 3.0),
        ] {
            assert!((s.signed_distance(Point2f::new(x, y)) - want).abs() < 1e-5);
        }
    }
}
