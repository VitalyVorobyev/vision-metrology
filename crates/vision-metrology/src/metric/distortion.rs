//! Forward (analytic) and inverse (iterative) Brown-Conrady distortion, and
//! the linear pinhole intrinsics map between normalized and pixel
//! coordinates.
//!
//! **Forward is cheap, inverse is not.** [`distort_pixel`] evaluates two
//! polynomials — it is what builds a `dst → src` [`warp::Map`](crate::warp::Map)
//! (the map needs the source pixel for a given ideal/undistorted
//! destination point, i.e. the forward model). [`undistort_pixel`] is an
//! iterative solve — reserve it for point-wise measurements (a caliper hit, a
//! detected feature), never for building a per-pixel map.
//!
//! Both stop at the first fold of the model, see [`Lens`].

use vm_primitives::Point2f;

use super::types::{BrownConrady5, CameraModel, PinholeIntrinsics};

/// Map normalized camera coordinates to pixel coordinates through the
/// pinhole intrinsics: `u = fx*x + skew*y + cx`, `v = fy*y + cy`.
#[inline]
pub(crate) fn normalized_to_pixel(intrinsics: &PinholeIntrinsics, normalized: Point2f) -> Point2f {
    Point2f::new(
        intrinsics.fx * normalized.x + intrinsics.skew * normalized.y + intrinsics.cx,
        intrinsics.fy * normalized.y + intrinsics.cy,
    )
}

/// Invert [`normalized_to_pixel`] — the **linear** part only, no
/// distortion. Closed-form (no iteration): the intrinsics matrix is upper
/// triangular.
#[inline]
pub(crate) fn pixel_to_normalized_linear(
    intrinsics: &PinholeIntrinsics,
    pixel: Point2f,
) -> Point2f {
    let y = (pixel.y - intrinsics.cy) / intrinsics.fy;
    let x = (pixel.x - intrinsics.cx - intrinsics.skew * y) / intrinsics.fx;
    Point2f::new(x, y)
}

/// Apply Brown-Conrady distortion to normalized coordinates, returning the
/// distorted normalized coordinates (still pre-intrinsics).
#[inline]
fn distort_normalized(dist: &BrownConrady5, x: f32, y: f32) -> (f32, f32) {
    let r2 = x * x + y * y;
    let radial = 1.0 + r2 * (dist.k1 + r2 * (dist.k2 + r2 * dist.k3));
    let xd = x * radial + 2.0 * dist.p1 * x * y + dist.p2 * (r2 + 2.0 * x * x);
    let yd = y * radial + dist.p1 * (r2 + 2.0 * y * y) + 2.0 * dist.p2 * x * y;
    (xd, yd)
}

/// Forward distortion model: normalized (undistorted) camera coordinates →
/// distorted **pixel** coordinates, or NaN coordinates when the direction is
/// not visible.
///
/// A distortion that is not monotonic folds: from some angle on, directions
/// further out come back towards the image centre, onto pixels that show
/// something nearer the axis. A calibration says nothing about the lens out
/// there, so a direction past the first fold has no pixel. The limit is one
/// angle for all directions: that of the first fold in any of them. It follows
/// from the coefficients alone, tangential ones included, and a lens without a
/// fold has none. Over 20,000 random lenses it was the first fold found
/// numerically to 1 part in 10⁹. Directions before the fold are lost only where
/// `|(p1, p2)| · r` is above 0.59, with `r` the length of the normalized direction. That is
/// far beyond a real lens, whose tangential terms are a few thousandths.
///
/// Analytic and cheap — this is the function to build a `dst → src`
/// undistortion [`warp::Map`](crate::warp::Map) with (see
/// [`undistort_map`](super::undistort_map)): a destination (ideal) pixel's
/// normalized ray, run forward through distortion, gives the pixel to
/// sample in the raw (distorted) source image.
///
/// ```
/// use vision_metrology::metric::{CameraModel, distort_pixel};
/// use vision_metrology::Point2f;
///
/// let camera = CameraModel::default(); // fx=fy=1, no distortion
/// let p = distort_pixel(&camera, Point2f::new(0.1, -0.2));
/// assert!((p.x - 0.1).abs() < 1e-6 && (p.y - (-0.2)).abs() < 1e-6);
/// ```
#[inline]
pub fn distort_pixel(camera: &CameraModel, normalized: Point2f) -> Point2f {
    Lens::new(camera)
        .distort(normalized)
        .unwrap_or(Point2f::new(f32::NAN, f32::NAN))
}

/// Inverse distortion model: distorted **pixel** coordinates → normalized
/// (undistorted) camera coordinates, or NaN coordinates when the pixel has none.
///
/// The answer is the one direction before the model's first fold (see
/// [`distort_pixel`]) that is imaged at `pixel`. It solves the model to a
/// relative `1e-12`, computed in `f64` and rounded to `f32`.
///
/// A strong barrel distortion that folds images no direction beyond some
/// distance from the principal point. A pixel out there has no answer, and
/// both returned coordinates are NaN, as they are for a pixel or a camera that
/// is not finite. [`pixel_to_plane`](super::pixel_to_plane) returns `None` for
/// it.
#[inline]
pub fn undistort_pixel(camera: &CameraModel, pixel: Point2f) -> Point2f {
    Lens::new(camera)
        .undistort(pixel)
        .unwrap_or(Point2f::new(f32::NAN, f32::NAN))
}

/// The distorted normalized point in `f64`, and the Jacobian `[a, b, c]` of
/// the distortion there: `a = ∂xd/∂x`, `b = ∂xd/∂y = ∂yd/∂x`, `c = ∂yd/∂y`.
#[inline]
pub(super) fn distort_with_jacobian(
    dist: &BrownConrady5,
    x: f64,
    y: f64,
) -> ((f64, f64), [f64; 3]) {
    let [k1, k2, k3, p1, p2] = [dist.k1, dist.k2, dist.k3, dist.p1, dist.p2].map(f64::from);
    let r2 = x * x + y * y;
    let radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
    let dradial = k1 + r2 * (2.0 * k2 + 3.0 * r2 * k3);
    let xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
    let yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
    let a = radial + 2.0 * x * x * dradial + 2.0 * p1 * y + 6.0 * p2 * x;
    let b = 2.0 * x * y * dradial + 2.0 * p1 * x + 2.0 * p2 * y;
    let c = radial + 2.0 * y * y * dradial + 6.0 * p1 * y + 2.0 * p2 * x;
    ((xd, yd), [a, b, c])
}

/// `r²` at the first fold of `dist`: infinite when it never folds, NaN when a coefficient is
/// not finite.
///
/// The distortion is the gradient of a function whose Hessian is its Jacobian `J`. On a disc
/// about the axis where `J` is positive definite that function is strictly convex, so no two
/// directions in the disc share a pixel. The first fold is the radius where `J` first loses
/// that in some direction.
///
/// With `q = |(p1, p2)|`, the radial part of `J` has the eigenvalues
/// `g = 1 + 3 k1 r² + 5 k2 r⁴ + 7 k3 r⁶` along the radius and `a = 1 + k1 r² + k2 r⁴ + k3 r⁶`
/// across it. At an angle whose cosine to `(p2, p1)` is `−u`, the tangential part subtracts
/// `6 q r u` and `2 q r u` from them and couples them by `2 q r √(1 − u²)`:
///
/// - At `u = 1`, `J` folds where `g = 6 q r`.
/// - Before that, `a > 10/3 q r` is enough for every other `u`: then `det J` exceeds
///   `q² r² [(6 − 6u)(10/3 − 2u) − 4(1 − u²)] = 16 q² r² (1 − u)² ≥ 0`.
///
/// So the first zero of `g − 6 q r` is the fold itself, unless `a − 10/3 q r` has an earlier
/// one, which then ends the disc too early, also for a lens that never folds. As `a r` is the
/// integral of `g`, that needs `g ≥ 6 q ρ` up to `r` with a mean of at most `10/3 q r`. For a
/// cubic in `ρ²` that is 1 at 0 there is none below `q r = 0.5977` (a linear program in the
/// three coefficients).
fn first_fold2(dist: &BrownConrady5) -> f64 {
    let [k1, k2, k3, p1, p2] = [dist.k1, dist.k2, dist.k3, dist.p1, dist.p2].map(f64::from);
    if ![k1, k2, k3, p1, p2].iter().all(|v| v.is_finite()) {
        return f64::NAN;
    }
    let q = p1.hypot(p2);
    let mut r = first_zero([1.0, -6.0 * q, 3.0 * k1, 0.0, 5.0 * k2, 0.0, 7.0 * k3]);
    if q > 0.0 {
        let across = [1.0, -10.0 / 3.0 * q, k1, 0.0, k2, 0.0, k3];
        r = r.min(first_zero(across));
    }
    r * r
}

/// The first zero at `r > 0` of the polynomial `c` (constant term first, positive), or
/// infinity when it stays positive. Never past the zero, up to rounding.
///
/// Each step expands the polynomial about the current `r` and drops the terms that raise it.
/// What is left cannot reach zero within the step.
fn first_zero(mut c: [f64; 7]) -> f64 {
    const MAX_STEPS: usize = 200;

    let (mut r, mut reach) = (0.0, 1.0);
    for _ in 0..MAX_STEPS {
        if c[1..].iter().all(|&v| v >= 0.0) {
            return f64::INFINITY;
        }
        // The polynomial falls by at most `fall · t` for any `t` up to `reach`.
        let fall = c[1..]
            .iter()
            .rev()
            .fold(0.0, |f, &v| f * reach - v.min(0.0));
        let step = reach.min(c[0] / fall);
        // Also ends on a constant term that rounding took to zero or below.
        if step.is_nan() || step <= 1e-13 * r {
            break;
        }
        r += step;
        reach = 2.0 * step;
        for i in 0..c.len() - 1 {
            for j in (i..c.len() - 1).rev() {
                c[j] += step * c[j + 1];
            }
        }
    }
    r
}

/// A camera with the limit of its lens model: the one test of what is visible.
#[derive(Debug, Clone, Copy)]
pub(super) struct Lens {
    camera: CameraModel,
    /// Coefficients of [`near`](Self::near)'s bound.
    near: [f64; 4],
    /// [`first_fold2`], once it is known.
    fold2: Option<f64>,
}

impl Lens {
    /// For one point: finds the fold only if the point needs it.
    ///
    /// A lens that never folds is mostly recognised here: with `k3 ≥ 0`, the lower bound
    /// `1 − 3q + (3 k1 − 3q) s + 5 k2 s²` of `g − 6 q r` has no zero when its discriminant is
    /// negative.
    #[inline]
    pub(super) fn new(camera: &CameraModel) -> Self {
        let d = &camera.distortion;
        let q3 = 3.0 * (d.p1.abs() as f64 + d.p2.abs() as f64);
        let [k1, k2, k3] = [d.k1, d.k2, d.k3].map(f64::from);
        let slope = 3.0 * k1 - q3;
        // 19.9 for 20: a lens this close to folding is left to the search for the fold.
        let never = slope * slope < 19.9 * k2 * (1.0 - q3) && q3 < 1.0;
        let never = never && (0.0..f64::INFINITY).contains(&k3) && k2 < f64::INFINITY;
        Self {
            camera: *camera,
            near: [
                1.0 - q3,
                q3 + 3.0 * k1.abs(),
                5.0 * k2.abs(),
                7.0 * k3.abs(),
            ],
            fold2: never.then_some(f64::INFINITY),
        }
    }

    /// For many points: finds the fold once.
    pub(super) fn for_many(camera: &CameraModel) -> Self {
        Self::new(camera).with_fold()
    }

    fn with_fold(mut self) -> Self {
        self.fold2
            .get_or_insert_with(|| first_fold2(&self.camera.distortion));
        self
    }

    /// Whether `s = r²` is before the first fold by a bound that needs no root, which holds
    /// for most images. It is below `g − 6 q r` and `a − 10/3 q r` of [`first_fold2`], since
    /// `6 q r ≤ 3 q (1 + s)`, and falls all the way from the axis.
    #[inline]
    fn near(&self, s: f64) -> bool {
        let [c0, c1, c2, c3] = self.near;
        c0 - s * (c1 + s * (c2 + s * c3)) > 1e-3
    }

    /// Whether the direction `(x, y)` lies before the first fold. False for a
    /// NaN anywhere.
    #[inline]
    fn sees(&self, x: f64, y: f64) -> bool {
        let s = x * x + y * y;
        match self.fold2 {
            Some(fold2) => s < fold2,
            None => self.near(s) || s < first_fold2(&self.camera.distortion),
        }
    }

    /// [`distort_pixel`], `None` when the direction is not visible.
    #[inline]
    pub(super) fn distort(&self, normalized: Point2f) -> Option<Point2f> {
        let (x, y) = (normalized.x, normalized.y);
        self.sees(x as f64, y as f64).then(|| {
            let (xd, yd) = distort_normalized(&self.camera.distortion, x, y);
            normalized_to_pixel(&self.camera.intrinsics, Point2f::new(xd, yd))
        })
    }

    /// [`undistort_pixel`], `None` when the pixel has no answer.
    ///
    /// Newton's method from the axis. A step is halved until it stays before
    /// the fold and brings the image of the point closer to the pixel, which
    /// a short enough step always does.
    fn undistort(&self, pixel: Point2f) -> Option<Point2f> {
        const MAX_STEPS: usize = 100;
        const SHORTEST: f64 = 1e-9;

        let intr = &self.camera.intrinsics;
        let v = (pixel.y as f64 - intr.cy as f64) / intr.fy as f64;
        let u = (pixel.x as f64 - intr.cx as f64 - intr.skew as f64 * v) / intr.fx as f64;
        let size = u.hypot(v);
        let focal = intr.fx.is_finite() && intr.fy.is_finite();
        if !(size.is_finite() && focal && self.sees(0.0, 0.0)) {
            return None;
        }
        let mut lens = *self;

        let (mut x, mut y) = (0.0, 0.0);
        let (mut at, mut jac) = distort_with_jacobian(&self.camera.distortion, x, y);
        let mut off = size;
        for _ in 0..MAX_STEPS {
            if off <= 1e-12 * size {
                return Some(Point2f::new(x as f32, y as f32));
            }
            let (ex, ey) = (u - at.0, v - at.1);
            let [a, b, c] = jac;
            let det = a * c - b * b;
            let (dx, dy) = ((c * ex - b * ey) / det, (a * ey - b * ex) / det);
            let mut t = 1.0;
            loop {
                let (nx, ny) = (x + t * dx, y + t * dy);
                if !lens.near(nx * nx + ny * ny) {
                    lens = lens.with_fold();
                }
                if lens.sees(nx, ny) {
                    let (nat, njac) = distort_with_jacobian(&self.camera.distortion, nx, ny);
                    let noff = (u - nat.0).hypot(v - nat.1);
                    if noff <= (1.0 - 0.25 * t) * off {
                        (x, y, at, jac, off) = (nx, ny, nat, njac, noff);
                        break;
                    }
                }
                t *= 0.5;
                if t < SHORTEST {
                    return None;
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metric::types::PinholeIntrinsics;

    fn camera_with_distortion() -> CameraModel {
        CameraModel {
            intrinsics: PinholeIntrinsics {
                fx: 800.0,
                fy: 810.0,
                cx: 320.0,
                cy: 240.0,
                skew: 0.0,
            },
            distortion: BrownConrady5 {
                k1: -0.12,
                k2: 0.02,
                k3: 0.0,
                p1: 0.001,
                p2: -0.0005,
            },
        }
    }

    #[test]
    fn undistort_inverts_distort_over_a_grid() {
        let camera = camera_with_distortion();
        let mut max_err = 0.0f32;
        for iy in -5..=5 {
            for ix in -5..=5 {
                let x = ix as f32 * 0.06;
                let y = iy as f32 * 0.06;
                let pixel = distort_pixel(&camera, Point2f::new(x, y));
                let back = undistort_pixel(&camera, pixel);
                let err = ((back.x - x).powi(2) + (back.y - y).powi(2)).sqrt();
                max_err = max_err.max(err);
            }
        }
        assert!(max_err < 1e-6, "round-trip max error {max_err}");
    }

    /// Random lenses: strong and weak, with and without tangential terms.
    fn random_lenses(count: usize) -> impl Iterator<Item = BrownConrady5> {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut uniform = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        (0..count).map(move |i| {
            let q = match i % 4 {
                0 => 0.0,
                _ => 10f64.powf(-4.0 + 3.7 * uniform()),
            };
            let (sn, cs) = (std::f64::consts::TAU * uniform()).sin_cos();
            BrownConrady5 {
                k1: (-1.0 + 1.6 * uniform()) as f32,
                k2: ((-0.6 + 1.2 * uniform()) * uniform().powi(2)) as f32,
                k3: ((-0.2 + 0.4 * uniform()) * uniform().powi(3)) as f32,
                p1: (q * cs) as f32,
                p2: (q * sn) as f32,
            }
        })
    }

    /// The Jacobian is positive definite at radius `r` in every direction. The direction
    /// opposite to `(p2, p1)` is where the tangential terms take most away.
    fn definite(d: &BrownConrady5, r: f64) -> bool {
        let worst = (-d.p1 as f64).atan2(-d.p2 as f64);
        (0..24).all(|i| {
            let (sn, cs) = (worst + i as f64 / 24.0 * std::f64::consts::TAU).sin_cos();
            let (_, [a, b, c]) = distort_with_jacobian(d, r * cs, r * sn);
            a > 0.0 && a * c - b * b > 0.0
        })
    }

    #[test]
    fn the_limit_is_the_first_fold() {
        const REACH: f64 = 6.0;
        let (mut folds, mut far, mut never) = (0, 0, 0);
        for d in random_lenses(20_000) {
            let fold = first_fold2(&d).sqrt();
            let camera = CameraModel {
                distortion: d,
                ..camera_with_distortion()
            };
            if Lens::new(&camera).fold2.is_some() {
                assert_eq!(fold, f64::INFINITY, "{d:?}");
                never += 1;
            }
            for i in 1..60 {
                let r = i as f64 / 60.0 * fold.min(REACH);
                assert!(definite(&d, r), "{d:?}: folds at {r}, limit {fold}");
            }
            if fold.is_finite() {
                assert!(definite(&d, fold * (1.0 - 1e-9)), "{d:?} before {fold}");
                assert!(!definite(&d, fold * (1.0 + 1e-9)), "{d:?} past {fold}");
                folds += 1;
                far += (fold > 1.5) as usize;
            }
        }
        assert!(folds > 10_000 && far > 1_000, "{folds} fold, {far} far out");
        assert!(never > 1_000, "{never} are known not to fold");
    }

    /// The shortcut for one point decides nothing: the results are those of the fold itself.
    #[test]
    fn one_point_and_many_give_the_same_bits() {
        let bits = |p: Option<Point2f>| p.map(|p| (p.x.to_bits(), p.y.to_bits()));
        for (i, distortion) in random_lenses(5_000).enumerate() {
            let camera = CameraModel {
                distortion,
                ..camera_with_distortion()
            };
            let (one, many) = (Lens::new(&camera), Lens::for_many(&camera));
            let fold = first_fold2(&distortion).sqrt().min(4.0);
            for k in 0..60 {
                let r = k as f64 / 50.0 * fold;
                let (sn, cs) = (i as f64 + 2.4 * k as f64).sin_cos();
                assert_eq!(one.sees(r * cs, r * sn), many.sees(r * cs, r * sn));
                let n = Point2f::new((r * cs) as f32, (r * sn) as f32);
                let pixel = one.distort(n);
                assert_eq!(bits(pixel), bits(many.distort(n)), "{distortion:?} at {n}");
                let pixel = pixel.unwrap_or(Point2f::new(20.0 * k as f32, 100.0));
                let (a, b) = (one.undistort(pixel), many.undistort(pixel));
                assert_eq!(bits(a), bits(b), "{distortion:?} at pixel {pixel}");
            }
        }
    }

    #[test]
    fn zero_distortion_is_the_identity_map() {
        let camera = CameraModel {
            intrinsics: PinholeIntrinsics {
                fx: 500.0,
                fy: 500.0,
                cx: 100.0,
                cy: 100.0,
                skew: 0.0,
            },
            distortion: BrownConrady5::default(),
        };
        let n = Point2f::new(0.05, -0.03);
        let pixel = distort_pixel(&camera, n);
        assert_eq!(pixel, normalized_to_pixel(&camera.intrinsics, n));
        let back = undistort_pixel(&camera, pixel);
        assert!((back.x - n.x).abs() < 1e-6);
        assert!((back.y - n.y).abs() < 1e-6);
    }

    #[test]
    fn pixel_to_normalized_linear_inverts_normalized_to_pixel_with_skew() {
        let intrinsics = PinholeIntrinsics {
            fx: 700.0,
            fy: 690.0,
            cx: 400.0,
            cy: 300.0,
            skew: 5.0,
        };
        let n = Point2f::new(0.2, -0.15);
        let pixel = normalized_to_pixel(&intrinsics, n);
        let back = pixel_to_normalized_linear(&intrinsics, pixel);
        assert!((back.x - n.x).abs() < 1e-6);
        assert!((back.y - n.y).abs() < 1e-6);
    }
}
