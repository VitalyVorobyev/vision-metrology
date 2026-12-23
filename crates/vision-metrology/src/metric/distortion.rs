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
//! Both stop at the first fold of the model, which [`Lens`] finds.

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
/// there, so a direction past the first fold has no pixel. The limit follows
/// from the coefficients alone, tangential ones included, and a lens without
/// a fold has none.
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

/// A camera with the limit of its lens model: the one test of what is visible.
///
/// The distortion is the gradient of a function whose Hessian is its Jacobian
/// `J`. On a disc about the axis where `J` is positive definite that function
/// is strictly convex, so no two directions in the disc share a pixel.
///
/// With `s = r²` and `q = |(p1, p2)|`, the radial part has the eigenvalues
/// `g(s) = 1 + 3 k1 s + 5 k2 s² + 7 k3 s³` along the radius and `a(s)`, the
/// mean of `g` over `[0, r]`, across it. The tangential part takes away at most
/// `6 q r` and `2 q r` from them, and couples the two. The disc is where
///
/// ```text
/// m(s) = g(s) − 3 q (1 + s)
/// ```
///
/// has been positive all the way from the axis. It gives `g > 6 q r` and
/// `a > q (3 + s)`, which make `det J` positive in every direction. Without
/// tangential terms the disc ends exactly at the first fold; with them, just
/// before it.
#[derive(Debug, Clone, Copy)]
pub(super) struct Lens {
    camera: CameraModel,
    /// Coefficients of `m(s)`, constant term first.
    margin: [f64; 4],
    /// Below this `s`, the sign of `m` tells which side of the first fold a
    /// point is on. Nothing past it is visible, whatever `m` says there.
    end: f64,
}

impl Lens {
    #[inline]
    pub(super) fn new(camera: &CameraModel) -> Self {
        let d = &camera.distortion;
        let q3 = 3.0 * (d.p1 as f64).hypot(d.p2 as f64);
        let margin = [
            1.0 - q3,
            3.0 * d.k1 as f64 - q3,
            5.0 * d.k2 as f64,
            7.0 * d.k3 as f64,
        ];
        // The local minimum of the cubic, when it has one at `s > 0`. If `m`
        // is negative there, it recovers beyond, but the fold came first.
        let [_, c1, c2, c3] = margin;
        let root = (c2 * c2 - 3.0 * c1 * c3).sqrt();
        let dip = if c2 >= 0.0 {
            -c1 / (c2 + root)
        } else {
            (root - c2) / (3.0 * c3)
        };
        let mut lens = Self {
            camera: *camera,
            margin,
            end: f64::INFINITY,
        };
        if dip > 0.0 && lens.margin_at(dip) <= 0.0 {
            lens.end = dip;
        }
        lens
    }

    #[inline]
    fn margin_at(&self, s: f64) -> f64 {
        let [c0, c1, c2, c3] = self.margin;
        c0 + s * (c1 + s * (c2 + s * c3))
    }

    /// Whether the direction `(x, y)` lies before the first fold. False for a
    /// NaN anywhere.
    #[inline]
    fn sees(&self, x: f64, y: f64) -> bool {
        let s = x * x + y * y;
        s < self.end && self.margin_at(s) > 0.0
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
        if !size.is_finite() {
            return None;
        }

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
                if self.sees(nx, ny) {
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

    /// The claim in [`Lens`]'s docs: the Jacobian is positive definite in every
    /// direction inside the limit, and the limit is close to the first place
    /// where it is not.
    #[test]
    fn the_limit_is_just_inside_the_first_fold() {
        // The nearest `r` up to 3 with a direction where `J` is not definite.
        let first_fold = |d: &BrownConrady5| {
            (1..=6000).map(|i| i as f64 * 5e-4).find(|r| {
                (0..180).any(|a| {
                    let (sn, cs) = (a as f64 * 2.0).to_radians().sin_cos();
                    let (_, [a, b, c]) = distort_with_jacobian(d, r * cs, r * sn);
                    !(a > 0.0 && a * c - b * b > 0.0)
                })
            })
        };
        let mut folds = 0;
        for k1 in [-1.0f32, -0.35, -0.1, 0.0, 0.3] {
            for k2 in [-0.5f32, 0.0, 0.12, 0.6] {
                for k3 in [-0.2f32, 0.0, 0.05] {
                    for (p1, p2) in [
                        (0.0f32, 0.0f32),
                        (0.001, -0.0005),
                        (0.0, 0.01),
                        (0.03, 0.04),
                    ] {
                        let distortion = BrownConrady5 { k1, k2, k3, p1, p2 };
                        let lens = Lens::new(&CameraModel {
                            distortion,
                            ..Default::default()
                        });
                        let limit = (1..=6000)
                            .map(|i| i as f64 * 5e-4)
                            .find(|&r| !lens.sees(r, 0.0));
                        let q = (p1 as f64).hypot(p2 as f64);
                        let (limit, fold) = (limit.unwrap_or(3.0), first_fold(&distortion));
                        folds += fold.is_some() as usize;
                        let fold = fold.unwrap_or(3.0);
                        assert!(limit <= fold + 1e-9, "{distortion:?}: {limit} past {fold}");
                        // A pure decentring term folds far out, where the bound is coarse.
                        if fold < 1.5 && q <= 0.01 {
                            assert!(limit > 0.97 * fold, "{distortion:?}: {limit} vs {fold}");
                        }
                        if q == 0.0 {
                            assert!((limit - fold).abs() < 1.1e-3, "{distortion:?}");
                        }
                    }
                }
            }
        }
        assert!(folds > 100, "{folds} lenses fold");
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
