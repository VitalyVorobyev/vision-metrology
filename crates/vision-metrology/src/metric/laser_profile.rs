//! Laser stripes as calibrated 3-D profiles: every sample of a
//! [`LaserLine`] cast through the camera and intersected with the light sheet.

use vm_primitives::{Error, Point2f, Point3f, Vec3f};

use crate::laser::{LaserLine, LaserSample, ScanAxis};

use super::distortion::undistort_pixel;
use super::project::ray_plane_intersect;
use super::types::{CameraModel, LaserPlane, Pose3};

/// Settings for [`laser_line_to_profile`].
#[derive(Debug, Clone, PartialEq)]
pub struct LaserProfileConfig {
    /// Smallest accepted angle between a viewing ray and the light sheet, in degrees, in
    /// `[0, 90)`. A ray closer to the sheet than this is rejected as
    /// [`LaserProfileReject::GrazingRay`]: its intersection moves by roughly
    /// `1 / sin(angle)` times the stripe-centre error. Default `5.0`.
    pub min_incidence_deg: f32,
}

impl Default for LaserProfileConfig {
    fn default() -> Self {
        Self {
            min_incidence_deg: 5.0,
        }
    }
}

/// One stripe sample lifted onto the light sheet.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LaserProfilePoint {
    /// The 3-D point in millimetres: camera frame, or the reference frame when
    /// [`laser_line_to_profile`] was given a pose.
    pub point: Point3f,
    /// The (distorted) image pixel the sample was lifted from.
    pub pixel: Point2f,
    /// The extractor's detection score for this sample.
    pub score: f32,
    /// The extractor's stripe width for this sample, in pixels.
    pub width: f32,
    /// Conditioning: millimetres of 3-D displacement per pixel of stripe-centre error
    /// along the scan direction (the image axis along which the sample's `center` is
    /// measured). Analytic, through the lens distortion and the ray/sheet geometry at
    /// this pixel; independent of the output frame. Not finite when the distortion model
    /// folds at the pixel.
    pub mm_per_px: f32,
}

/// Why a stripe sample has no 3-D point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum LaserProfileReject {
    /// The extractor found no stripe on this scan line (`valid` is false, or the centre is
    /// not finite).
    InvalidSample,
    /// The viewing ray meets the sheet at less than
    /// [`LaserProfileConfig::min_incidence_deg`], or runs parallel to it.
    GrazingRay,
    /// The ray's line meets the sheet behind the camera.
    BehindCamera,
}

/// One entry of a [`LaserProfile`]: a sample's scan index and its point or rejection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LaserProfileSample {
    /// The row (or column) index of the [`LaserSample`] this entry came from.
    pub scan_i: usize,
    /// The lifted point, or why there is none.
    pub outcome: Result<LaserProfilePoint, LaserProfileReject>,
}

/// A laser stripe in millimetres: one entry per [`LaserLine`] sample, in sample order.
#[derive(Debug, Clone, PartialEq)]
pub struct LaserProfile {
    samples: Vec<LaserProfileSample>,
    points: Vec<Point3f>,
}

impl LaserProfile {
    /// Every sample of the line, in its order, each lifted or rejected.
    #[inline]
    pub fn samples(&self) -> &[LaserProfileSample] {
        &self.samples
    }

    /// The lifted points only, in sample order (rejected samples are skipped).
    #[inline]
    pub fn points(&self) -> &[Point3f] {
        &self.points
    }
}

/// Lift a laser stripe onto its calibrated light sheet.
///
/// For every entry of `line.samples` (not `line.points`, which drops the scan index), the
/// stripe-centre pixel is formed — `(center, scan_i)` for [`ScanAxis::Rows`],
/// `(scan_i, center)` for [`ScanAxis::Cols`] — undistorted and cast as a camera-frame
/// ray as [`pixel_to_ray`](super::pixel_to_ray) casts it, and intersected with `plane` by
/// [`ray_plane_intersect`].
///
/// **Frames.** `plane` is in the camera frame, and so are the points when `reference` is
/// `None`. With `Some(pose)`, `pose` is camera-from-reference (as everywhere in
/// [`metric`](super)): the points are mapped by `pose.inverse()` into the reference frame.
///
/// **Output.** One [`LaserProfileSample`] per input sample, in the same order, carrying
/// the scan index and either a point or a [`LaserProfileReject`]. A rejection is a result,
/// not an error. The extractor reports no covariance, so none is invented here: each
/// point carries the extractor's `score` and `width` and the geometric conditioning figure
/// [`LaserProfilePoint::mm_per_px`].
///
/// # Errors
/// [`Error::InvalidConfig`] when `cfg.min_incidence_deg` is not in `[0, 90)`.
pub fn laser_line_to_profile(
    camera: &CameraModel,
    plane: &LaserPlane,
    line: &LaserLine,
    reference: Option<&Pose3>,
    cfg: &LaserProfileConfig,
) -> Result<LaserProfile, Error> {
    let min_deg = cfg.min_incidence_deg;
    if !(min_deg.is_finite() && (0.0..90.0).contains(&min_deg)) {
        return Err(Error::InvalidConfig("min_incidence_deg must be in [0, 90)"));
    }
    let sin_min = (min_deg as f64).to_radians().sin();
    let ref_from_cam = reference.map(|cam_from_ref| cam_from_ref.inverse());

    let mut samples = Vec::with_capacity(line.samples.len());
    let mut points = Vec::with_capacity(line.samples.len());
    for s in &line.samples {
        let outcome = lift_sample(camera, plane, line.axis, s, sin_min).map(|mut hit| {
            if let Some(t) = &ref_from_cam {
                hit.point = t * hit.point;
            }
            hit
        });
        if let Ok(hit) = &outcome {
            points.push(hit.point);
        }
        samples.push(LaserProfileSample {
            scan_i: s.scan_i,
            outcome,
        });
    }
    Ok(LaserProfile { samples, points })
}

/// Lift one sample in the camera frame.
fn lift_sample(
    camera: &CameraModel,
    plane: &LaserPlane,
    axis: ScanAxis,
    s: &LaserSample,
    sin_min: f64,
) -> Result<LaserProfilePoint, LaserProfileReject> {
    if !s.valid || !s.center.is_finite() {
        return Err(LaserProfileReject::InvalidSample);
    }
    let (pixel, along_x) = match axis {
        ScanAxis::Rows => (Point2f::new(s.center, s.scan_i as f32), true),
        ScanAxis::Cols { .. } => (Point2f::new(s.scan_i as f32, s.center), false),
    };
    // `pixel_to_ray`'s cast, with the undistorted point kept for the derivative.
    let und = undistort_pixel(camera, pixel);
    let ray = Vec3f::new(und.x, und.y, 1.0).normalize();
    // The sine of the ray/sheet angle: `ray` and the normal are both unit.
    let sin_incidence = plane.normal().cast::<f64>().dot(&ray.cast::<f64>()).abs();
    // `1e-9` is `ray_plane_intersect`'s own parallel threshold, so a `None` below can
    // only mean "behind the camera".
    if !(sin_incidence >= sin_min && sin_incidence >= 1e-9) {
        return Err(LaserProfileReject::GrazingRay);
    }
    let point = ray_plane_intersect(Point3f::origin(), ray, &plane.as_plane3())
        .ok_or(LaserProfileReject::BehindCamera)?;
    Ok(LaserProfilePoint {
        point,
        pixel,
        score: s.score,
        width: s.width,
        mm_per_px: mm_per_px(camera, plane, und, along_x),
    })
}

/// `|dP/dc|`: millimetres of 3-D displacement per pixel of stripe-centre motion along the
/// image `x` axis (`along_x`) or `y` axis, at the pixel whose undistorted normalised
/// coordinates are `und`.
///
/// With `(x, y) = und`, the point is
/// `P = t · r`, `r = (x, y, 1)`, `t = −d / (n·r)`, so
/// `dP/dc = −d · (r_c (n·r) − r (n·r_c)) / (n·r)²` with `r_c = (x_c, y_c, 0)`. The
/// derivative `(x_c, y_c)` is a column of the inverse of the pixel-from-normalised
/// Jacobian `K₂ · J_dist`, so the lens distortion is part of the figure.
// Invariant 20: the derivative runs in f64.
fn mm_per_px(camera: &CameraModel, plane: &LaserPlane, und: Point2f, along_x: bool) -> f32 {
    let (x, y) = (und.x as f64, und.y as f64);
    let k = &camera.distortion;
    let (k1, k2, k3, p1, p2) = (
        k.k1 as f64,
        k.k2 as f64,
        k.k3 as f64,
        k.p1 as f64,
        k.p2 as f64,
    );
    let r2 = x * x + y * y;
    let radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
    let dradial = k1 + r2 * (2.0 * k2 + 3.0 * r2 * k3);
    // Jacobian of the distorted normalised point with respect to the undistorted one.
    let cross = 2.0 * x * y * dradial + 2.0 * p1 * x + 2.0 * p2 * y;
    let j11 = radial + 2.0 * x * x * dradial + 2.0 * p1 * y + 6.0 * p2 * x;
    let j22 = radial + 2.0 * y * y * dradial + 6.0 * p1 * y + 2.0 * p2 * x;
    let (j12, j21) = (cross, cross);
    // Pixel from distorted normalised: [[fx, skew], [0, fy]].
    let intr = &camera.intrinsics;
    let (fx, fy, skew) = (intr.fx as f64, intr.fy as f64, intr.skew as f64);
    let a11 = fx * j11 + skew * j21;
    let a12 = fx * j12 + skew * j22;
    let a21 = fy * j21;
    let a22 = fy * j22;
    let det = a11 * a22 - a12 * a21;
    let (xc, yc) = if along_x {
        (a22 / det, -a21 / det)
    } else {
        (-a12 / det, a11 / det)
    };
    let n = plane.normal().cast::<f64>();
    let d = plane.offset() as f64;
    let r = nalgebra::Vector3::new(x, y, 1.0);
    let rc = nalgebra::Vector3::new(xc, yc, 0.0);
    let s = n.dot(&r);
    let dp = (rc * s - r * n.dot(&rc)) * (-d / (s * s));
    dp.norm() as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metric::project::pixel_to_ray;
    use crate::metric::types::{BrownConrady5, PinholeIntrinsics};

    fn camera() -> CameraModel {
        CameraModel {
            intrinsics: PinholeIntrinsics {
                fx: 1000.0,
                fy: 990.0,
                cx: 320.0,
                cy: 240.0,
                skew: 0.0,
            },
            distortion: BrownConrady5 {
                k1: -0.2,
                k2: 0.05,
                k3: 0.0,
                p1: 0.001,
                p2: -0.0008,
            },
        }
    }

    /// The analytic derivative against a central difference in f64, at a few pixels
    /// and both axes.
    #[test]
    fn mm_per_px_matches_a_central_difference() {
        let cam = camera();
        let plane = LaserPlane::new(Vec3f::new(2.0, 0.3, 1.0), -600.0).unwrap();
        let lift = |p: Point2f| -> nalgebra::Vector3<f64> {
            let r = pixel_to_ray(&cam, p).cast::<f64>();
            let n = plane.normal().cast::<f64>();
            r * (-(plane.offset() as f64) / n.dot(&r))
        };
        for &(u, v) in &[(100.0f32, 80.0f32), (320.0, 240.0), (560.0, 420.0)] {
            for along_x in [true, false] {
                let h = 0.5f32;
                let (a, b) = if along_x {
                    (Point2f::new(u - h, v), Point2f::new(u + h, v))
                } else {
                    (Point2f::new(u, v - h), Point2f::new(u, v + h))
                };
                let fd = ((lift(b) - lift(a)).norm() / (2.0 * h as f64)) as f32;
                let und = undistort_pixel(&cam, Point2f::new(u, v));
                let an = mm_per_px(&cam, &plane, und, along_x);
                assert!(
                    (an / fd - 1.0).abs() < 2e-3,
                    "analytic {an} vs finite difference {fd} at ({u}, {v}) along_x={along_x}"
                );
            }
        }
    }
}
