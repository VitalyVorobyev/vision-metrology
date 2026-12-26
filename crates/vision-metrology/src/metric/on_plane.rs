//! A fit in millimetres from the edge points that a fit in pixels used.

use vm_primitives::{Circle2f, Error, Line2f, Point2f, Vec2f};

use super::project::pixel_to_plane;
use super::types::{CameraModel, Plane3, Pose3};
use crate::fit::{Fit, FitConfig, RobustLoss, fit_circle, fit_line};

/// Fit a circle on `plane`, in millimetres, to the points that a circle fit in the image used.
///
/// `points` are those that `fit` was made from, in pixels, such as the hits of a
/// [`MetrologyResult`](crate::measure::MetrologyResult). Each one that `fit` used is mapped with
/// [`pixel_to_plane`], and the circle is fitted to the results. Mapping the fitted circle instead
/// would be wrong: a circle seen at an angle is an ellipse in the image.
///
/// **`cfg` is in pixels**, as for `fit`. Its robust radius and `tol` are converted with the mean
/// length on the plane of one pixel across the edge. `cfg.ransac` is not used, because `fit` has
/// chosen the points.
///
/// **A robust fit in the image drops good points where the view is tilted**, because they lie on
/// an ellipse. Then make `fit` without a loss, and give the loss here.
///
/// # What the covariance holds
/// [`Fit::covariance`] is that of the fit on the plane, in millimetres. The noise of a point is
/// taken from the residuals there, as one value for all points, so nothing is carried over from
/// the pixels. Equal noise in pixels is unequal in millimetres under a tilted camera: the stated
/// deviation of the centre of a full circle is then too small along the tilt and too large across it,
/// and that of an arc can be the other way round. An error of the calibration or of the plane is
/// common to all points and is not in it.
///
/// [`Fit::inliers`] are indices into `points`. A point whose ray misses the plane is left out.
///
/// # Errors
/// - [`Error::InvalidConfig`] as from [`fit_circle`].
/// - [`Error::SizeMismatch`] when `fit` used a point that `points` does not have.
/// - [`Error::Degenerate`] when no point reaches the plane, or a pixel spans no length there
///   because the plane passes through the camera centre; and as from [`fit_circle`].
/// - [`Error::InsufficientData`] when too few points reach it.
///
/// # Example
/// ```
/// use vision_metrology::fit::{FitConfig, fit_circle};
/// use vision_metrology::metric::*;
/// use vision_metrology::{Point2f, Vec3f};
///
/// let camera = CameraModel {
///     intrinsics: PinholeIntrinsics { fx: 800.0, fy: 800.0, cx: 320.0, cy: 240.0, skew: 0.0 },
///     ..Default::default()
/// };
/// // The plane is 400 mm away and tilted by 30°.
/// let pose = Pose3::new(Vec3f::new(0.0, 0.0, 400.0), Vec3f::new(0.52, 0.0, 0.0));
/// let rim: Vec<Point2f> = (0..24)
///     .map(|i| {
///         let (sin, cos) = (i as f32 * 15f32.to_radians()).sin_cos();
///         let mm = Point2f::new(10.0 + 25.0 * cos, 5.0 + 25.0 * sin);
///         plane_to_pixel(&camera, &pose, mm).expect("in view")
///     })
///     .collect();
///
/// let cfg = FitConfig::default();
/// let in_pixels = fit_circle(&rim, &cfg)?;
/// let hole = fit_circle_on_plane(&camera, &pose, &Plane3::xy(), &rim, &in_pixels, &cfg)?;
/// assert!((hole.model.radius - 25.0).abs() < 1e-3);
/// # Ok::<(), vision_metrology::Error>(())
/// ```
pub fn fit_circle_on_plane(
    camera: &CameraModel,
    pose: &Pose3,
    plane: &Plane3,
    points: &[Point2f],
    fit: &Fit<Circle2f>,
    cfg: &FitConfig,
) -> Result<Fit<Circle2f>, Error> {
    let to_mm = |p| pixel_to_plane(camera, pose, plane, p);
    let across = |p: Point2f| (p - fit.model.center).normalize();
    refit(to_mm, points, &fit.inliers, across, cfg, fit_circle)
}

/// Fit a line on `plane`, in millimetres, to the points that a line fit in the image used.
///
/// The arguments, the errors and the covariance are as for [`fit_circle_on_plane`].
/// The edge must be straight on the plane: a lens bends it in the image, by more than a tight
/// robust radius of `fit` allows if the distortion is strong.
pub fn fit_line_on_plane(
    camera: &CameraModel,
    pose: &Pose3,
    plane: &Plane3,
    points: &[Point2f],
    fit: &Fit<Line2f>,
    cfg: &FitConfig,
) -> Result<Fit<Line2f>, Error> {
    let to_mm = |p| pixel_to_plane(camera, pose, plane, p);
    let normal = Vec2f::new(-fit.model.dir.y, fit.model.dir.x);
    refit(to_mm, points, &fit.inliers, |_| normal, cfg, fit_line)
}

/// `across` is the unit normal of the edge in the image at a point.
fn refit<M>(
    to_mm: impl Fn(Point2f) -> Option<Point2f>,
    points: &[Point2f],
    used: &[u32],
    across: impl Fn(Point2f) -> Vec2f,
    cfg: &FitConfig,
    fit: impl Fn(&[Point2f], &FitConfig) -> Result<Fit<M>, Error>,
) -> Result<Fit<M>, Error> {
    cfg.validate()?;
    let (mut indices, mut mapped) = (Vec::new(), Vec::new());
    let mut sum = 0.0;
    for &i in used {
        let p = *points.get(i as usize).ok_or(Error::SizeMismatch {
            expected: i as usize + 1,
            actual: points.len(),
        })?;
        if let (Some(a), Some(b)) = (to_mm(p), to_mm(p + across(p))) {
            indices.push(i);
            mapped.push(a);
            sum += f64::from((b - a).norm());
        }
    }
    let mm_per_px = (sum / mapped.len() as f64) as f32;
    // Also false for the NaN of no point at all.
    if !(mm_per_px > 0.0 && mm_per_px.is_finite()) {
        return Err(Error::Degenerate("the points do not reach the plane"));
    }
    let loss = match cfg.loss {
        RobustLoss::None => RobustLoss::None,
        RobustLoss::Huber { k } => RobustLoss::Huber { k: k * mm_per_px },
        RobustLoss::Tukey { c } => RobustLoss::Tukey { c: c * mm_per_px },
    };
    let cfg = FitConfig {
        loss,
        ransac: None,
        tol: cfg.tol * mm_per_px,
        ..*cfg
    };
    let mut fit = fit(&mapped, &cfg)?;
    for i in &mut fit.inliers {
        *i = indices[*i as usize];
    }
    Ok(fit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit::RansacConfig;
    use crate::metric::PinholeIntrinsics;

    /// A camera looking straight at the plane, so millimetres are pixels times a constant.
    fn head_on(mm_per_px: f32) -> (CameraModel, Pose3) {
        let camera = CameraModel {
            intrinsics: PinholeIntrinsics {
                fx: 800.0,
                fy: 800.0,
                cx: 200.0,
                cy: 160.0,
                skew: 0.0,
            },
            ..Default::default()
        };
        (camera, Pose3::translation(0.0, 0.0, 800.0 * mm_per_px))
    }

    /// `n` points on a circle of 40 px at (230, 180), point `i` out by `out(i)`.
    fn rim(n: usize, out: impl Fn(usize) -> f32) -> Vec<Point2f> {
        let at = |i: usize| {
            let (s, c) = (i as f32 / n as f32 * std::f32::consts::TAU).sin_cos();
            Point2f::new(230.0, 180.0) + Vec2f::new(c, s) * (40.0 + out(i))
        };
        (0..n).map(at).collect()
    }

    fn on_plane(
        mm_per_px: f32,
        points: &[Point2f],
        fit: &Fit<Circle2f>,
        cfg: &FitConfig,
    ) -> Result<Fit<Circle2f>, Error> {
        let (camera, pose) = head_on(mm_per_px);
        fit_circle_on_plane(&camera, &pose, &Plane3::xy(), points, fit, cfg)
    }

    /// Head on, the fit on the plane is the pixel fit times the scale, so the robust loss
    /// must down-weight the same points and the refinement stop at the same place, whatever
    /// the millimetres per pixel. Errors are compared in pixels.
    #[test]
    fn the_lengths_of_the_settings_are_converted_to_the_plane() {
        let points = rim(36, |i| {
            (if i % 5 == 0 { 3.0 } else { 0.0 }) - if i % 7 == 3 { 1.5 } else { 0.0 }
        });
        for mm_per_px in [5.0, 0.0002] {
            for loss in [
                RobustLoss::None,
                RobustLoss::Huber { k: 2.0 },
                RobustLoss::Tukey { c: 4.0 },
            ] {
                let cfg = FitConfig {
                    loss,
                    ..FitConfig::default()
                };
                let pixel = fit_circle(&points, &cfg).expect("fits");
                let mm = on_plane(mm_per_px, &points, &pixel, &cfg).expect("fits");
                let (c, p) = (mm.model.center, pixel.model.center);
                for (name, on_plane, in_image) in [
                    ("cx", c.x, p.x - 200.0),
                    ("cy", c.y, p.y - 160.0),
                    ("r", mm.model.radius, pixel.model.radius),
                    ("rms", mm.rms, pixel.rms),
                ] {
                    let got = on_plane / mm_per_px;
                    assert!(
                        (got - in_image).abs() < 0.002,
                        "{loss:?} at {mm_per_px} mm/px: {name} {got} != {in_image} px"
                    );
                }
            }
        }
    }

    /// The outlier that the pixel fit rejected is not seen again, with or without a loss, and
    /// the points keep their numbers.
    #[test]
    fn only_the_points_that_the_pixel_fit_used_are_fitted() {
        let points = rim(12, |i| if i == 4 { 25.0 } else { 0.0 });
        let tukey = FitConfig {
            loss: RobustLoss::Tukey { c: 2.0 },
            ..FitConfig::default()
        };
        let pixel = fit_circle(&points, &tukey).expect("fits");
        let used: Vec<u32> = (0..12).filter(|&i| i != 4).collect();
        assert_eq!(pixel.inliers, used, "the outlier is rejected");
        // A consensus of 100 points would be an error if it were looked for.
        let ransac = Some(RansacConfig {
            min_inliers: 100,
            ..RansacConfig::default()
        });
        for cfg in [
            tukey,
            FitConfig {
                ransac,
                ..FitConfig::default()
            },
        ] {
            let mm = on_plane(0.5, &points, &pixel, &cfg).expect("fits");
            assert!((mm.model.radius - 20.0).abs() < 1e-3 && mm.rms < 1e-3);
            assert_eq!(mm.inliers, used);
        }
    }

    #[test]
    fn what_cannot_be_fitted_is_an_error() {
        let points = rim(12, |_| 0.0);
        let cfg = FitConfig::default();
        let pixel = fit_circle(&points, &cfg).expect("fits");
        let bad = FitConfig {
            tol: f32::NAN,
            ..cfg
        };
        let refused = on_plane(0.5, &points, &pixel, &bad);
        assert!(matches!(refused, Err(Error::InvalidConfig(_))));
        let other = on_plane(0.5, &points[..6], &pixel, &cfg);
        assert!(matches!(other, Err(Error::SizeMismatch { .. })));
        // Behind the camera, and through its centre.
        for mm_per_px in [-0.5, 0.0] {
            let missed = on_plane(mm_per_px, &points, &pixel, &cfg);
            assert!(matches!(missed, Err(Error::Degenerate(_))), "{missed:?}");
        }
    }
}
