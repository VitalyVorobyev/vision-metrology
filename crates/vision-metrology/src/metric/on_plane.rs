//! A fit in millimetres from the edge points that a fit in pixels used.

use vm_primitives::{Circle2f, Error, Line2f, Point2f, Vec2f};

use super::ImageToPlane;
use crate::fit::{Fit, FitConfig, FitStatus, RobustLoss, fit_circle, fit_line};

/// Fit a circle on the plane, in millimetres, to the points that a circle fit in the image used.
///
/// `points` are those that `fit` was made from, in pixels, such as the hits of a
/// [`MetrologyResult`](crate::measure::MetrologyResult). Each one that `fit` used is mapped with
/// `image_to_plane`, and the circle is fitted to the results. Mapping the fitted circle instead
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
/// and that of an arc can be the other way round. An error of the calibration, of the scale or of
/// the plane is common to all points and is not in it.
///
/// [`Fit::inliers`] are indices into `points`. A point whose ray misses the plane is left out.
/// [`Fit::status`] is that of the fit on the plane. Where that one converged, a
/// [`FitStatus::LowCoverage`] of `fit` is kept, and with [`ImageToPlane::scale`] any status of `fit`.
/// With [`ImageToPlane::calibrated`], `fit` may be `NotConverged` and the result `Converged`: under a tilt
/// only the points on the plane lie on the shape.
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
/// let to_mm = ImageToPlane::calibrated(&camera, &pose, &Plane3::xy());
/// let hole = fit_circle_on_plane(&to_mm, &rim, &in_pixels, &cfg)?;
/// assert!((hole.model.radius - 25.0).abs() < 1e-3);
/// # Ok::<(), vision_metrology::Error>(())
/// ```
pub fn fit_circle_on_plane(
    image_to_plane: &ImageToPlane,
    points: &[Point2f],
    fit: &Fit<Circle2f>,
    cfg: &FitConfig,
) -> Result<Fit<Circle2f>, Error> {
    let across = |p: Point2f| (p - fit.model.center).normalize();
    refit(image_to_plane, points, fit, across, cfg, fit_circle)
}

/// Fit a line on the plane, in millimetres, to the points that a line fit in the image used.
///
/// The arguments, the errors and the covariance are as for [`fit_circle_on_plane`].
/// The edge must be straight on the plane: a lens bends it in the image, by more than a tight
/// robust radius of `fit` allows if the distortion is strong.
pub fn fit_line_on_plane(
    image_to_plane: &ImageToPlane,
    points: &[Point2f],
    fit: &Fit<Line2f>,
    cfg: &FitConfig,
) -> Result<Fit<Line2f>, Error> {
    let normal = Vec2f::new(-fit.model.dir.y, fit.model.dir.x);
    refit(image_to_plane, points, fit, |_| normal, cfg, fit_line)
}

/// `across` is the unit normal of the edge in the image at a point.
fn refit<M>(
    image_to_plane: &ImageToPlane,
    points: &[Point2f],
    pixel: &Fit<M>,
    across: impl Fn(Point2f) -> Vec2f,
    cfg: &FitConfig,
    fit: impl Fn(&[Point2f], &FitConfig) -> Result<Fit<M>, Error>,
) -> Result<Fit<M>, Error> {
    cfg.validate()?;
    let (mut indices, mut mapped) = (Vec::new(), Vec::new());
    let mut sum = 0.0;
    for &i in &pixel.inliers {
        let p = *points.get(i as usize).ok_or(Error::SizeMismatch {
            expected: i as usize + 1,
            actual: points.len(),
        })?;
        if let Some((at, length)) = image_to_plane.map_with_length(p, across(p)) {
            indices.push(i);
            mapped.push(at);
            sum += f64::from(length);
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
    // A plane does not uncover what the calipers did not see, and a scale leaves the problem as
    // it was.
    if pixel.status == FitStatus::LowCoverage || image_to_plane.is_scale() {
        fit.status = fit.status.and(pixel.status);
    }
    Ok(fit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit::RansacConfig;
    use crate::metric::{CameraModel, PinholeIntrinsics, Plane3, Pose3, plane_to_pixel};
    use vm_primitives::Vec3f;

    /// A camera looking straight at the plane, so millimetres are pixels times a constant.
    fn head_on(mm_per_px: f32) -> ImageToPlane {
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
        let pose = Pose3::translation(0.0, 0.0, 800.0 * mm_per_px);
        ImageToPlane::calibrated(&camera, &pose, &Plane3::xy())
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
        fit_circle_on_plane(&head_on(mm_per_px), points, fit, cfg)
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

    /// With a scale, the fit in millimetres is the fit in pixels in another unit: every number,
    /// far from the origin, whatever the scale. Lengths are compared in pixels.
    #[test]
    fn with_a_scale_a_fit_is_the_pixel_fit_in_another_unit() {
        let off = |i: usize| match i {
            7 | 20 => 9.0,
            _ => 0.3 * (i as f32 * 2.4).sin(),
        };
        let ring: Vec<Point2f> = (0..36)
            .map(|i| {
                let (s, c) = (i as f32 * 10f32.to_radians()).sin_cos();
                Point2f::new(1900.0, 1400.0) + Vec2f::new(c, s) * (300.0 + off(i))
            })
            .collect();
        let edge: Vec<Point2f> = (0..36)
            .map(|i| Point2f::new(1000.0 + 25.0 * i as f32, 400.0 + 10.0 * i as f32 + off(i)))
            .collect();
        for mm_per_px in [1e-4f32, 5.0] {
            let to_mm = ImageToPlane::scale(mm_per_px).expect("a scale");
            let s = f64::from(mm_per_px);
            for loss in [
                RobustLoss::None,
                RobustLoss::Huber { k: 0.5 },
                RobustLoss::Tukey { c: 1.5 },
            ] {
                let what = format!("{loss:?} at {mm_per_px} mm/px");
                let same = |name: &str, mm: f64, px: f64, limit: f64| {
                    let off = (mm - px).abs();
                    assert!(off <= limit, "{what}: {name} {mm} != {px}");
                };
                let cfg = FitConfig {
                    loss,
                    ..FitConfig::default()
                };

                let px = fit_circle(&ring, &cfg).expect("a circle");
                let mm = fit_circle_on_plane(&to_mm, &ring, &px, &cfg).expect("a circle");
                assert_eq!((mm.status, &mm.inliers), (px.status, &px.inliers), "{what}");
                for (name, mm, px) in [
                    ("cx", mm.model.center.x, px.model.center.x),
                    ("cy", mm.model.center.y, px.model.center.y),
                    ("r", mm.model.radius, px.model.radius),
                    ("rms", mm.rms, px.rms),
                    ("max_dev", mm.max_dev, px.max_dev),
                ] {
                    same(name, f64::from(mm) / s, f64::from(px), 3e-4);
                }
                let (cov, want) = (mm.covariance().unwrap(), px.covariance().unwrap());
                let off = (cov / (s * s) - want).norm() / want.norm();
                same("circle covariance", off, 0.0, 1e-4);

                let px = fit_line(&edge, &cfg).expect("a line");
                let mm = fit_line_on_plane(&to_mm, &edge, &px, &cfg).expect("a line");
                assert_eq!((mm.status, &mm.inliers), (px.status, &px.inliers), "{what}");
                for (name, mm, px) in [
                    ("x", mm.model.p.x, px.model.p.x),
                    ("y", mm.model.p.y, px.model.p.y),
                    ("rms", mm.rms, px.rms),
                    ("max_dev", mm.max_dev, px.max_dev),
                ] {
                    same(name, f64::from(mm) / s, f64::from(px), 3e-4);
                }
                same("extent", mm.extent().0 / s, px.extent().0, 3e-4);
                same("angle", mm.model.dir.perp(&px.model.dir).into(), 0.0, 1e-6);
                let (cov, want) = (mm.covariance().unwrap(), px.covariance().unwrap());
                same("angle variance", cov[(0, 0)] / want[(0, 0)], 1.0, 1e-4);
                same(
                    "offset variance",
                    cov[(1, 1)] / want[(1, 1)] / (s * s),
                    1.0,
                    1e-3,
                );
            }
        }
    }

    /// A hole of 84.5 px at 0.5 mm per px, whole and with two thirds of its rim covered: too few
    /// calipers for a pass in pixels are too few in millimetres.
    #[cfg(all(feature = "measure", feature = "relate"))]
    #[test]
    fn a_covered_hole_does_not_pass_in_millimetres() {
        use crate::measure::{MetrologyFit, MetrologyModel, MetrologyObject, MetrologyShape};
        use crate::relate::{Tolerance, Verdict, diameter};
        use vm_primitives::{Image, Similarity2f};

        let center = Point2f::new(80.3, 79.6);
        let mut model = MetrologyModel::new();
        let shape = MetrologyShape::Circle {
            center: Point2f::new(80.0, 80.0),
            radius: 42.0,
            arc: None,
        };
        model.add(MetrologyObject::new(shape)).expect("an object");
        let limits = Tolerance {
            lower: Some(41.0),
            upper: Some(43.0),
        };
        let maps = [ImageToPlane::scale(0.5).expect("a scale"), head_on(0.5)];
        for (covered, want) in [(0.0f32, Verdict::Pass), (230.0, Verdict::Uncertain)] {
            let image = Image::from_fn(160, 160, |x, y| {
                let d = Point2f::new(x as f32, y as f32) - center;
                let turn = d.y.atan2(d.x).to_degrees().rem_euclid(360.0);
                let hole = 20.0 + 180.0 * (42.75 - d.norm()).clamp(0.0, 1.0);
                (if turn < covered { 110.0 } else { hole }).round() as u8
            });
            let result = model.apply(&image, &Similarity2f::identity()).remove(0);
            let result = result.expect("a hole");
            let MetrologyFit::Circle(pixel) = &result.fit else {
                panic!("a circle")
            };
            let rim: Vec<Point2f> = result.hits.iter().map(|hit| hit.p).collect();
            for to_mm in &maps {
                let cfg = FitConfig::default();
                let hole = fit_circle_on_plane(to_mm, &rim, pixel, &cfg).expect("a hole");
                assert_eq!(hole.status, pixel.status, "{covered}°, {to_mm:?}");
                let verdict = limits.check(diameter(&hole), 2.0);
                assert_eq!(verdict, Ok(want), "{covered}°, {to_mm:?}");
            }
        }
    }

    /// A scale leaves the problem as it was, so a pixel fit that did not converge stays one, also
    /// where the rounding of the millimetres lets the second fit converge.
    #[test]
    fn a_scale_does_not_make_a_fit_converge() {
        let points = [
            (243.32, 120.0),
            (245.55, 126.86),
            (243.68, 140.48),
            (239.07, 146.2),
            (227.58, 148.57),
            (225.0, 153.84),
            (222.04, 158.9),
            (218.7, 163.7),
            (214.96, 168.2),
            (210.9, 172.41),
            (206.54, 176.29),
            (201.88, 179.82),
            (192.5, 175.38),
        ]
        .map(|(x, y)| Point2f::new(x, y));
        let cfg = FitConfig {
            loss: RobustLoss::Tukey { c: 0.5 },
            ..FitConfig::default()
        };
        let pixel = fit_circle(&points, &cfg).expect("a circle");
        assert_eq!(pixel.status, FitStatus::NotConverged);
        let to_mm = ImageToPlane::scale(0.02).expect("a scale");
        let mm = fit_circle_on_plane(&to_mm, &points, &pixel, &cfg).expect("a circle");
        assert_eq!(mm.status, FitStatus::NotConverged);
    }

    /// Under a tilt the robust fit of the ellipse in the image only chooses points. They lie on
    /// the circle on the plane, whatever that fit ended with.
    #[test]
    fn a_calibrated_fit_converges_where_the_pixel_fit_does_not() {
        let camera = CameraModel {
            intrinsics: PinholeIntrinsics {
                fx: 800.0,
                fy: 800.0,
                cx: 320.0,
                cy: 240.0,
                skew: 0.0,
            },
            ..Default::default()
        };
        let tilt = Vec3f::new(30f32.to_radians(), 0.0, 0.0);
        let pose = Pose3::new(Vec3f::new(0.0, 0.0, 400.0), tilt);
        let points: Vec<Point2f> = (0..36)
            .map(|i| {
                let (s, c) = (i as f32 * 10f32.to_radians()).sin_cos();
                plane_to_pixel(&camera, &pose, Point2f::new(25.0 * c, 25.0 * s)).expect("in view")
            })
            .collect();
        let cfg = FitConfig {
            loss: RobustLoss::Tukey { c: 2.0 },
            ..FitConfig::default()
        };
        let pixel = fit_circle(&points, &cfg).expect("a circle");
        assert_eq!(pixel.status, FitStatus::NotConverged);
        let to_mm = ImageToPlane::calibrated(&camera, &pose, &Plane3::xy());
        let mm = fit_circle_on_plane(&to_mm, &points, &pixel, &cfg).expect("a circle");
        assert_eq!(mm.status, FitStatus::Converged);
        assert!((mm.model.radius - 25.0).abs() < 1e-3);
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
