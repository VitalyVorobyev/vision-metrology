//! `fit_circle_on_plane` and `fit_line_on_plane` against a true circle and a true line on a
//! plane, seen by a camera with a lens at several tilts.
//!
//! The points carry equal noise in pixels, across the edge in the image. A ratio is the stated
//! standard deviation over the observed one, as in `uncertainty`.
use vision_metrology::fit::{FitConfig, RobustLoss, fit_circle, fit_line};
use vision_metrology::metric::{
    BrownConrady5, CameraModel, ImageToPlane, PinholeIntrinsics, Plane3, Pose3,
    fit_circle_on_plane, fit_line_on_plane, plane_to_pixel,
};
use vision_metrology::{Point2f, Vec2f, Vec3f};

use super::uncertainty::{Normal, Spread, TRIALS};

/// Standard deviation of a point, in pixels.
const SIGMA: f64 = 0.1;
/// Points on a shape, and how many of them lie 6 to 10 px to one side.
const POINTS: usize = 40;
const OUTLIERS: usize = 4;
/// The circle, in millimetres.
const CENTRE: (f32, f32) = (12.0, -8.0);
const RADIUS: f32 = 30.0;

fn camera() -> CameraModel {
    CameraModel {
        intrinsics: PinholeIntrinsics {
            fx: 1500.0,
            fy: 1500.0,
            cx: 640.0,
            cy: 480.0,
            skew: 0.0,
        },
        distortion: BrownConrady5 {
            k1: -0.12,
            k2: 0.02,
            k3: 0.0,
            p1: 0.0004,
            p2: -0.0003,
        },
    }
}

/// `at(t)` runs along the shape on the plane, for `t` in 0..1. The points in the image, and
/// which of them are outliers.
fn seen(pose: &Pose3, rng: &mut Normal, at: impl Fn(f32) -> Point2f) -> Vec<Point2f> {
    let pixel = |t: f32| plane_to_pixel(&camera(), pose, at(t)).expect("in view");
    (0..POINTS)
        .map(|i| {
            let t = i as f32 / POINTS as f32;
            let p = pixel(t);
            let along = (pixel(t + 0.002) - p).normalize();
            let off = if i % (POINTS / OUTLIERS) == 3 {
                6.0 + 4.0 * rng.unit()
            } else {
                SIGMA * rng.next()
            };
            p + Vec2f::new(-along.y, along.x) * off as f32
        })
        .collect()
}

/// Bias in standard deviations of the mean and ratio, of values whose truth is 0.
fn judge(name: &str, spread: &Spread, (lo, hi): (f64, f64)) {
    let of_mean = spread.std() / (TRIALS as f64).sqrt();
    let (bias, sd, ratio) = (spread.mean(), spread.std(), spread.ratio());
    println!("{name:32} bias {bias:+.6}, sd {sd:.6}, stated over observed {ratio:.3}");
    // The noise of the mean, and the rounding of a pixel position in f32: 1e-4 px at most.
    assert!(bias.abs() < 4.0 * of_mean + 3e-5, "{name}: {bias}");
    assert!(ratio > lo && ratio < hi, "{name}: {ratio}");
}

#[test]
fn a_fit_on_a_tilted_plane_finds_the_shape_and_states_its_scatter() {
    // A line and a circle of the part are no such shapes in the image, so the outliers are left
    // to the fit on the plane.
    let in_image = FitConfig::default();
    let cfg = FitConfig {
        loss: RobustLoss::Tukey { c: 0.6 },
        max_iters: 200,
        ..FitConfig::default()
    };
    // The plane is not that of the pose, so its own frame counts.
    let plane = Plane3 {
        n: Vec3f::new(0.0, 0.0, 1.0),
        d: -5.0,
    };
    // Equal noise in pixels is unequal on a tilted plane, so the ratios leave 1 with the tilt.
    for (deg, bounds) in [
        (0.0f32, (0.94, 1.08)),
        (25.0, (0.94, 1.09)),
        (45.0, (0.91, 1.15)),
    ] {
        let on_reference = Pose3::new(
            Vec3f::new(0.0, 0.0, 400.0),
            Vec3f::new(deg.to_radians(), 0.0, 0.0),
        );
        let to_mm = ImageToPlane::calibrated(&camera(), &on_reference, &plane);
        // `plane_to_pixel` takes the plane z = 0: put it at the plane's height.
        let pose = on_reference * Pose3::translation(0.0, 0.0, 5.0);
        let mut spreads: [Spread; 5] = Default::default();
        for trial in 0..TRIALS {
            let mut rng = Normal::new(trial + 1);
            let rim = seen(&pose, &mut rng, |t| {
                let (s, c) = (t * std::f32::consts::TAU).sin_cos();
                Point2f::new(CENTRE.0 + RADIUS * c, CENTRE.1 + RADIUS * s)
            });
            let raw = fit_circle(&rim, &in_image).expect("a circle");
            let fit = fit_circle_on_plane(&to_mm, &rim, &raw, &cfg).expect("a circle on the plane");
            let c = fit.covariance().expect("a covariance");
            let m = fit.model;
            spreads[0].push(f64::from(m.center.x - CENTRE.0), c[(0, 0)]);
            spreads[1].push(f64::from(m.center.y - CENTRE.1), c[(1, 1)]);
            spreads[2].push(f64::from(m.radius - RADIUS), c[(2, 2)]);

            // The line y = −20 + x / 2, over 80 mm of x.
            let edge = seen(&pose, &mut rng, |t| {
                Point2f::new(-40.0 + 80.0 * t, -40.0 + 40.0 * t)
            });
            let raw = fit_line(&edge, &in_image).expect("a line");
            let fit = fit_line_on_plane(&to_mm, &edge, &raw, &cfg).expect("a line on the plane");
            let c = fit.covariance().expect("a covariance");
            // Where the fitted line passes the true point nearest to its own, and its angle.
            let true_dir = Vec2f::new(2.0, 1.0).normalize();
            let dir = fit.model.dir * fit.model.dir.dot(&true_dir).signum();
            let normal = Vec2f::new(-true_dir.y, true_dir.x);
            let off = (fit.model.p - Point2f::new(0.0, -20.0)).dot(&normal);
            spreads[3].push(f64::from(off), c[(1, 1)]);
            spreads[4].push(f64::from(true_dir.perp(&dir)), c[(0, 0)]);
        }
        for (name, spread) in [
            ("circle x, mm", &spreads[0]),
            ("circle y, mm", &spreads[1]),
            ("circle radius, mm", &spreads[2]),
            ("line offset, mm", &spreads[3]),
            ("line angle, rad", &spreads[4]),
        ] {
            judge(&format!("{deg}°: {name}"), spread, bounds);
        }
    }
}
