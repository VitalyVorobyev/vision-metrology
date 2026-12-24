//! `RigTrajectory::scale_ratio`: the length of a path against one known from outside.
//!
//! - **A wrong plane height** shows in the ratio and not in the agreement between views, and
//!   what else moves the ratio does so by the amount that the module docs state.
//! - **Noise** neither biases the ratio nor adds length at rest, and `sigma` is its spread.
//! - **Inputs**: nothing to compare is `None`, a bad external length is an error.

#[path = "rig/fixture.rs"]
mod fixture;

use fixture::{Inc, Rng, increments, shifts, views};
use vision_metrology::metric::rig::{
    RigPoseConfig, RigPoseEstimator, RigPoseTuning, RigTrajectory, RigView, ViewShift,
};
use vision_metrology::metric::{
    CameraModel, PinholeIntrinsics, PlaneGrid, Pose3, homography_plane_to_image,
};
use vision_metrology::relate::Measured;
use vision_metrology::{Error, Point2f, Vec2f, Vec3f};

fn exact(value: f64) -> Measured {
    Measured {
        value,
        sigma: Some(0.0),
    }
}

fn estimate(views: &[RigView], shifts: &[Option<ViewShift>]) -> RigTrajectory {
    // The stated covariance is the true one: no floor on top of it.
    let cfg = RigPoseConfig {
        tuning: RigPoseTuning {
            shift_sigma_floor_px: 1e-4,
            ..Default::default()
        },
        ..Default::default()
    };
    RigPoseEstimator::new()
        .estimate(views, shifts, &cfg)
        .unwrap()
}

/// The true path length of the substrate point `p`.
fn length(incs: &[Inc], mut p: (f64, f64)) -> f64 {
    incs.iter()
        .map(|i| {
            let q = i.apply(p);
            let d = (q.0 - p.0).hypot(q.1 - p.1);
            p = q;
            d
        })
        .sum()
}

/// Three cameras 400 mm above the plane, turned about their axes and tilted by up to 8°. The
/// calibration has the plane at the reference height 0, and it lies at `plane`; the calibration's
/// focal length is `focal` times the true one. Returns the assumed views and the shifts seen.
fn rig_at(
    plane: Pose3,
    focal: f32,
    incs: &[Inc],
    sigma_px: f64,
) -> (Vec<RigView>, Vec<Option<ViewShift>>) {
    let camera = |focal: f32| CameraModel {
        intrinsics: PinholeIntrinsics {
            fx: 8000.0 * focal,
            fy: 8000.0 * focal,
            cx: 640.0,
            cy: 512.0,
            skew: 0.0,
        },
        ..Default::default()
    };
    // Plane coordinates in millimetres.
    let mm = PlaneGrid {
        origin_mm: Point2f::origin(),
        mm_per_px: 1.0,
        w: 1,
        h: 1,
    };
    let pose = |v: usize| {
        let turn = Pose3::new(Vec3f::zeros(), Vec3f::z() * (2.1 * v as f32));
        let tilt = Pose3::new(Vec3f::zeros(), Vec3f::x() * (0.07 * v as f32));
        let (s, c) = (2.1 * v as f32).sin_cos();
        let over = Pose3::new(Vec3f::new(-30.0 * c, -30.0 * s, 0.0), Vec3f::zeros());
        Pose3::new(Vec3f::new(0.0, 0.0, 400.0), Vec3f::zeros()) * tilt * turn * over
    };
    let view = |v: usize, at: Pose3, focal: f32| RigView {
        plane_to_image: homography_plane_to_image(&camera(focal), &(pose(v) * at), &mm),
    };
    let assumed = (0..3).map(|v| view(v, Pose3::identity(), focal)).collect();
    let real: Vec<_> = (0..3)
        .map(|v| view(v, plane, 1.0).plane_to_image.matrix().cast::<f64>())
        .collect();
    let mut rng = Rng::new(5);
    let mut out = Vec::new();
    for inc in incs {
        for h in &real {
            let c = nalgebra::Vector3::new(640.0, 512.0, 1.0);
            let p = h.try_inverse().unwrap() * c;
            let q = inc.apply((p.x / p.z, p.y / p.z));
            let c1 = h * nalgebra::Vector3::new(q.0, q.1, 1.0);
            let mut shift = shifts(1, &[*inc], 0.0, 1)[0].unwrap();
            shift.d_px = Vec2f::new(
                (c1.x / c1.z - c.x + sigma_px * rng.normal()) as f32,
                (c1.y / c1.z - c.y + sigma_px * rng.normal()) as f32,
            );
            shift.centroid = Point2f::new(640.0, 512.0);
            let var = (sigma_px * sigma_px) as f32;
            shift.covariance = [var, 0.0, var];
            out.push(Some(shift));
        }
    }
    (assumed, out)
}

/// `height` mm nearer to the cameras: z points away from them.
fn nearer(height: f32) -> Pose3 {
    Pose3::new(Vec3f::new(0.0, 0.0, -height), Vec3f::zeros())
}

#[test]
fn a_height_error_shows_in_the_ratio_and_not_in_the_agreement() {
    let incs = increments(100);
    let external = Measured {
        value: length(&incs, (0.0, 0.0)),
        sigma: Some(0.0005 * length(&incs, (0.0, 0.0))),
    };
    let [good, bad] = [0.0, 4.0].map(|height| {
        let (views, shifts) = rig_at(nearer(height), 1.0, &incs, 0.05);
        estimate(&views, &shifts)
    });
    let ratio = |t: &RigTrajectory| t.scale_ratio(Point2f::origin(), external).unwrap().unwrap();

    // The plane is 4 mm of 400 nearer: 1% of the scale.
    let (a, b) = (ratio(&good), ratio(&bad));
    eprintln!("{a:?} {b:?}");
    assert!((a.value - 1.0).abs() < 3.0 * a.sigma.unwrap(), "{a:?}");
    assert!((b.value - 1.01).abs() < 0.002, "{b:?}");
    assert!((b.value - 1.0) > 10.0 * b.sigma.unwrap(), "{b:?}");

    // The views agree as well as before.
    let median = |t: &RigTrajectory| t.stats.residual_median_mm.unwrap();
    eprintln!("{} {}", median(&good), median(&bad));
    assert!((median(&bad) / median(&good) - 1.0).abs() < 0.05);
    let scale = |t: &RigTrajectory| {
        t.frames.iter().map(|f| f.residual_scale).sum::<f32>() / t.frames.len() as f32
    };
    eprintln!("{} {}", scale(&good), scale(&bad));
    assert!((scale(&bad) / scale(&good) - 1.0).abs() < 0.05);
}

/// A focal length does the same as a height. A tilted plane is another height in every view: there
/// the views disagree, and the ratio is about their mean.
#[test]
fn what_else_moves_the_ratio() {
    let incs = increments(100);
    let external = exact(length(&incs, (0.0, 0.0)));
    let read = |plane: Pose3, focal: f32| {
        let (views, shifts) = rig_at(plane, focal, &incs, 1e-3);
        let t = estimate(&views, &shifts);
        let ratio = t.scale_ratio(Point2f::origin(), external).unwrap();
        (ratio.unwrap().value, t.stats.residual_median_mm.unwrap())
    };
    let (_, exactly) = read(nearer(0.0), 1.0);
    let (long, agree) = read(nearer(0.0), 1.01);
    assert!((long - 1.0 / 1.01).abs() < 3e-4, "{long}");
    assert!(agree < 1.5 * exactly, "{agree} {exactly}");
    let tilt = Pose3::new(Vec3f::zeros(), Vec3f::y() * 5f32.to_radians());
    let (tilted, disagree) = read(tilt, 1.0);
    eprintln!("tilt {tilted} {disagree} {exactly}");
    assert!((tilted - 1.0).abs() < 0.005, "{tilted}");
    assert!(disagree > 10.0 * exactly, "{disagree} {exactly}");
}

/// Mean and spread of the ratio, its mean `sigma`, and the mean of the plain ratio.
fn trials(incs: &[Inc], sigma_px: f64, point: (f64, f64), n: u64) -> [f64; 4] {
    let true_length = length(incs, point);
    let mut path = vec![point];
    for i in incs {
        path.push(i.apply(*path.last().unwrap()));
    }
    let path: Vec<_> = path
        .iter()
        .map(|p| Point2f::new(p.0 as f32, p.1 as f32))
        .collect();
    let point = path[0];
    let (mut s1, mut s2, mut sg, mut plain) = (0.0, 0.0, 0.0, 0.0);
    let mut got = 0.0;
    for seed in 1..=n {
        let t = estimate(&views(3), &shifts(3, incs, sigma_px, seed));
        plain += f64::from(t.path_length_ratio(point, &path).unwrap().unwrap()) / n as f64;
        let Some(r) = t.scale_ratio(point, exact(true_length)).unwrap() else {
            continue;
        };
        got += 1.0;
        s1 += r.value;
        s2 += r.value * r.value;
        sg += r.sigma.unwrap().powi(2);
    }
    let mean = s1 / got;
    [
        mean,
        (s2 / got - mean * mean).sqrt(),
        (sg / got).sqrt(),
        plain,
    ]
}

fn steady(step: f64, n: usize, theta: f64) -> Vec<Inc> {
    vec![
        Inc {
            tx: step,
            ty: 0.0,
            theta,
        };
        n
    ]
}

/// One step's noise per axis with 0.05 px at 20 px/mm over three views.
const STEP_SIGMA: f64 = 0.05 / 20.0 / 1.732;

/// 0.4 mm at every 20th step, at rest between them.
fn stop_and_go(n: usize) -> Vec<Inc> {
    (0..n)
        .flat_map(|k| steady(if k % 20 == 0 { 0.4 } else { 0.0 }, 1, 0.0))
        .collect()
}

#[test]
#[ignore = "prints the evidence table"]
fn table() {
    let row = |name: &str, incs: &[Inc]| {
        let [m, sd, sg, plain] = trials(incs, 0.05, (5.0, 3.0), 200);
        println!(
            "{name:22} plain {:+.4} ratio {:+.5} sd {sd:.5} sigma {sg:.5}",
            plain - 1.0,
            m - 1.0
        );
    };
    for k in [2.0, 3.0, 5.0, 10.0, 30.0, 100.0] {
        row(&format!("{k} sigma"), &steady(k * STEP_SIGMA, 400, 0.0));
    }
    row("stop and go", &stop_and_go(400));
    row("turning, 0.1 mm", &steady(0.1, 400, 0.005));
}

#[test]
fn noise_does_not_lengthen_the_path() {
    for (incs, plain_bias) in [
        (steady(5.0 * STEP_SIGMA, 400, 0.0), 0.015),
        (stop_and_go(400), 0.05),
        (steady(0.1, 400, 0.005), -1.0),
    ] {
        let [mean, sd, sigma, plain] = trials(&incs, 0.05, (5.0, 3.0), 60);
        // Four standard errors of the mean, and what the first order leaves out.
        assert!(
            (mean - 1.0).abs() < 4.0 * sd / 60f64.sqrt() + 2e-4,
            "{mean} {sd}"
        );
        assert!(plain - 1.0 > plain_bias, "the plain ratio reads {plain}");
        // The residual scale, never below 1, makes the stated covariance about 1.2 times as large.
        assert!((0.9..1.6).contains(&(sigma / sd)), "{sigma} {sd}");
    }
}

/// The point is carried by the rotation too, and the anchor changes nothing.
#[test]
fn the_path_is_that_of_the_point() {
    let incs = increments(80);
    let t = estimate(&views(3), &shifts(3, &incs, 0.0, 1));
    for point in [(0.0, 0.0), (40.0, -25.0), (-3000.0, 2000.0)] {
        let external = exact(length(&incs, point));
        let p = Point2f::new(point.0 as f32, point.1 as f32);
        let r = t.scale_ratio(p, external).unwrap().unwrap();
        assert!((r.value - 1.0).abs() < 1e-4, "{point:?}: {r:?}");
    }
}

#[test]
fn nothing_to_compare_is_none_and_a_bad_length_an_error() {
    let origin = Point2f::origin();
    let t = estimate(&views(3), &shifts(3, &increments(20), 0.05, 1));
    // The external length and its sigma go into the ratio's.
    let r = t.scale_ratio(origin, exact(8.0)).unwrap().unwrap();
    let wide = Measured {
        value: 8.0,
        sigma: Some(0.8),
    };
    let wide = t.scale_ratio(origin, wide).unwrap().unwrap();
    assert_eq!(wide.value, r.value);
    assert!((wide.sigma.unwrap() / r.value - 0.1).abs() < 1e-3);
    let unknown = Measured {
        value: 8.0,
        sigma: None,
    };
    assert_eq!(t.scale_ratio(origin, unknown).unwrap().unwrap().sigma, None);

    assert_eq!(t.scale_ratio(origin, exact(0.0)).unwrap(), None);
    let still = estimate(&views(3), &shifts(3, &steady(0.0, 200, 0.0), 0.05, 1));
    assert_eq!(still.scale_ratio(origin, exact(8.0)).unwrap(), None);
    let empty = estimate(&views(3), &[]);
    assert_eq!(empty.scale_ratio(origin, exact(8.0)).unwrap(), None);

    for bad in [f64::NAN, f64::INFINITY, -1.0] {
        for external in [
            exact(bad),
            Measured {
                value: 8.0,
                sigma: Some(bad),
            },
        ] {
            let r = t.scale_ratio(origin, external);
            assert!(
                matches!(r, Err(Error::Degenerate(_))),
                "{external:?}: {r:?}"
            );
        }
    }
    let far = Point2f::new(f32::NAN, 0.0);
    assert!(matches!(
        t.scale_ratio(far, exact(8.0)),
        Err(Error::Degenerate(_))
    ));
}
