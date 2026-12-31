//! `RigTrajectory::scale_ratio`: the length of a path against one known from outside.
//!
//! - **A wrong plane height** shows in the ratio and not in the agreement between views, and
//!   what else moves the ratio does so by the amount that the module docs state.
//! - **Noise** neither biases the ratio nor adds length at rest, and `sigma` is its spread.
//! - **Inputs**: nothing to compare is `None`, a bad external length is an error.

#[path = "rig/fixture.rs"]
mod fixture;

use std::f64::consts::TAU;
use std::ops::Range;

use fixture::{Inc, Rng, increments, shifts, views, views_scaled};
use vision_metrology::fit::FitStatus;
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
        status: FitStatus::Converged,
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
        status: FitStatus::Converged,
    };
    let [good, bad] = [0.0, 4.0].map(|height| {
        let (views, shifts) = rig_at(nearer(height), 1.0, &incs, 0.05);
        estimate(&views, &shifts)
    });
    let ratio = |t: &RigTrajectory| t.scale_ratio(Point2f::origin(), external).unwrap().unwrap();

    // The plane is 4 mm of 400 nearer: 1% of the scale.
    let (a, b) = (ratio(&good), ratio(&bad));
    assert!((a.value - 1.0).abs() < 3.0 * a.sigma.unwrap(), "{a:?}");
    assert!((b.value - 1.01).abs() < 0.002, "{b:?}");
    assert!((b.value - 1.0) > 10.0 * b.sigma.unwrap(), "{b:?}");

    // The views agree as well as before.
    let median = |t: &RigTrajectory| t.stats.residual_median_mm.unwrap();
    assert!((median(&bad) / median(&good) - 1.0).abs() < 0.05);
    let scale = |t: &RigTrajectory| {
        t.frames.iter().map(|f| f.residual_scale).sum::<f32>() / t.frames.len() as f32
    };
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
        // `sigma` is the spread, about 1.2 times too large because the residual scale is never
        // below 1, with what the steps add up to beyond the chords, evenly distributed.
        let expected = (1.2 * sd).hypot((plain - mean) / 3f64.sqrt());
        assert!((sigma / expected - 1.0).abs() < 0.2, "{sigma} {expected}");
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
        status: FitStatus::Converged,
    };
    let wide = t.scale_ratio(origin, wide).unwrap().unwrap();
    assert_eq!(wide.value, r.value);
    assert!((wide.sigma.unwrap() / r.value - 0.1).abs() < 1e-3);
    let unknown = Measured {
        value: 8.0,
        sigma: None,
        status: FitStatus::Converged,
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
                status: FitStatus::Converged,
            },
        ] {
            let r = t.scale_ratio(origin, external);
            assert!(
                matches!(r, Err(Error::Degenerate(_))),
                "{external:?}: {r:?}"
            );
        }
    }
    // So small that the ratio overflows.
    for tiny in [
        exact(1e-310),
        Measured {
            value: 1e-310,
            sigma: None,
            status: FitStatus::Converged,
        },
        Measured {
            value: 1e-200,
            sigma: Some(1.0),
            status: FitStatus::Converged,
        },
    ] {
        let r = t.scale_ratio(origin, tiny);
        assert!(matches!(r, Err(Error::Degenerate(_))), "{tiny:?}: {r:?}");
    }
    let far = Point2f::new(f32::NAN, 0.0);
    assert!(matches!(
        t.scale_ratio(far, exact(8.0)),
        Err(Error::Degenerate(_))
    ));
}

/// Increments without rotation along `points`, in units of [`STEP_SIGMA`].
fn along(points: impl IntoIterator<Item = (f64, f64)>) -> Vec<Inc> {
    let points: Vec<_> = points.into_iter().collect();
    points
        .windows(2)
        .map(|w| Inc {
            tx: (w[1].0 - w[0].0) * STEP_SIGMA,
            ty: (w[1].1 - w[0].1) * STEP_SIGMA,
            theta: 0.0,
        })
        .collect()
}

/// `n` steps to and fro along x, `turn` steps each way.
fn to_and_fro(step: f64, turn: usize, n: usize) -> Vec<(f64, f64)> {
    let wave = |k: usize| turn.abs_diff(k % (2 * turn)) as f64;
    (0..=n).map(|k| (step * wave(k), 0.0)).collect()
}

/// Points at every `step` of the way along the corners `via`: a part at a steady speed, which turns
/// between two frames.
fn paced(via: &[(f64, f64)], step: f64) -> Vec<(f64, f64)> {
    let mut out = vec![via[0]];
    let mut ahead = step;
    for w in via.windows(2) {
        let (dx, dy) = (w[1].0 - w[0].0, w[1].1 - w[0].1);
        let side = dx.hypot(dy);
        while ahead <= side {
            out.push((w[0].0 + dx * ahead / side, w[0].1 + dy * ahead / side));
            ahead += step;
        }
        ahead -= side;
    }
    out
}

/// Points at every `step` of arc on a circle, `turns` times round.
fn circle(radius: f64, step: f64, turns: f64) -> Vec<(f64, f64)> {
    let n = (TAU * radius * turns / step).round() as usize;
    (0..=n)
        .map(|k| {
            let (s, c) = (TAU * turns * k as f64 / n as f64).sin_cos();
            (radius * c, radius * s)
        })
        .collect()
}

/// A path by name, its increments, and its length where the frames do not see all of it.
type Path = (&'static str, Vec<Inc>, Option<f64>);

/// Lengths in standard deviations of one step along one axis.
fn paths() -> Vec<Path> {
    let line = |step: f64, n: usize| (0..=n).map(|k| (step * k as f64, 0.0)).collect::<Vec<_>>();
    // Real motion of the size of the noise, not noise: the part does move.
    let mut rng = Rng::new(99);
    let mut jitter = |step: f64, n: usize, size: f64| -> Vec<_> {
        (0..=n)
            .map(|k| (step * k as f64 + size * rng.normal(), size * rng.normal()))
            .collect()
    };
    let then = |mut a: Vec<(f64, f64)>, step: (f64, f64), n: usize| {
        for _ in 0..n {
            let p = a[a.len() - 1];
            a.push((p.0 + step.0, p.1 + step.1));
        }
        a
    };
    let mm = 1.0 / STEP_SIGMA;
    let mut all = vec![
        ("straight, 100", line(100.0, 100), None),
        ("straight, 30", line(30.0, 400), None),
        ("straight, 20", line(20.0, 400), None),
        ("straight, 5", line(5.0, 400), None),
        ("straight, 2", line(2.0, 400), None),
        ("straight, 1", line(1.0, 1000), None),
        ("straight, 1, short", line(1.0, 800), None),
        ("jitter 1 on 5", jitter(5.0, 400, 1.0), None),
        ("jitter 3 on 2", jitter(2.0, 400, 3.0), None),
        ("jitter 10 in place", jitter(0.0, 300, 10.0), None),
        ("jitter 40 in place", jitter(0.0, 300, 40.0), None),
        (
            "zigzag, 5 by 5",
            (0..=400)
                .map(|k| (5.0 * k as f64, 5.0 * (k % 2) as f64))
                .collect(),
            None,
        ),
        (
            "zigzag, 30 by 30",
            (0..=400)
                .map(|k| (30.0 * k as f64, 30.0 * (k % 2) as f64))
                .collect(),
            None,
        ),
        (
            "4 of 100, 5 of 9 back",
            then(line(100.0, 4), (-9.0, 0.0), 5),
            None,
        ),
        (
            "20 of 100, 150 of 2 across",
            then(line(100.0, 20), (0.0, 2.0), 150),
            None,
        ),
        ("to and fro 300 by 30", to_and_fro(30.0, 10, 400), None),
        ("to and fro 200 by 10", to_and_fro(10.0, 20, 400), None),
        ("to and fro 100 by 2", to_and_fro(2.0, 50, 800), None),
        ("circle 1 mm by 2", circle(mm, 2.0, 1.0), None),
        ("circle 1 mm by 2, arc", circle(mm, 2.0, 1.0), Some(TAU)),
        (
            "circle 5 mm by 100, arc",
            circle(5.0 * mm, 100.0, 3.0),
            Some(3.0 * TAU * 5.0),
        ),
        (
            "square 2000 by 50",
            then(
                then(then(line(50.0, 40), (0.0, 50.0), 40), (-50.0, 0.0), 40),
                (0.0, -50.0),
                40,
            ),
            None,
        ),
    ]
    .into_iter()
    .map(|(name, points, length)| (name, along(points), length))
    .collect::<Vec<_>>();
    let swings = |reach: f64, n: usize| -> Vec<_> {
        (0..=n).map(|k| (reach * (k % 2) as f64, 0.0)).collect()
    };
    let square = |side: f64| {
        [
            (0.0, 0.0),
            (side, 0.0),
            (side, side),
            (0.0, side),
            (0.0, 0.0),
        ]
    };
    for (name, via, step) in [
        ("turns between frames, 1030", swings(1030.0, 20), 100.0),
        ("turns between frames, 250", swings(250.0, 60), 100.0),
        ("turns between frames, 340", swings(340.0, 60), 30.0),
        ("corners between, 2050", square(2050.0).to_vec(), 100.0),
        ("corners between, 1050", square(1050.0).to_vec(), 60.0),
    ] {
        let points = paced(&via, step);
        let arc = (points.len() - 1) as f64 * step * STEP_SIGMA;
        all.push((name, along(points), Some(arc)));
    }
    let mut dwell = line(100.0, 20);
    dwell = then(then(dwell, (0.0, 0.0), 30), (-100.0, 0.0), 20);
    all.push(("out, 30 at rest, back", along(dwell), None));
    all.push((
        "circle 0.7 mm by 100, arc",
        along(circle(0.7 * mm, 100.0, 5.0)),
        Some(5.0 * TAU * 0.7),
    ));
    all.push(("stop and go, 0.4 mm", stop_and_go(400), None));
    all.push(("0.1 mm, turning", steady(0.1, 400, 0.005), None));
    all
}

/// Of `seeds`: how many gave no ratio, how many a ratio over 3 `sigma` from 1, and the mean ratio
/// and `sigma`. With the default configuration, and views that are `scale` times too large.
fn verdicts(incs: &[Inc], arc: Option<f64>, scale: f64, seeds: Range<u64>) -> [f64; 4] {
    let external = arc.unwrap_or_else(|| length(incs, (0.0, 0.0)));
    judge(external, (0.0, 0.0), seeds, |seed| {
        (views_scaled(3, 1.0 / scale), shifts(3, incs, 0.05, seed))
    })
}

/// The counts of [`verdicts`] over the scans that `make` gives for each seed.
fn judge(
    external: f64,
    point: (f64, f64),
    seeds: Range<u64>,
    make: impl Fn(u64) -> (Vec<RigView>, Vec<Option<ViewShift>>),
) -> [f64; 4] {
    let point = Point2f::new(point.0 as f32, point.1 as f32);
    let (mut none, mut beyond, mut value, mut sigma) = (0.0, 0.0, 0.0, 0.0);
    let n = seeds.clone().count() as f64;
    for seed in seeds {
        let (views, shifts) = make(seed);
        let t = RigPoseEstimator::new()
            .estimate(&views, &shifts, &RigPoseConfig::default())
            .unwrap();
        match t.scale_ratio(point, exact(external)).unwrap() {
            None => none += 1.0,
            Some(r) => {
                let s = r.sigma.unwrap();
                beyond += f64::from(u8::from((r.value - 1.0).abs() > 3.0 * s));
                value += r.value;
                sigma += s;
            }
        }
    }
    let got = f64::max(n - none, 1.0);
    [none / n, beyond / n, value / got, sigma / got]
}

/// What the views see of a step.
#[derive(Clone, Copy, PartialEq)]
enum Lost {
    /// No view: the step is bridged.
    Bridged,
    /// All but one view: the rotation is held.
    Held,
}

/// 300 steps of which a share is lost, by name, with the point whose path it is.
struct Scan {
    name: &'static str,
    kind: Lost,
    /// Lost steps lie in one run in the middle, not at random.
    run: bool,
    point: (f64, f64),
    step: fn(usize) -> Inc,
}

const STEPS: usize = 300;

/// Speeds in mm per step.
fn scans() -> Vec<Scan> {
    fn go(tx: f64, theta: f64) -> Inc {
        Inc { tx, ty: 0.0, theta }
    }
    let origin = (0.0, 0.0);
    let scan = |name, kind, run, point, step| Scan {
        name,
        kind,
        run,
        point,
        step,
    };
    vec![
        scan("random, straight", Lost::Bridged, false, origin, |_| {
            go(3.0, 0.0)
        }),
        scan("random, turning", Lost::Bridged, false, origin, |_| {
            go(3.0, 0.01)
        }),
        scan("random, 20 on, 20 off", Lost::Bridged, false, origin, |k| {
            go(if k / 20 % 2 == 0 { 3.0 } else { 0.0 }, 0.0)
        }),
        scan("run, 20 on, 20 off", Lost::Bridged, true, origin, |k| {
            go(if k / 20 % 2 == 0 { 3.0 } else { 0.0 }, 0.0)
        }),
        scan("run, speed +-30%", Lost::Bridged, true, origin, |k| {
            go(3.0 * (1.0 + 0.3 * (TAU * k as f64 / 90.0).sin()), 0.0)
        }),
        scan(
            "run, 0.5 mm, speed +-30%",
            Lost::Bridged,
            true,
            origin,
            |k| go(0.5 * (1.0 + 0.3 * (TAU * k as f64 / 90.0).sin()), 0.0),
        ),
        scan(
            "run at the peak of a sine",
            Lost::Bridged,
            true,
            origin,
            |k| {
                go(
                    3.0 * (TAU / 2.0 * (k as f64 + 0.5) / STEPS as f64).sin(),
                    0.0,
                )
            },
        ),
        scan(
            "run at the peak of a ramp",
            Lost::Bridged,
            true,
            origin,
            |k| go(3.0 * (1.0 - (k as f64 + 0.5 - 150.0).abs() / 150.0), 0.0),
        ),
        // The part creeps, and is fast in the 15 steps in the middle.
        scan("run at a burst", Lost::Bridged, true, origin, |k| {
            go(if (143..158).contains(&k) { 3.0 } else { 0.5 }, 0.0)
        }),
        scan("held run, +-4 mrad", Lost::Held, true, (40.0, 0.0), |k| {
            go(3.0, 0.004 * (TAU * k as f64 / 90.0).sin())
        }),
        scan(
            "held at random, +-4 mrad",
            Lost::Held,
            false,
            (40.0, 0.0),
            |k| go(3.0, 0.004 * (TAU * k as f64 / 90.0).sin()),
        ),
    ]
}

/// As [`verdicts`], with `share` of the steps lost.
fn lost_verdicts(scan: &Scan, share: f64, scale: f64, seeds: Range<u64>) -> [f64; 4] {
    let incs: Vec<Inc> = (0..STEPS).map(scan.step).collect();
    let count = (share * STEPS as f64).round() as usize;
    let first = (STEPS - count) / 2;
    judge(length(&incs, scan.point), scan.point, seeds, |seed| {
        let mut rng = Rng::new(seed ^ 0xABCD_EF00);
        let mut all = shifts(3, &incs, 0.05, seed);
        for k in 0..STEPS {
            let lost = if scan.run {
                (first..first + count).contains(&k)
            } else {
                rng.unit() < share
            };
            let from = if scan.kind == Lost::Bridged { 0 } else { 1 };
            if lost {
                all[3 * k + from..3 * (k + 1)].fill(None);
            }
        }
        (views_scaled(3, 1.0 / scale), all)
    })
}

/// Steps that were not measured widen `sigma`, or there is no ratio: a right plane is not blamed.
#[test]
fn lost_steps_do_not_blame_a_right_plane() {
    for scan in scans() {
        for share in [0.01, 0.05, 0.2] {
            let [none, beyond, value, sigma] = lost_verdicts(&scan, share, 1.0, 20_001..20_011);
            let what = format!("{} {share}: {value} +- {sigma}, none {none}", scan.name);
            assert_eq!(beyond, 0.0, "{what}");
            // One lost frame in a hundred leaves a ratio, and it cannot find 1%.
            if share == 0.01 && scan.run {
                assert!(none == 0.0 && 3.0 * sigma > 0.01, "{what}");
            }
            // More than three bridged in a row, or a fifth of all: not checked.
            if share == 0.2 || (share == 0.05 && scan.run && scan.kind == Lost::Bridged) {
                assert!(none > 0.95, "{what}");
            }
            if scan.name.starts_with("held") && share == 0.05 {
                assert!(none < 0.05 && sigma > 0.02, "{what}");
            }
        }
    }
}

/// One view alone holds the rotation at every step.
#[test]
fn a_single_view_does_not_check_the_scale() {
    let incs = increments(60);
    let t = estimate(&views(1), &shifts(1, &incs, 0.05, 1));
    let external = exact(length(&incs, (0.0, 0.0)));
    assert_eq!(t.scale_ratio(Point2f::origin(), external).unwrap(), None);
}

#[test]
#[ignore = "prints the evidence table"]
fn lost_table() {
    let seeds = if std::env::var("DEV").is_ok() {
        1..101
    } else {
        30_001..30_501
    };
    for scan in scans() {
        for share in [0.01, 0.05, 0.1, 0.2] {
            let [none, beyond, value, sigma] = lost_verdicts(&scan, share, 1.0, seeds.clone());
            println!(
                "{:26} {share:4} {value:.4} +- {sigma:.4}  none {none:.3} beyond {beyond:.3}",
                scan.name
            );
            assert!(beyond <= 0.01);
        }
    }
}

/// The rule was written for seeds 1 to 100. These are others, and they give the evidence table.
const FRESH: Range<u64> = 10_001..10_501;

/// The ratio must not accuse a calibration that is right: on every path it is `None` or within
/// 3 `sigma` of 1.
#[test]
fn a_right_plane_is_not_blamed_on_any_path() {
    let mut measured = 0;
    for (name, incs, arc) in paths() {
        let [none, beyond, value, sigma] = verdicts(&incs, arc, 1.0, 20_001..20_011);
        assert_eq!(beyond, 0.0, "{name}: {value} +- {sigma}, none {none}");
        measured += usize::from(none < 0.5);
    }
    assert!(measured > 20, "only {measured} paths have a ratio");
}

/// The paths that a sum of chords gets most wrong, by name.
#[test]
fn a_reversal_a_turn_and_a_circle_widen_sigma() {
    let all = paths();
    let of = |name: &str| {
        let (_, incs, arc) = all.iter().find(|p| p.0 == name).unwrap();
        verdicts(incs, *arc, 1.0, 1..21)
    };
    for (name, short) in [
        ("4 of 100, 5 of 9 back", 0.101),
        ("20 of 100, 150 of 2 across", 0.13),
        ("circle 1 mm by 2, arc", 0.20),
        ("corners between, 2050", 0.0073),
    ] {
        let [none, beyond, value, sigma] = of(name);
        assert!(none < 0.1 && beyond == 0.0, "{name}");
        // The chords do miss length. `sigma` says so.
        assert!((1.0 - value - short).abs() < 0.03, "{name}: {value}");
        assert!(sigma > (1.0 - value) / 2.0, "{name}: {value} +- {sigma}");
    }
    // To and fro in less than a chord: nothing to compare.
    assert_eq!(of("to and fro 200 by 10")[0], 1.0);
}

/// Long straight steps find 1%.
#[test]
fn one_percent_shows_on_a_straight_path() {
    let incs = along((0..=100).map(|k| (100.0 * f64::from(k), 0.0)));
    for scale in [0.99, 1.01] {
        let [none, beyond, value, sigma] = verdicts(&incs, None, scale, 20_001..20_011);
        assert_eq!([none, beyond], [0.0, 1.0], "{value} +- {sigma}");
        assert!((value - scale).abs() < sigma, "{value}");
    }
}

#[test]
#[ignore = "prints the evidence table"]
fn path_table() {
    for (name, incs, arc) in paths() {
        let [none, beyond, value, sigma] = verdicts(&incs, arc, 1.0, FRESH);
        let [_, found, ..] = verdicts(&incs, arc, 1.01, FRESH);
        println!(
            "{name:28} {value:.4} +- {sigma:.4}  none {none:.3} beyond {beyond:.3}  1% found {found:.3}"
        );
        assert!(beyond <= 0.01, "{name}");
    }
}
