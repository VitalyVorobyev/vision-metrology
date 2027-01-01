//! How often `Tolerance::check` with `k = 2` is wrong, and what makes a stated deviation wrong
//! without a sign of it.
//!
//! The observed deviation `sd` is half the central 68 % of the values. "On the limit" counts
//! `Pass` for a part exactly on its upper limit, "outside" for one 6 `sd` beyond it, and "good"
//! counts `Fail` for a part in the middle of a tolerance of ± 6 `sd`.
use vision_metrology::fit::{
    FitConfig, FitStatus, RansacConfig, RobustLoss, fit_circle, fit_ellipse, fit_line,
};
use vision_metrology::measure::{MetrologyFit, MetrologyModel, MetrologyObject, MetrologyShape};
use vision_metrology::metric::{
    BrownConrady5, CameraModel, ImageToPlane, PinholeIntrinsics, Plane3, Pose3, plane_to_pixel,
};
use vision_metrology::relate::{GapReference, Measured, Tolerance, Verdict, diameter, gap};
use vision_metrology::{Image, Point2f, Similarity2f, Vec2f, Vec3f};

use super::uncertainty::{Normal, Spread};

const TRIALS: u64 = 6000;
/// Standard deviation of a point.
const SIGMA: f64 = 0.1;

/// Percent of wrong verdicts: on the limit, outside, good.
fn rates(name: &str, truth: f64, mut one: impl FnMut(&mut Normal) -> Measured) -> [f64; 3] {
    let mut spread = Spread::default();
    let values: Vec<Measured> = (0..TRIALS)
        .map(|trial| {
            let m = one(&mut Normal::new(trial + 1));
            spread.push(m.value, m.sigma.expect("a sigma").powi(2));
            m
        })
        .collect();
    let sd = spread.width();
    let percent = |lower: Option<f64>, upper: f64, wrong: Verdict| {
        let limits = Tolerance {
            lower: lower.map(|l| truth + l * sd),
            upper: Some(truth + upper * sd),
        };
        let n = values
            .iter()
            .filter(|m| limits.check(**m, 2.0) == Ok(wrong))
            .count();
        100.0 * n as f64 / TRIALS as f64
    };
    let got = [
        percent(None, 0.0, Verdict::Pass),
        percent(None, -6.0, Verdict::Pass),
        percent(Some(-6.0), 6.0, Verdict::Fail),
    ];
    println!("{name:44} on the limit, outside, good: {got:.2?} %");
    got
}

/// Errors of `n` points, exactly `outliers` of them 8 to 16 deviations off.
fn errors(n: usize, outliers: usize, rng: &mut Normal) -> Vec<f64> {
    let mut e: Vec<f64> = (0..n).map(|_| SIGMA * rng.next()).collect();
    let mut order: Vec<usize> = (0..n).collect();
    for i in 0..outliers {
        order.swap(i, i + (rng.unit() * (n - i) as f64) as usize);
        let side = if rng.unit() < 0.5 { -1.0 } else { 1.0 };
        e[order[i]] = side * SIGMA * (8.0 + 8.0 * rng.unit());
    }
    e
}

/// Points on an outline of semi-axes 80 and `b`, over `arc` degrees.
fn outline(b: f64, arc: f64, errors: &[f64]) -> Vec<Point2f> {
    let steps = errors.len() as f64 - if arc < 360.0 { 1.0 } else { 0.0 };
    errors
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let (s, c) = (0.7 + arc.to_radians() * i as f64 / steps).sin_cos();
            let (nx, ny) = (b * c, 80.0 * s);
            let h = nx.hypot(ny);
            let (x, y) = (80.0 * c + e * nx / h, b * s + e * ny / h);
            Point2f::new((1000.0 + x) as f32, (700.0 + y) as f32)
        })
        .collect()
}

fn tukey(ransac: bool) -> FitConfig {
    let c = (5.0 * SIGMA) as f32;
    FitConfig {
        loss: RobustLoss::Tukey { c },
        ransac: ransac.then(|| RansacConfig {
            inlier_tol: c,
            ..RansacConfig::default()
        }),
        max_iters: 200,
        ..FitConfig::default()
    }
}

#[test]
fn verdicts_go_wrong_when_a_fit_keeps_an_outlier() {
    for (n, outliers, ransac, bound) in [
        (10, 0, false, [6.0, 0.05, 0.05]),
        (10, 2, false, [7.5, 0.5, 1.1]),
        (10, 2, true, [7.5, 0.5, 1.1]),
        (32, 0, false, [4.0, 0.05, 0.05]),
        (32, 6, false, [4.5, 0.2, 0.3]),
    ] {
        let name = format!("circle 180°, {n} points, {outliers} outliers, RANSAC {ransac}");
        let got = rates(&name, 160.0, |rng| {
            let pts = outline(80.0, 180.0, &errors(n, outliers, rng));
            diameter(&fit_circle(&pts, &tukey(ransac)).expect("a fit"))
        });
        assert!(got.iter().zip(bound).all(|(g, b)| *g <= b), "{name}");
    }
    for (outliers, bound) in [(0, [4.5, 0.05, 0.05]), (6, [5.0, 0.3, 0.5])] {
        let name = format!("ellipse 240°, 32 points, {outliers} outliers");
        let got = rates(&name, 80.0, |rng| {
            let pts = outline(50.0, 240.0, &errors(32, outliers, rng));
            let fit = fit_ellipse(&pts, &tukey(false)).expect("a fit");
            Measured {
                value: f64::from(fit.model.semi_axes.x),
                sigma: fit.covariance().map(|c| c[(2, 2)].sqrt()),
                status: FitStatus::Converged,
            }
        });
        assert!(got.iter().zip(bound).all(|(g, b)| *g <= b), "{name}");
    }
}

/// The deviation is itself estimated from the residuals. The value over it follows Student's
/// distribution with as many degrees of freedom as there are points over parameters.
#[test]
fn few_points_pass_on_the_limit_more_often() {
    let cfg = FitConfig::default();
    // Percent of a Student variable above 2, for 1, 2, 4, 10 and 30 degrees of freedom.
    for (n, percent) in [(3, 14.76), (4, 9.18), (6, 5.81), (12, 3.67), (32, 2.73)] {
        let got = rates(&format!("offset of a line, {n} points"), 0.0, |rng| {
            let pts: Vec<Point2f> = errors(n, 0, rng)
                .iter()
                .enumerate()
                .map(|(i, e)| Point2f::new(20.0 * i as f32, *e as f32))
                .collect();
            let fit = fit_line(&pts, &cfg).expect("a fit");
            Measured {
                value: f64::from(fit.model.p.y),
                sigma: fit.covariance().map(|c| c[(1, 1)].sqrt()),
                status: FitStatus::Converged,
            }
        });
        assert!((got[0] - percent).abs() < 1.5, "{n}: {got:?}");
    }
    for (n, percent) in [(4, 14.76), (10, 4.28)] {
        let got = rates(&format!("circle 360°, {n} points"), 160.0, |rng| {
            let pts = outline(80.0, 360.0, &errors(n, 0, rng));
            diameter(&fit_circle(&pts, &cfg).expect("a fit"))
        });
        assert!((got[0] - percent).abs() < 1.5, "{n}: {got:?}");
    }
}

/// Equal noise in pixels is not equal noise in millimetres under a tilted camera: the far edge
/// scatters more than the near one, along the tilt.
#[test]
fn a_tilted_plane_states_too_little_along_the_tilt() {
    let camera = CameraModel {
        intrinsics: PinholeIntrinsics {
            fx: 1500.0,
            fy: 1500.0,
            cx: 640.0,
            cy: 480.0,
            skew: 0.0,
        },
        distortion: BrownConrady5::default(),
    };
    for (deg, lo, hi) in [
        (0.0, 0.95, 1.05),
        (20.0, 0.93, 1.03),
        (45.0, 0.82, 0.92),
        (60.0, 0.74, 0.86),
    ] {
        let pose = Pose3::new(
            Vec3f::new(0.0, 0.0, 400.0),
            Vec3f::new((deg as f32).to_radians(), 0.0, 0.0),
        );
        let to_mm = ImageToPlane::calibrated(&camera, &pose, &Plane3::xy());
        // The length of an 80 mm square along the tilt, from all four sides fitted as one.
        let mut spread = Spread::default();
        for trial in 0..TRIALS {
            let mut rng = Normal::new(trial + 1);
            let sides = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0f32)].map(|(nx, ny)| {
                (0..8)
                    .map(|i| {
                        let t = -30.0 + 60.0 * i as f32 / 7.0;
                        let at = |t: f32| {
                            let q = Point2f::new(40.0 * nx - t * ny, 40.0 * ny + t * nx);
                            plane_to_pixel(&camera, &pose, q).expect("in view")
                        };
                        let (p, q) = (at(t), at(t + 1.0));
                        let along = (q - p).normalize();
                        let e = (SIGMA * rng.next()) as f32;
                        let p = p + Vec2f::new(-along.y, along.x) * e;
                        to_mm.map(p).expect("on the plane")
                    })
                    .collect::<Vec<_>>()
            });
            let fit = vision_metrology::fit::fit_rect(
                sides.each_ref().map(Vec::as_slice),
                &FitConfig::default(),
            );
            let rect = fit.expect("sides").rect.expect("a rectangle");
            let c = rect.covariance().expect("a covariance");
            spread.push(f64::from(rect.model.half_size.y), c[(3, 3)]);
        }
        let ratio = spread.ratio();
        println!("tilted by {deg}°: stated over observed along the tilt {ratio:.3}");
        assert!(ratio > lo && ratio < hi, "{deg}°: {ratio}");
    }
}

/// Two wrong edges that the fit is sure of. A dark cover 0.6 px outside half of one side, and a
/// stronger parallel edge 6 px outside a side.
#[test]
fn a_wrong_edge_can_look_right() {
    let (cx, cy, hx, hy) = (150.3f32, 120.6f32, 60.2f32, 40.4f32);
    let inside = |x: f32, y: f32, right: f32| {
        // Coverage of the pixel by the box.
        let span =
            |t: f32, lo: f32, hi: f32| ((t + 0.5).min(hi) - (t - 0.5).max(lo)).clamp(0.0, 1.0);
        span(x, cx - hx, cx + right) * span(y, cy - hy, cy + hy)
    };
    let draw = |level: &dyn Fn(f32, f32) -> f32| {
        let mut rng = Normal::new(4);
        Image::from_fn(300, 240, |x, y| {
            let noise = 2.0 * rng.next() as f32;
            (level(x as f32, y as f32) + noise)
                .round()
                .clamp(0.0, 255.0) as u8
        })
    };
    let covered = draw(&|x, y| {
        let right = if y > cy { hx + 0.6 } else { hx };
        200.0 - 160.0 * inside(x, y, right)
    });
    let neighbour = draw(&|x, y| {
        let step = (x - (cx + hx + 6.0) + 0.5).clamp(0.0, 1.0);
        100.0 - 60.0 * inside(x, y, hx) + 90.0 * step
    });
    for (name, img, off) in [
        ("cover 0.6 px outside half a side", &covered, 0.6f64),
        ("stronger edge 6 px outside a side", &neighbour, 6.0),
    ] {
        let mut model = MetrologyModel::new();
        model
            .add(MetrologyObject {
                n_calipers: 24,
                caliper_half_width: 3.0,
                fit: FitConfig {
                    loss: RobustLoss::Tukey { c: 0.3 },
                    ..FitConfig::default()
                },
                ..MetrologyObject::new(MetrologyShape::Rectangle {
                    center: Point2f::new(cx, cy),
                    half_size: Vec2f::new(hx, hy),
                    angle: 0.0,
                })
            })
            .expect("an object that can be measured");
        let found = model.apply(img, &Similarity2f::identity()).remove(0);
        let found = found.expect("measured");
        let MetrologyFit::Rectangle(fit) = &found.fit else {
            panic!("a rectangle")
        };
        let rect = fit.rect.as_ref().expect("all sides");
        let (right, left) = (fit.sides[0].as_ref(), fit.sides[2].as_ref());
        let across = gap(
            right.expect("a side"),
            left.expect("a side"),
            GapReference::Mean,
            0.2,
        );
        let across = across.expect("a gap").width.expect("they face each other");
        let width = 2.0 * f64::from(rect.model.half_size.x);
        let sigma = 2.0 * rect.covariance().expect("a covariance")[(2, 2)].sqrt();
        let error = width - 2.0 * f64::from(hx);
        println!(
            "{name}: {:?}, {} of 24 used, max_dev {:.3}, width off by {error:+.3} with sigma \
             {sigma:.4}, by the sides {:+.3}",
            rect.status,
            rect.n_used,
            rect.max_dev,
            across.middle.value - 2.0 * f64::from(hx),
        );
        assert_eq!(rect.status, FitStatus::Converged);
        assert!((error - off).abs() < 0.1 && sigma < 0.02, "{name}");
    }
}
