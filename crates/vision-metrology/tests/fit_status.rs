//! What `Fit::status` promises: `Converged` is the answer that a far larger budget gives,
//! `NotConverged` is not yet that, and `AxisLimit` is an ellipse that no budget determines.

use vision_metrology::fit::{
    Fit, FitConfig, FitStatus, RansacConfig, RobustLoss, fit_circle, fit_ellipse, fit_line,
    fit_rigid, fit_similarity,
};
use vision_metrology::{Circle2f, Ellipse2f, Error, Isometry2f, Point2f, Vec2f};

const LOSSES: [RobustLoss; 3] = [
    RobustLoss::None,
    RobustLoss::Huber { k: 0.2 },
    RobustLoss::Tukey { c: 1.0 },
];

/// Uniform in `[-1, 1)`, reproducible.
struct Lcg(u64);

impl Lcg {
    fn signed(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0) as f32
    }
}

fn arc(e: &Ellipse2f, span_deg: f32, noise: f32, seed: u64) -> Vec<Point2f> {
    let mut rng = Lcg(seed);
    (0..60)
        .map(|i| {
            let t = seed as f32 + (i as f32 / 60.0 - 0.5) * span_deg.to_radians();
            e.point_at(t) + Vec2f::new(rng.signed(), rng.signed()) * noise
        })
        .collect()
}

fn budget(max_iters: usize, loss: RobustLoss) -> FitConfig {
    FitConfig {
        max_iters,
        loss,
        ..Default::default()
    }
}

/// How far the parameters of the two fits differ, in px.
fn apart(a: &Fit<Ellipse2f>, b: &Fit<Ellipse2f>) -> f32 {
    let axes = (a.model.semi_axes - b.model.semi_axes).norm();
    axes + (a.model.center - b.model.center).norm()
}

#[test]
fn an_ellipse_says_how_it_ended() {
    let mut counts = [0usize; 3];
    for shift in [0.0f32, 8000.0] {
        let truth = Ellipse2f {
            center: Point2f::new(150.0 + shift, 120.0 - shift),
            semi_axes: Vec2f::new(60.0, 35.0),
            angle: 0.3,
        };
        for loss in LOSSES {
            for span in [360.0f32, 180.0, 90.0, 60.0, 45.0, 30.0, 20.0, 10.0] {
                for seed in 0..6 {
                    let case = format!("shift {shift}, {loss:?}, {span} deg, seed {seed}");
                    let pts = arc(&truth, span, 0.2, seed);
                    let fit = fit_ellipse(&pts, &budget(20, loss)).expect(&case);
                    let long = fit_ellipse(&pts, &budget(20_000, loss)).expect(&case);
                    assert_ne!(long.status, FitStatus::NotConverged, "{case}");
                    match fit.status {
                        // The valley of a short arc is flat: a step below `tol` can still be
                        // a small share of the way.
                        FitStatus::Converged => {
                            counts[0] += 1;
                            assert!(apart(&fit, &long) < 0.02, "{case}: {fit:?} {long:?}");
                        }
                        FitStatus::NotConverged => counts[1] += 1,
                        FitStatus::AxisLimit => {
                            counts[2] += 1;
                            assert_eq!(long.status, FitStatus::AxisLimit, "{case}");
                        }
                        other => panic!("{case}: {other:?}"),
                    }
                    if long.status == FitStatus::AxisLimit {
                        assert!(long.model.semi_major() > 5.0 * 60.0 * span / 60.0, "{case}");
                        assert_ne!(fit.status, FitStatus::Converged, "{case}");
                    }
                    if span >= 90.0 {
                        assert_eq!(fit.status, FitStatus::Converged, "{case}");
                    }
                }
            }
        }
    }
    assert!(counts.iter().all(|&n| n > 0), "{counts:?}");
}

/// The same fits in other units, and without a tolerance, end the same way.
#[test]
fn a_fit_at_its_rounding_has_converged() {
    for (scale, shift) in [
        (1.0f32, 0.0f32),
        (1.0, 1e5),
        (1e-3, 0.0),
        (1e3, 0.0),
        (0.02, -300.0),
    ] {
        for span in [360.0f32, 90.0, 40.0] {
            for loss in [RobustLoss::None, RobustLoss::Huber { k: scale }] {
                for tol in [1e-4 * scale, 0.0, -1.0] {
                    let cfg = FitConfig {
                        tol,
                        max_iters: 60,
                        loss,
                        ..Default::default()
                    };
                    let truth = Circle2f {
                        center: Point2f::new(40.0 * scale + shift, 30.0 * scale - shift),
                        radius: 50.0 * scale,
                    };
                    let mut rng = Lcg(7);
                    let pts: Vec<Point2f> = (0..50)
                        .map(|i| {
                            let r = Circle2f {
                                radius: truth.radius + 0.05 * scale * rng.signed(),
                                ..truth
                            };
                            r.point_at(i as f32 / 50.0 * span.to_radians())
                        })
                        .collect();
                    let case = format!("scale {scale}, shift {shift}, {span} deg, {loss:?}, {tol}");
                    let circle = fit_circle(&pts, &cfg).expect(&case);
                    assert_eq!(circle.status, FitStatus::Converged, "{case}: circle");
                    let line = fit_line(&pts, &cfg).expect(&case);
                    assert_eq!(line.status, FitStatus::Converged, "{case}: line");
                    let turned = Isometry2f::new(Vec2f::new(3.0 * scale, shift), 0.3);
                    let dst: Vec<Point2f> = pts.iter().rev().map(|p| turned * p).collect();
                    let src: Vec<Point2f> = pts.iter().rev().copied().collect();
                    let rigid = fit_rigid(&src, &dst, None, &cfg).expect(&case);
                    assert_eq!(rigid.fit.status, FitStatus::Converged, "{case}: rigid");
                    let similar = fit_similarity(&src, &dst, None, &cfg).expect(&case);
                    assert_eq!(
                        similar.fit.status,
                        FitStatus::Converged,
                        "{case}: similarity"
                    );
                    if span == 360.0 {
                        let ellipse = fit_ellipse(&pts, &cfg).expect(&case);
                        assert_eq!(ellipse.status, FitStatus::Converged, "{case}: ellipse");
                    }
                }
            }
        }
    }
}

/// `Converged` is where a far larger budget ends too, wherever the points lie. A Tukey loss can
/// drop or take a point after many small steps, so a fit that merely moves slowly is not there.
#[test]
fn a_converged_fit_stays_where_it_is() {
    let mut rng = Lcg(1);
    let mut unit = move || 0.5 + 0.5 * rng.signed();
    let mut converged = [0usize; 3];
    const CASES: usize = 4000;
    for case in 0..CASES {
        let n = 8 + (41.0 * unit()) as usize;
        let size = 20.0 * 15.0f32.powf(unit());
        let noise = 0.01 * 50.0f32.powf(unit());
        let far = [0.0f32, 600.0, 3000.0, 20_000.0][case % 4];
        let center = Point2f::new(far * (2.0 * unit() - 1.0), far * (2.0 * unit() - 1.0));
        let k = noise * (1.0 + 4.0 * unit());
        let loss = if case / 4 % 2 == 0 {
            RobustLoss::Tukey { c: 1.2 * k }
        } else {
            RobustLoss::Huber { k }
        };
        let (from, arc) = (6.3 * unit(), (72.0 + 288.0 * unit()).to_radians());
        let share = 0.25 * unit();
        let off: Vec<f32> = (0..n)
            .map(|_| {
                let blunder = if unit() < share {
                    6.0 * unit() - 3.0
                } else {
                    0.0
                };
                // Nearly normal.
                noise * ((0..6).map(|_| unit()).sum::<f32>() - 3.0) * 1.4 + blunder
            })
            .collect();
        let along = Vec2f::new(from.cos(), from.sin());
        let on_line: Vec<Point2f> = (off.iter().enumerate())
            .map(|(i, d)| {
                let t = size * i as f32 / n as f32;
                center + along * t + Vec2f::new(-along.y, along.x) * *d
            })
            .collect();
        let round = |b: f32| -> Vec<Point2f> {
            let at = |(i, d): (usize, &f32)| {
                let (s, c) = (from + arc * i as f32 / n as f32).sin_cos();
                center + Vec2f::new((size + d) * c, (b * size + d) * s)
            };
            off.iter().enumerate().map(at).collect()
        };
        let what = format!("case {case}, {loss:?}");
        let (short, long) = (budget(100, loss), budget(5000, loss));
        let (a, b) = (fit_line(&on_line, &short), fit_line(&on_line, &long));
        if let (Ok(a), Ok(b)) = (a, b)
            && a.status == FitStatus::Converged
        {
            let turn = (b.model.dir - a.model.dir).norm() * size;
            assert!(turn + (b.model.p - a.model.p).norm() < 0.02, "{what}: line");
            converged[0] += 1;
        }
        let pts = round(1.0);
        if let (Ok(a), Ok(b)) = (fit_circle(&pts, &short), fit_circle(&pts, &long))
            && a.status == FitStatus::Converged
        {
            let (a, b) = (a.model, b.model);
            let moved = (b.center - a.center).norm() + (b.radius - a.radius).abs();
            assert!(moved < 0.02, "{what}: circle by {moved}");
            converged[1] += 1;
        }
        let pts = round(0.6);
        if let (Ok(a), Ok(b)) = (fit_ellipse(&pts, &short), fit_ellipse(&pts, &long))
            && a.status == FitStatus::Converged
        {
            assert!(apart(&a, &b) < 0.02, "{what}: ellipse by {}", apart(&a, &b));
            converged[2] += 1;
        }
    }
    assert!(
        converged.iter().all(|&n| n > CASES * 97 / 100),
        "{converged:?}"
    );
}

/// The points lie on a grid that `f32` holds at every distance, so nothing but the place changes.
#[test]
fn a_fit_does_not_feel_how_far_its_points_are_from_the_origin() {
    let grid = |v: f32| (v * 64.0).round() / 64.0;
    let bump = |i: usize| {
        if i % 7 == 3 {
            0.4
        } else {
            (i as f32 * 2.4).sin() * 0.06
        }
    };
    let round: Vec<Point2f> = (0..24)
        .map(|i| {
            let (s, c) = (i as f32 * 0.2).sin_cos();
            Point2f::new(grid((50.0 + bump(i)) * c), grid((50.0 + bump(i)) * s))
        })
        .collect();
    let straight: Vec<Point2f> = (0..24)
        .map(|i| Point2f::new(4.0 * i as f32, grid(2.0 * i as f32 + bump(i))))
        .collect();
    for loss in [
        RobustLoss::None,
        RobustLoss::Huber { k: 0.1 },
        RobustLoss::Tukey { c: 0.3 },
    ] {
        for ransac in [None, Some(RansacConfig::default())] {
            let cfg = FitConfig {
                ransac,
                ..budget(100, loss)
            };
            let at = |shift: f32| {
                let moved = |pts: &[Point2f]| -> Vec<Point2f> {
                    let by = Vec2f::new(shift, -shift);
                    pts.iter().map(|p| p + by).collect()
                };
                let line = fit_line(&moved(&straight), &cfg).expect("a line");
                let circle = fit_circle(&moved(&round), &cfg).expect("a circle");
                let ellipse = fit_ellipse(&moved(&round), &cfg).expect("an ellipse");
                let same = [
                    [line.rms, line.max_dev, line.model.dir.x],
                    [circle.rms, circle.max_dev, circle.model.radius],
                    [ellipse.rms, ellipse.max_dev, ellipse.model.semi_axes.x],
                ];
                (same, [line.inliers, circle.inliers, ellipse.inliers])
            };
            let near = at(0.0);
            for shift in [3000.0f32, 65_536.0] {
                let far = at(shift);
                assert_eq!(near.1, far.1, "{cfg:?} at {shift}");
                for (a, b) in near.0.iter().flatten().zip(far.0.iter().flatten()) {
                    assert!(
                        (a - b).abs() <= 1e-6 * a.abs(),
                        "{cfg:?} at {shift}: {a}, {b}"
                    );
                }
            }
        }
    }
}

/// Two fits whose updates are within the rounding of the coordinates after 20 iterations, and
/// that then still drop an outlier.
#[test]
fn a_fit_that_creeps_goes_on() {
    let points = |xy: &[(f32, f32)]| -> Vec<Point2f> {
        xy.iter().map(|&(x, y)| Point2f::new(x, y)).collect()
    };
    let circle = points(&[
        (2393.0928, 2089.5364),
        (2384.1458, 2139.7097),
        (2364.6555, 2186.7373),
        (2334.6592, 2228.015),
        (2296.4734, 2261.8127),
        (2251.923, 2286.2385),
        (2202.8787, 2300.173),
        (2151.9338, 2302.845),
        (2101.7268, 2294.0796),
        (2054.5547, 2274.1458),
        (2013.1516, 2244.6177),
        (1979.4203, 2206.4033),
        (1955.1208, 2161.4773),
        (1941.0757, 2112.756),
    ]);
    let ellipse = points(&[
        (1564.4115, 1764.8994),
        (1517.4386, 1792.9946),
        (1456.0071, 1806.8215),
        (1386.7566, 1808.3829),
        (1337.1993, 1786.7196),
        (1290.839, 1755.9778),
        (1274.0083, 1717.5742),
        (1284.5319, 1678.9303),
        (1320.9924, 1648.8384),
        (1375.3899, 1624.231),
        (1436.1815, 1619.7168),
        (1504.0522, 1628.7355),
        (1554.6936, 1653.5476),
        (1584.9734, 1688.3866),
        (1587.6412, 1728.5197),
    ]);
    let cfg = |c| FitConfig {
        loss: RobustLoss::Tukey { c },
        ..Default::default()
    };
    let circle = fit_circle(&circle, &cfg(0.1345)).expect("a full circle");
    assert_eq!((circle.status, circle.n_used), (FitStatus::Converged, 10));
    assert!(
        (circle.model.center.y - 2075.681).abs() < 2e-3,
        "{circle:?}"
    );
    let ellipse = fit_ellipse(&ellipse, &cfg(0.269)).expect("a full ellipse");
    assert_eq!((ellipse.status, ellipse.n_used), (FitStatus::Converged, 9));
    let minor = ellipse.model.semi_minor();
    assert!((minor - 95.051).abs() < 2e-3, "{ellipse:?}");
}

#[test]
fn a_budget_of_no_iterations_converges_only_for_a_closed_form() {
    let truth = Ellipse2f {
        center: Point2f::new(50.0, 60.0),
        semi_axes: Vec2f::new(30.0, 20.0),
        angle: 0.0,
    };
    let pts = arc(&truth, 200.0, 0.2, 3);
    let shifted: Vec<Point2f> = pts.iter().map(|p| p + Vec2f::new(4.0, 5.0)).collect();
    for loss in LOSSES {
        let cfg = budget(0, loss);
        let closed = if loss == RobustLoss::None {
            FitStatus::Converged
        } else {
            FitStatus::NotConverged
        };
        // The points are a wide arc, so give the line a loss that keeps all of them.
        let line = match loss {
            RobustLoss::Tukey { .. } => RobustLoss::Tukey { c: 100.0 },
            other => other,
        };
        assert_eq!(fit_line(&pts, &budget(0, line)).unwrap().status, closed);
        let rigid = fit_rigid(&pts, &shifted, None, &cfg).unwrap();
        assert_eq!(rigid.fit.status, closed);
        for status in [
            fit_circle(&pts, &budget(0, line)).unwrap().status,
            fit_ellipse(&pts, &cfg).unwrap().status,
        ] {
            assert_eq!(status, FitStatus::NotConverged);
        }
    }
}

/// One step of an annealed loss is not a converged fit, however short it is.
#[test]
fn an_annealed_loss_has_not_converged_before_its_own_radius() {
    let line: Vec<Point2f> = (0..40)
        .map(|i| Point2f::new(i as f32, if i % 10 == 3 { 30.0 } else { 5.0 }))
        .collect();
    let cfg = |max_iters| budget(max_iters, RobustLoss::Tukey { c: 0.5 });
    let status = |n| fit_line(&line, &cfg(n)).map(|f| f.status);
    assert_eq!(status(1).ok(), Some(FitStatus::NotConverged));
    assert_eq!(status(40).ok(), Some(FitStatus::Converged));
}

/// Every fit refuses a setting that means nothing, and takes the ones that do.
#[test]
fn a_setting_without_meaning_is_an_error() {
    let pts: Vec<Point2f> = (0..24)
        .map(|i| {
            let (s, c) = (i as f32 * 0.26).sin_cos();
            Point2f::new(30.0 + 20.0 * c, 40.0 + 12.0 * s)
        })
        .collect();
    let fits = |cfg: FitConfig| {
        [
            fit_line(&pts, &cfg).err(),
            fit_circle(&pts, &cfg).err(),
            fit_ellipse(&pts, &cfg).err(),
            fit_rigid(&pts, &pts, None, &cfg).err(),
            fit_similarity(&pts, &pts, None, &cfg).err(),
        ]
    };
    let tol = |tol| FitConfig {
        tol,
        ..Default::default()
    };
    let ransac = |iters, inlier_tol| FitConfig {
        ransac: Some(RansacConfig {
            iters,
            inlier_tol,
            ..Default::default()
        }),
        ..Default::default()
    };
    let mut bad = vec![
        tol(f32::NAN),
        ransac(0, 1.0),
        ransac(10, f32::NAN),
        ransac(10, -1.0),
        budget(20, RobustLoss::Tukey { c: 0.0 }),
    ];
    for v in [f32::NAN, -1e-9, f32::NEG_INFINITY] {
        bad.push(budget(20, RobustLoss::Huber { k: v }));
        bad.push(budget(20, RobustLoss::Tukey { c: v }));
    }
    for cfg in bad {
        for (i, e) in fits(cfg).iter().enumerate() {
            let refused = matches!(e, Some(Error::InvalidConfig(_)));
            assert!(refused, "fit {i}, {cfg:?}: {e:?}");
        }
    }
    for loss in [
        RobustLoss::Huber { k: 0.0 },
        RobustLoss::Huber { k: f32::INFINITY },
        RobustLoss::Tukey { c: f32::INFINITY },
    ] {
        assert_eq!(fits(budget(20, loss)), [const { None }; 5], "{loss:?}");
    }
    // Below zero every iteration runs, as at 0.
    let circle = |t| fit_circle(&pts, &tol(t)).expect("a fit");
    assert_eq!(circle(-1.0), circle(0.0));
}
