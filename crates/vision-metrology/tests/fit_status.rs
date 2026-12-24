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
    println!("converged, not converged, axis limit: {counts:?}");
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

/// The default budget is long enough for robust lines through points with outliers. It changes
/// nothing for a fit that 20 iterations settle, also far from the origin, where rounding keeps
/// the updates above `tol`.
#[test]
fn a_longer_budget_changes_only_the_fits_that_need_it() {
    let mut rng = Lcg(11);
    let (mut late, mut never, mut rounded) = (0, 0, 0);
    for case in 0..1200 {
        let shift = [0.0f32, 600.0, 2500.0][case % 3];
        let turn = 3.2 * rng.signed();
        let along = Vec2f::new(turn.cos(), turn.sin());
        let across = Vec2f::new(-along.y, along.x);
        let from = Point2f::new(300.0 + shift, 200.0 - shift);
        let pts: Vec<Point2f> = (0..16)
            .map(|i| {
                let off = if i % 5 == 1 { 4.0 } else { 0.1 };
                from + along * (6.0 * i as f32) + across * (off * rng.signed())
            })
            .collect();
        let loss = [
            RobustLoss::Tukey { c: 0.3 },
            RobustLoss::Huber { k: 0.1 },
            RobustLoss::None,
        ][case / 3 % 3];
        let short = fit_line(&pts, &budget(20, loss)).expect("points on a line");
        let default = FitConfig {
            loss,
            ..Default::default()
        };
        let long = fit_line(&pts, &default).expect("points on a line");
        if short.status == FitStatus::Converged {
            assert_eq!(short, long, "{case}");
            // Without a tolerance every iteration runs, as the documentation says.
            let all = FitConfig {
                tol: 0.0,
                ..default
            };
            let all = fit_line(&pts, &all).expect("points on a line");
            rounded += usize::from(all.model != long.model);
        } else {
            late += 1;
            never += usize::from(long.status == FitStatus::NotConverged);
        }
    }
    println!("over 20 iterations: {late}, over 100: {never}; moved by rounding: {rounded}");
    assert!(late > 10 && rounded > 10, "{late} {rounded}");
    assert!(10 * never <= late, "{never} of {late}");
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

#[test]
fn a_ransac_setting_without_meaning_is_an_error() {
    let pts: Vec<Point2f> = (0..20)
        .map(|i| {
            let (s, c) = (i as f32 * 0.3).sin_cos();
            Point2f::new(20.0 * c, 20.0 * s)
        })
        .collect();
    let good = RansacConfig::default();
    for bad in [
        RansacConfig { iters: 0, ..good },
        RansacConfig {
            inlier_tol: f32::NAN,
            ..good
        },
        RansacConfig {
            inlier_tol: -1.0,
            ..good
        },
    ] {
        let cfg = FitConfig {
            ransac: Some(bad),
            ..Default::default()
        };
        for error in [
            fit_line(&pts, &cfg).err(),
            fit_circle(&pts, &cfg).err(),
            fit_ellipse(&pts, &cfg).err(),
            fit_rigid(&pts, &pts, None, &cfg).err(),
            fit_similarity(&pts, &pts, None, &cfg).err(),
        ] {
            assert!(matches!(error, Some(Error::InvalidConfig(_))), "{error:?}");
        }
    }
}
