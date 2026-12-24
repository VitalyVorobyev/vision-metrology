//! When a fit states a covariance and when it does not, and what `extent` and the known
//! features return. Whether the numbers are right is in the accuracy suite.
#![cfg(feature = "fit")]

use nalgebra::{Matrix2, Matrix3};
use vision_metrology::fit::{
    Fit, FitConfig, RansacConfig, RobustLoss, fit_circle, fit_ellipse, fit_line,
};
use vision_metrology::{Circle2f, Error, Line2f, Point2f, Vec2f};

/// `n` points on `y = 5`, 10 px apart, alternately 0.1 px above and below in pairs.
fn edge(n: usize) -> Vec<Point2f> {
    (0..n)
        .map(|i| Point2f::new(10.0 * i as f32, if i % 4 < 2 { 5.1 } else { 4.9 }))
        .collect()
}

fn ring(n: usize, a: f32, b: f32, noise: f32) -> Vec<Point2f> {
    (0..n)
        .map(|i| {
            let (s, c) = (std::f32::consts::TAU * i as f32 / n as f32).sin_cos();
            let d = if i % 4 < 2 { noise } else { -noise };
            Point2f::new(50.0 + (a + d) * c, 60.0 + (b + d) * s)
        })
        .collect()
}

fn tukey(c: f32) -> FitConfig {
    FitConfig {
        loss: RobustLoss::Tukey { c },
        ..FitConfig::default()
    }
}

/// The closed form for evenly spaced points: the variance of a point over `n`, and over the
/// scatter along the line.
#[test]
fn a_line_covariance_is_the_textbook_one() {
    let pts = edge(40);
    let fit = fit_line(&pts, &FitConfig::default()).unwrap();
    let c = fit.covariance().unwrap();
    let var = 40.0 * f64::from(fit.rms).powi(2) / 38.0;
    let mean = 195.0;
    let scatter: f64 = pts.iter().map(|p| (f64::from(p.x) - mean).powi(2)).sum();
    assert!((c[(1, 1)] / (var / 40.0) - 1.0).abs() < 1e-5, "{c}");
    assert!((c[(0, 0)] / (var / scatter) - 1.0).abs() < 1e-5, "{c}");
    assert_eq!(c[(0, 1)], 0.0);
    assert!((fit.point_sigma().unwrap() - var.sqrt()).abs() < 1e-6);
}

/// With a robust loss: `n/(n − p) · K · Σw · Σψ² / (Σψ′)²` over `N = Σw J Jᵀ`, written out from
/// the residuals, and unlike what the weighted residuals alone state.
#[test]
fn a_robust_loss_widens_the_covariance() {
    let pts: Vec<Point2f> = (0..24)
        .map(|i| {
            let d = [0.02, -0.12, -0.02, 0.07, 0.12, -0.07][i % 6];
            Point2f::new(10.0 * i as f32, 5.0 + d)
        })
        .collect();
    for loss in [RobustLoss::Tukey { c: 0.35 }, RobustLoss::Huber { k: 0.05 }] {
        let cfg = FitConfig {
            loss,
            max_iters: 200,
            ..FitConfig::default()
        };
        let fit = fit_line(&pts, &cfg).unwrap();
        let (p, d) = (fit.model.p, fit.model.dir);
        // Weight, influence and its slope at a residual.
        let at = |r: f64| match loss {
            RobustLoss::Tukey { c } => {
                let u = (r / f64::from(c)).powi(2);
                let w = (1.0 - u).powi(2);
                (w, w * r, (1.0 - u) * (1.0 - 5.0 * u))
            }
            RobustLoss::Huber { k } if r.abs() > f64::from(k) => {
                let w = f64::from(k) / r.abs();
                (w, w * r, 0.0)
            }
            _ => (1.0, r, 1.0),
        };
        let mut sum = [0.0; 5];
        for q in &pts {
            let r = f64::from(q.y - p.y) * f64::from(d.x) - f64::from(q.x - p.x) * f64::from(d.y);
            let (w, psi, slope) = at(r);
            for (s, v) in sum
                .iter_mut()
                .zip([w, psi * psi, slope, slope * slope, w * r * r])
            {
                *s += v;
            }
        }
        let [w, square, slope, slope_sq, naive] = sum;
        let n = pts.len() as f64;
        let k = 1.0 + 2.0 / n * (n * slope_sq / (slope * slope) - 1.0);
        let want = n / (n - 2.0) * k * square / (slope * slope);
        let got = fit.covariance().unwrap()[(1, 1)];
        assert!(
            (got / want - 1.0).abs() < 1e-3,
            "{loss:?}: {got}, not {want}"
        );
        assert!(
            (got / (naive / (n - 2.0) / w) - 1.0).abs() > 0.1,
            "{loss:?}"
        );
    }
}

/// Full circle: `cx` and `cy` vary by `2σ²/n`, the radius by `σ²/n`.
#[test]
fn a_circle_covariance_is_the_textbook_one() {
    let fit = fit_circle(&ring(64, 30.0, 30.0, 0.05), &FitConfig::default()).unwrap();
    let c = fit.covariance().unwrap() * (64.0 / fit.point_sigma().unwrap().powi(2));
    let expected = Matrix3::from_diagonal(&nalgebra::Vector3::new(2.0, 2.0, 1.0));
    assert!((c - expected).amax() < 2e-3, "{c}");
}

#[test]
fn as_many_points_as_parameters_have_no_covariance_until_sigma_is_given() {
    let cfg = FitConfig::default();
    let line = fit_line(&edge(2), &cfg).unwrap();
    assert_eq!((line.covariance(), line.point_sigma()), (None, None));
    let c = line.with_point_sigma(0.2).unwrap().covariance().unwrap();
    // Two points 10 px apart.
    assert!((c[(1, 1)] - 0.02).abs() < 1e-9, "{c}");
    assert!((c[(0, 0)] - 0.04 / 50.0).abs() < 1e-7, "{c}");

    let circle = fit_circle(&ring(3, 30.0, 30.0, 0.0), &cfg).unwrap();
    assert_eq!(circle.covariance(), None);
    let ellipse = fit_ellipse(&ring(5, 30.0, 20.0, 0.0), &cfg).unwrap();
    assert_eq!(ellipse.covariance(), None);
    assert!(
        ellipse
            .with_point_sigma(0.1)
            .unwrap()
            .covariance()
            .is_some()
    );
}

#[test]
fn a_bad_point_sigma_is_refused() {
    let fit = fit_line(&edge(8), &FitConfig::default()).unwrap();
    for sigma in [-1.0, f64::NAN, f64::INFINITY] {
        let got = fit.clone().with_point_sigma(sigma);
        assert!(matches!(got, Err(Error::InvalidConfig(_))), "{sigma}");
    }
    let exact = fit.with_point_sigma(0.0).unwrap().covariance();
    assert_eq!(exact, Some(Matrix2::zeros()));
}

#[test]
fn a_fit_that_did_not_converge_has_no_covariance() {
    let mut pts = ring(24, 30.0, 30.0, 0.3);
    pts[3].x += 6.0;
    let cfg = FitConfig {
        max_iters: 1,
        ..tukey(1.0)
    };
    let fit = fit_circle(&pts, &cfg).unwrap();
    assert_ne!(fit.status, vision_metrology::fit::FitStatus::Converged);
    assert_eq!(fit.covariance(), None);
}

/// A circle has no major axis. The rest is that of the circle.
#[test]
fn an_ellipse_with_equal_axes_has_no_angle() {
    let fit = fit_ellipse(&ring(32, 30.0, 30.0, 0.0), &FitConfig::default())
        .unwrap()
        .with_point_sigma(0.1)
        .unwrap();
    let c = fit.covariance().unwrap();
    assert!(c[(4, 4)] > 1.0, "{c}");
    for i in 0..4 {
        assert!(c[(i, i)] > 0.0 && c[(i, i)] < 0.01, "{c}");
        assert!(!c[(i, 4)].is_nan(), "{c}");
    }
}

/// It moves with the points: far from the origin, turned a quarter, and in other units.
#[test]
fn the_covariance_follows_the_frame() {
    let pts = ring(40, 30.0, 30.0, 0.1)[..22].to_vec();
    let cfg = tukey(1.0);
    let base = fit_circle(&pts, &cfg).unwrap().covariance().unwrap();
    let moved = |f: &dyn Fn(Point2f) -> Point2f, cfg: &FitConfig| {
        let pts: Vec<Point2f> = pts.iter().map(|&p| f(p)).collect();
        fit_circle(&pts, cfg).unwrap().covariance().unwrap()
    };
    let near = |a: Matrix3<f64>, b: Matrix3<f64>, what: &str| {
        assert!((a - b).amax() < 0.02 * b.amax(), "{what}: {a}{b}");
    };
    near(
        moved(&|p| Point2f::new(p.x + 4000.0, p.y + 2000.0), &cfg),
        base,
        "shifted",
    );
    let turned = moved(&|p| Point2f::new(-p.y, p.x), &cfg);
    let turn = Matrix3::new(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
    near(turned, turn * base * turn.transpose(), "turned");
    let k = 0.05f32;
    let small = FitConfig {
        tol: cfg.tol * k,
        ..tukey(k)
    };
    let scaled = moved(&|p| Point2f::new(p.x * k, p.y * k), &small);
    near(scaled / f64::from(k * k), base, "scaled");
}

/// Over the points that were used, not over an outlier past the end.
#[test]
fn the_extent_is_that_of_the_points_used() {
    let mut pts = edge(20);
    let fit = fit_line(&pts, &FitConfig::default()).unwrap();
    let (lo, hi) = fit.extent();
    assert!((lo + 95.0).abs() < 1e-3 && (hi - 95.0).abs() < 1e-3);
    pts.push(Point2f::new(300.0, 40.0));
    let ransac = FitConfig {
        ransac: Some(RansacConfig::default()),
        ..FitConfig::default()
    };
    for cfg in [tukey(0.6), ransac] {
        let fit = fit_line(&pts, &cfg).unwrap();
        let (lo, hi) = fit.extent();
        assert!((hi - lo - 190.0).abs() < 0.01, "{cfg:?}: {lo} to {hi}");
    }
}

#[test]
fn a_known_feature_returns_what_it_was_given() {
    let model = Line2f {
        p: Point2f::new(1.0, 2.0),
        dir: Vec2f::new(0.0, 4.0),
    };
    let cov = Matrix2::new(1e-6, 1e-5, 1e-5, 0.01);
    let fit = Fit::<Line2f>::known(model, (-3.0, 5.0), Some(cov)).unwrap();
    assert_eq!(fit.model.dir, Vec2f::new(0.0, 1.0));
    assert_eq!((fit.extent(), fit.covariance()), ((-3.0, 5.0), Some(cov)));
    assert_eq!((fit.n_used, fit.rms), (0, 0.0));
    let circle = Circle2f {
        center: Point2f::new(1.0, 2.0),
        radius: 3.0,
    };
    let fit = Fit::<Circle2f>::known(circle, None).unwrap();
    assert_eq!((fit.model, fit.covariance()), (circle, None));

    let line = |model, extent, cov| Fit::<Line2f>::known(model, extent, cov).is_err();
    let no_dir = Line2f {
        dir: Vec2f::zeros(),
        ..model
    };
    assert!(line(no_dir, (0.0, 1.0), None));
    assert!(line(model, (1.0, 0.0), None));
    assert!(line(model, (f64::NAN, 1.0), None));
    assert!(line(model, (0.0, 1.0), Some(-cov)));
    // A correlation of 10, and a matrix that is not symmetric.
    let off = |a, b| Some(Matrix2::new(1e-6, a, b, 0.01));
    assert!(line(model, (0.0, 1.0), off(1e-3, 1e-3)));
    assert!(line(model, (0.0, 1.0), off(1e-5, 0.0)));
    let circle = |c| Fit::<Circle2f>::known(c, None).is_err();
    assert!(circle(Circle2f {
        radius: 0.0,
        ..fit.model
    }));
    assert!(circle(Circle2f {
        radius: f32::NAN,
        ..fit.model
    }));
}
