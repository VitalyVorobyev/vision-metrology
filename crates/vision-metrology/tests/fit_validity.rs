//! Primitive fits away from friendly inputs: far from the origin, very small and very large,
//! on short arcs, contaminated, and with too few points left.
//!
//! Every case has a known truth. Distances to it are measured by [`true_distance`], a brute
//! search in `f64` that shares no code with the fitter.

use std::f64::consts::TAU;

use vision_metrology::fit::{
    FitConfig, RansacConfig, RobustLoss, fit_circle, fit_ellipse, fit_line,
};
use vision_metrology::{Ellipse2f, Error, Point2f};

/// Seeded generator for the noise; the tests must be reproducible.
struct Lcg(u64);

impl Lcg {
    /// Uniform in `[-1, 1)`.
    fn signed(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
}

#[derive(Debug, Clone, Copy)]
struct Truth {
    cx: f64,
    cy: f64,
    a: f64,
    b: f64,
    angle: f64,
}

impl Truth {
    fn at(&self, t: f64, off: f64) -> (f64, f64) {
        let (st, ct) = t.sin_cos();
        let (sa, ca) = self.angle.sin_cos();
        let (nx, ny) = (ct / self.a, st / self.b);
        let n = nx.hypot(ny);
        let (x, y) = (self.a * ct + off * nx / n, self.b * st + off * ny / n);
        (self.cx + x * ca - y * sa, self.cy + x * sa + y * ca)
    }

    /// `n` points over `extent_deg` of parameter from `start_deg`, displaced along the
    /// normal by up to `noise` px.
    fn arc(
        &self,
        n: usize,
        start_deg: f64,
        extent_deg: f64,
        noise: f64,
        seed: u64,
    ) -> Vec<Point2f> {
        let mut rng = Lcg(seed);
        let steps = if extent_deg >= 360.0 { n } else { n - 1 } as f64;
        (0..n)
            .map(|i| {
                let t = (start_deg + extent_deg * i as f64 / steps).to_radians();
                let (x, y) = self.at(t, noise * rng.signed());
                Point2f::new(x as f32, y as f32)
            })
            .collect()
    }
}

impl From<&Ellipse2f> for Truth {
    fn from(e: &Ellipse2f) -> Self {
        Self {
            cx: e.center.x as f64,
            cy: e.center.y as f64,
            a: e.semi_axes.x as f64,
            b: e.semi_axes.y as f64,
            angle: e.angle as f64,
        }
    }
}

/// Unsigned distance from `(x, y)` to the ellipse: a scan of its parameter, then a
/// golden-section search around the best sample.
fn true_distance(e: &Truth, (x, y): (f64, f64)) -> f64 {
    let d = |t: f64| {
        let (px, py) = e.at(t, 0.0);
        (px - x).hypot(py - y)
    };
    const N: usize = 720;
    let step = TAU / N as f64;
    let best = (0..N)
        .map(|i| i as f64 * step)
        .min_by(|&s, &t| d(s).total_cmp(&d(t)))
        .expect("samples");
    let (mut lo, mut hi) = (best - step, best + step);
    let g = 0.618_033_988_749_895;
    for _ in 0..60 {
        let (m, n) = (hi - g * (hi - lo), lo + g * (hi - lo));
        if d(m) < d(n) { hi = n } else { lo = m }
    }
    d(0.5 * (lo + hi))
}

/// Largest error of centre and semi-axes, in px.
fn param_error(e: &Ellipse2f, t: &Truth) -> f64 {
    let c = (e.center.x as f64 - t.cx).hypot(e.center.y as f64 - t.cy);
    c.max((e.semi_major() as f64 - t.a).abs())
        .max((e.semi_minor() as f64 - t.b).abs())
}

/// Largest distance from the true arc to the fitted ellipse.
fn arc_error(e: &Ellipse2f, t: &Truth, start_deg: f64, extent_deg: f64) -> f64 {
    let e = Truth::from(e);
    (0..=40)
        .map(|i| t.at((start_deg + extent_deg * i as f64 / 40.0).to_radians(), 0.0))
        .map(|p| true_distance(&e, p))
        .fold(0.0, f64::max)
}

fn robust(loss: RobustLoss) -> FitConfig {
    FitConfig {
        loss,
        ..FitConfig::default()
    }
}

const SHIFTS: [(f64, f64); 3] = [(0.0, 0.0), (8000.0, 6000.0), (-8000.0, 300.0)];

/// Exact points, so the only error is the `f32` rounding of the input: at 8000 px one step is
/// 4.9e-4 px, at the origin under 2.5e-4 px for every size here.
#[test]
fn ellipse_is_recovered_at_any_position_and_size() {
    for (cx, cy) in SHIFTS {
        for a in [5.0, 30.0, 300.0, 1000.0, 3000.0] {
            for ratio in [1.0, 2.0, 5.0] {
                for (start, extent) in [(20.0, 60.0), (20.0, 120.0), (0.0, 360.0)] {
                    let t = Truth {
                        cx,
                        cy,
                        a,
                        b: a / ratio,
                        angle: 0.5,
                    };
                    let pts = t.arc(60, start, extent, 0.0, 0);
                    let what = format!("{t:?} arc {extent}");
                    let fit = fit_ellipse(&pts, &FitConfig::default())
                        .unwrap_or_else(|e| panic!("{what}: {e}"));
                    let on_arc = arc_error(&fit.model, &t, start, extent);
                    assert!(on_arc < 1.5e-3, "{what}: {on_arc} px off the arc");
                    assert!(fit.max_dev < 1.5e-3, "{what}: max_dev {}", fit.max_dev);
                    // A 60 degree arc multiplies the rounding of its points a
                    // thousandfold; the wider ones pin the parameters.
                    let tol = match extent as u32 {
                        360 => 1.5e-3,
                        120 => 0.03,
                        _ => 1.0,
                    };
                    let err = param_error(&fit.model, &t);
                    assert!(err < tol, "{what}: parameters off by {err} px");
                }
            }
        }
    }
}

/// On a noisy partial arc the algebraic fit shrinks the ellipse. The refined one is centred on
/// the truth: the median error over many trials is a small part of their spread.
#[test]
fn partial_arcs_are_not_biased() {
    for (cx, cy) in [(300.0, 200.0), (8000.0, 6000.0)] {
        for (b, extent, start_bias, tol) in [
            (80.0, 120.0, 0.5, 0.15),
            (50.0, 120.0, 1.0, 0.15),
            (20.0, 120.0, 4.0, 0.4),
            (50.0, 90.0, 8.0, 0.6),
        ] {
            let t = Truth {
                cx,
                cy,
                a: 100.0,
                b,
                angle: 0.5,
            };
            let median = |max_iters| {
                let cfg = FitConfig {
                    max_iters,
                    ..FitConfig::default()
                };
                let mut errs: Vec<f64> = (0..200)
                    .map(|k| {
                        // Uniform noise of 0.17 px RMS.
                        let pts = t.arc(60, 40.0 * k as f64, extent, 0.3, k);
                        let fit = fit_ellipse(&pts, &cfg).expect("fits");
                        fit.model.semi_major() as f64 - t.a
                    })
                    .collect();
                errs.sort_by(f64::total_cmp);
                errs[errs.len() / 2]
            };
            let (start, refined) = (median(0), median(20));
            let what = format!("{t:?} arc {extent}: start {start}, refined {refined}");
            assert!(start < -start_bias, "the start is biased, {what}");
            assert!(refined.abs() < tol, "{what}");
        }
    }
}

/// When noise bends the best curve open there is no best ellipse. The result stays one whose
/// `f32` parameters still hold the curve.
#[test]
fn an_open_curve_gives_a_bounded_ellipse() {
    let parabola: Vec<Point2f> = (-20i32..=20)
        .map(|i| {
            // Noise, or the algebraic start would already be the parabola.
            let noise = 0.1 * (i * 7 % 5) as f32;
            Point2f::new(400.0 + i as f32, 300.0 + 0.02 * (i * i) as f32 + noise)
        })
        .collect();
    let n = parabola.len() as f64;
    let mean_y = parabola.iter().map(|p| p.y as f64).sum::<f64>() / n;
    let spread = (parabola
        .iter()
        .map(|p| (p.x as f64 - 400.0).powi(2) + (p.y as f64 - mean_y).powi(2))
        .sum::<f64>()
        / n)
        .sqrt();
    let run = |max_iters| {
        let cfg = FitConfig {
            max_iters,
            ..FitConfig::default()
        };
        fit_ellipse(&parabola, &cfg).expect("fits")
    };
    let start = run(0);
    for fit in [run(20), run(500)] {
        let a = fit.model.semi_major() as f64;
        assert!(a > 50.0 * spread, "{a} px is no open curve");
        assert!(a <= 100.0 * spread * 1.0001, "{a} px, spread {spread}");
        assert!(fit.rms <= start.rms, "{} above {}", fit.rms, start.rms);
    }
}

/// Collinear is a shape, not a size: a circle fits in any units, with and without RANSAC, and
/// points on a line do not.
#[test]
fn circles_of_any_size_fit_and_lines_do_not() {
    for r in [1e-4, 1e-3, 1.0, 3000.0] {
        for (cx, cy) in [(0.0, 0.0), (3.0 * r, -2.0 * r)] {
            let t = Truth {
                cx,
                cy,
                a: r,
                b: r,
                angle: 0.0,
            };
            let ransac = RansacConfig {
                inlier_tol: 0.01 * r as f32,
                min_inliers: 30,
                ..RansacConfig::default()
            };
            for ransac in [None, Some(ransac)] {
                let cfg = FitConfig {
                    ransac,
                    ..FitConfig::default()
                };
                let fit = fit_circle(&t.arc(40, 0.0, 200.0, 0.0, 0), &cfg)
                    .unwrap_or_else(|e| panic!("{t:?}: {e}"));
                assert!((fit.model.radius as f64 - r).abs() < 1e-5 * r, "{fit:?}");

                let s = r as f32;
                for (dx, dy) in [(1.0f32, 0.0f32), (0.0, 1.0), (1.0, 1.0), (0.5, -0.25)] {
                    let line: Vec<Point2f> = (0..40)
                        .map(|i| Point2f::new(dx * s * i as f32, dy * s * i as f32))
                        .collect();
                    let r = fit_circle(&line, &cfg);
                    assert!(r.is_err(), "{s}*({dx}, {dy}): {r:?}");
                }
            }
        }
    }
}

/// The other side: an arc whose sagitta is ten roundings of its coordinates is an arc.
#[test]
fn shallow_arcs_above_the_rounding_still_fit() {
    for (cx, cy) in [(0.0, 0.0), (640.0, 480.0), (8000.0, 6000.0)] {
        for chord in [10.0, 300.0, 2000.0] {
            for start in [0.0f64, 0.6, 1.5, 2.9] {
                let magnitude = f64::max(cx, cy) + chord;
                let sagitta = 10.0 * magnitude * f32::EPSILON as f64;
                let r = chord * chord / (8.0 * sagitta);
                let half = 0.5 * chord / r;
                // On the arc's middle, so that the coordinates stay of that magnitude; the
                // difference of cosines without cancellation.
                let pts: Vec<Point2f> = (0..60)
                    .map(|i| half * (i as f64 / 29.5 - 1.0))
                    .map(|t| (r * t.sin(), -2.0 * r * (0.5 * t).sin().powi(2)))
                    .map(|(u, v)| {
                        let (s, c) = start.sin_cos();
                        Point2f::new((cx + u * c - v * s) as f32, (cy + u * s + v * c) as f32)
                    })
                    .collect();
                let fit = fit_circle(&pts, &FitConfig::default()).unwrap_or_else(|e| {
                    panic!("({cx}, {cy}), chord {chord}, angle {start}, r {r}: {e}")
                });
                let ratio = fit.model.radius as f64 / r;
                assert!(
                    (0.8..1.25).contains(&ratio),
                    "({cx}, {cy}), chord {chord}, angle {start}: radius {} of {r}",
                    fit.model.radius
                );
            }
        }
    }
}

/// Outliers: Huber limits their pull, Tukey removes it.
#[test]
fn robust_losses_resist_outliers_on_an_ellipse() {
    for (cx, cy) in SHIFTS {
        for (a, ratio) in [(60.0, 1.5), (60.0, 4.0), (1500.0, 2.0)] {
            let t = Truth {
                cx,
                cy,
                a,
                b: a / ratio,
                angle: 0.9,
            };
            let mut pts = t.arc(80, 0.0, 360.0, 0.1, 3);
            // Six gross outliers, up to a semi-minor axis away.
            let gross = [4usize, 17, 18, 40, 55, 71];
            for (k, &i) in gross.iter().enumerate() {
                let off = t.b * (0.3 + 0.12 * k as f64);
                let (x, y) = t.at(i as f64 / 80.0 * TAU, off);
                pts[i] = Point2f::new(x as f32, y as f32);
            }
            let run = |loss| {
                let cfg = FitConfig {
                    max_iters: 60,
                    ..robust(loss)
                };
                fit_ellipse(&pts, &cfg).unwrap_or_else(|e| panic!("{t:?} {loss:?}: {e}"))
            };
            let plain = param_error(&run(RobustLoss::None).model, &t);
            let huber = run(RobustLoss::Huber { k: 0.2 });
            let tukey = run(RobustLoss::Tukey { c: 1.0 });
            let (h, k) = (param_error(&huber.model, &t), param_error(&tukey.model, &t));
            assert!(
                plain > 0.05 * t.b,
                "{t:?}: the outliers must matter, {plain}"
            );
            assert!(h < 0.1 * plain, "{t:?}: Huber error {h}, plain {plain}");
            assert_eq!(huber.n_used, 80, "Huber discards no point");
            assert!(k < 0.06, "{t:?}: Tukey error {k}");
            assert_eq!(tukey.n_used, 74, "{t:?}: Tukey drops exactly the outliers");
            assert!(gross.iter().all(|&i| !tukey.inliers.contains(&(i as u32))));
            assert!(tukey.max_dev < 0.2, "{t:?}: {}", tukey.max_dev);
        }
    }
}

/// RANSAC works at any position too, with a majority of the points on the curve.
#[test]
fn ellipse_ransac_works_far_from_the_origin() {
    for (cx, cy) in SHIFTS {
        for a in [10.0, 200.0, 3000.0] {
            let t = Truth {
                cx,
                cy,
                a,
                b: 0.6 * a,
                angle: 1.1,
            };
            let mut pts = t.arc(60, 0.0, 200.0, 0.1, 5);
            let mut rng = Lcg(9);
            for _ in 0..25 {
                let (x, y) = (cx + a * rng.signed(), cy + a * rng.signed());
                pts.push(Point2f::new(x as f32, y as f32));
            }
            let cfg = FitConfig {
                loss: RobustLoss::Tukey { c: 0.5 },
                ransac: Some(RansacConfig {
                    iters: 1000,
                    inlier_tol: 0.3,
                    min_inliers: 40,
                    seed: 1,
                }),
                ..FitConfig::default()
            };
            let fit = fit_ellipse(&pts, &cfg).unwrap_or_else(|e| panic!("{t:?}: {e}"));
            let err = arc_error(&fit.model, &t, 0.0, 200.0);
            assert!(err < 0.15, "{t:?}: {err} px off the arc");
            assert!((55..=64).contains(&fit.n_used), "{t:?}: {}", fit.n_used);
        }
    }
}

/// Finite points at the end of `f32`: an error, or numbers that are finite.
#[test]
fn residuals_that_overflow_are_not_reported() {
    let dirs = [
        (1.0, 0.0),
        (-1.0, 0.0),
        (0.0, 1.0),
        (0.0, -1.0),
        (0.7, 0.7),
        (-0.7, 0.71),
    ];
    let pts = dirs.map(|(x, y): (f32, f32)| Point2f::new(3e38 * x, 3e38 * y));
    let cfg = FitConfig::default();
    let line = fit_line(&pts, &cfg);
    assert!(matches!(line, Err(Error::Degenerate(_))), "{line:?}");
    let circle = fit_circle(&pts, &cfg).expect("a circle");
    let ellipse = fit_ellipse(&pts, &cfg).expect("an ellipse");
    for v in [circle.rms, circle.max_dev, ellipse.rms, ellipse.max_dev] {
        assert!(v.is_finite() && v > 0.0, "{v}");
    }
}

/// Far from the origin, `f32` rounds small steps away. The points left on one place have no
/// spread to divide by, and the fit must say so rather than search without end.
#[test]
fn points_that_rounding_puts_on_one_place_are_no_ellipse() {
    let pts: Vec<Point2f> = (0..40)
        .map(|i| 1e-6 * f64::from(i))
        .map(|t| Point2f::new((8000.0 + t) as f32, (6000.0 + 0.3 * t) as f32))
        .collect();
    assert!(pts.iter().all(|p| *p == pts[0]));
    for ransac in [None, Some(RansacConfig::default())] {
        let cfg = FitConfig {
            ransac,
            ..FitConfig::default()
        };
        let r = fit_ellipse(&pts, &cfg);
        assert!(matches!(r, Err(Error::Degenerate(_))), "{r:?}");
    }
}

/// A loss that leaves no point, or fewer than the model needs, has fitted nothing. Every point but
/// the last one or two sits 1 px off the shape that `max_iters: 0` returns.
#[test]
fn too_few_surviving_points_are_an_error() {
    let mut line: Vec<Point2f> = (0..40)
        .map(|i| Point2f::new(i as f32, if (i / 2) % 2 == 0 { 1.0 } else { -1.0 }))
        .collect();
    let mut ring: Vec<Point2f> = (0..40)
        .map(|i| {
            let r = if i % 2 == 0 { 21.0 } else { 19.0f64 };
            let t = i as f64 / 40.0 * TAU;
            Point2f::new((r * t.cos()) as f32, (r * t.sin()) as f32)
        })
        .collect();
    let fit = |c| FitConfig {
        max_iters: 0,
        ..robust(RobustLoss::Tukey { c })
    };
    let none = fit_ellipse(&ring, &fit(0.3));
    assert!(matches!(none, Err(Error::Degenerate(_))), "{none:?}");
    line.push(Point2f::new(19.5, 0.0));
    ring.extend([Point2f::new(20.0, 0.0), Point2f::new(-20.0, 0.0)]);
    assert_eq!(fit_line(&line, &fit(3.0)).expect("fits").n_used, 41);
    assert_eq!(fit_circle(&ring, &fit(3.0)).expect("fits").n_used, 42);
    for r in [
        fit_line(&line, &fit(0.5)).map(|f| f.n_used),
        fit_circle(&ring, &fit(0.5)).map(|f| f.n_used),
    ] {
        assert!(matches!(r, Err(Error::Degenerate(_))), "{r:?}");
    }
}

/// A line passes through any two points, so two that agree with it alone say nothing.
#[test]
fn two_of_four_points_on_an_arc_are_not_a_robust_line() {
    let pts = [0.0f32, 0.6, 1.2, 1.8].map(|a| Point2f::new(50.0 * a.cos(), 50.0 * a.sin()));
    let cfg = FitConfig {
        loss: RobustLoss::Tukey { c: 0.2 },
        ..FitConfig::default()
    };
    let r = fit_line(&pts, &cfg);
    assert!(matches!(r, Err(Error::Degenerate(_))), "{r:?}");
}
