//! Primitive fits away from friendly inputs: far from the origin, very small and very large,
//! on short arcs, contaminated, and with non-finite points.
//!
//! Every case has a known truth. Distances to it are measured by [`true_distance`], a brute
//! search in `f64` that shares no code with the fitter.

use std::f64::consts::TAU;

use vision_metrology::fit::{
    Fit, FitConfig, RansacConfig, RobustLoss, fit_circle, fit_ellipse, fit_line, fit_rigid,
    fit_similarity,
};
use vision_metrology::{Ellipse2f, Error, Point2f, Vec2f};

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

/// The refinement minimises the reported residual, so it can only lower it.
#[test]
fn refinement_never_raises_the_residual() {
    let mut gain = (0.0f64, 0);
    for (cx, cy) in SHIFTS {
        for a in [5.0, 60.0, 1000.0, 3000.0] {
            for ratio in [1.0, 2.0, 5.0] {
                for extent in [60.0, 120.0, 360.0] {
                    for seed in 0..10 {
                        let t = Truth {
                            cx,
                            cy,
                            a,
                            b: a / ratio,
                            angle: -0.8,
                        };
                        let noise = 0.01 * t.b;
                        let pts = t.arc(50, 35.0 * seed as f64, extent, noise, seed);
                        let run = |max_iters| {
                            let cfg = FitConfig {
                                max_iters,
                                ..FitConfig::default()
                            };
                            fit_ellipse(&pts, &cfg)
                                .unwrap_or_else(|e| panic!("{t:?} arc {extent} seed {seed}: {e}"))
                        };
                        let (start, refined) = (run(0), run(20));
                        // The model is rounded to `f32` after the refinement.
                        let slack = 1.0 + 1e-5;
                        assert!(
                            refined.rms <= start.rms * slack,
                            "{t:?} arc {extent} seed {seed}: rms {} above the start's {}",
                            refined.rms,
                            start.rms
                        );
                        gain.0 += (1.0 - refined.rms / start.rms) as f64;
                        gain.1 += 1;
                    }
                }
            }
        }
    }
    let mean = gain.0 / gain.1 as f64;
    assert!(
        mean > 1e-3,
        "the refinement changed nothing: mean gain {mean}"
    );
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

/// The default budget reaches the least-squares optimum on short arcs too, where centre and
/// axes trade against each other along a curved valley.
#[test]
fn short_arcs_converge_within_the_default_budget() {
    let mut open = 0;
    for b in [80.0, 50.0, 20.0] {
        for extent in [45.0, 60.0] {
            for seed in 0..50 {
                let t = Truth {
                    cx: 700.0,
                    cy: 300.0,
                    a: 100.0,
                    b,
                    angle: 0.5,
                };
                let pts = t.arc(60, 37.0 * seed as f64, extent, 0.05, seed);
                let run = |max_iters| {
                    let cfg = FitConfig {
                        max_iters,
                        ..FitConfig::default()
                    };
                    fit_ellipse(&pts, &cfg).expect("fits")
                };
                let (short, long) = (run(20), run(2000));
                // A few of the flattest arcs have no best ellipse at all.
                if long.model.semi_major() > 1000.0 {
                    open += 1;
                    continue;
                }
                let what = format!("{t:?} arc {extent} seed {seed}");
                assert!(
                    short.rms <= long.rms * (1.0 + 1e-5),
                    "{what}: rms {} above the optimum {}",
                    short.rms,
                    long.rms
                );
                let moved = (short.model.semi_axes - long.model.semi_axes).norm();
                assert!(moved < 0.02, "{what}: axes {moved} px short of the optimum");
            }
        }
    }
    assert!(open <= 6, "{open} of 300 arcs have no optimum");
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

/// A Tukey radius far above every residual is least squares, not a reason to fall back to
/// the unrefined start.
#[test]
fn a_wide_tukey_radius_still_refines() {
    for (scale, noise, c) in [
        (1.0, 0.3, f32::INFINITY),
        (1.0, 0.3, 1e7),
        (1e-4, 1e-6, 30.0),
    ] {
        for seed in 0..100 {
            let t = Truth {
                cx: 0.0,
                cy: 0.0,
                a: 100.0 * scale,
                b: 50.0 * scale,
                angle: 0.5,
            };
            let pts = t.arc(60, 37.0 * seed as f64, 120.0, noise, seed);
            let run = |loss| {
                let cfg = FitConfig {
                    tol: 1e-4 * scale as f32,
                    ..robust(loss)
                };
                fit_ellipse(&pts, &cfg).expect("fits")
            };
            let (plain, tukey) = (run(RobustLoss::None), run(RobustLoss::Tukey { c }));
            let gap = (plain.model.semi_axes - tukey.model.semi_axes).norm() as f64;
            assert!(gap < 1e-3 * scale, "c {c}, seed {seed}: axes {gap} apart");
            assert_eq!(tukey.n_used, 60);
        }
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

/// `f32` rounding bends a sloped line. Neither a circle nor an ellipse may fit that bend,
/// however fine or far away the line is.
#[test]
fn sloped_lines_are_neither_circles_nor_ellipses() {
    for slope in [0.0, 0.01, 0.3, 0.37, 1.0 / 3.0, 1.0, 1.7, 30.0] {
        for step in [1e-5, 1e-3, 0.1, 1.1, 70.0] {
            for (x0, y0) in [(0.0, 0.0), (0.0, 1.3), (640.0, -480.0), (8000.0, 6000.0)] {
                for n in [5, 40, 300] {
                    for swap in [false, true] {
                        let pts: Vec<Point2f> = (0..n)
                            .map(|i| i as f64 * step)
                            .map(|t| ((x0 + t) as f32, (y0 + slope * t) as f32))
                            .map(|(u, v)| if swap { (v, u) } else { (u, v) })
                            .map(|(u, v)| Point2f::new(u, v))
                            .collect();
                        let ransac = RansacConfig {
                            iters: 50,
                            inlier_tol: 0.1 * step as f32,
                            ..RansacConfig::default()
                        };
                        for ransac in [None, Some(ransac)] {
                            let cfg = FitConfig {
                                ransac,
                                ..FitConfig::default()
                            };
                            let what = format!(
                                "({x0}, {y0}), slope {slope}, {n} steps of {step}, swap {swap}, \
                                 RANSAC {}",
                                ransac.is_some()
                            );
                            let circle = fit_circle(&pts, &cfg);
                            assert!(circle.is_err(), "{what}: {:?}", circle.map(|f| f.model));
                            let ellipse = fit_ellipse(&pts, &cfg);
                            assert!(ellipse.is_err(), "{what}: {:?}", ellipse.map(|f| f.model));
                        }
                    }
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

/// The reported residuals are orthogonal distances, also where an algebraic distance is not
/// one: far outside, at a sharp end, and at the centre.
#[test]
fn ellipse_residuals_are_orthogonal_distances() {
    let t = Truth {
        cx: 8000.0,
        cy: 6000.0,
        a: 50.0,
        b: 10.0,
        angle: 0.3,
    };
    let base = t.arc(200, 0.0, 360.0, 0.0, 0);
    for (x, y) in [
        t.at(0.0, 100.0),
        t.at(0.0, -5.0),
        t.at(1.2, 7.0),
        t.at(2.0, -4.0),
        (t.cx, t.cy),
        (t.cx + 0.01, t.cy),
    ] {
        let mut pts = base.clone();
        pts.push(Point2f::new(x as f32, y as f32));
        // The curve itself is recovered when RANSAC leaves the extra point out.
        let cfg = FitConfig {
            ransac: Some(RansacConfig {
                inlier_tol: 0.05,
                min_inliers: 150,
                ..RansacConfig::default()
            }),
            ..FitConfig::default()
        };
        let clean = fit_ellipse(&pts, &cfg).expect("fits").model;
        assert!(param_error(&clean, &t) < 5e-3, "{clean:?}");

        let plain = fit_ellipse(&pts, &FitConfig::default()).expect("fits");
        let model = Truth::from(&plain.model);
        let want = pts
            .iter()
            .map(|p| true_distance(&model, (p.x as f64, p.y as f64)))
            .fold(0.0, f64::max);
        let got = plain.max_dev as f64;
        assert!(
            (got - want).abs() < 1e-3 * want.max(1.0),
            "point ({x}, {y}): max_dev {got}, orthogonal distance {want}"
        );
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

/// Points with exact `f32` sums, so a shift or a power-of-two scale rounds none of them.
fn lattice(pts: &[Point2f]) -> Vec<Point2f> {
    let snap = |v: f32| (v * 256.0).round() / 256.0;
    pts.iter()
        .map(|p| Point2f::new(snap(p.x), snap(p.y)))
        .collect()
}

/// Shifted input gives the shifted model, and scaled input the scaled one, with the same
/// residuals. Pixel lengths of the config scale with the points.
#[test]
fn fits_are_equivariant_to_shift_and_scale() {
    let t = Truth {
        cx: 0.0,
        cy: 0.0,
        a: 40.0,
        b: 22.0,
        angle: 0.4,
    };
    let base_ell = lattice(&t.arc(60, 10.0, 200.0, 0.3, 7));
    let round = Truth { b: 40.0, ..t };
    let base_circ = lattice(&round.arc(60, 10.0, 90.0, 0.3, 8));
    let base_line = lattice(
        &(0..50)
            .map(|i| Point2f::new(i as f32 * 0.9, i as f32 * 0.4 + (i % 5) as f32 * 0.1))
            .collect::<Vec<_>>(),
    );
    let place = |pts: &[Point2f], s: f32, d: Vec2f| -> Vec<Point2f> {
        pts.iter()
            .map(|p| Point2f::from(p.coords * s) + d)
            .collect()
    };
    let residuals =
        |what: &str, s: f32, tol: f32, base: (f32, f32, usize), got: (f32, f32, usize)| {
            assert!(
                (got.0 - s * base.0).abs() < tol,
                "{what}: rms {} vs {}",
                got.0,
                s * base.0
            );
            assert!(
                (got.1 - s * base.1).abs() < tol,
                "{what}: max_dev {} vs {}",
                got.1,
                s * base.1
            );
            assert_eq!(got.2, base.2, "{what}: n_used");
        };
    fn stats<M>(f: &Fit<M>) -> (f32, f32, usize) {
        (f.rms, f.max_dev, f.n_used)
    }

    for loss in [
        RobustLoss::None,
        RobustLoss::Huber { k: 0.2 },
        RobustLoss::Tukey { c: 1.0 },
    ] {
        for (s, dx, dy) in [
            (1.0f32, 8000.0f32, 6000.0f32),
            (1.0, -8000.0, 4000.0),
            (0.125, 0.0, 0.0),
            (64.0, 0.0, 0.0),
            (0.125, 512.0, 1024.0),
        ] {
            let d = Vec2f::new(dx, dy);
            let scaled = FitConfig {
                loss: match loss {
                    RobustLoss::Huber { k } => RobustLoss::Huber { k: k * s },
                    RobustLoss::Tukey { c } => RobustLoss::Tukey { c: c * s },
                    other => other,
                },
                tol: 1e-4 * s,
                max_iters: 60,
                ..FitConfig::default()
            };
            let cfg = FitConfig {
                max_iters: 60,
                ..robust(loss)
            };
            let what = format!("{loss:?} x{s} +({dx}, {dy})");
            // Rounding of an `f32` model at that position, amplified by the arc.
            let tol = 4e-3 * s.max(1.0);

            let (p, q) = (
                fit_ellipse(&base_ell, &cfg).expect("fits"),
                fit_ellipse(&place(&base_ell, s, d), &scaled).expect("fits"),
            );
            assert!(
                (q.model.center - d - p.model.center * s).norm() < tol,
                "{what}: {q:?} {p:?}"
            );
            assert!(
                (q.model.semi_axes - p.model.semi_axes * s).norm() < tol,
                "{what}"
            );
            assert!((q.model.angle - p.model.angle).abs() < 1e-4, "{what}");
            residuals(&what, s, tol, stats(&p), stats(&q));

            let (p, q) = (
                fit_circle(&base_circ, &cfg).expect("fits"),
                fit_circle(&place(&base_circ, s, d), &scaled).expect("fits"),
            );
            assert!(
                (q.model.center - d - p.model.center * s).norm() < tol,
                "{what}"
            );
            assert!((q.model.radius - p.model.radius * s).abs() < tol, "{what}");
            residuals(&what, s, tol, stats(&p), stats(&q));

            let (p, q) = (
                fit_line(&base_line, &cfg).expect("fits"),
                fit_line(&place(&base_line, s, d), &scaled).expect("fits"),
            );
            assert!((q.model.p - d - p.model.p * s).norm() < tol, "{what}");
            assert!((q.model.dir - p.model.dir).norm() < 1e-5, "{what}");
            residuals(&what, s, tol, stats(&p), stats(&q));
        }
    }
}

/// One non-finite coordinate is an error from every fitter, with or without a robust loss or
/// RANSAC: no path may drop the point silently or return a NaN model.
#[test]
fn non_finite_points_are_an_error_everywhere() {
    let t = Truth {
        cx: 50.0,
        cy: 40.0,
        a: 20.0,
        b: 12.0,
        angle: 0.2,
    };
    let round = Truth { b: 20.0, ..t };
    let line: Vec<Point2f> = (0..30).map(|i| Point2f::new(i as f32, 5.0)).collect();
    let ransac = RansacConfig {
        min_inliers: 10,
        ..RansacConfig::default()
    };
    for loss in [
        RobustLoss::None,
        RobustLoss::Huber { k: 1.0 },
        RobustLoss::Tukey { c: 2.0 },
    ] {
        for ransac in [None, Some(ransac)] {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                for (at, in_x) in [(0, true), (7, false), (29, true)] {
                    let cfg = FitConfig {
                        ransac,
                        ..robust(loss)
                    };
                    let what = format!("{bad} at {at}, {cfg:?}");
                    let spoil = |mut pts: Vec<Point2f>| {
                        if in_x {
                            pts[at].x = bad
                        } else {
                            pts[at].y = bad
                        }
                        pts
                    };
                    fn check<T: std::fmt::Debug>(r: Result<T, Error>, what: &str) {
                        assert!(matches!(r, Err(Error::Degenerate(_))), "{what}: {r:?}");
                    }
                    let good = t.arc(30, 0.0, 300.0, 0.0, 0);
                    let spoiled = spoil(good.clone());
                    check(
                        fit_line(&spoil(line.clone()), &cfg),
                        &format!("line, {what}"),
                    );
                    check(
                        fit_circle(&spoil(round.arc(30, 0.0, 300.0, 0.0, 0)), &cfg),
                        &format!("circle, {what}"),
                    );
                    check(fit_ellipse(&spoiled, &cfg), &format!("ellipse, {what}"));
                    for (src, dst) in [(&good, &spoiled), (&spoiled, &good)] {
                        check(fit_rigid(src, dst, None, &cfg), &format!("rigid, {what}"));
                        check(
                            fit_similarity(src, dst, None, &cfg),
                            &format!("similarity, {what}"),
                        );
                    }
                }
            }
        }
    }
}

/// The three-point case: a NaN point used to pass a form gate with `max_dev == 0`.
#[test]
fn a_nan_point_cannot_pass_a_form_gate() {
    let pts = [
        Point2f::new(0.0, 0.0),
        Point2f::new(1.0, 0.0),
        Point2f::new(f32::NAN, 1.0),
    ];
    let fit = fit_line(&pts, &FitConfig::default());
    assert!(matches!(fit, Err(Error::Degenerate(_))), "{fit:?}");
}

/// Finite points so large that the residual overflows leave nothing to report.
#[test]
fn overflowing_residuals_are_an_error() {
    let far = 3e38f32;
    let pts = [
        Point2f::new(far, 0.0),
        Point2f::new(-far, 0.0),
        Point2f::new(0.0, far),
        Point2f::new(0.0, -far),
        Point2f::new(0.7 * far, 0.7 * far),
        Point2f::new(-0.7 * far, 0.71 * far),
    ];
    for (rms, max_dev) in [
        fit_line(&pts, &FitConfig::default()).map(|f| (f.rms, f.max_dev)),
        fit_circle(&pts, &FitConfig::default()).map(|f| (f.rms, f.max_dev)),
        fit_ellipse(&pts, &FitConfig::default()).map(|f| (f.rms, f.max_dev)),
    ]
    .into_iter()
    .flatten()
    {
        assert!(
            rms.is_finite() && max_dev.is_finite(),
            "rms {rms}, max_dev {max_dev}"
        );
    }
}

/// A loss that leaves fewer points than the model needs has fitted nothing: one point cannot
/// carry a line, nor two a circle.
#[test]
fn too_few_surviving_points_are_an_error() {
    // Every point but the first ones sits 1 px off the shape that `max_iters: 0` returns.
    let mut line: Vec<Point2f> = (0..40)
        .map(|i| Point2f::new(i as f32, if (i / 2) % 2 == 0 { 1.0 } else { -1.0 }))
        .collect();
    line.push(Point2f::new(19.5, 0.0));
    let mut ring: Vec<Point2f> = (0..40)
        .map(|i| {
            let r = if i % 2 == 0 { 21.0 } else { 19.0f64 };
            let t = i as f64 / 40.0 * TAU;
            Point2f::new((r * t.cos()) as f32, (r * t.sin()) as f32)
        })
        .collect();
    ring.extend([Point2f::new(20.0, 0.0), Point2f::new(-20.0, 0.0)]);
    let fit = |c| FitConfig {
        max_iters: 0,
        ..robust(RobustLoss::Tukey { c })
    };
    assert_eq!(fit_line(&line, &fit(3.0)).expect("fits").n_used, 41);
    assert_eq!(fit_circle(&ring, &fit(3.0)).expect("fits").n_used, 42);
    for r in [
        fit_line(&line, &fit(0.5)).map(|f| f.n_used),
        fit_circle(&ring, &fit(0.5)).map(|f| f.n_used),
    ] {
        assert!(matches!(r, Err(Error::Degenerate(_))), "{r:?}");
    }
}

/// A Tukey radius below every residual leaves no point; that is not a fit to all of them.
#[test]
fn a_loss_that_rejects_every_point_is_an_error() {
    let zigzag: Vec<Point2f> = (0..40)
        .map(|i| Point2f::new(i as f32, if i % 2 == 0 { 1.0 } else { -1.0 }))
        .collect();
    let ring: Vec<Point2f> = (0..40)
        .map(|i| {
            let r = if i % 2 == 0 { 21.0 } else { 19.0f64 };
            let t = i as f64 / 40.0 * TAU;
            Point2f::new((r * t.cos()) as f32, (r * t.sin()) as f32)
        })
        .collect();
    let cfg = FitConfig {
        max_iters: 0,
        ..robust(RobustLoss::Tukey { c: 0.3 })
    };
    for r in [
        fit_line(&zigzag, &cfg).map(|f| f.n_used),
        fit_circle(&ring, &cfg).map(|f| f.n_used),
        fit_ellipse(&ring, &cfg).map(|f| f.n_used),
    ] {
        assert!(matches!(r, Err(Error::Degenerate(_))), "{r:?}");
    }
}

/// Points on a line determine no ellipse, wherever the line is.
#[test]
fn collinear_points_are_not_an_ellipse() {
    for (cx, cy) in [(0.0f32, 0.0f32), (8000.0, 6000.0)] {
        for (dx, dy) in [(1.0f32, 0.0f32), (0.0, 1.0), (0.5, 0.25), (1.0, -1.0)] {
            for s in [0.25f32, 64.0] {
                let pts: Vec<Point2f> = (0..30)
                    .map(|i| Point2f::new(cx + dx * s * i as f32, cy + dy * s * i as f32))
                    .collect();
                let r = fit_ellipse(&pts, &FitConfig::default());
                assert!(r.is_err(), "({cx}, {cy}) + i*{s}*({dx}, {dy}): {r:?}");
            }
        }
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
