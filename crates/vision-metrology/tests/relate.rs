//! What the dimensions between features are, on exact features, and what they refuse. Their
//! standard deviations are checked against repeated fits in the accuracy suite.
#![cfg(feature = "relate")]

use nalgebra::{Matrix2, Matrix3};
use vision_metrology::fit::{Fit, FitStatus};
use vision_metrology::relate::*;
use vision_metrology::{Circle2f, Error, Line2f, Point2f, Vec2f};

/// From `(x0, y0)` to `(x1, y1)`, known exactly.
fn edge(x0: f32, y0: f32, x1: f32, y1: f32) -> Fit<Line2f> {
    let d = Vec2f::new(x1 - x0, y1 - y0);
    let half = f64::from(d.norm()) / 2.0;
    let model = Line2f {
        p: Point2f::new((x0 + x1) / 2.0, (y0 + y1) / 2.0),
        dir: d,
    };
    Fit::<Line2f>::known(model, (-half, half), Some(Matrix2::zeros())).unwrap()
}

fn circle(x: f32, y: f32, radius: f32) -> Fit<Circle2f> {
    let center = Point2f::new(x, y);
    let cov = Matrix3::from_diagonal(&nalgebra::Vector3::new(0.01, 0.04, 0.09));
    Fit::<Circle2f>::known(Circle2f { center, radius }, Some(cov)).unwrap()
}

fn near(got: f64, want: f64) {
    assert!((got - want).abs() < 1e-5, "{got}, not {want}");
}

#[test]
fn distances_have_the_signs_they_document() {
    let base = edge(0.0, 10.0, 100.0, 10.0);
    for y in [4.0, 16.0] {
        let d = point_line_distance(Point2f::new(500.0, y), &base);
        near(d.value, 6.0);
        assert_eq!(d.sigma, None, "a plain point has no covariance");
        near(
            line_circle_distance(&base, &circle(30.0, y, 2.0)).value,
            4.0,
        );
        near(
            line_circle_distance(&base, &circle(30.0, y, 9.0)).value,
            -3.0,
        );
    }
    let a = circle(0.0, 0.0, 10.0);
    for (b, want) in [
        (circle(30.0, 0.0, 5.0), 15.0),
        (circle(13.0, 0.0, 5.0), -2.0),
        (circle(3.0, 0.0, 5.0), 2.0),
        (circle(0.0, 0.0, 4.0), 6.0),
        (circle(7.0, 0.0, 5.0), -2.0),
    ] {
        near(circle_circle_distance(&a, &b).value, want);
        assert_eq!(
            circle_circle_distance(&a, &b),
            circle_circle_distance(&b, &a)
        );
    }
}

/// By hand: along x the variance of a centre is 0.01, and that of a radius 0.09.
#[test]
fn variances_add_along_the_direction_of_measurement() {
    let (a, b) = (circle(0.0, 0.0, 10.0), circle(30.0, 0.0, 5.0));
    near(point_point_distance(&a, &b).sigma.unwrap(), 0.02f64.sqrt());
    near(circle_circle_distance(&a, &b).sigma.unwrap(), 0.2f64.sqrt());
    near(diameter(&a).sigma.unwrap(), 0.6);
    let c = concentricity(&a, &b);
    near(c.zone_diameter.value, 60.0);
    near(c.zone_diameter.sigma.unwrap(), 2.0 * 0.02f64.sqrt());
    // One centre: the direction known worst, along y.
    near(point_point_distance(&a, &a).sigma.unwrap(), 0.08f64.sqrt());
}

#[test]
fn a_corner_and_its_angle() {
    let a = edge(0.0, 0.0, 100.0, 0.0);
    let b = edge(50.0, 20.0, 80.0, 50.0);
    let corner = line_line_intersection(&a, &b).unwrap();
    near(corner.x, 30.0);
    near(corner.y, 0.0);
    // Either way round, and between the lines, not their directions.
    let back = edge(80.0, 50.0, 50.0, 20.0);
    for b in [&b, &back] {
        near(line_line_angle(&a, b).value, std::f64::consts::FRAC_PI_4);
    }
    assert_eq!(line_line_intersection(&a, &edge(0.0, 5.0, 9.0, 5.0)), None);
    assert_eq!(line_line_intersection(&a, &a), None);
}

#[test]
fn a_gap_is_read_where_the_edges_face_each_other() {
    let a = edge(0.0, 0.0, 100.0, 0.0);
    // From x = 60 to 160, rising by 10.
    let b = edge(160.0, 30.0, 60.0, 20.0);
    let g = gap(&a, &b, GapReference::First, 0.2).unwrap();
    near(g.angle.value, 0.1f64.atan());
    let w = g.width.unwrap();
    near(w.smallest.value, 20.0);
    near(w.middle.value, 22.0);
    near(w.largest.value, 24.0);
    near(w.length, 40.0);
    // The order and the direction of the edges do not matter.
    let same = gap(&b, &a, GapReference::Second, 0.2).unwrap().width;
    let same = same.unwrap();
    near(same.smallest.value, 20.0);
    near(same.largest.value, 24.0);
    // Perpendicular to the mean direction it is shorter.
    let mean = gap(&a, &b, GapReference::Mean, 0.2).unwrap().width;
    assert!(mean.unwrap().middle.value < w.middle.value);
    // Edges that cross inside the stretch: one end is negative and the middle is not.
    for b in [edge(0.0, -2.0, 100.0, 6.0), edge(0.0, 2.0, 100.0, -6.0)] {
        let w = gap(&a, &b, GapReference::First, 0.1).unwrap().width;
        let w = w.unwrap();
        near(w.smallest.value, -2.0);
        near(w.middle.value, 2.0);
        near(w.largest.value, 6.0);
    }
}

#[test]
fn a_gap_without_a_width_says_why() {
    let a = edge(0.0, 0.0, 100.0, 0.0);
    let past = edge(100.0, 20.0, 160.0, 20.0);
    let tilted = edge(0.0, 20.0, 100.0, 40.0);
    let of = |b, max| gap(&a, b, GapReference::Mean, max).unwrap();
    assert_eq!(of(&past, 0.1).width, Err(GapReject::NoCommonExtent));
    let g = of(&tilted, 0.1);
    assert_eq!(g.width, Err(GapReject::TooOblique));
    near(g.angle.value, 0.2f64.atan());
    assert!(of(&tilted, 0.3).width.is_ok());
    for bad in [-0.1, f64::NAN, f64::INFINITY, 1.6] {
        let got = gap(&a, &tilted, GapReference::Mean, bad);
        assert!(matches!(got, Err(Error::InvalidConfig(_))), "{bad}");
    }
}

#[test]
fn an_orientation_belongs_to_the_length_on_the_drawing() {
    let base = edge(0.0, 0.0, 100.0, 0.0);
    for flip in [false, true] {
        let e = |x0, y0, x1, y1| {
            if flip {
                edge(x1, y1, x0, y0)
            } else {
                edge(x0, y0, x1, y1)
            }
        };
        let o = parallelism(&e(0.0, 50.0, 40.0, 50.4), &base, 40f64.hypot(0.4)).unwrap();
        near(o.zone.value, 0.4);
        near(o.angle.value, 0.01f64.atan());
        let o = perpendicularity(&e(10.0, 0.0, 10.5, 50.0), &base, 2.0 * 50f64.hypot(0.5));
        let o = o.unwrap();
        near(o.zone.value, 1.0);
        near(o.angle.value, -(0.01f64.atan()));
    }
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        for of in [parallelism, perpendicularity] {
            assert!(matches!(
                of(&base, &base, bad),
                Err(Error::InvalidConfig(_))
            ));
        }
    }
    // Without a covariance there is a zone and no sigma.
    let plain = Fit::<Line2f>::known(base.model, (0.0, 0.0), None).unwrap();
    assert_eq!(parallelism(&base, &plain, 10.0).unwrap().zone.sigma, None);
}

/// Calipers stop short of the corners. The zone is that of the whole side.
#[test]
fn a_side_measured_short_of_its_corners_has_the_zone_of_the_whole_side() {
    let base = edge(0.0, 0.0, 100.0, 0.0);
    // An 80.8 px side, 0.03 off square, read over its middle 68.8 px.
    let short = edge(0.18, 6.0, 0.18 + 0.03 * 68.8, 74.8);
    let (lo, hi) = short.extent();
    assert!((hi - lo - 68.8 * 1f64.hypot(0.03)).abs() < 1e-4);
    let side = 80.8 * 1f64.hypot(0.03);
    let o = perpendicularity(&short, &base, side).unwrap();
    near(o.zone.value, 80.8 * 0.03);
    let limit = Tolerance {
        lower: None,
        upper: Some(2.3),
    };
    assert_eq!(limit.check(o.zone, 2.0), Ok(Verdict::Fail));
}

#[test]
fn a_verdict_keeps_clear_of_the_limits() {
    use Verdict::{Fail, Pass, Uncertain};
    let limits = Tolerance {
        lower: Some(9.0),
        upper: Some(11.0),
    };
    let at = |value, sigma| Measured {
        value,
        sigma: Some(sigma),
        status: FitStatus::Converged,
    };
    for (value, k0, k2) in [
        (8.7, Fail, Fail),
        (8.9, Fail, Uncertain),
        (9.0, Pass, Uncertain),
        (9.1, Pass, Uncertain),
        (9.3, Pass, Pass),
        (10.7, Pass, Pass),
        (10.9, Pass, Uncertain),
        (11.1, Fail, Uncertain),
        (11.3, Fail, Fail),
    ] {
        assert_eq!(limits.check(at(value, 0.1), 0.0), Ok(k0), "{value}");
        assert_eq!(limits.check(at(value, 0.1), 2.0), Ok(k2), "{value}");
        // Wider than the tolerance: nothing passes.
        assert_ne!(limits.check(at(value, 1.0), 2.0), Ok(Pass), "{value}");
    }
    let upper = Tolerance {
        lower: None,
        upper: Some(0.1),
    };
    assert_eq!(upper.check(at(-5.0, 0.1), 2.0), Ok(Pass));
    assert_eq!(upper.check(at(0.5, 0.1), 2.0), Ok(Fail));
}

/// An allowance of 0.4 on a sigma of 0.3 makes 0.5, and moves the verdict with it.
#[test]
fn an_allowance_widens_the_deviation() {
    let limits = Tolerance {
        lower: None,
        upper: Some(11.0),
    };
    let measured = Measured {
        value: 10.2,
        sigma: Some(0.3),
        status: FitStatus::Converged,
    };
    assert_eq!(limits.check(measured, 2.0), Ok(Verdict::Pass));
    let wider = measured.with_allowance(0.4).expect("a deviation");
    near(wider.value, 10.2);
    near(wider.sigma.expect("a sigma"), 0.5);
    assert_eq!(limits.check(wider, 2.0), Ok(Verdict::Uncertain));
    // It is not the whole uncertainty, so it cannot stand in for a sigma that is missing.
    let unknown = Measured {
        sigma: None,
        ..measured
    };
    assert_eq!(unknown.with_allowance(0.4), Ok(unknown));
    for bad in [-0.1, f64::NAN, f64::INFINITY] {
        let got = measured.with_allowance(bad);
        assert!(matches!(got, Err(Error::InvalidConfig(_))), "{bad}");
    }
}

/// A matrix that cannot be a covariance is no knowledge, and must not read as a perfect one.
#[test]
fn an_impossible_covariance_gives_no_sigma_of_zero() {
    let limits = Tolerance {
        lower: Some(9.0),
        upper: Some(11.0),
    };
    let line = edge(10.0, 0.0, 10.0, 50.0);
    for covariance in [
        Matrix2::new(1.0, 0.0, 0.0, f64::NAN),
        Matrix2::new(f64::INFINITY, 0.0, 0.0, 1.0),
        Matrix2::new(-4.0, 0.0, 0.0, -4.0),
        // Negative along one diagonal only.
        Matrix2::new(1.0, 5.0, 5.0, 1.0),
        Matrix2::new(1.0, 0.5, -0.5, 1.0),
        Matrix2::new(0.0, 0.1, 0.1, 1.0),
    ] {
        let point = MeasuredPoint {
            x: 0.0,
            y: 0.0,
            covariance: Some(covariance),
            status: FitStatus::Converged,
        };
        for d in [
            point_point_distance(point, &circle(6.0, -8.0, 2.0)),
            point_line_distance(point, &line),
        ] {
            near(d.value, 10.0);
            let sigma = d.sigma.expect("a covariance was given");
            assert!(sigma.is_nan(), "{covariance}: {sigma}");
            let got = limits.check(d, 2.0);
            assert!(matches!(got, Err(Error::Degenerate(_))), "{got:?}");
        }
    }
    // Fully correlated, exact in one direction, and exact: all possible.
    for (covariance, expected) in [
        (Matrix2::new(1.0, 1.0, 1.0, 1.0), 1.0),
        (Matrix2::new(4.0, 0.0, 0.0, 0.0), 2.0),
        (Matrix2::zeros(), 0.0),
    ] {
        let point = MeasuredPoint {
            x: 0.0,
            y: 0.0,
            covariance: Some(covariance),
            status: FitStatus::Converged,
        };
        near(point_line_distance(point, &line).sigma.unwrap(), expected);
    }
}

#[test]
fn nothing_passes_by_omission() {
    let limits = Tolerance {
        lower: Some(9.0),
        upper: Some(11.0),
    };
    let m = |value, sigma| Measured {
        value,
        sigma,
        status: FitStatus::Converged,
    };
    assert_eq!(limits.check(m(10.0, None), 0.0), Ok(Verdict::Pass));
    for (bad, k) in [
        (m(10.0, None), 1.0),
        (m(10.0, Some(f64::NAN)), 1.0),
        (m(10.0, Some(-1.0)), 1.0),
        (m(10.0, Some(f64::INFINITY)), 1.0),
        (m(f64::NAN, Some(0.1)), 0.0),
        (m(f64::NAN, Some(0.1)), 1.0),
        (m(f64::INFINITY, Some(0.1)), 1.0),
    ] {
        let got = limits.check(bad, k);
        assert!(matches!(got, Err(Error::Degenerate(_))), "{bad:?}, {k}");
    }
    let good = m(10.0, Some(0.1));
    for k in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            limits.check(good, k),
            Err(Error::InvalidConfig(_))
        ));
    }
    for (lower, upper) in [
        (None, None),
        (Some(11.0), Some(9.0)),
        (Some(f64::NAN), None),
        (None, Some(f64::INFINITY)),
    ] {
        let got = Tolerance { lower, upper }.check(good, 2.0);
        assert!(matches!(got, Err(Error::InvalidConfig(_))));
    }
}

/// Whatever is measured from a fit that is not converged says so, and may fail but not pass.
#[test]
fn a_fit_that_is_not_converged_never_passes() {
    let bad = |mut line: Fit<Line2f>| {
        line.status = FitStatus::NotConverged;
        line
    };
    let short = |mut circle: Fit<Circle2f>| {
        circle.status = FitStatus::LowCoverage;
        circle
    };
    let (l, m) = (edge(0.0, 0.0, 50.0, 0.0), edge(0.0, 10.0, 50.0, 10.0));
    let up = edge(0.0, 0.0, 0.0, 50.0);
    let (a, b) = (circle(20.0, 30.0, 5.0), circle(50.0, 30.0, 5.0));
    let (bad_l, bad_a) = (bad(l.clone()), short(a.clone()));
    let corner = line_line_intersection(&bad_l, &up).expect("a corner");
    let sides = |a, b| gap(a, b, GapReference::Mean, 0.1).unwrap().width.unwrap();
    let square = perpendicularity(&up, &bad_l, 50.0).unwrap();
    let round = concentricity(&bad_a, &b);
    let all = [
        (diameter(&bad_a), FitStatus::LowCoverage),
        (point_point_distance(&a, &bad_a), FitStatus::LowCoverage),
        (point_point_distance(corner, &a), FitStatus::NotConverged),
        (point_line_distance(&bad_a, &l), FitStatus::LowCoverage),
        (point_line_distance(&a, &bad_l), FitStatus::NotConverged),
        (line_line_angle(&l, &bad_l), FitStatus::NotConverged),
        (
            line_circle_distance(&bad_l, &bad_a),
            FitStatus::NotConverged,
        ),
        (circle_circle_distance(&b, &bad_a), FitStatus::LowCoverage),
        (round.distance, FitStatus::LowCoverage),
        (round.zone_diameter, FitStatus::LowCoverage),
        (sides(&m, &bad_l).middle, FitStatus::NotConverged),
        (square.zone, FitStatus::NotConverged),
        (square.angle, FitStatus::NotConverged),
    ];
    let wide = Tolerance {
        lower: Some(-1e3),
        upper: Some(1e3),
    };
    let none = Tolerance {
        lower: Some(1e3),
        upper: None,
    };
    for (k, (value, status)) in all.into_iter().enumerate() {
        assert_eq!(value.status, status, "dimension {k}");
        assert_eq!(wide.check(value, 0.0), Ok(Verdict::Uncertain));
        assert_eq!(none.check(value, 0.0), Ok(Verdict::Fail));
    }
    assert_eq!(wide.check(diameter(&a), 0.0), Ok(Verdict::Pass));
}
