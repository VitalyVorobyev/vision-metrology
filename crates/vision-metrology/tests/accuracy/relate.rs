//! The standard deviation that each dimension states, against its spread over seeded trials.
//!
//! Every trial draws new points for both features and fits them, so the ratios include the
//! covariance of the fits. Well and badly conditioned cases stand side by side: a corner of 90°
//! and one of 4°, a gap read at its middle and far from the middle of an edge, a circle from a
//! short arc. Where a value cannot be negative and lies near zero, first order fails; those
//! cases are measured in `first_order_fails_near_zero`.
use vision_metrology::fit::{Fit, FitConfig, FitStatus, fit_circle, fit_line};
use vision_metrology::relate::{
    GapReference, Measured, circle_circle_distance, concentricity, diameter, gap,
    line_circle_distance, line_line_angle, line_line_intersection, parallelism, perpendicularity,
    point_line_distance, point_point_distance,
};
use vision_metrology::{Circle2f, Line2f, Point2f};

use super::uncertainty::{Normal, Spread, TRIALS};

/// A true edge: its middle, direction in degrees, length, and points on it.
#[derive(Clone, Copy)]
struct Side {
    at: (f64, f64),
    deg: f64,
    length: f64,
    n: usize,
    sigma: f64,
}

impl Side {
    fn fit(&self, rng: &mut Normal) -> Fit<Line2f> {
        let (s, c) = self.deg.to_radians().sin_cos();
        let pts: Vec<Point2f> = (0..self.n)
            .map(|i| {
                let t = self.length * (i as f64 / (self.n - 1) as f64 - 0.5);
                let d = self.sigma * rng.next();
                Point2f::new(
                    (self.at.0 + t * c - d * s) as f32,
                    (self.at.1 + t * s + d * c) as f32,
                )
            })
            .collect();
        fit_line(&pts, &FitConfig::default()).expect("a line")
    }
}

/// A true circle: centre, radius, the arc seen from 0° on, and points on it.
#[derive(Clone, Copy)]
struct Round {
    at: (f64, f64),
    r: f64,
    arc: f64,
    n: usize,
    sigma: f64,
}

impl Round {
    fn fit(&self, rng: &mut Normal) -> Fit<Circle2f> {
        let pts: Vec<Point2f> = (0..self.n)
            .map(|i| {
                let phi = self.arc.to_radians() * i as f64 / self.n as f64;
                let r = self.r + self.sigma * rng.next();
                Point2f::new(
                    (self.at.0 + r * phi.cos()) as f32,
                    (self.at.1 + r * phi.sin()) as f32,
                )
            })
            .collect();
        fit_circle(&pts, &FitConfig::default()).expect("a circle")
    }
}

fn side(x: f64, y: f64, deg: f64, length: f64) -> Side {
    Side {
        at: (600.0 + x, 500.0 + y),
        deg,
        length,
        n: 24,
        sigma: 0.1,
    }
}

fn round(x: f64, y: f64, r: f64, arc: f64) -> Round {
    Round {
        at: (600.0 + x, 500.0 + y),
        r,
        arc,
        n: 32,
        sigma: 0.1,
    }
}

/// Mean error in units of the spread, and stated over observed.
fn study(name: &str, truth: f64, mut once: impl FnMut(&mut Normal) -> Measured) -> (f64, f64) {
    let mut spread = Spread::default();
    for trial in 0..TRIALS {
        let m = once(&mut Normal::new(trial + 1));
        spread.push(m.value, m.sigma.expect("a sigma").powi(2));
    }
    let (bias, std, ratio) = (spread.mean() - truth, spread.std(), spread.ratio());
    println!("{name:46} true {truth:9.4} bias {bias:+.5} spread {std:.5} ratio {ratio:.3}");
    (bias / std, ratio)
}

/// As [`study`], for a value far enough from zero.
fn holds(name: &str, truth: f64, once: impl FnMut(&mut Normal) -> Measured) {
    let (bias, ratio) = study(name, truth, once);
    assert!(bias.abs() < 0.1, "{name}: {bias} of the spread");
    assert!((0.9..1.1).contains(&ratio), "{name}: {ratio}");
}

#[test]
fn distances_and_angles_state_their_spread() {
    let hole = round(0.0, 0.0, 20.0, 360.0);
    for (name, other) in [
        ("two full circles", round(80.0, 30.0, 12.0, 360.0)),
        (
            "a full circle and an arc of 70°",
            round(80.0, 30.0, 40.0, 70.0),
        ),
    ] {
        let d = 80f64.hypot(30.0);
        holds(&format!("centres: {name}"), d, |r| {
            point_point_distance(&hole.fit(r), &other.fit(r))
        });
        let clear = d - 20.0 - other.r;
        holds(&format!("outlines: {name}"), clear, |r| {
            circle_circle_distance(&hole.fit(r), &other.fit(r))
        });
    }
    let ring = round(4.0, -3.0, 50.0, 360.0);
    holds("thinnest wall", 25.0, |r| {
        circle_circle_distance(&hole.fit(r), &ring.fit(r))
    });
    holds("diameter, full", 40.0, |r| diameter(&hole.fit(r)));
    holds("diameter, arc of 60°", 160.0, |r| {
        diameter(&round(0.0, 0.0, 80.0, 60.0).fit(r))
    });
    holds("eccentricity as a zone", 10.0, |r| {
        concentricity(&hole.fit(r), &ring.fit(r)).zone_diameter
    });
    for (name, base) in [
        ("across its middle", side(0.0, 60.0, 0.0, 200.0)),
        ("four lengths past its end", side(-160.0, 60.0, 0.0, 40.0)),
        ("tilted", side(-42.426_406_9, 42.426_406_9, 45.0, 100.0)),
    ] {
        holds(&format!("point to line: {name}"), 60.0, |r| {
            point_line_distance(&hole.fit(r), &base.fit(r))
        });
        holds(&format!("line to circle: {name}"), 40.0, |r| {
            line_circle_distance(&base.fit(r), &hole.fit(r))
        });
    }
    holds("line that cuts a circle", -15.0, |r| {
        line_circle_distance(&side(0.0, -5.0, 0.0, 200.0).fit(r), &hole.fit(r))
    });
    let base = side(0.0, 0.0, 0.0, 200.0);
    for deg in [90.0f64, 30.0, 4.0] {
        let (s, c) = deg.to_radians().sin_cos();
        let other = side(90.0 * c, 90.0 * s, deg, 120.0);
        holds(
            &format!("angle of {deg}°"),
            deg.min(80.0).to_radians(),
            |r| {
                if deg == 90.0 {
                    line_line_angle(&base.fit(r), &side(0.0, 0.0, 80.0, 120.0).fit(r))
                } else {
                    line_line_angle(&base.fit(r), &other.fit(r))
                }
            },
        );
        let corner =
            |r: &mut Normal| line_line_intersection(&base.fit(r), &other.fit(r)).expect("a corner");
        holds(&format!("corner of {deg}°, x"), 600.0, |r| {
            let p = corner(r);
            Measured {
                value: p.x,
                sigma: p.covariance.map(|c| c[(0, 0)].sqrt()),
                status: FitStatus::Converged,
            }
        });
        holds(&format!("corner of {deg}°, x + 3y"), 2100.0, |r| {
            let p = corner(r);
            Measured {
                value: p.x + 3.0 * p.y,
                sigma: p
                    .covariance
                    .map(|c| (c[(0, 0)] + 6.0 * c[(0, 1)] + 9.0 * c[(1, 1)]).sqrt()),
                status: FitStatus::Converged,
            }
        });
    }
}

#[test]
fn gaps_and_orientations_state_their_spread() {
    // Parallel, then 3° apart, the second edge short and off to one side.
    let base = side(0.0, 0.0, 20.0, 200.0);
    let (s, c) = 20f64.to_radians().sin_cos();
    let across = |g: f64, along: f64, turn: f64, length: f64| {
        side(along * c - g * s, along * s + g * c, 20.0 + turn, length)
    };
    for (name, other) in [
        ("parallel", across(40.0, 0.0, 0.0, 200.0)),
        ("3° apart", across(40.0, 0.0, 3.0, 200.0)),
        ("8° apart, short, at the end", across(40.0, 80.0, 8.0, 40.0)),
        ("reversed", across(40.0, 0.0, 181.0, 100.0)),
    ] {
        for reference in [
            GapReference::Mean,
            GapReference::First,
            GapReference::Second,
        ] {
            let exact = |side: Side| Side { sigma: 0.0, ..side };
            let between = |a: Side, b: Side, r: &mut Normal| {
                gap(&a.fit(r), &b.fit(r), reference, 0.2)
                    .expect("a limit")
                    .width
                    .expect("a width")
            };
            let truth = between(exact(base), exact(other), &mut Normal::new(1));
            let of = |r: &mut Normal| between(base, other, r);
            let label = format!("gap, {name}, {reference:?}");
            holds(&format!("{label}, middle"), truth.middle.value, |r| {
                of(r).middle
            });
            // The ends change places by noise when the edges are parallel.
            if name != "parallel" {
                holds(&format!("{label}, smallest"), truth.smallest.value, |r| {
                    of(r).smallest
                });
                holds(&format!("{label}, largest"), truth.largest.value, |r| {
                    of(r).largest
                });
            }
        }
        if name != "parallel" {
            let turn: f64 = other.deg - base.deg;
            let turn = turn - 180.0 * (turn / 180.0).round();
            let zone = other.length * turn.to_radians().sin().abs();
            holds(&format!("parallelism, {name}"), zone, |r| {
                parallelism(&other.fit(r), &base.fit(r), other.length)
                    .expect("a positive length")
                    .zone
            });
        }
    }
    let upright = side(0.0, 60.0, 109.0, 60.0);
    holds(
        "perpendicularity, 1° off, zone",
        60.0 * 1f64.to_radians().sin(),
        |r| {
            let o = perpendicularity(&upright.fit(r), &base.fit(r), 60.0);
            o.expect("a positive length").zone
        },
    );
    holds(
        "perpendicularity, 1° off, angle",
        -1f64.to_radians(),
        |r| {
            let o = perpendicularity(&upright.fit(r), &base.fit(r), 60.0);
            o.expect("a positive length").angle
        },
    );
}

/// How far the mean and the stated deviation are off for values of 0 to 4 standard deviations.
#[test]
fn first_order_fails_near_zero() {
    // The centre of a full circle through 32 points of 0.1 px is known to 0.025 px, and the
    // distance of two such to 0.0354 px.
    let sigma = 0.1 / 4.0 * 2f64.sqrt();
    let hole = round(0.0, 0.0, 20.0, 360.0);
    for (k, too_large, ratio) in [
        (0.0, 1.35, 1.65),
        (1.0, 0.65, 1.4),
        (2.0, 0.35, 1.2),
        (3.0, 0.25, 1.1),
        (4.0, 0.2, 1.1),
    ] {
        let other = round(k * sigma, 0.0, 30.0, 360.0);
        let mut mean = 0.0;
        let (_, got) = study(&format!("centres {k} deviations apart"), k * sigma, |r| {
            let m = concentricity(&hole.fit(r), &other.fit(r)).distance;
            mean += m.value / TRIALS as f64;
            m
        });
        let bias = mean / sigma - k;
        assert!(bias > -0.05 && bias < too_large, "{k}: bias {bias}");
        assert!(got > 0.9 && got < ratio, "{k}: ratio {got}");
    }
}
