//! `contour_deviation` on points with known answers. Drawn parts are in the accuracy suite, and
//! shifts, units and turns of the input in the invariance tables.
#![cfg(feature = "relate")]

use vision_metrology::curve::Curve;
use vision_metrology::fit::FitStatus;
use vision_metrology::relate::*;
use vision_metrology::{Error, Isometry2f, Point2f, Vec2f};

fn at(x: f32, y: f32) -> Point2f {
    Point2f::new(x, y)
}

/// A rectangle of 60 × 40 with a corner at the origin. The normal points into it.
fn plate() -> Curve {
    Curve::closed(vec![
        at(0.0, 0.0),
        at(60.0, 0.0),
        at(60.0, 40.0),
        at(0.0, 40.0),
    ])
    .unwrap()
}

fn cfg(max_unseen: f64) -> ContourDeviationConfig {
    ContourDeviationConfig {
        point_sigma: Some(0.0),
        ..ContourDeviationConfig::new(max_unseen)
    }
}

fn within(d: f64) -> Tolerance {
    Tolerance {
        lower: Some(-d),
        upper: Some(d),
    }
}

/// Stations every `spacing`, the first half a spacing along so that none is at a corner, each with
/// an edge at `offset(i)` along the normal.
fn probe(
    nominal: &Curve,
    spacing: f32,
    mut offset: impl FnMut(usize) -> Option<f32>,
) -> (Vec<Point2f>, Vec<Option<Point2f>>) {
    let count = (nominal.length() / spacing).round() as usize;
    let station = |i: usize| {
        nominal
            .at((i as f32 + 0.5) * spacing)
            .expect("on the curve")
    };
    let edge = |i| offset(i).map(|d| station(i).point + station(i).normal * d);
    let edges = (0..count).map(edge).collect();
    ((0..count).map(|i| station(i).point).collect(), edges)
}

/// Edges off by up to 0.5 on a turned plate at 5000, in pixels and at 0.02 mm a pixel.
#[test]
fn exact_points_far_from_the_origin() {
    let pose = Isometry2f::new(Vec2f::new(5000.0, 5000.0), 0.2146);
    let wave = |i: usize| 0.5 * (i as f32 * 0.7).sin();
    for (unit, limit) in [(1.0f32, 1e-3), (0.02, 1e-3 * 0.02)] {
        let corners = plate().points().iter().map(|p| (pose * p) * unit).collect();
        let nominal = Curve::closed(corners).unwrap();
        let (stations, edges) = probe(&nominal, 2.0 * unit, |i| Some(wave(i) * unit));
        let got = contour_deviation(&nominal, &stations, &edges, &cfg(1e3)).unwrap();
        for (i, st) in got.stations.iter().enumerate() {
            let want = f64::from(wave(i) * unit);
            let d = st.deviation.unwrap();
            assert!(
                (d - want).abs() < limit,
                "station {i} at {unit}: {d}, not {want}"
            );
        }
    }
}

/// The one line of the documentation that turns the sign into "positive is too much material",
/// for both windings of an outer contour and of a hole.
#[test]
fn the_sign_becomes_too_much_material() {
    let grow = |by: f32| {
        move |p: Point2f| {
            let side = |v: f32, size: f32| {
                if v <= 0.0 {
                    -by
                } else if v >= size {
                    size + by
                } else {
                    v
                }
            };
            at(side(p.x, 60.0), side(p.y, 40.0))
        }
    };
    for nominal in [plate(), plate().reversed()] {
        let stations = nominal.resample(5.0).unwrap().into_points();
        let area = f64::from(nominal.signed_area().unwrap());
        // The outline moved outwards by 1: more material on a part, less round a hole.
        let edges: Vec<_> = stations.iter().map(|&p| Some(grow(1.0)(p))).collect();
        let got = contour_deviation(&nominal, &stations, &edges, &cfg(10.0)).unwrap();
        for d in got.stations.iter().map(|st| st.deviation.unwrap()) {
            assert!(
                -d * area.signum() >= 1.0,
                "a larger part has more material: {d}, {area}"
            );
            assert!(
                d * area.signum() <= -1.0,
                "a larger hole has less: {d}, {area}"
            );
        }
    }
}

/// Seeded deviations, hidden stations and limits: no range outside and no long unseen stretch is
/// ever passed, at any `k`, and with neither the plain comparison passes.
#[test]
fn outside_and_the_verdict_agree() {
    let mut state = 7u32;
    let mut unit = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1 << 24) as f32
    };
    let open = Curve::open(vec![at(0.0, 0.0), at(70.0, 10.0), at(140.0, -5.0)]).unwrap();
    let mut seen = [0; 3];
    for trial in 0..400 {
        let nominal = if trial % 2 == 0 {
            plate()
        } else {
            open.clone()
        };
        let (hidden, size) = ([0.0, 0.02, 0.2][trial % 3], 0.5 + unit());
        let (stations, edges) = probe(&nominal, 4.0, |_| {
            let d = size * (2.0 * unit() - 1.0);
            (unit() >= hidden).then_some(d)
        });
        let limits = match trial % 4 {
            0 => Tolerance {
                lower: None,
                upper: Some(0.9),
            },
            1 => Tolerance {
                lower: Some(-0.7),
                upper: Some(1.1),
            },
            _ => within(0.9),
        };
        let cfg = ContourDeviationConfig {
            point_sigma: Some(0.05),
            ..ContourDeviationConfig::new(9.0)
        };
        let got = contour_deviation(&nominal, &stations, &edges, &cfg).unwrap();
        let sigma = [got.smallest, got.largest, got.zone].map(|m| m.sigma);
        assert_eq!(sigma, [Some(0.05), Some(0.05), Some(0.1)]);
        let clean = got.outside(&limits).unwrap().is_empty();
        let covered = got.longest_unseen <= 9.0;
        for k in [0.0, 1e-9, 2.0, 50.0] {
            let verdict = got.check(&limits, k).unwrap();
            assert!(
                verdict != Verdict::Pass || (clean && covered),
                "trial {trial}, k {k}: passed with {got:?}"
            );
        }
        let plain = got.check(&limits, 0.0).unwrap();
        assert_eq!(plain == Verdict::Pass, clean && covered, "trial {trial}");
        assert_eq!(plain == Verdict::Fail, !clean, "trial {trial}");
        seen[plain as usize] += 1;
    }
    assert!(
        seen.iter().all(|&n| n > 20),
        "every verdict comes up: {seen:?}"
    );
}

/// What no station saw, at the ends of an open contour, across the first vertex of a closed one,
/// and said with `None`, with a NaN edge or with a NaN station.
#[test]
fn an_unseen_stretch_counts_wherever_it_is() {
    let line = Curve::open(vec![at(0.0, 0.0), at(100.0, 0.0)]).unwrap();
    let loop_ = plate(); // 200 long
    let good = |keep: fn(usize) -> bool| move |i: usize| keep(i).then_some(0.1);
    for (name, nominal, keep, unseen, share, share_lost) in [
        (
            "everything",
            &line,
            (|_| true) as fn(usize) -> bool,
            5.0,
            1.0,
            1.0,
        ),
        ("the start", &line, |i| i >= 4, 22.5, 0.8, 0.775),
        ("the end", &line, |i| i < 16, 22.5, 0.8, 0.775),
        (
            "the middle",
            &line,
            |i| !(8..11).contains(&i),
            20.0,
            0.85,
            0.8,
        ),
        ("everything of a loop", &loop_, |_| true, 5.0, 1.0, 1.0),
        (
            "across the first vertex",
            &loop_,
            |i| (3..37).contains(&i),
            35.0,
            0.85,
            0.825,
        ),
    ] {
        let (stations, edges) = probe(nominal, 5.0, good(keep));
        let nan = at(f32::NAN, 1.0);
        let as_nan: Vec<_> = edges.iter().map(|e| Some(e.unwrap_or(nan))).collect();
        let mut lost = stations.clone();
        for (station, edge) in lost.iter_mut().zip(&edges) {
            if edge.is_none() {
                *station = nan;
            }
        }
        let all: Vec<_> = stations.iter().map(|&p| Some(p)).collect();
        for (stations, edges, share) in [
            (&stations, &edges, share),
            (&stations, &as_nan, share),
            // A station without a place leaves a gap between its neighbours.
            (&lost, &all, share_lost),
        ] {
            let got = contour_deviation(nominal, stations, edges, &cfg(10.0)).unwrap();
            assert!(
                (got.longest_unseen - unseen).abs() < 1e-4,
                "{name}: {got:?}"
            );
            assert!((got.seen - share).abs() < 1e-6, "{name}: {}", got.seen);
            let want = if share < 1.0 {
                Verdict::Uncertain
            } else {
                Verdict::Pass
            };
            assert_eq!(got.check(&within(1.0), 0.0), Ok(want), "{name}");
            // The zone alone says the same.
            let zone = Tolerance {
                lower: None,
                upper: Some(2.0),
            };
            assert_eq!(zone.check(got.zone, 0.0), Ok(want), "{name}");
        }
    }
}

/// With every second station unseen no stretch is long, and half of the contour was not seen.
#[test]
fn scattered_unseen_stations_lower_the_seen_share() {
    for nominal in [
        plate(),
        Curve::open(vec![at(0.0, 0.0), at(200.0, 0.0)]).unwrap(),
    ] {
        let (stations, edges) = probe(&nominal, 5.0, |i| (i % 2 == 0).then_some(0.1));
        let got = contour_deviation(&nominal, &stations, &edges, &cfg(12.0)).unwrap();
        assert!((got.seen - 0.5).abs() < 1e-6, "{}", got.seen);
        assert!((got.longest_unseen - 10.0).abs() < 1e-4, "{got:?}");
        assert_eq!(got.check(&within(1.0), 0.0), Ok(Verdict::Pass));
    }
}

/// Ranges end at a good station, at a change of side and at a hidden one, and go on across the
/// first vertex of a closed contour.
#[test]
fn ranges_outside_the_limits() {
    let (loop_, open) = (plate(), Curve::open(plate().into_points()).unwrap());
    let d = |i: usize| match i {
        0 | 1 => Some(1.5),
        39 => Some(2.0),
        10 | 11 => Some(-3.0),
        12 => Some(1.2),
        20 | 22 => Some(1.1),
        21 => None,
        _ => Some(0.5),
    };
    let ranges = |nominal: &Curve, limits: &Tolerance, unseen: f64| -> Vec<(f64, f64, f64)> {
        let (stations, edges) = probe(nominal, 5.0, d);
        let got = contour_deviation(nominal, &stations, &edges, &cfg(unseen)).unwrap();
        let round = |v: f64| (v * 1e3).round() / 1e3;
        (got.outside(limits).unwrap().iter())
            .map(|r| (round(r.s_start), round(r.s_end), round(r.peak)))
            .collect()
    };
    let inner = [
        (52.5, 57.5, -3.0),
        (62.5, 62.5, 1.2),
        (102.5, 102.5, 1.1),
        (112.5, 112.5, 1.1),
    ];
    let mut want = vec![(197.5, 7.5, 2.0)];
    want.extend(inner);
    assert_eq!(ranges(&loop_, &within(1.0), 12.0), want);
    want[0] = (2.5, 7.5, 1.5); // 160 long: no station 39
    assert_eq!(ranges(&open, &within(1.0), 12.0), want);
    let below = Tolerance {
        lower: Some(-1.0),
        upper: None,
    };
    assert_eq!(ranges(&loop_, &below, 12.0), inner[..1]);
    // Stations further apart than `max_unseen` do not make a range: each of the eight is one.
    assert_eq!(ranges(&loop_, &within(1.0), 4.0).len(), 8);
}

/// The distance to the nominal contour, and not to another part of it.
#[test]
fn the_nearest_point_is_found_near_the_station() {
    // A slot 8 wide: 6 off one wall is 2 from the other.
    let slot = Curve::closed(vec![
        at(0.0, 0.0),
        at(100.0, 0.0),
        at(100.0, 8.0),
        at(0.0, 8.0),
    ]);
    // A corner that was made with a radius of 10, along its bisector: 2.929 from both sides, and
    // 4.142 along the scan.
    let corner = Curve::open(vec![at(0.0, 0.0), at(50.0, 0.0), at(50.0, 50.0)]);
    let cut = (10.0 - 50f64.sqrt()) as f32;
    for (nominal, station, edge, want) in [
        // 1 from the side behind the corner, which is 8 along the contour from a station 5 away.
        (corner.clone(), at(45.0, 0.0), at(49.0, 3.0), 1.0),
        (slot, at(50.0, 0.0), at(50.0, 6.0), 6.0),
        (corner, at(50.0, 0.0), at(50.0 - cut, cut), f64::from(cut)),
    ] {
        let got = contour_deviation(&nominal.unwrap(), &[station], &[Some(edge)], &cfg(1e3));
        let d = got.unwrap().largest.value;
        assert!((d - want).abs() < 1e-5, "{d}, not {want}");
    }
}

fn best(max_unseen: f64) -> ContourDeviationConfig {
    ContourDeviationConfig {
        alignment: ContourAlignment::BestFit,
        ..cfg(max_unseen)
    }
}

/// A part that is shifted by (1.6, 1.2) and turned by 0.01 fits the nominal contour exactly once
/// the motion is out, and the motion is reported.
#[test]
fn a_best_fit_reports_what_it_takes_out() {
    let (x, y) = (3000.0, -2000.0);
    let corners = plate().into_points();
    let nominal = Curve::closed(corners.iter().map(|p| at(p.x + x, p.y + y)).collect()).unwrap();
    let stations = nominal.resample(2.0).unwrap().into_points();
    let centre = Vec2f::new(x + 30.0, y + 20.0);
    let turn = Isometry2f::rotation(0.01);
    let edges: Vec<_> = (stations.iter())
        .map(|p| Some(turn * (p - centre) + centre + Vec2f::new(1.6, 1.2)))
        .collect();
    let placed = contour_deviation(&nominal, &stations, &edges, &cfg(3.0)).unwrap();
    assert!(
        placed.motion.is_none() && placed.zone.value > 3.0,
        "{placed:?}"
    );

    let fitted = contour_deviation(&nominal, &stations, &edges, &best(3.0)).unwrap();
    assert!(fitted.zone.value < 2e-3, "{:?}", fitted.zone);
    assert_eq!(fitted.zone.status, FitStatus::Converged);
    let motion = fitted.motion.unwrap();
    assert!(
        (motion.shift + Vec2f::new(1.6, 1.2)).norm() < 1e-3,
        "{motion:?}"
    );
    assert!(
        (motion.transform.rotation.angle() + 0.01).abs() < 1e-5,
        "{motion:?}"
    );
    let farthest = |(p, q): (&Point2f, &Option<Point2f>)| f64::from((q.unwrap() - p).norm());
    let farthest = stations
        .iter()
        .zip(&edges)
        .map(farthest)
        .fold(0.0, f64::max);
    assert!(
        (motion.largest - farthest).abs() < 2e-3,
        "{motion:?}, not {farthest}"
    );
}

/// Where points change from one side of a corner to the next, a full step of the fit goes too far.
/// Without shorter ones this fit ends at an rms of 3.4.
#[test]
fn a_best_fit_shortens_a_step_that_goes_too_far() {
    let nominal = Curve::closed(vec![at(1.0, 2.0), at(40.0, -1.0), at(36.0, 29.0)]).unwrap();
    let stations = nominal.resample_count(6).unwrap().into_points();
    let off = [
        (-4.0, 0.0),
        (4.0, 2.0),
        (-4.0, 2.0),
        (-4.0, -4.0),
        (1.0, -3.0),
        (-3.0, 3.0),
    ];
    let edges: Vec<_> = (stations.iter().zip(off))
        .map(|(p, (x, y))| Some(p + Vec2f::new(x, y)))
        .collect();
    let got = contour_deviation(&nominal, &stations, &edges, &best(1e3)).unwrap();
    assert_eq!(got.zone.status, FitStatus::Converged);
    assert!(got.rms < 0.4, "{}", got.rms);
}

/// A contour does not say how far a part is along a straight line or turned round a circle.
#[test]
fn a_best_fit_leaves_what_the_contour_does_not_say() {
    let line = Curve::open(vec![at(10.0, 5.0), at(170.0, 125.0)]).unwrap();
    let circle = (0..90).map(|i| {
        let (s, c) = (i as f32 * 4f32.to_radians()).sin_cos();
        at(300.0 + 50.0 * c, 200.0 + 50.0 * s)
    });
    let circle = Curve::closed(circle.collect()).unwrap();
    let rough = |i: usize| Some(0.4 + 0.1 * (i as f32 * 2.3).sin());
    for (name, nominal, free) in [
        (
            "line",
            line,
            (|m| m.shift.dot(&Vec2f::new(0.8, 0.6))) as fn(ContourMotion) -> f32,
        ),
        ("circle", circle, |m| 50.0 * m.transform.rotation.angle()),
    ] {
        let (stations, edges) = probe(&nominal, 4.0, rough);
        let got = contour_deviation(&nominal, &stations, &edges, &best(5.0)).unwrap();
        let motion = got.motion.unwrap();
        assert!(free(motion).abs() < 0.01, "{name} moved freely: {motion:?}");
        assert!(got.rms < 0.41, "{name}: {got:?}");
    }
}

#[test]
fn what_cannot_be_compared_is_refused_by_name() {
    let (stations, edges) = probe(&plate(), 5.0, |_| Some(0.0));
    let run = |stations: &[Point2f], edges: &[Option<Point2f>], cfg: &ContourDeviationConfig| {
        contour_deviation(&plate(), stations, edges, cfg).unwrap_err()
    };
    let far = at(1.0, f32::NEG_INFINITY);
    let (mut bad_stations, mut bad_edges) = (stations.clone(), edges.clone());
    (bad_stations[3], bad_edges[3]) = (far, Some(far));
    let bad_sigma = ContourDeviationConfig {
        point_sigma: Some(-1.0),
        ..cfg(5.0)
    };
    for (name, setting, error) in [
        ("stations has", false, run(&bad_stations, &edges, &cfg(5.0))),
        ("measured has", false, run(&stations, &bad_edges, &cfg(5.0))),
        (
            "measured must",
            false,
            run(&stations, &edges[1..], &cfg(5.0)),
        ),
        ("max_unseen", true, run(&stations, &edges, &cfg(0.0))),
        ("max_unseen", true, run(&stations, &edges, &cfg(f64::NAN))),
        ("point_sigma", true, run(&stations, &edges, &bad_sigma)),
    ] {
        assert_eq!(matches!(error, Error::InvalidConfig(_)), setting, "{error}");
        assert!(
            error.to_string().contains(name),
            "{error} does not say {name}"
        );
    }
    let none = vec![None; stations.len()];
    for error in [run(&stations, &none, &cfg(5.0)), run(&[], &[], &cfg(5.0))] {
        assert!(error.to_string().contains("polarity"), "{error}");
    }
    assert_eq!(
        run(&stations[..3], &edges[..3], &best(5.0)),
        Error::InsufficientData { need: 4, got: 3 }
    );
}
