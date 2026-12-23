//! Measured bead ends: `BeadTracker` with `BeadConfig::ends`, on straight beads with shaped
//! ends whose signed distance is exact (`bead/end_scene.rs`).
//!
//! - **Both ends.** A bead with a half disc at its start and a square end is closed at both
//!   ends, within a pixel of its outline, from a prior that runs past both.
//! - **Off by default.** Without `ends` the result has none, and turning them on changes
//!   nothing else in the result, to the bit.
//! - **A noise pair past the end.** Under heavy noise and a low caliper threshold, the
//!   final stage's last hit can pair noise several pixels past a square end. The measured
//!   end starts from the bead's own walls and still finds the end.
//! - **Conventions.** A reversed prior swaps the ends, and each rim runs from the `−n`
//!   wall to the `+n` wall.
//! - **Absence.** A bead running off the image leaves that end unobserved; an image
//!   without a bead has no walls at either end.
//! - **No false ends.** A prior stopping 30 px short of the end, and a bead running off
//!   the image about 25 px past the end station, are not reported as measured ends.
//! - **Explaining.** `explain_bead` returns `track`'s ends to the bit, with each end's
//!   rays and evidence.

#[path = "bead/end_scene.rs"]
mod end_scene;

use end_scene::{End, EndScene};
use vision_metrology::measure::diagnostics::explain_bead;
use vision_metrology::measure::{
    BeadCapConfig, BeadCapReject, BeadConfig, BeadEnd, BeadTracker, TrackedBead,
};
use vision_metrology::{Image, Point2f};

const HALF: f64 = 15.0;

/// A bead 30 px wide along a line at 10°, 160 px between its chords, with a half disc at
/// the start and a square end at the chord.
fn scene() -> EndScene {
    let a = 10f64.to_radians();
    let t = [a.cos(), a.sin()];
    let start = [50.0, 60.0];
    EndScene {
        width: 260,
        height: 140,
        a: start,
        b: [start[0] + 160.0 * t[0], start[1] + 160.0 * t[1]],
        half: HALF,
        start: End::Round,
        end: End::Square { depth: 0.0 },
        bg: 40.0,
        fg: 180.0,
        blur: 1.2,
        distractor: None,
    }
}

/// A prior along the axis from `s0` to `s1` px of arc length from `a`, 2 px off it.
fn prior(sc: &EndScene, s0: f64, s1: f64) -> Vec<Point2f> {
    let (t, n) = sc.frame();
    (0..=40)
        .map(|k| {
            let s = s0 + (s1 - s0) * f64::from(k) / 40.0;
            Point2f::new(
                (sc.a[0] + s * t[0] + 2.0 * n[0]) as f32,
                (sc.a[1] + s * t[1] + 2.0 * n[1]) as f32,
            )
        })
        .collect()
}

fn config() -> BeadConfig {
    BeadConfig {
        min_width: 15.0,
        max_width: 45.0,
        ends: Some(BeadCapConfig::default()),
        ..BeadConfig::default()
    }
}

/// The worst |signed distance| of an end's rim from the outline.
fn worst(sc: &EndScene, end: &BeadEnd) -> f64 {
    let cap = end.cap.as_ref().expect("measured");
    sc.distances(&cap.rim)
        .into_iter()
        .fold(0.0, |m, d| m.max(d.abs()))
}

/// The points as the open curve a bead tracker takes.
fn open(points: &[Point2f]) -> vision_metrology::curve::Curve {
    vision_metrology::curve::Curve::open(points.to_vec()).expect("an open curve")
}

fn track(cfg: BeadConfig, img: &Image<u8>, prior: &[Point2f]) -> TrackedBead {
    BeadTracker::new(cfg)
        .expect("valid")
        .track(img, &open(prior), None)
        .expect("tracked")
}

#[test]
fn both_ends_are_closed_from_a_prior_past_them() {
    let sc = scene();
    let bead = track(config(), &sc.image(0.0, 0), &prior(&sc, -12.0, 172.0));
    let ends = bead.ends.as_ref().expect("ends are on");
    let (start, end) = (worst(&sc, &ends.start), worst(&sc, &ends.end));
    eprintln!("worst rim distance: start (half disc) {start:.3} px, end (square) {end:.3} px");
    // Measured: 0.25 and 0.86 px; the square end's worst is at a blurred corner.
    assert!(
        start < 0.5,
        "the half disc's rim is {start:.3} px off at worst"
    );
    assert!(
        end < 1.2,
        "the square end's rim is {end:.3} px off at worst"
    );
    // The end stations are stations with walls, inside the bead.
    for e in [&ends.start, &ends.end] {
        let i = e.station.expect("an end station");
        assert!(bead.samples[i].hit.is_ok());
    }
    let s = ends.start.cap.as_ref().unwrap();
    let e = ends.end.cap.as_ref().unwrap();
    assert_eq!(s.rim.len(), 61);
    assert_eq!(s.coverage, 1.0);
    assert!(s.evidence > 0.6 && e.evidence > 0.6);
    // The half disc reaches a half chord past its station's chord, and the square end
    // about the half chord's half the tracker steps back by.
    let past_b = |p: Point2f| {
        let (t, _) = sc.frame();
        (f64::from(p.x) - sc.b[0]) * t[0] + (f64::from(p.y) - sc.b[1]) * t[1]
    };
    let tip = e
        .rim
        .iter()
        .map(|&p| past_b(p))
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        tip.abs() < 1.0,
        "the square end's rim reaches {tip:.2} px past the end"
    );
}

#[test]
fn ends_are_off_by_default_and_change_nothing_else() {
    let sc = scene();
    let img = sc.image(2.0, 7);
    let p = prior(&sc, -12.0, 172.0);
    let off = track(
        BeadConfig {
            ends: None,
            ..config()
        },
        &img,
        &p,
    );
    assert_eq!(off.ends, None);
    assert_eq!(BeadConfig::default().ends, None);
    let mut on = track(config(), &img, &p);
    assert!(on.ends.is_some());
    on.ends = None;
    assert_eq!(on, off, "measuring the ends changes nothing else");
}

/// The regression for a station past the bead's end that pairs noise: 25 DN of noise on
/// 140 DN of contrast, a caliper threshold of 5 in both stages, a prior 10 px past a
/// square end. In 8 of the first 120 trials the final stage's last hit pairs noise more
/// than 3 px past the end; in the two kept here it lies 7.8 and 10.5 px past the end and
/// 6.1 and 5.0 px off the axis.
#[test]
fn a_noise_pair_past_the_end_does_not_move_the_measured_end() {
    let sc = scene();
    let (t, n) = sc.frame();
    let mut cfg = config();
    cfg.track.threshold = 5.0;
    cfg.measure.threshold = 5.0;
    let along = |p: Point2f| {
        let q = [f64::from(p.x) - sc.b[0], f64::from(p.y) - sc.b[1]];
        (q[0] * t[0] + q[1] * t[1], q[0] * n[0] + q[1] * n[1])
    };
    for seed in [8u64, 50] {
        let bead = track(cfg, &sc.image(25.0, seed), &prior(&sc, 20.0, 170.0));
        let last = bead
            .samples
            .iter()
            .rposition(|s| s.hit.is_ok())
            .expect("hits");
        let (past, across) = along(bead.samples[last].point);
        eprintln!("seed {seed}: last hit {past:.1} px past the end, {across:.1} px across");
        assert!(
            past > 5.0,
            "the fixture's last hit pairs noise past the end"
        );

        let end = &bead.ends.as_ref().expect("ends are on").end;
        let station = end.station.expect("an end station");
        let (inside, _) = along(bead.samples[station].point);
        assert!(
            inside < 0.0,
            "the end station lies inside the bead, {inside:.1} px"
        );
        let cap = end.cap.as_ref().expect("measured");
        let mut d: Vec<f64> = sc.distances(&cap.rim).iter().map(|v| v.abs()).collect();
        d.sort_by(f64::total_cmp);
        let (median, worst) = (d[d.len() / 2], d[d.len() - 1]);
        eprintln!("  measured end: median {median:.2} px, worst {worst:.2} px from the outline");
        // Measured: medians 0.20 and 0.28 px, worst 1.86 and 1.33 px.
        assert!(
            median < 0.4 && worst < 2.8,
            "median {median:.2}, worst {worst:.2}"
        );
    }
}

#[test]
fn a_reversed_prior_swaps_the_ends() {
    let sc = scene();
    let img = sc.image(0.0, 0);
    let p = prior(&sc, -12.0, 172.0);
    let rev: Vec<Point2f> = p.iter().rev().copied().collect();
    let fwd = track(config(), &img, &p).ends.expect("ends");
    let bwd = track(config(), &img, &rev).ends.expect("ends");
    for (a, b) in [(&fwd.start, &bwd.end), (&fwd.end, &bwd.start)] {
        let (a, b) = (a.cap.as_ref().unwrap(), b.cap.as_ref().unwrap());
        // The normals flip, so the rim runs the other way round.
        for (p, q) in a.rim.iter().zip(b.rim.iter().rev()) {
            assert!((*p - *q).norm() < 0.05, "{p:?} against {q:?}");
        }
        assert!((a.outward - b.outward).norm() < 1e-3);
    }
}

#[test]
fn an_end_off_the_image_is_unobserved_and_a_missing_bead_has_no_walls() {
    // The square end runs 5 px past the image's right edge.
    let sc = EndScene {
        b: [264.0, 88.2],
        ..scene()
    };
    let bead = track(config(), &sc.image(0.0, 0), &prior(&sc, -12.0, 200.0));
    let ends = bead.ends.expect("ends are on");
    assert!(ends.start.cap.is_ok(), "{:?}", ends.start.cap);
    assert!(
        matches!(
            ends.end.cap,
            Err(BeadCapReject::Unobserved | BeadCapReject::NoWalls)
        ),
        "{:?}",
        ends.end.cap
    );

    let flat = Image::from_vec(260, 140, vec![40u8; 260 * 140]).expect("sized");
    let none = track(config(), &flat, &prior(&scene(), 0.0, 160.0));
    let ends = none.ends.expect("ends are on");
    for e in [&ends.start, &ends.end] {
        assert_eq!(e.station, None);
        assert_eq!(e.cap, Err(BeadCapReject::NoWalls));
    }
}

/// The end, measured from a prior along the axis from `s0` to `s1` on `sc`.
fn end_from(sc: &EndScene, s0: f64, s1: f64) -> (TrackedBead, f64) {
    let bead = track(config(), &sc.image(0.0, 0), &prior(sc, s0, s1));
    let (t, _) = sc.frame();
    let i = bead
        .ends
        .as_ref()
        .unwrap()
        .end
        .station
        .expect("an end station");
    let p = bead.samples[i].point;
    let along = (f64::from(p.x) - sc.a[0]) * t[0] + (f64::from(p.y) - sc.a[1]) * t[1];
    (bead, along)
}

#[test]
fn a_prior_stopping_short_of_the_end_leaves_it_open() {
    // The prior stops 30 px short of the square end, so the end station lies more than
    // the search's two half chords (30 px) from it: the walls go on, and no end closes them.
    let sc = scene();
    let (bead, at) = end_from(&sc, -12.0, 130.0);
    assert!(
        160.0 - at > 30.0,
        "the end station is {:.1} px from the end",
        160.0 - at
    );
    let ends = bead.ends.unwrap();
    assert_eq!(ends.end.cap, Err(BeadCapReject::Open));
    assert!(ends.start.cap.is_ok(), "{:?}", ends.start.cap);
}

#[test]
fn a_bead_running_off_the_image_is_not_measured_as_ended() {
    // The bead runs on past the image's right edge, and the prior stops where the end
    // station lies about 25 px from it, inside the search's two half chords.
    let (t, _) = scene().frame();
    let sc = EndScene {
        b: [50.0 + 260.0 * t[0], 60.0 + 260.0 * t[1]],
        ..scene()
    };
    let (bead, at) = end_from(&sc, -12.0, 195.0);
    let border = (259.0 - sc.a[0]) / t[0];
    let gap = border - at;
    assert!(
        (20.0..30.0).contains(&gap),
        "the end station is {gap:.1} px from the edge"
    );
    let cap = &bead.ends.unwrap().end.cap;
    assert!(
        matches!(cap, Err(BeadCapReject::Open | BeadCapReject::Unobserved)),
        "{cap:?}"
    );
}

#[test]
fn explain_bead_traces_the_ends_to_the_bit() {
    let sc = scene();
    let img = sc.image(3.0, 11);
    let p = prior(&sc, -12.0, 172.0);
    let mut tracker = BeadTracker::new(config()).expect("valid");
    let trace = explain_bead(&mut tracker, &img, &open(&p), None).expect("tracked");
    assert_eq!(
        trace.result,
        tracker.track(&img, &open(&p), None).expect("tracked")
    );
    let ends = trace.result.ends.as_ref().expect("ends are on");
    for (traced, end) in [(&trace.start_cap, &ends.start), (&trace.end_cap, &ends.end)] {
        let traced = traced.as_ref().expect("the end ran");
        assert_eq!(Some(traced.station), end.station);
        assert_eq!(traced.cap, end.cap);
        assert_eq!(traced.rays, 61);
        assert_eq!(traced.response.len(), traced.rays * traced.radii.len());
        assert_eq!(traced.evidence.len(), traced.response.len());
        let cap = end.cap.as_ref().expect("measured");
        assert_eq!(traced.center, cap.center);
        assert_eq!(traced.outward, cap.outward);
        // The search reaches two half chords.
        let reach = *traced.radii.last().unwrap();
        assert!(reach >= 2.0 * traced.half_chord && reach < 2.0 * traced.half_chord + 0.3);
    }
    // Without ends there is nothing to trace.
    let mut plain = BeadTracker::new(BeadConfig {
        ends: None,
        ..config()
    })
    .expect("valid");
    let trace = explain_bead(&mut plain, &img, &open(&p), None).expect("tracked");
    assert!(trace.start_cap.is_none() && trace.end_cap.is_none());
}

#[test]
fn an_invalid_end_config_is_rejected() {
    let mut cap = BeadCapConfig::default();
    cap.tuning.rays = 2;
    let cfg = BeadConfig {
        ends: Some(cap),
        ..config()
    };
    assert!(BeadTracker::new(cfg).is_err());
}

#[test]
fn visibility_reaches_end_rays_between_the_walls() {
    use vision_metrology::measure::Derivative;
    let sc = scene();
    let img = sc.image(0.0, 0);
    let p = prior(&sc, -12.0, 172.0);
    let mut cfg = config();
    cfg.track.profile.derivative = Derivative::Continuous;
    cfg.measure.profile.derivative = Derivative::Continuous;
    let mut tracker = BeadTracker::new(cfg).unwrap();
    let reference = tracker.track(&img, &open(&p), None).unwrap().ends.unwrap();
    assert!(reference.end.cap.is_ok());
    let mut mask = Image::from_vec(sc.width, sc.height, vec![255u8; sc.width * sc.height]).unwrap();
    // Cover the square cut across its middle, leaving the opposite end clear.
    for y in 78..98 {
        mask.as_view_mut().row_mut(y)[201..215].fill(0);
    }
    let got = tracker
        .track(&img, &open(&p), Some(&mask.as_view()))
        .unwrap()
        .ends
        .unwrap();
    assert!(got.start.cap.is_ok());
    assert!(matches!(got.end.cap, Err(BeadCapReject::Unobserved)));
}
