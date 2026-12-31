//! `measure::RibbonTracker` end to end, on rendered ribbons with continuous ground truth.
//!
//! Every scene comes from the ribbon fixture (`examples/common/ribbon_scene.rs`): a light ribbon
//! 50 px wide, blurred by σ = 1.2 px, at 180 DN on a 40 DN background, along a line at 17°,
//! a clockwise arc of radius 150 px, or a sine of amplitude 12 px and period 160 px. The
//! fixture's `nearest(p)` gives a point's arc length and signed distance from the true
//! centreline, and `width(s)` the true width.
//!
//! Stations within `END_MARGIN` px of a ribbon end, or of a gap's end, carry no truth
//! (the fixture cuts the ribbon square there) and are left out of accuracy checks.
//!
//! What a shift, a turn, light, pixel type and stride do to a result is in
//! `tests/invariance.rs`; noise is in `tests/accuracy.rs`.

#[path = "../examples/common/ribbon_scene.rs"]
mod ribbon_scene;

// How far a prior may be off and still converge.
#[path = "ribbon/basins.rs"]
mod basins;

// Coupled pairing (ADR-0019).
#[path = "ribbon/coupled.rs"]
mod coupled;

use std::f64::consts::TAU;
use std::num::NonZeroUsize;

use ribbon_scene::{Curve, P2, Raster, RibbonShape, Scene, Step, Stripe, Width};
use vision_metrology::measure::diagnostics::{RibbonStationTrace, explain, explain_ribbon};
use vision_metrology::measure::{
    Caliper, RejectReason, RibbonConfig, RibbonPolarity, RibbonReject, RibbonSample, RibbonStop,
    RibbonTracker, RibbonTuning, TrackedRibbon,
};
use vision_metrology::{Error, Image, Point2f, Vec2f};

const SIZE: (usize, usize) = (340, 280);
const BG: f64 = 40.0;
const FG: f64 = 180.0;
const SIGMA: f64 = 1.2;
const WIDTH: f64 = 50.0;
/// Arc length, px, from a ribbon end or a gap end within which a station carries no truth.
const END_MARGIN: f64 = 10.0;

/// The refined centreline's worst distance from the truth, px, on a noise-free `u8` render
/// with the default config. Measured: 0.019 (line), 0.025 (arc), 0.029 (sine).
const CENTER_TOL: f64 = 0.06;
/// The final stage's worst width error, px, on the same renders. Measured: 0.017 (line),
/// 0.019 (arc), 0.024 (sine).
const WIDTH_TOL: f64 = 0.04;

fn line() -> Curve {
    let a = P2::new(60.0, 70.0);
    Curve::line(a, a + P2::polar(17f64.to_radians()) * 220.0)
}

fn arc() -> Curve {
    Curve::arc(P2::new(170.0, 260.0), 150.0, -2.4, 1.4)
}

fn sine() -> Curve {
    Curve::sine(P2::new(60.0, 150.0), P2::polar(0.1), 240.0, 12.0, 160.0)
}

fn ribbon_on(curve: Curve) -> RibbonShape {
    RibbonShape::new(curve, Width::Const(WIDTH))
}

fn render(shape: &RibbonShape) -> Raster {
    Scene::new(SIZE.0, SIZE.1, shape.clone(), BG, FG, SIGMA).render()
}

/// A prior along `ribbon` from arc length `s0` to `s1`, a vertex every 4 px, moved by
/// `shift` and by `bend(s)` px along the true normal.
fn prior(
    shape: &RibbonShape,
    s0: f64,
    s1: f64,
    shift: P2,
    bend: impl Fn(f64) -> f64,
) -> Vec<Point2f> {
    let n = ((s1 - s0) / 4.0).ceil() as usize;
    (0..=n)
        .map(|k| {
            let s = s0 + (s1 - s0) * k as f64 / n as f64;
            (shape.curve.center(s) + shape.curve.normal(s) * bend(s) + shift).point()
        })
        .collect()
}

/// The standard perturbed prior: 15 px in from each end, shifted by (3, −4) px and bent
/// by ±3 px over the ribbon's length.
fn perturbed(shape: &RibbonShape) -> Vec<Point2f> {
    let len = shape.length();
    prior(shape, 15.0, len - 15.0, P2::new(3.0, -4.0), |s| {
        3.0 * (TAU * s / len).sin()
    })
}

/// Whether arc length `s` carries truth: away from the ends and from every gap's ends.
fn has_truth(shape: &RibbonShape, s: f64) -> bool {
    let away = |a: f64| (s - a).abs() > END_MARGIN;
    away(0.0) && away(shape.length()) && shape.gaps.iter().all(|&(a, b)| away(a) && away(b))
}

/// The worst centreline distance and the worst width error over the stations with truth,
/// and how many stations were checked.
fn errors(ribbon: &TrackedRibbon, shape: &RibbonShape) -> (f64, f64, usize) {
    let (mut center, mut width, mut n) = (0.0f64, 0.0f64, 0);
    for smp in &ribbon.samples {
        let (s, d) = shape.nearest(smp.point);
        if !has_truth(shape, s) {
            continue;
        }
        n += 1;
        center = center.max(d.abs());
        if let Ok(hit) = smp.hit {
            width = width.max((f64::from(hit.pair.width) - shape.width(s)).abs());
        }
    }
    (center, width, n)
}

/// The points as the open curve a ribbon tracker takes.
fn open(points: &[Point2f]) -> vision_metrology::curve::Curve {
    vision_metrology::curve::Curve::open(points.to_vec()).expect("an open curve")
}

fn track(cfg: RibbonConfig, img: &Image<u8>, prior: &[Point2f]) -> TrackedRibbon {
    let mut tracker = RibbonTracker::new(cfg).expect("a valid config");
    tracker
        .track(img.as_view(), &open(prior), None)
        .expect("a trackable prior")
}

/// The refined centreline and the widths are the truth's, station by station, whatever the
/// curve, a width that varies along it, a background nearly as steep as the ribbon's contrast,
/// or a highlight inside the ribbon.
#[test]
fn a_perturbed_prior_converges_onto_the_ribbon() {
    let tapered = |c| RibbonShape::new(c, Width::Linear { w0: 35.0, w1: 65.0 });
    let plain = |r: &RibbonShape| Scene::new(SIZE.0, SIZE.1, r.clone(), BG, FG, SIGMA);
    let sloped = |r: &RibbonShape| {
        // From 20 DN to 133 DN across the image; nothing clips.
        Scene::new(SIZE.0, SIZE.1, r.clone(), 20.0, 140.0, SIGMA)
            .gradient(P2::new(0.0, 0.0), P2::new(0.25, 0.1))
    };
    let shiny = |r: &RibbonShape| {
        plain(r).highlight(Stripe {
            offset: 6.0,
            width: 8.0,
            contrast: 50.0,
        })
    };
    type Draw<'a> = &'a dyn Fn(&RibbonShape) -> Scene;
    let cases: [(&str, RibbonShape, Draw, f64); 6] = [
        ("line", ribbon_on(line()), &plain, WIDTH_TOL),
        ("arc", ribbon_on(arc()), &plain, WIDTH_TOL),
        ("sine", ribbon_on(sine()), &plain, WIDTH_TOL),
        // Measured: 0.038 px.
        ("tapered sine", tapered(sine()), &plain, 0.06),
        ("sloped background", ribbon_on(sine()), &sloped, WIDTH_TOL),
        ("highlight", ribbon_on(arc()), &shiny, WIDTH_TOL),
    ];
    for (name, shape, draw, width_tol) in cases {
        let img = draw(&shape).render().to_u8();
        let got = track(RibbonConfig::default(), &img, &perturbed(&shape));
        let (center, width, n) = errors(&got, &shape);
        let stats = got.summary.stats.expect("a ribbon");
        assert!(n > 40, "{name}: only {n} stations checked");
        assert_eq!(got.summary.support, 1.0, "{name}: every station hits");
        assert!(center < CENTER_TOL, "{name}: centreline {center:.4} px off");
        assert!(width < width_tol, "{name}: width off by {width:.4} px");
        // The first pass carries the prior's error; the loop then converges.
        let first = got.track.passes[0].solve.expect("solved");
        assert!(first.correction_max > 5.0, "{name}: {first:?}");
        assert_eq!(got.track.stop, RibbonStop::Converged, "{name}");
        assert!(
            stats.center_rms < 0.05 && stats.center_max_dev < 0.1,
            "{name}: {stats:?}"
        );
        // Per-station pairing has no path to report.
        assert!(got.summary.path.is_none() && got.track.passes.iter().all(|p| p.path.is_none()));
        let sampled = |s: &RibbonSample| s.margin.is_none() && s.wall.is_none();
        assert!(got.samples.iter().all(sampled), "{name}");
    }
}

/// Every station says why, the one pass weighs and moves nothing, and the curve stays where the
/// prior put it.
#[test]
fn a_missing_ribbon_is_a_result_not_an_error() {
    let shape = ribbon_on(line());
    let prior = perturbed(&shape);
    let flat = Image::new_fill(SIZE.0, SIZE.1, 100u8);
    let light = render(&shape).to_u8();
    let dark = RibbonConfig {
        polarity: RibbonPolarity::Dark,
        ..RibbonConfig::default()
    };
    let no_edge = RibbonReject::Caliper(RejectReason::NoEdge);
    for (name, img, cfg, reason) in [
        ("flat", &flat, RibbonConfig::default(), no_edge),
        ("wrong polarity", &light, dark, RibbonReject::NoPair),
    ] {
        let mut tracker = RibbonTracker::new(cfg).expect("valid");
        let trace = explain_ribbon(&mut tracker, img, &open(&prior), None).expect("a result");
        let got = &trace.result;
        let n = got.samples.len();
        assert_eq!(got.track.stop, RibbonStop::TooFewValid, "{name}");
        assert_eq!(got.track.passes.len(), 1, "{name}");
        assert_eq!(got.track.passes[0].n_valid, 0, "{name}");
        assert_eq!(got.summary.support, 0.0, "{name}");
        assert!(got.summary.stats.is_none(), "{name}");
        assert!(got.samples.iter().all(|s| s.hit == Err(reason)), "{name}");
        assert_eq!(got.summary.rejects, vec![(reason, n)]);
        assert!((got.centerline[0] - prior[0]).norm() < 1e-3, "{name}");
        let pass = &trace.passes[0];
        assert_eq!(
            (&pass.weights, &pass.corrections),
            (&vec![0.0; n], &vec![0.0; n])
        );
        assert!(
            pass.stations
                .iter()
                .chain(&trace.measure)
                .all(|s| s.hit == Err(reason))
        );
    }
}

#[test]
fn a_ribbon_leaving_the_image_is_rejected_where_it_leaves() {
    // Horizontal, running off the right edge at x = 339 and on to x = 500.
    let shape = ribbon_on(Curve::line(P2::new(40.0, 140.0), P2::new(500.0, 140.0)));
    let img = render(&shape).to_u8();
    let prior = prior(&shape, 15.0, 440.0, P2::new(0.0, 4.0), |_| 0.0);
    let got = track(RibbonConfig::default(), &img, &prior);
    let mut off = 0;
    for smp in &got.samples {
        let x = smp.point.x;
        if x > SIZE.0 as f32 + 5.0 {
            // Every edge such a strip finds is in border fill.
            off += 1;
            assert_eq!(
                smp.hit,
                Err(RibbonReject::Caliper(RejectReason::OffImage)),
                "station at x = {x}"
            );
        } else if x < SIZE.0 as f32 - 60.0 {
            let hit = smp.hit.expect("a hit inside the image");
            assert!((hit.pair.center.y - 140.0).abs() < 0.05, "x = {x}: {hit:?}");
            assert!(
                (smp.point.y - 140.0).abs() < 0.05,
                "x = {x}: {:?}",
                smp.point
            );
        }
    }
    assert!(off > 20, "{off} stations off the image");
    let off_image = RibbonReject::Caliper(RejectReason::OffImage);
    assert!(
        got.summary.rejects.iter().any(|&(r, _)| r == off_image),
        "{:?}",
        got.summary.rejects
    );
}

#[test]
fn a_gap_is_bridged_and_reported() {
    let shape = ribbon_on(line()).gap(100.0, 130.0);
    let img = render(&shape).to_u8();
    let got = track(RibbonConfig::default(), &img, &perturbed(&shape));
    let (center, width, _) = errors(&got, &shape);
    let gap = got.summary.longest_gap;
    assert!((gap - 30.0).abs() <= 8.0, "longest gap {gap} px");
    assert!((got.track.passes[0].longest_gap - 30.0).abs() <= 8.0);
    // Inside the gap the curve is bridged, not left behind.
    assert!(center < CENTER_TOL, "centre {center:.4}");
    assert!(width < WIDTH_TOL, "width {width:.4}");
    for smp in &got.samples {
        let (s, _) = shape.nearest(smp.point);
        if s > 100.0 + 3.0 && s < 130.0 - 3.0 {
            assert!(smp.hit.is_err(), "a hit inside the gap at s = {s}");
        }
    }
}

/// The line ribbon with a step 80 DN brighter beyond its +n edge, `near` px outside the edge
/// at the ribbon's start and diverging to 30 px at its end.
fn line_with_step(near: f64) -> (RibbonShape, Image<u8>) {
    let shape = ribbon_on(line());
    let (a, len) = (shape.curve.center(0.0), shape.length());
    let (t, n) = (shape.curve.tangent(0.0), shape.curve.normal(0.0));
    let tilt = ((30.0 - near) / len).atan();
    let dir = t * tilt.cos() + n * tilt.sin();
    let step = Step {
        point: a + n * (0.5 * WIDTH + near),
        normal: dir.perp(),
        contrast: 80.0,
    };
    let scene = Scene::new(SIZE.0, SIZE.1, shape.clone(), BG, FG, SIGMA).step(step);
    (shape, scene.render().to_u8())
}

#[test]
fn clearance_rejects_a_distractor_beside_an_edge() {
    let (shape, img) = line_with_step(3.0);
    let prior = perturbed(&shape);
    let clear = RibbonConfig {
        clearance: Some(8.0),
        ..RibbonConfig::default()
    };
    let got = track(clear, &img, &prior);
    let (mut rejected, mut hits) = (0, 0);
    for smp in &got.samples {
        let (s, _) = shape.nearest(smp.point);
        // The step's distance from the +n edge here.
        let gap = 3.0 + 27.0 * s / shape.length();
        match smp.hit {
            Err(RibbonReject::Clearance) => {
                assert!(gap < 8.0 + 3.0, "rejected with the step {gap:.1} px away");
                rejected += 1;
            }
            Ok(hit) => {
                assert!(gap > 8.0 - 3.0, "a hit with the step {gap:.1} px away");
                let err = (f64::from(hit.pair.width) - WIDTH).abs();
                assert!(
                    err < 0.1,
                    "width off by {err:.3} with the step {gap:.1} px away"
                );
                hits += 1;
            }
            Err(other) => panic!("s = {s:.1}: {other:?}"),
        }
    }
    assert!(
        rejected >= 5 && hits >= 30,
        "{rejected} rejected, {hits} hits"
    );
    // The rejected stations are at the start, so the curve there is extrapolated from the
    // rest; where the ribbon was measured, the curve is on it.
    let worst = got
        .samples
        .iter()
        .filter(|smp| smp.hit.is_ok())
        .map(|smp| shape.nearest(smp.point).1.abs())
        .fold(0.0f64, f64::max);
    assert!(worst < CENTER_TOL, "centre {worst:.4} at a hit");
    assert!(got.summary.support < 1.0 && got.summary.longest_gap > 20.0);

    // Without the gate the same stations measure, beside the distractor.
    let open = track(RibbonConfig::default(), &img, &prior);
    assert_eq!(open.summary.support, 1.0);
}

#[test]
fn without_clearance_a_distractor_near_an_edge_pulls_it() {
    // The step touches the ribbon's +n edge at its start and diverges to 30 px at its end.
    let (shape, img) = line_with_step(0.0);
    let got = track(RibbonConfig::default(), &img, &perturbed(&shape));
    assert_eq!(got.summary.support, 1.0);
    let (mut near, mut far) = (0.0f64, 0.0f64);
    for smp in &got.samples {
        let (s, _) = shape.nearest(smp.point);
        let gap = 30.0 * s / shape.length();
        let hit = smp.hit.expect("a hit");
        let width = f64::from(hit.pair.width) - WIDTH;
        let center = shape.nearest(hit.pair.center).1;
        if gap < 3.0 {
            // The step's rising edge pushes the ribbon's falling one inwards.
            near = near.min(width);
            assert!(
                width < 0.0 && center < 0.0,
                "gap {gap:.1}: {width} / {center}"
            );
        } else if gap > 7.0 {
            far = far.max(width.abs()).max(center.abs());
        }
    }
    // Measured: up to 0.43 px short within 3 px of the step; beyond 7 px, within 0.017 px.
    // Nearer than about 5 px, use `clearance`.
    assert!(near < -0.25 && near > -0.8, "{near}");
    assert!(far < 0.03, "{far}");
}

#[test]
fn bad_priors_are_errors() {
    let img = Image::from_vec(8, 8, vec![0u8; 64]).expect("image");
    let mut tracker = RibbonTracker::new(RibbonConfig::default()).expect("valid");
    let p = Point2f::new(2.0, 3.0);
    // A ribbon has two ends, and a closed curve none.
    let ring = vision_metrology::curve::Curve::closed(vec![
        p,
        Point2f::new(6.0, 3.0),
        Point2f::new(4.0, 6.0),
    ]);
    let ring = ring.expect("a triangle");
    let closed = Error::InvalidConfig("a ribbon's prior must be an open curve");
    assert_eq!(
        tracker.track(img.as_view(), &ring, None).unwrap_err(),
        closed
    );
    assert_eq!(
        explain_ribbon(&mut tracker, img.as_view(), &ring, None).unwrap_err(),
        closed
    );
    // At the end of `f32`'s range the strips cannot be placed: a result, not a panic.
    let far = open(&[Point2f::new(3e38, 3e38), Point2f::new(3e38, f32::MAX)]);
    match tracker.track(img.as_view(), &far, None) {
        Ok(ribbon) => assert_eq!(ribbon.summary.support, 0.0),
        Err(e) => assert!(matches!(e, Error::InvalidConfig(_)), "{e}"),
    }
    let bad = RibbonConfig {
        min_width: 90.0,
        ..RibbonConfig::default()
    };
    assert!(RibbonTracker::new(bad).is_err());
    assert!(tracker.set_config(bad).is_err());
    assert_eq!(tracker.config(), &RibbonConfig::default());
}

/// The default config with `bending_px` and `passes` set, and `tol` tiny when `all_passes`.
fn tuned(bending_px: f32, passes: usize, all_passes: bool) -> RibbonConfig {
    let d = RibbonConfig::default();
    RibbonConfig {
        tuning: RibbonTuning {
            bending_px,
            passes: NonZeroUsize::new(passes).expect("at least one pass"),
            tol: if all_passes { 1e-6 } else { d.tuning.tol },
            ..d.tuning
        },
        ..d
    }
}

/// The penalties act on each pass's correction, so a deviation of the prior shorter than about
/// 2π·bending_px decays over passes rather than in one: `Converged` says that the corrections
/// stopped, not that the curve fits. The final stage's `center_max_dev` reports what is left.
#[test]
fn a_coarse_polygon_prior_converges_only_with_a_short_bending_length() {
    // Six vertices on the arc, one every 40 px: the chords' 1.3 px sagitta varies along
    // the curve faster than the default bending length passes.
    let shape = ribbon_on(arc());
    let img = render(&shape).to_u8();
    let len = shape.length();
    let polygon: Vec<Point2f> = (0..=5)
        .map(|k| 15.0 + (len - 30.0) * f64::from(k) / 5.0)
        .map(|s| shape.curve.center(s).point())
        .collect();
    // Measured: 0.160 px left after 3 passes, 0.41 px after 4, and 0.044 px.
    for (bending_px, passes, lo, hi) in [
        (4.0, 10, 0.11, 0.24),
        (8.0, 10, 0.3, 0.6),
        (2.0, 6, 0.0, 0.07),
    ] {
        let got = track(tuned(bending_px, passes, false), &img, &polygon);
        let (center, _, _) = errors(&got, &shape);
        let max_dev = f64::from(got.summary.stats.expect("hits").center_max_dev);
        assert!(
            center > lo && center < hi,
            "bending_px {bending_px}: {center} px off"
        );
        assert!(
            max_dev > lo && max_dev < hi,
            "the final stage reports {max_dev}"
        );
        assert!(
            lo == 0.0 || got.track.stop == RibbonStop::Converged,
            "{:?}",
            got.track.stop
        );
    }
}

/// A tent 14 px high and 60 px wide on the straight ribbon, seen with a 2 px tangent window: the
/// curvature concentrates at the apex, where the full first correction would turn a segment
/// back on the next one, so the fold guard shortens it.
#[test]
fn a_kinked_prior_is_stepped_without_folding() {
    let shape = ribbon_on(line());
    let img = render(&shape).to_u8();
    let len = shape.length();
    let prior = prior(&shape, 15.0, len - 15.0, P2::new(0.0, 0.0), |s| {
        14.0 * (1.0 - (s - 0.5 * len).abs() / 30.0).max(0.0)
    });
    // Measured: a first step of 0.668; 5.49 px left after one pass and 0.42 px after six.
    for (passes, left) in [(1, 8.0), (6, 0.65)] {
        let mut cfg = tuned(8.0, passes, true);
        cfg.tuning.tangent_window_px = 2.0;
        let got = track(cfg, &img, &prior);
        let (center, _, _) = errors(&got, &shape);
        let scale = got.track.passes[0].solve.expect("solved").step_scale;
        let step = |w: &[Point2f]| (w[1] - w[0]).normalize().dot(&(w[2] - w[1]).normalize());
        let turn = got.centerline.windows(3).map(step).fold(1.0f32, f32::min);
        assert!(scale < 0.8, "first step {scale}");
        assert!(
            turn > 0.9,
            "after {passes} passes segments turn by acos {turn}"
        );
        assert!(center < left, "after {passes} passes: {center} px off");
    }
}

// ── explaining a run ─────────────────────────────────────────────────────

/// The line ribbon with a gap at arc length 150..175, crossed at a shallow angle by a step
/// 80 DN brighter on its +n side, tracked with `min_margin` 0.7:
/// - in the gap, the step's edge has no partner, and the stations find no pair;
/// - where the step runs near the ribbon's −n edge, its edge and the ribbon's +n edge make a
///   second pair whose score is close enough to the ribbon's that the margin gate rejects
///   the station as ambiguous;
/// - everywhere else the ribbon is found.
fn troubled() -> (Image<u8>, Vec<Point2f>, RibbonConfig) {
    let shape = ribbon_on(line()).gap(150.0, 175.0);
    let (len, t, n) = (
        shape.length(),
        shape.curve.tangent(0.0),
        shape.curve.normal(0.0),
    );
    // The step's edge crosses the ribbon at its middle, (s − L/2)/3 px along the normal at
    // arc length s.
    let tilt = (1.0f64 / 3.0).atan();
    let dir = t * tilt.cos() + n * tilt.sin();
    let step = Step {
        point: shape.curve.center(0.5 * len),
        normal: dir.perp(),
        contrast: 80.0,
    };
    let img = Scene::new(SIZE.0, SIZE.1, shape.clone(), BG, FG, SIGMA)
        .step(step)
        .render()
        .to_u8();
    let cfg = RibbonConfig {
        min_margin: Some(0.7),
        ..RibbonConfig::default()
    };
    (img, perturbed(&shape), cfg)
}

/// How many of `stations` found the ribbon, were rejected by a gate before the margin, and
/// were ambiguous.
fn kinds(stations: &[RibbonStationTrace]) -> (usize, usize, usize) {
    let ambiguous = Err(RibbonReject::Ambiguous);
    let hits = stations.iter().filter(|s| s.hit.is_ok()).count();
    let unclear = stations.iter().filter(|s| s.hit == ambiguous).count();
    (hits, stations.len() - hits - unclear, unclear)
}

#[test]
fn explaining_is_tracking_with_every_station_of_every_pass() {
    let (img, prior, cfg) = troubled();
    let mut tracker = RibbonTracker::new(cfg).expect("valid");
    let trace = explain_ribbon(&mut tracker, img.as_view(), &open(&prior), None).expect("tracked");
    // To the bit, signed zeros included: `Debug` prints each float's shortest round-trip form.
    // The tracker that explained tracks as before, after a shorter prior too, and explains the
    // same again.
    let text = |b: &TrackedRibbon| format!("{b:?}");
    assert_eq!(text(&trace.result), text(&track(cfg, &img, &prior)));
    let short = tracker.track(img.as_view(), &open(&prior[..prior.len() / 2]), None);
    assert!(short.expect("tracked").samples.len() < trace.result.samples.len());
    let after = tracker.track(img.as_view(), &open(&prior), None);
    assert_eq!(text(&trace.result), text(&after.expect("tracked")));
    let again = explain_ribbon(&mut tracker, img.as_view(), &open(&prior), None);
    assert_eq!(again.expect("tracked"), trace);

    // The scene has every kind of station. Measured: 30 hits, 6 rejected and 13 ambiguous in
    // the first pass; 38, 7 and 4 in the final stage.
    for (hits, rejected, ambiguous) in [kinds(&trace.passes[0].stations), kinds(&trace.measure)] {
        assert!(
            hits > 20 && rejected >= 4 && ambiguous >= 2,
            "{hits} hits, {rejected} rejected, {ambiguous} ambiguous"
        );
    }

    let ribbon = &trace.result;
    let n = ribbon.samples.len();
    assert_eq!(trace.passes.len(), ribbon.track.passes.len());
    assert!(trace.passes.len() > 1);
    assert_eq!(trace.measure.len(), n);

    let stage = |stations: &[RibbonStationTrace], half_width: f32| {
        for (i, st) in stations.iter().enumerate() {
            // n = t.perp(), exactly.
            assert_eq!(st.normal, Vec2f::new(-st.tangent.y, st.tangent.x), "{i}");
            assert!(
                st.window.0 < 0.0 && st.window.1 > 0.0,
                "{i}: {:?}",
                st.window
            );
            // The strip runs through the station along its normal, from −n to +n.
            let mid = Point2f::from((st.strip.start.coords + st.strip.end.coords) * 0.5);
            assert!((mid - st.point).norm() < 1e-3, "{i}");
            let along = (st.strip.end - st.strip.start).normalize();
            assert!((along - st.normal).norm() < 1e-5, "{i}");
            assert_eq!(st.strip.half_width, half_width);
            // A caliper rejection is the station's; a hit's edges are the caliper's.
            match st.caliper.reject {
                Some(r) => assert_eq!(st.hit, Err(RibbonReject::Caliper(r)), "{i}"),
                None => assert!(!st.caliper.edges.is_empty(), "{i}"),
            }
            if let Ok(hit) = st.hit {
                assert!(st.caliper.edges.contains(&hit.pair.first), "{i}");
                assert!(st.caliper.edges.contains(&hit.pair.second), "{i}");
            }
        }
    };
    for (k, (p, rec)) in trace.passes.iter().zip(&ribbon.track.passes).enumerate() {
        assert_eq!(p.stations.len(), n, "pass {k}");
        assert_eq!(p.weights.len(), n, "pass {k}");
        assert_eq!(p.corrections.len(), n, "pass {k}");
        stage(&p.stations, cfg.track.half_width);
        let valid = p.stations.iter().filter(|s| s.hit.is_ok()).count();
        assert_eq!(valid, rec.n_valid, "pass {k}");
        for (st, &w) in p.stations.iter().zip(&p.weights) {
            assert!(
                st.hit.is_ok() || w == 0.0,
                "pass {k}: a rejected station weighs {w}"
            );
            assert!((0.0..=1.0).contains(&w), "pass {k}: weight {w}");
        }
        let solve = rec.solve.expect("every pass solved");
        let largest = p.corrections.iter().fold(0.0f32, |m, c| m.max(c.abs()));
        assert_eq!(largest, solve.correction_max, "pass {k}");
    }
    // The next pass measured where this one moved the curve: resampling slides a station
    // along the curve, not across it.
    let (p0, p1, mid) = (&trace.passes[0], &trace.passes[1], n / 2);
    let (before, after) = (&p0.stations[mid], &p1.stations[mid]);
    let moved = before.point + before.normal * p0.corrections[mid];
    let (across, along) = (
        (after.point - moved).dot(&before.normal),
        (after.point - moved).dot(&before.tangent),
    );
    // Measured: a 4.72 px correction, then 0.06 px across and 0.74 px along.
    assert!(p0.corrections[mid].abs() > 3.0);
    assert!(
        across.abs() < 0.15 && along.abs() < 2.0,
        "{across} / {along}"
    );

    // The final stage is the result's samples, with the evidence beside them.
    stage(&trace.measure, cfg.measure.half_width);
    for (st, smp) in trace.measure.iter().zip(&ribbon.samples) {
        assert_eq!(
            (st.point, st.normal, st.hit),
            (smp.point, smp.normal, smp.hit)
        );
    }
    // Each caliper trace is `explain` of a caliper of the stage's config at that strip, up to
    // the rounding of the strip's endpoints to `f32`. That changes the profile by up to 2e-4
    // DN, and moves the weakest edge, of 9 DN, by 2.5e-4 px. Where it takes the spacing under a
    // whole pixel the smoothing kernel is one sample longer, and the amplitude 0.6 % lower.
    for st in trace.measure.iter().step_by(5) {
        let mut alone =
            Caliper::strip(st.strip, cfg.measure.to_measure_config()).expect("a valid caliper");
        let again = explain(&mut alone, img.as_view());
        assert_eq!(again.reject, st.caliper.reject);
        assert_eq!(again.edges.len(), st.caliper.edges.len());
        for (a, b) in again.edges.iter().zip(&st.caliper.edges) {
            assert!((a.t - b.t).abs() < 4e-4, "{a:?} and {b:?}");
            assert!(
                (a.amplitude / b.amplitude - 1.0).abs() < 8e-3,
                "{a:?} and {b:?}"
            );
        }
    }
}

/// The names and shapes that a caller reads from a serialized trace.
#[cfg(feature = "serde")]
#[test]
fn a_ribbon_trace_serializes() {
    let (img, prior, cfg) = troubled();
    let mut tracker = RibbonTracker::new(cfg).expect("valid");
    let trace = explain_ribbon(&mut tracker, img.as_view(), &open(&prior), None).expect("tracked");
    let v = serde_json::to_value(&trace).expect("serializable");
    let n = trace.result.samples.len();
    assert_eq!(v["measure"].as_array().map(Vec::len), Some(n));
    assert_eq!(v["passes"][0]["weights"].as_array().map(Vec::len), Some(n));
    let st = &v["passes"][0]["stations"][0];
    assert!(st["strip"]["start"].is_array() && st["caliper"]["profile"].is_array());
    assert!(st["hit"].get("Ok").is_some() || st["hit"].get("Err").is_some());
}
