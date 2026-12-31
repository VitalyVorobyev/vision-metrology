//! `RibbonTracker` benchmarks: one `track` call on a 1280×1024 frame.
//!
//! Run with `cargo bench -p vision-metrology --bench ribbon`.
//!
//! The scene is the ribbon fixture's S-bend (two arcs of radius 600 px turning 0.9 rad
//! each, 1080 px long), a light ribbon 50 px wide, blurred by σ 1.2 px, under 2 DN of
//! seeded noise, rendered once outside the timed loop. The prior is the truth from 10 px
//! in from each end, moved 2 px along the normal and bent by a further 1 px sine over its
//! length. `tol` is tiny, so every configured pass runs. The pose count is set through
//! `spacing`; `s15` and `s30` are the tracking reach, `track.max_offset`.
//!
//! The gaps bench removes the ribbon over 30% of its length, in three gaps, and adds a
//! distractor step beside it. The explain bench runs `diagnostics::explain_ribbon` on the
//! 300-pose, 3-pass case. The narrow benches put a ribbon 6 px wide on the same S-bend,
//! with a width range of 2–12 px and a reach of 8 px, the coupled path's prototype state
//! space, with per-station and with coupled pairing (ADR-0019).
//!
//! The ends benches measure the S-bend's two square ends: the 300-pose, 3-pass case with
//! `RibbonConfig::ends` set, and `RibbonCapper` alone on one end, from walls 5 px inside it
//! (61 rays out to two half chords, 25 px, every 0.25 px). Their numbers are in
//! `docs/performance.md`.
//!
//! ## Measured ranges on Apple M4 Pro, release
//!
//! Criterion estimates across three runs under varying load. The continuous cases
//! verify identical results before timing the cost of an all-visible mask.
//!
//! | 300 stations, narrow ribbon, one coupled pass | Time |
//! |---|---|
//! | Default derivative | 2.22–3.94 ms |
//! | Continuous | 24.28–33.37 ms |
//! | Continuous with visibility | 26.73–42.86 ms |
//!
//! See `docs/performance.md` for all cases and measurement conditions.

#[path = "../examples/common/ribbon_scene.rs"]
mod ribbon_scene;

use std::hint::black_box;
use std::num::NonZeroUsize;

use criterion::{Criterion, criterion_group, criterion_main};
use ribbon_scene::{Curve, P2, RibbonShape, Scene, Step, Width};
use vision_metrology::Image;
use vision_metrology::curve::Curve as Path;
use vision_metrology::measure::diagnostics::explain_ribbon;
use vision_metrology::measure::{
    Derivative, RibbonCaliper, RibbonCapConfig, RibbonCapper, RibbonConfig, RibbonCoupling,
    RibbonPairing, RibbonPolarity, RibbonTracker, RibbonTuning,
};

const SIZE: (usize, usize) = (1280, 1024);

fn s_bend() -> RibbonShape {
    RibbonShape::new(
        Curve::s_bend(P2::new(150.0, 740.0), 0.0, 600.0, -0.9),
        Width::Const(50.0),
    )
}

/// The rendered scene, under 2 DN of noise.
fn render(scene: Scene) -> Image<u8> {
    scene.render().noisy(2.0, 7).to_u8()
}

/// The prior: 10 px in from each end, a vertex every 4 px, 2 px off and bent by 1 px.
fn prior(shape: &RibbonShape) -> Path {
    let len = shape.length();
    let n = ((len - 20.0) / 4.0).ceil() as usize;
    let points = (0..=n)
        .map(|k| {
            let s = 10.0 + (len - 20.0) * k as f64 / n as f64;
            let bend = 2.0 + (std::f64::consts::TAU * s / len).sin();
            (shape.curve.center(s) + shape.curve.normal(s) * bend).point()
        })
        .collect();
    Path::open(points).expect("an open curve")
}

/// The polyline length of `prior`, px.
fn length(prior: &Path) -> f32 {
    prior
        .points()
        .windows(2)
        .map(|w| (w[1] - w[0]).norm())
        .sum()
}

/// The default config placing `poses` stations on `prior`, every one of `passes` run,
/// with a tracking reach of `reach` px.
fn config(prior: &Path, poses: usize, passes: usize, reach: f32) -> RibbonConfig {
    let d = RibbonConfig::default();
    RibbonConfig {
        spacing: length(prior) / (poses - 1) as f32,
        track: RibbonCaliper {
            max_offset: reach,
            ..d.track
        },
        tuning: RibbonTuning {
            passes: NonZeroUsize::new(passes).expect("at least one pass"),
            tol: 1e-6,
            ..d.tuning
        },
        ..d
    }
}

fn bench_track(c: &mut Criterion) {
    let shape = s_bend();
    let img = render(Scene::new(SIZE.0, SIZE.1, shape.clone(), 40.0, 180.0, 1.2));
    let view = img.as_view();
    let prior = prior(&shape);

    for (id, poses, passes, reach) in [
        ("ribbon_track_1280x1024_100poses_s15_1pass", 100, 1, 15.0),
        ("ribbon_track_1280x1024_300poses_s15_1pass", 300, 1, 15.0),
        ("ribbon_track_1280x1024_300poses_s15_3pass", 300, 3, 15.0),
        ("ribbon_track_1280x1024_300poses_s30_3pass", 300, 3, 30.0),
    ] {
        let mut tracker = RibbonTracker::new(config(&prior, poses, passes, reach)).expect("valid");
        let got = tracker.track(view, &prior, None).expect("tracked");
        assert_eq!(got.samples.len(), poses, "{id}");
        assert_eq!(got.track.passes.len(), passes, "{id}");
        assert_eq!(got.summary.support, 1.0, "{id}");
        c.bench_function(id, |b| {
            b.iter(|| {
                let ribbon = tracker.track(black_box(&view), black_box(&prior), None);
                black_box(ribbon.expect("tracked").samples.len());
            });
        });
    }
}

fn bench_track_gaps(c: &mut Criterion) {
    let len = s_bend().length();
    let mut shape = s_bend();
    for (a, b) in [(0.15, 0.25), (0.45, 0.55), (0.75, 0.85)] {
        shape = shape.gap(a * len, b * len);
    }
    // A step 60 DN brighter 8 px beyond the ribbon's +n edge at a third of its length, along
    // the tangent there: the ribbon curves away from it on both sides.
    let s = len / 3.0;
    let n = shape.curve.normal(s);
    let step = Step {
        point: shape.curve.center(s) + n * (25.0 + 8.0),
        normal: n,
        contrast: 60.0,
    };
    let img = render(Scene::new(SIZE.0, SIZE.1, shape.clone(), 40.0, 180.0, 1.2).step(step));
    let view = img.as_view();
    let prior = prior(&shape);
    let mut tracker = RibbonTracker::new(config(&prior, 300, 3, 15.0)).expect("valid");
    let got = tracker.track(view, &prior, None).expect("tracked");
    assert_eq!(got.track.passes.len(), 3);
    assert!(
        got.summary.support > 0.6 && got.summary.support < 0.75,
        "support {}",
        got.summary.support
    );
    c.bench_function(
        "ribbon_track_1280x1024_300poses_s15_3pass_30pct_gaps",
        |b| {
            b.iter(|| {
                let ribbon = tracker.track(black_box(&view), black_box(&prior), None);
                black_box(ribbon.expect("tracked").samples.len());
            });
        },
    );
}

fn bench_explain(c: &mut Criterion) {
    let shape = s_bend();
    let img = render(Scene::new(SIZE.0, SIZE.1, shape.clone(), 40.0, 180.0, 1.2));
    let view = img.as_view();
    let prior = prior(&shape);
    let mut tracker = RibbonTracker::new(config(&prior, 300, 3, 15.0)).expect("valid");
    c.bench_function("ribbon_explain_1280x1024_300poses_s15_3pass", |b| {
        b.iter(|| {
            let trace = explain_ribbon(&mut tracker, black_box(&view), black_box(&prior), None);
            black_box(trace.expect("tracked").measure.len());
        });
    });
}

/// A narrow ribbon, 6 px wide on the S-bend under 2 DN of noise, searched with a width range
/// of 2–12 px and a reach of 8 px: the coupled path's state space is the prototype's.
fn bench_coupled(c: &mut Criterion) {
    let shape = RibbonShape::new(
        Curve::s_bend(P2::new(150.0, 740.0), 0.0, 600.0, -0.9),
        Width::Const(6.0),
    );
    let img = render(Scene::new(SIZE.0, SIZE.1, shape.clone(), 40.0, 180.0, 1.0));
    let view = img.as_view();
    let prior = prior(&shape);
    for (id, passes, pairing) in [
        (
            "ribbon_track_narrow_300poses_s8_3pass",
            3,
            RibbonPairing::PerStation,
        ),
        (
            "ribbon_track_narrow_300poses_s8_1pass_coupled",
            1,
            RibbonPairing::Coupled(RibbonCoupling::default()),
        ),
        (
            "ribbon_track_narrow_300poses_s8_3pass_coupled",
            3,
            RibbonPairing::Coupled(RibbonCoupling::default()),
        ),
    ] {
        let cfg = RibbonConfig {
            min_width: 2.0,
            max_width: 12.0,
            pairing,
            ..config(&prior, 300, passes, 8.0)
        };
        let mut tracker = RibbonTracker::new(cfg).expect("valid");
        let got = tracker.track(view, &prior, None).expect("tracked");
        assert_eq!(got.samples.len(), 300, "{id}");
        assert!(
            got.summary.support > 0.95,
            "{id}: {:?}",
            got.summary.rejects
        );
        c.bench_function(id, |b| {
            b.iter(|| {
                let ribbon = tracker.track(black_box(&view), black_box(&prior), None);
                black_box(ribbon.expect("tracked").samples.len());
            });
        });
    }
    // Identical work with and without visibility checks. Mask creation and the
    // equivalence check are outside the timed loop.
    let mut cfg = RibbonConfig {
        min_width: 2.0,
        max_width: 12.0,
        pairing: RibbonPairing::Coupled(RibbonCoupling::default()),
        ..config(&prior, 300, 1, 8.0)
    };
    cfg.track.profile.derivative = Derivative::Continuous;
    cfg.measure.profile.derivative = Derivative::Continuous;
    let mut tracker = RibbonTracker::new(cfg).unwrap();
    let mask = Image::from_vec(SIZE.0, SIZE.1, vec![1u8; SIZE.0 * SIZE.1]).unwrap();
    let visible = mask.as_view();
    let reference = tracker.track(view, &prior, None).unwrap();
    assert!(reference.summary.support > 0.95);
    assert_eq!(
        tracker.track(view, &prior, Some(&visible)).unwrap(),
        reference
    );
    for (name, mask) in [
        ("ribbon_coupled_continuous_300poses", None),
        ("ribbon_coupled_continuous_300poses_visible", Some(&visible)),
    ] {
        c.bench_function(name, |b| {
            b.iter(|| {
                tracker
                    .track(black_box(view), black_box(&prior), black_box(mask))
                    .unwrap()
            });
        });
    }
}

/// The S-bend's square ends: the tracker measuring both, and the capper alone on one.
fn bench_ends(c: &mut Criterion) {
    let shape = s_bend();
    let img = render(Scene::new(SIZE.0, SIZE.1, shape.clone(), 40.0, 180.0, 1.2));
    let view = img.as_view();
    let prior = prior(&shape);
    let cfg = RibbonConfig {
        ends: Some(RibbonCapConfig::default()),
        ..config(&prior, 300, 3, 15.0)
    };
    let mut tracker = RibbonTracker::new(cfg).expect("valid");
    let got = tracker.track(view, &prior, None).expect("tracked");
    let ends = got.ends.expect("ends are on");
    assert!(ends.start.cap.is_ok() && ends.end.cap.is_ok(), "{ends:?}");
    c.bench_function("ribbon_track_1280x1024_300poses_s15_3pass_ends", |b| {
        b.iter(|| {
            let ribbon = tracker.track(black_box(&view), black_box(&prior), None);
            black_box(ribbon.expect("tracked").ends.is_some());
        });
    });

    let s = shape.length() - 5.0;
    let (p, n) = (shape.center(s), shape.normal(s));
    let walls = [p - n * 25.0, p + n * 25.0];
    let heading = shape.tangent(s);
    let mut capper = RibbonCapper::new(RibbonCapConfig::default()).expect("valid");
    let cap = capper.measure(view, None, walls, heading, RibbonPolarity::Light);
    assert!(cap.is_ok(), "{cap:?}");
    c.bench_function("ribbon_cap_50px_61rays", |b| {
        b.iter(|| {
            let cap = capper.measure(
                black_box(view),
                None,
                black_box(walls),
                heading,
                RibbonPolarity::Light,
            );
            black_box(cap.expect("measured").extent);
        });
    });
}

criterion_group!(
    benches,
    bench_track,
    bench_track_gaps,
    bench_explain,
    bench_coupled,
    bench_ends
);
criterion_main!(benches);
