//! `EdgeTracker` benchmarks: one `track` call on a 1280×1024 frame.
//!
//! Run with `cargo bench -p vision-metrology --bench edge_tracker`.
//!
//! The scene is the ribbon fixture's S-bend (two arcs of radius 600 px turning 0.9 rad
//! each, 1080 px long), a light ribbon 50 px wide, blurred by σ 1.2 px, under 2 DN of
//! seeded noise, rendered once outside the timed loop. The tracker follows the ribbon's
//! `+n` wall from a prior 10 px in from each end, 2 px off the wall and bent by a further
//! 1 px sine over its length. The pose count is set through `spacing`; the search
//! half-width is the default 10 px. The benches differ in the selection (`coupled`, the
//! default, or `independent`) and in the profile's derivative (`continuous`, the default,
//! or `dog`, the caliper's derivative of Gaussian on a bilinear profile).
//!
//! The gaps bench removes the ribbon over 30% of its length, in three gaps, and passes a
//! mask that excludes nothing. The explain bench runs `diagnostics::explain_edge`
//! on the default 300-pose case.
//!
//! The closed benches track a disc of radius 172 px, as long round as the S-bend, under
//! the same blur, contrast and noise, from a closed prior 2 px outside it and bent by a
//! further 1 px, with 300 stations.
//!
//! ## Measured numbers (2026-12-03, Apple M4 Pro, release, `lto = "thin"`, `codegen-units = 1`)
//!
//! | Benchmark                                                  | Time      |
//! |-------------------------------------------------------------|-----------|
//! | `edge_track_1280x1024_100poses_coupled_continuous`           | 1.20 ms   |
//! | `edge_track_1280x1024_300poses_coupled_continuous`           | 3.44 ms   |
//! | `edge_track_1280x1024_300poses_independent_continuous`       | 3.31 ms   |
//! | `edge_track_1280x1024_300poses_coupled_dog`                  | 0.29 ms   |
//! | `edge_track_1280x1024_300poses_coupled_continuous_gaps_mask` | 3.46 ms   |
//! | `edge_explain_1280x1024_300poses_coupled_continuous`         | 3.52 ms   |
//!
//! Closed against open, measured together on 2026-12-03 (the machine ran about 8% slower
//! than for the table above):
//!
//! | Selection and profile      | Open, 300 poses | Closed, 300 poses | Ratio |
//! |----------------------------|-----------------|-------------------|-------|
//! | `coupled_continuous`       | 3.72 ms         | 4.04 ms           | 1.08  |
//! | `independent_continuous`   | 3.62 ms         | 3.74 ms           | 1.03  |
//! | `coupled_dog`              | 0.318 ms        | 0.526 ms          | 1.65  |
//!
//! Re-run and update this table, and `docs/performance.md`, whenever the tracker's or the
//! strip caliper's hot path changes.

#[path = "../examples/common/closed_shape.rs"]
mod closed_shape;
#[path = "../examples/common/ribbon_scene.rs"]
mod ribbon_scene;

use std::hint::black_box;

use closed_shape::{Part, Shape};
use criterion::{Criterion, criterion_group, criterion_main};
use ribbon_scene::{Curve, P2, RibbonShape, Scene, Width};
use vision_metrology::curve::Curve as Prior;
use vision_metrology::measure::diagnostics::explain_edge;
use vision_metrology::measure::{
    Derivative, EdgeSelection, EdgeTrackConfig, EdgeTracker, PolaritySelect,
};
use vision_metrology::{Image, Point2f};

const SIZE: (usize, usize) = (1280, 1024);
const WIDTH: f64 = 50.0;

fn s_bend() -> RibbonShape {
    RibbonShape::new(
        Curve::s_bend(P2::new(150.0, 740.0), 0.0, 600.0, -0.9),
        Width::Const(WIDTH),
    )
}

/// The rendered scene, under 2 DN of noise.
fn render(scene: Scene) -> Image<u8> {
    scene.render().noisy(2.0, 7).to_u8()
}

/// The prior: the `+n` wall from 10 px in from each end, a vertex every 4 px, 2 px off
/// and bent by 1 px.
fn prior(ribbon: &RibbonShape) -> Prior {
    let len = ribbon.length();
    let n = ((len - 20.0) / 4.0).ceil() as usize;
    let pts: Vec<Point2f> = (0..=n)
        .map(|k| {
            let s = 10.0 + (len - 20.0) * k as f64 / n as f64;
            let bend = 0.5 * WIDTH + 2.0 + (std::f64::consts::TAU * s / len).sin();
            (ribbon.curve.center(s) + ribbon.curve.normal(s) * bend).point()
        })
        .collect();
    Prior::open(pts).expect("a prior")
}

/// The default config placing `poses` stations on `prior`.
fn config(prior: &Prior, poses: usize, selection: EdgeSelection, dog: bool) -> EdgeTrackConfig {
    let mut cfg = EdgeTrackConfig {
        spacing: prior.length() / (poses - 1) as f32,
        selection,
        ..EdgeTrackConfig::new(PolaritySelect::Falling)
    };
    if dog {
        cfg.caliper.profile.derivative = Derivative::DerivativeOfGaussian;
    }
    cfg
}

fn bench_track(c: &mut Criterion) {
    let ribbon = s_bend();
    let img = render(Scene::new(SIZE.0, SIZE.1, ribbon.clone(), 40.0, 180.0, 1.2));
    let view = img.as_view();
    let prior = prior(&ribbon);
    let coupled = EdgeSelection::default();

    for (id, poses, selection, dog) in [
        (
            "edge_track_1280x1024_100poses_coupled_continuous",
            100,
            coupled,
            false,
        ),
        (
            "edge_track_1280x1024_300poses_coupled_continuous",
            300,
            coupled,
            false,
        ),
        (
            "edge_track_1280x1024_300poses_independent_continuous",
            300,
            EdgeSelection::Independent,
            false,
        ),
        (
            "edge_track_1280x1024_300poses_coupled_dog",
            300,
            coupled,
            true,
        ),
    ] {
        let mut tracker = EdgeTracker::new(config(&prior, poses, selection, dog)).expect("valid");
        let got = tracker.track(view, &prior, None).expect("tracked");
        assert_eq!(got.stations.len(), poses, "{id}");
        assert_eq!(got.summary.support, 1.0, "{id}");
        c.bench_function(id, |b| {
            b.iter(|| {
                let edge = tracker.track(black_box(&view), black_box(&prior), None);
                black_box(edge.expect("tracked").stations.len());
            });
        });
    }
}

fn bench_track_gaps(c: &mut Criterion) {
    let len = s_bend().length();
    let mut ribbon = s_bend();
    for (a, b) in [(0.15, 0.25), (0.45, 0.55), (0.75, 0.85)] {
        ribbon = ribbon.gap(a * len, b * len);
    }
    let scene = Scene::new(SIZE.0, SIZE.1, ribbon.clone(), 40.0, 180.0, 1.2);
    let img = render(scene);
    let view = img.as_view();
    let mask = Image::new_fill(SIZE.0, SIZE.1, 255u8);
    let mask = mask.as_view();
    let prior = prior(&ribbon);
    let cfg = config(&prior, 300, EdgeSelection::default(), false);
    let mut tracker = EdgeTracker::new(cfg).expect("valid");
    let got = tracker.track(view, &prior, Some(&mask)).expect("tracked");
    assert!(
        got.summary.support > 0.6 && got.summary.support < 0.75,
        "support {}",
        got.summary.support
    );
    c.bench_function(
        "edge_track_1280x1024_300poses_coupled_continuous_gaps_mask",
        |b| {
            b.iter(|| {
                let edge = tracker.track(black_box(&view), black_box(&prior), Some(&mask));
                black_box(edge.expect("tracked").stations.len());
            });
        },
    );
}

/// A closed prior of the open benches' length: a disc of radius 172 px, 1080.7 px
/// round, under the same blur, contrast and noise, tracked from a prior 2 px outside it
/// and bent by a further 1 px, with the same station count.
fn bench_track_closed(c: &mut Criterion) {
    let shape = Shape::Disc {
        center: P2::new(640.3, 511.6),
        radius: 172.0,
    };
    let len = shape.length();
    let raster = Part::new(SIZE.0, SIZE.1, shape, 40.0, 180.0, 1.2).render();
    let img = raster.noisy(2.0, 7).to_u8();
    let view = img.as_view();
    let pts = shape.outline(270, 0.0, |s| 2.0 + (std::f64::consts::TAU * s / len).sin());
    let prior = Prior::closed(pts.into_iter().map(P2::point).collect()).expect("a prior");
    let coupled = EdgeSelection::default();
    for (id, selection, dog) in [
        (
            "edge_track_closed_1280x1024_300poses_coupled_continuous",
            coupled,
            false,
        ),
        (
            "edge_track_closed_1280x1024_300poses_independent_continuous",
            EdgeSelection::Independent,
            false,
        ),
        (
            "edge_track_closed_1280x1024_300poses_coupled_dog",
            coupled,
            true,
        ),
    ] {
        let mut cfg = EdgeTrackConfig {
            spacing: prior.length() / 300.0,
            selection,
            ..EdgeTrackConfig::new(PolaritySelect::Rising)
        };
        if dog {
            cfg.caliper.profile.derivative = Derivative::DerivativeOfGaussian;
        }
        let mut tracker = EdgeTracker::new(cfg).expect("valid");
        let got = tracker.track(view, &prior, None).expect("tracked");
        assert_eq!(got.stations.len(), 300, "{id}");
        assert_eq!(got.summary.support, 1.0, "{id}");
        assert!(got.curve.is_closed(), "{id}");
        c.bench_function(id, |b| {
            b.iter(|| {
                let edge = tracker.track(black_box(&view), black_box(&prior), None);
                black_box(edge.expect("tracked").stations.len());
            });
        });
    }
}

fn bench_explain(c: &mut Criterion) {
    let ribbon = s_bend();
    let img = render(Scene::new(SIZE.0, SIZE.1, ribbon.clone(), 40.0, 180.0, 1.2));
    let view = img.as_view();
    let prior = prior(&ribbon);
    let cfg = config(&prior, 300, EdgeSelection::default(), false);
    let mut tracker = EdgeTracker::new(cfg).expect("valid");
    c.bench_function("edge_explain_1280x1024_300poses_coupled_continuous", |b| {
        b.iter(|| {
            let trace = explain_edge(&mut tracker, black_box(&view), black_box(&prior), None);
            black_box(trace.expect("tracked").stations.len());
        });
    });
}

criterion_group!(
    benches,
    bench_track,
    bench_track_gaps,
    bench_track_closed,
    bench_explain
);
criterion_main!(benches);
