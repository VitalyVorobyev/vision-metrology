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
//! ## Measured numbers (2026-12-02, Apple M4 Pro, release, `lto = "thin"`, `codegen-units = 1`)
//!
//! | Benchmark                                                  | Time      |
//! |-------------------------------------------------------------|-----------|
//! | `edge_track_1280x1024_100poses_coupled_continuous`           | 1.24 ms   |
//! | `edge_track_1280x1024_300poses_coupled_continuous`           | 3.54 ms   |
//! | `edge_track_1280x1024_300poses_independent_continuous`       | 3.40 ms   |
//! | `edge_track_1280x1024_300poses_coupled_dog`                  | 0.30 ms   |
//! | `edge_track_1280x1024_300poses_coupled_continuous_gaps_mask` | 3.41 ms   |
//! | `edge_explain_1280x1024_300poses_coupled_continuous`         | 3.62 ms   |
//!
//! Re-run and update this table, and `docs/performance.md`, whenever the tracker's or the
//! strip caliper's hot path changes.

#[path = "../examples/common/ribbon.rs"]
mod ribbon;

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use ribbon::{Curve, P2, Ribbon, Scene, Width};
use vision_metrology::curve::Curve as Prior;
use vision_metrology::measure::diagnostics::explain_edge;
use vision_metrology::measure::{
    Derivative, EdgeSelection, EdgeTrackConfig, EdgeTracker, PolaritySelect,
};
use vision_metrology::{Image, Point2f};

const SIZE: (usize, usize) = (1280, 1024);
const WIDTH: f64 = 50.0;

fn s_bend() -> Ribbon {
    Ribbon::new(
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
fn prior(ribbon: &Ribbon) -> Prior {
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
        polarity: PolaritySelect::Falling,
        spacing: prior.length() / (poses - 1) as f32,
        selection,
        ..EdgeTrackConfig::default()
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

criterion_group!(benches, bench_track, bench_track_gaps, bench_explain);
criterion_main!(benches);
