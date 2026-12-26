#[path = "../examples/gen_showcase/pcb.rs"]
mod pcb;
#[path = "../examples/gen_showcase/photo.rs"]
mod photo;
use criterion::{Criterion, criterion_group, criterion_main};
use vision_metrology::prelude::*;

fn benchmark(c: &mut Criterion) {
    let photo = photo::load_source("pico2_pcb.png").unwrap();
    assert_eq!(photo.rgb.dimensions(), (960, 720));
    let board = photo.luma;
    let mut matcher = ShapeMatcher::new();
    c.bench_function("pico_960x720/teach", |b| {
        b.iter(|| pcb::pad_model(&board).unwrap())
    });
    let (_, model) = pcb::pad_model(&board).unwrap();
    let disjoint = ShapeSearchConfig {
        scale_range: Some((0.8, 0.9)),
        ..pcb::pad_search()
    };
    c.bench_function("pico_960x720/disjoint_scale", |b| {
        b.iter(|| {
            matcher
                .find(&board, &model, &disjoint)
                .expect("a valid config")
        })
    });
    for threshold in [0.70, 0.65] {
        let mut cfg = pcb::pad_search();
        cfg.min_score = Some(threshold);
        let found = matcher.find(&board, &model, &cfg).expect("a valid config");
        let report = pcb::evaluate(&found, &pcb::pads());
        assert_eq!(report.extra, 0);
        assert!(report.hits >= if threshold == 0.65 { 42 } else { 38 });
        c.bench_function(&format!("pico_960x720/find_{threshold:.2}"), |b| {
            b.iter(|| matcher.find(&board, &model, &cfg).expect("a valid config"))
        });
        #[cfg(feature = "rayon")]
        for threads in [2, 4, 8] {
            let n = std::num::NonZeroUsize::new(threads).unwrap();
            let mut matcher = ShapeMatcher::with_threads(n).unwrap();
            c.bench_function(
                &format!("pico_960x720/find_{threshold:.2}_threads_{threads}"),
                |b| b.iter(|| matcher.find(&board, &model, &cfg).expect("a valid config")),
            );
        }
    }
    let mut split = pcb::pad_search();
    split.min_score = Some(0.70);
    split.tuning.proposal_min_score = Some(0.65);
    let found = matcher
        .find(&board, &model, &split)
        .expect("a valid config");
    assert!(found.iter().all(|m| Some(m.score) >= split.min_score));
    c.bench_function("pico_960x720/propose_0.65_accept_0.70", |b| {
        b.iter(|| {
            matcher
                .find(&board, &model, &split)
                .expect("a valid config")
        })
    });
    let traces = photo::load_source("pcb_traces.png").unwrap().luma;
    let mut detector = Edge2DDetector::new();
    let cfg = Edge2DConfig::default();
    let edges = detector.detect(&traces, &cfg).unwrap();
    let graph = pcb::trace_graph(&traces, &edges);
    let mut group = c.benchmark_group("traces_960x699");
    group.bench_function("detect", |b| {
        b.iter(|| detector.detect(&traces, &cfg).unwrap())
    });
    group.bench_function("graph", |b| b.iter(|| pcb::trace_graph(&traces, &edges)));
    group.bench_function("segment", |b| b.iter(|| pcb::trace_segments(&graph)));
    group.bench_function("pipeline", |b| {
        b.iter(|| {
            let edges = detector.detect(&traces, &cfg).unwrap();
            pcb::trace_segments(&pcb::trace_graph(&traces, &edges))
        })
    });
}
criterion_group!(benches, benchmark);
criterion_main!(benches);
