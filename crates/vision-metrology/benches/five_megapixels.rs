//! One case at 2448×2048, the frame of a common 5 MP camera, for operators whose time follows
//! the size of the image. The other benches use 1280×1024 frames and smaller.
//!
//! Run with `cargo bench -p vision-metrology --bench five_megapixels`.

use std::hint::black_box;
use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};
use vision_metrology::contour::{ContourBuildConfig, build_graph_from_edgels};
use vision_metrology::corr::{
    CorrConfig, CorrTemplate, CorrTemplateConfig, TranslationConfig, TranslationEstimator,
    TranslationStatus, find,
};
use vision_metrology::lsd::{LsdConfig, LsdDetector};
use vision_metrology::matching::{
    ShapeMatcher, ShapeModelBuilder, ShapeModelConfig, ShapeSearchConfig,
};
use vision_metrology::segment::{label_components, watershed};
use vision_metrology::vm_primitives::thin_binary;
use vision_metrology::{Connectivity, Edge2DConfig, Edge2DDetector, Image, Point2f, Rect2f};

const W: usize = 2448;
const H: usize = 2048;

/// Discs on a grid and one L-shaped part, on a background with noise of ±4 grey levels. The part
/// is at `at`, turned by `angle` (rad).
fn scene(at: (f32, f32), angle: f32) -> Image<u8> {
    let (sin, cos) = angle.sin_cos();
    let mut state = 1u64;
    Image::from_fn(W, H, |x, y| {
        let (fx, fy) = (x as f32, y as f32);
        let (dx, dy) = (fx - at.0, fy - at.1);
        let (u, v) = (cos * dx + sin * dy, cos * dy - sin * dx);
        let part = (-60.0..60.0).contains(&u) && (-60.0..-20.0).contains(&v)
            || (-60.0..-20.0).contains(&u) && (-20.0..60.0).contains(&v);
        let near = dx.hypot(dy) < 130.0;
        let disc = (fx % 153.0 - 76.0).hypot(fy % 146.0 - 73.0) < 45.0;
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let noise = (state >> 60) as f32 * 0.5 - 4.0;
        let level = if part || (disc && !near) { 190.0 } else { 60.0 };
        (level + 0.01 * fx + noise) as u8
    })
}

/// The magnitude of the gradient, by central differences.
fn gradient(image: &Image<u8>) -> Image<f32> {
    let at = |x: usize, y: usize| f32::from(image.data()[y.min(H - 1) * W + x.min(W - 1)]);
    Image::from_fn(W, H, |x, y| {
        let gx = at(x + 1, y) - at(x.saturating_sub(1), y);
        let gy = at(x, y + 1) - at(x, y.saturating_sub(1));
        gx.hypot(gy)
    })
}

fn bench(c: &mut Criterion) {
    let mut group = c.benchmark_group("2448x2048");
    // The spread of these is small, and each run is long.
    group
        .sample_size(10)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(3));

    let frame = scene((1290.0, 1105.0), 0.0);
    let turned = scene((1290.0, 1105.0), 0.4);

    let mut edges = Edge2DDetector::new();
    let edge_cfg = Edge2DConfig::default();
    let graph_cfg = ContourBuildConfig::default();
    group.bench_function("edges_and_contours", |b| {
        b.iter(|| {
            let edgels = edges.detect(black_box(&frame), &edge_cfg).unwrap();
            build_graph_from_edgels(W, H, &edgels, &graph_cfg)
        });
    });

    let binary = Image::from_fn(W, H, |x, y| u8::from(frame.data()[y * W + x] > 128));
    group.bench_function("label_components", |b| {
        b.iter(|| label_components(black_box(&binary), Connectivity::C8));
    });

    let relief = gradient(&frame);
    let seeds: Vec<_> = (40..H)
        .step_by(78)
        .flat_map(|y| (40..W).step_by(78).map(move |x| (x, y)))
        .collect();
    assert_eq!(seeds.len(), 806);
    group.bench_function("watershed_806_seeds", |b| {
        b.iter(|| watershed(black_box(&relief), &seeds).unwrap());
    });

    let bar = Image::from_fn(W, H, |_, y| u8::from((800..1200).contains(&y)));
    group.bench_function("thin_bar_400px", |b| {
        b.iter(|| thin_binary(black_box(&bar)))
    });

    let taught = scene((700.0, 675.0), 0.0);
    let window = Rect2f {
        x: 620.0,
        y: 595.0,
        width: 160.0,
        height: 160.0,
    };
    let found = |at: Point2f| (at.x - 1290.0).hypot(at.y - 1105.0) < 2.0;
    for (name, rotation, image) in [
        ("corr_find_160x160_upright", false, &frame),
        ("corr_find_160x160_rotated", true, &turned),
    ] {
        let cfg = CorrTemplateConfig {
            rotation,
            ..Default::default()
        };
        let template = CorrTemplate::from_image(&taught, window, &cfg).unwrap();
        let cfg = CorrConfig {
            rotation,
            ..Default::default()
        };
        let hit = find(&template, image, &cfg).unwrap().expect("found");
        assert!(found(hit.position), "{hit:?}");
        group.bench_function(name, |b| {
            b.iter(|| find(&template, black_box(image), &cfg).unwrap());
        });
    }

    let model = ShapeModelBuilder::new()
        .build(&taught, window, &ShapeModelConfig::default())
        .unwrap();
    let mut matcher = ShapeMatcher::new();
    let cfg = ShapeSearchConfig::default();
    let hits = matcher.find(&turned, &model, &cfg).unwrap();
    assert!(!hits.is_empty());
    group.bench_function("shape_find_360deg", |b| {
        b.iter(|| matcher.find(black_box(&turned), &model, &cfg).unwrap());
    });

    let mut lsd = LsdDetector::new();
    let cfg = LsdConfig {
        downscale_levels: 0,
        ..Default::default()
    };
    group.bench_function("lsd_full_resolution", |b| {
        b.iter(|| lsd.detect(black_box(&frame), &cfg).unwrap());
    });

    // The texture of the `corr` bench, with the middle of the frame left out.
    let texture = |dx: f32, dy: f32| {
        Image::from_fn(W, H, |x, y| {
            let (x, y) = (x as f32 - dx, y as f32 - dy);
            (100.0
                + 25.0 * (x * 0.17 + y * 0.13).sin()
                + 20.0 * (x * 0.08 - y * 0.21).cos()
                + 15.0 * (x * 0.31 + y * 0.07).sin()
                + 10.0 * (x * 0.03 + y * 0.39).cos())
            .round() as u8
        })
    };
    let (before, now) = (texture(0.0, 0.0), texture(0.7, -0.3));
    let mask = Image::from_fn(W, H, |x, y| {
        u8::from(!((W / 3..2 * W / 3).contains(&x) && (H / 3..2 * H / 3).contains(&y)))
    });
    let mask = Some(mask.as_view());
    let cfg = TranslationConfig::default();
    let mut estimator = TranslationEstimator::new();
    let mut estimate = || {
        estimator
            .estimate(&before, &now, mask.as_ref(), mask.as_ref(), None, &cfg)
            .unwrap()
    };
    assert_eq!(estimate().status, TranslationStatus::Accepted);
    group.bench_function("corr_translation_masked", |b| b.iter(&mut estimate));

    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
