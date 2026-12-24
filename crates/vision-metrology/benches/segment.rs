use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use vision_metrology::Connectivity;
use vision_metrology::Image;
use vision_metrology::segment::{
    AdaptiveThreshConfig, GrayFeatureConfig, LocalContrastConfig, adaptive_threshold,
    blob_features, component_stats, fill_holes, gray_features, inscribed_circles,
    label_connected_components, otsu_threshold, threshold_hysteresis, threshold_local_contrast,
    watershed,
};

const W: usize = 1280;
const H: usize = 1024;

/// Build a binary image with a checkerboard pattern of 32×32 blocks.
fn checkerboard(w: usize, h: usize) -> Image<u8> {
    let data: Vec<u8> = (0..w * h)
        .map(|i| {
            let x = i % w;
            let y = i / w;
            if ((x / 32) + (y / 32)).is_multiple_of(2) {
                255
            } else {
                0
            }
        })
        .collect();
    Image::from_vec(w, h, data).unwrap()
}

fn bench_otsu(c: &mut Criterion) {
    let img = checkerboard(W, H);
    c.bench_function("otsu_1280x1024", |b| {
        b.iter(|| otsu_threshold(black_box(img.as_view())))
    });
}

fn bench_adaptive(c: &mut Criterion) {
    let img = checkerboard(W, H);
    let cfg = AdaptiveThreshConfig {
        radius: 15,
        offset: 0.0,
    };
    c.bench_function("adaptive_threshold_1280x1024", |b| {
        b.iter(|| adaptive_threshold(black_box(img.as_view()), &cfg).unwrap())
    });
}

fn bench_thresholds(c: &mut Criterion) {
    let img = checkerboard(W, H);
    let cfg = LocalContrastConfig::default();
    c.bench_function("threshold_local_contrast_1280x1024", |b| {
        b.iter(|| threshold_local_contrast(black_box(&img), &cfg).unwrap())
    });
    c.bench_function("threshold_hysteresis_1280x1024", |b| {
        b.iter(|| threshold_hysteresis(black_box(&img), 50.0, 99.0, Connectivity::C8).unwrap())
    });
    c.bench_function("fill_holes_1280x1024", |b| {
        b.iter(|| fill_holes(black_box(&img), None, Connectivity::C8))
    });
}

fn bench_ccl_1280x1024(c: &mut Criterion) {
    let img = checkerboard(W, H);
    c.bench_function("ccl_1280x1024", |b| {
        b.iter(|| label_connected_components(black_box(img.as_view()), Connectivity::C8))
    });
}

fn bench_region_measures(c: &mut Criterion) {
    let img = checkerboard(W, H);
    let labels = label_connected_components(img.as_view(), Connectivity::C4);
    c.bench_function("component_stats_1280x1024", |b| {
        b.iter(|| component_stats(black_box(&labels), 1))
    });
    c.bench_function("blob_features_1280x1024", |b| {
        b.iter(|| blob_features(black_box(&labels), 1))
    });
    c.bench_function("gray_features_1280x1024", |b| {
        b.iter(|| gray_features(black_box(&labels), &img, &GrayFeatureConfig::default()).unwrap())
    });
    c.bench_function("inscribed_circles_1280x1024", |b| {
        b.iter(|| inscribed_circles(black_box(&labels), 1))
    });
}

fn bench_watershed(c: &mut Criterion) {
    // Flat gradient image, seeds at four corners.
    let data = vec![0.0f32; W * H];
    let grad = Image::from_vec(W, H, data).unwrap();
    let seeds = vec![(0usize, 0usize), (W - 1, 0), (0, H - 1), (W - 1, H - 1)];
    c.bench_function("watershed_1280x1024_4seeds", |b| {
        b.iter(|| watershed(black_box(grad.as_view()), black_box(&seeds)).unwrap())
    });
}

criterion_group!(
    benches,
    bench_otsu,
    bench_adaptive,
    bench_thresholds,
    bench_ccl_1280x1024,
    bench_region_measures,
    bench_watershed
);
criterion_main!(benches);
