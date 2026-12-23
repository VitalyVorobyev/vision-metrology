use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use vision_metrology::Image;
use vision_metrology::surface::{InspectConfig, ReferenceModel, SurfaceInspector};

const W: usize = 1280;
const H: usize = 1024;

fn part(seed: usize) -> Image<u8> {
    Image::from_fn(W, H, |x, y| {
        let i = ((seed << 24) | (y * W + x)) as u64;
        let noise = (i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 61) as u8;
        (60 + 80 * ((x / 40 + y / 40) % 2)) as u8 + noise
    })
}

fn bench_surface(c: &mut Criterion) {
    let mut model = ReferenceModel::new(W, H).unwrap();
    for seed in 0..10 {
        model.add(part(seed), None).unwrap();
    }
    let img = part(77);
    let wide = Image::from_fn(W, H, |x, y| f32::from(img.data()[y * W + x]));
    let mask = Image::from_fn(W, H, |x, _| u8::from(x > 100));
    let plain = InspectConfig::default();
    let lit = InspectConfig {
        fit_light: true,
        ..Default::default()
    };
    let tolerant = InspectConfig {
        shift_tolerance: 1.0,
        ..Default::default()
    };
    c.bench_function("surface_add_u8_1280x1024", |b| {
        b.iter(|| model.clone().add(black_box(&img), None).unwrap())
    });
    c.bench_function("surface_inspector_new_tolerance_1_1280x1024", |b| {
        b.iter(|| SurfaceInspector::new(black_box(&model), &tolerant).unwrap())
    });
    let mut inspector = SurfaceInspector::new(&model, &plain).unwrap();
    c.bench_function("surface_inspect_u8_1280x1024", |b| {
        b.iter(|| inspector.inspect(black_box(&img), None).unwrap())
    });
    c.bench_function("surface_inspect_f32_1280x1024", |b| {
        b.iter(|| inspector.inspect(black_box(&wide), None).unwrap())
    });
    c.bench_function("surface_inspect_u8_masked_1280x1024", |b| {
        b.iter(|| {
            inspector
                .inspect(black_box(&img), Some(mask.as_view()))
                .unwrap()
        })
    });
    let mut inspector = SurfaceInspector::new(&model, &lit).unwrap();
    c.bench_function("surface_inspect_u8_light_1280x1024", |b| {
        b.iter(|| inspector.inspect(black_box(&img), None).unwrap())
    });
}

criterion_group!(benches, bench_surface);
criterion_main!(benches);
