//! Preparation of an image before it is measured, on 1280×1024 frames.

use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use vm_primitives::{
    ChannelOrder, ColorView, Image, ImageOp, LUMA_BT601, ShadingCorrection, check_image,
    combine_images, linear_map, stretch_contrast,
};

const W: usize = 1280;
const H: usize = 1024;

fn texture() -> Image<u8> {
    Image::from_fn(W, H, |x, y| {
        let wave = (x as f32 * 0.05).sin() + (y as f32 * 0.03).cos();
        (110.0 + 50.0 * wave) as u8 + (x * 7 + y * 13) as u8 % 5
    })
}

fn bench_prep(c: &mut Criterion) {
    let img = texture();
    let other = Image::from_fn(W, H, |x, y| (x + y) as u8);
    let raw: Image<u16> = linear_map(&img, 16.0, 0.0).unwrap();
    c.bench_function("abs_diff_u8_1280x1024", |b| {
        b.iter(|| combine_images(black_box(&img), ImageOp::AbsDiff, &other).unwrap())
    });
    c.bench_function("linear_map_u16_to_u8_1280x1024", |b| {
        b.iter(|| linear_map::<_, u8>(black_box(&raw), 0.0625, 0.0).unwrap())
    });
    c.bench_function("stretch_contrast_u16_1280x1024", |b| {
        b.iter(|| stretch_contrast(black_box(&raw), 1.0, 99.0, None).unwrap())
    });
    c.bench_function("check_image_u8_1280x1024", |b| {
        b.iter(|| check_image(black_box(&img), [0.0, 255.0], None).unwrap())
    });
    let shading = ShadingCorrection::from_flat(&img, None, 10.0).unwrap();
    c.bench_function("shading_apply_u8_1280x1024", |b| {
        b.iter(|| shading.apply(black_box(&img)).unwrap())
    });
    let rgb: Vec<u8> = (0..3 * W * H).map(|i| (i * 7) as u8).collect();
    c.bench_function("luma_u8_1280x1024", |b| {
        b.iter(|| {
            let view = ColorView::from_slice(W, H, 3 * W, black_box(&rgb), ChannelOrder::Rgb);
            view.unwrap().to_luma(LUMA_BT601).unwrap()
        })
    });
}

criterion_group!(benches, bench_prep);
criterion_main!(benches);
