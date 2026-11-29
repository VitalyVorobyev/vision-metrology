use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use vm_primitives::{BorderMode, FilterWorkspace, Image};

fn deterministic_u8(w: usize, h: usize) -> Image<u8> {
    let data = (0..w * h)
        .map(|i| {
            let x = i % w;
            let y = i / w;
            ((x * 13 + y * 7 + (x ^ y)) % 256) as u8
        })
        .collect();
    Image::from_vec(w, h, data).expect("valid image")
}

fn deterministic_f32(w: usize, h: usize) -> Image<f32> {
    let data = (0..w * h)
        .map(|i| {
            let x = i % w;
            let y = i / w;
            ((x * 13 + y * 7 + (x ^ y)) % 256) as f32
        })
        .collect();
    Image::from_vec(w, h, data).expect("valid image")
}

fn bench_filter(c: &mut Criterion) {
    let (w, h) = (1280usize, 1024usize);
    let src_u8 = deterministic_u8(w, h);
    let mut dst_u8 = Image::new_fill(w, h, 0u8);
    let src_f32 = deterministic_f32(w, h);
    let mut dst_f32 = Image::new_fill(w, h, 0.0f32);
    let mut ws = FilterWorkspace::new();

    // Warm workspace before timing.
    ws.box_mean_into(
        &src_u8.as_view(),
        5,
        BorderMode::Clamp,
        &mut dst_u8.as_view_mut(),
    )
    .unwrap();
    ws.gaussian_into(
        &src_f32.as_view(),
        12.0,
        BorderMode::Clamp,
        &mut dst_f32.as_view_mut(),
    )
    .unwrap();
    ws.median_into(
        &src_u8.as_view(),
        15,
        BorderMode::Clamp,
        &mut dst_u8.as_view_mut(),
    )
    .unwrap();
    ws.top_hat_into(
        &src_u8.as_view(),
        15,
        BorderMode::Clamp,
        &mut dst_u8.as_view_mut(),
    )
    .unwrap();

    c.bench_function("filter_box_mean_r1_1280x1024", |b| {
        b.iter(|| {
            ws.box_mean_into(
                black_box(&src_u8.as_view()),
                1,
                BorderMode::Clamp,
                &mut dst_u8.as_view_mut(),
            )
            .unwrap();
            black_box(&dst_u8);
        });
    });

    c.bench_function("filter_box_mean_r5_1280x1024", |b| {
        b.iter(|| {
            ws.box_mean_into(
                black_box(&src_u8.as_view()),
                5,
                BorderMode::Clamp,
                &mut dst_u8.as_view_mut(),
            )
            .unwrap();
            black_box(&dst_u8);
        });
    });

    c.bench_function("filter_binomial_o4_1280x1024", |b| {
        b.iter(|| {
            ws.binomial_into(
                black_box(&src_u8.as_view()),
                4,
                BorderMode::Clamp,
                &mut dst_u8.as_view_mut(),
            )
            .unwrap();
            black_box(&dst_u8);
        });
    });

    c.bench_function("filter_gaussian_s1_5_1280x1024", |b| {
        b.iter(|| {
            ws.gaussian_into(
                black_box(&src_f32.as_view()),
                1.5,
                BorderMode::Clamp,
                &mut dst_f32.as_view_mut(),
            )
            .unwrap();
            black_box(&dst_f32);
        });
    });

    c.bench_function("filter_gaussian_s12_1280x1024", |b| {
        b.iter(|| {
            ws.gaussian_into(
                black_box(&src_f32.as_view()),
                12.0,
                BorderMode::Clamp,
                &mut dst_f32.as_view_mut(),
            )
            .unwrap();
            black_box(&dst_f32);
        });
    });

    for radius in [1usize, 3, 7, 15] {
        let name = format!("filter_median_r{radius}_1280x1024");
        c.bench_function(&name, |b| {
            b.iter(|| {
                ws.median_into(
                    black_box(&src_u8.as_view()),
                    radius,
                    BorderMode::Clamp,
                    &mut dst_u8.as_view_mut(),
                )
                .unwrap();
                black_box(&dst_u8);
            });
        });
    }

    for radius in [1usize, 5, 15] {
        let name = format!("filter_erode_gray_r{radius}_1280x1024");
        c.bench_function(&name, |b| {
            b.iter(|| {
                ws.erode_gray_into(
                    black_box(&src_u8.as_view()),
                    radius,
                    BorderMode::Clamp,
                    &mut dst_u8.as_view_mut(),
                )
                .unwrap();
                black_box(&dst_u8);
            });
        });
    }

    c.bench_function("filter_open_gray_r5_1280x1024", |b| {
        b.iter(|| {
            ws.open_gray_into(
                black_box(&src_u8.as_view()),
                5,
                BorderMode::Clamp,
                &mut dst_u8.as_view_mut(),
            )
            .unwrap();
            black_box(&dst_u8);
        });
    });

    c.bench_function("filter_top_hat_r5_1280x1024", |b| {
        b.iter(|| {
            ws.top_hat_into(
                black_box(&src_u8.as_view()),
                5,
                BorderMode::Clamp,
                &mut dst_u8.as_view_mut(),
            )
            .unwrap();
            black_box(&dst_u8);
        });
    });
}

criterion_group!(benches, bench_filter);
criterion_main!(benches);
