use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use vm_primitives::{BorderMode, FilterWorkspace, Image, LocalStats};

fn deterministic_u8(w: usize, h: usize) -> Image<u8> {
    Image::from_fn(w, h, |x, y| ((x * 13 + y * 7 + (x ^ y)) % 256) as u8)
}

fn deterministic_f32(w: usize, h: usize) -> Image<f32> {
    Image::from_fn(w, h, |x, y| ((x * 13 + y * 7 + (x ^ y)) % 256) as f32)
}

fn bench_filter(c: &mut Criterion) {
    let (w, h) = (1280usize, 1024usize);
    let src_u8 = deterministic_u8(w, h);
    let mut dst_u8 = Image::empty();
    let src_f32 = deterministic_f32(w, h);
    let mut dst_f32 = Image::empty();
    let mut ws = FilterWorkspace::new();

    // Warm workspace before timing.
    ws.box_mean_into(&src_u8, 5, &mut dst_u8).unwrap();
    ws.gaussian_into(&src_f32, 12.0, &mut dst_f32).unwrap();
    ws.median_into(&src_u8, 15, &mut dst_u8).unwrap();
    ws.top_hat_into(&src_u8, 15, &mut dst_u8).unwrap();

    c.bench_function("filter_box_mean_r1_1280x1024", |b| {
        b.iter(|| {
            ws.box_mean_into(black_box(&src_u8), 1, &mut dst_u8)
                .unwrap();
            black_box(&dst_u8);
        });
    });

    c.bench_function("filter_box_mean_r5_1280x1024", |b| {
        b.iter(|| {
            ws.box_mean_into(black_box(&src_u8), 5, &mut dst_u8)
                .unwrap();
            black_box(&dst_u8);
        });
    });

    c.bench_function("filter_binomial_o4_1280x1024", |b| {
        b.iter(|| {
            ws.binomial_into(black_box(&src_u8), 4, &mut dst_u8)
                .unwrap();
            black_box(&dst_u8);
        });
    });

    c.bench_function("filter_gaussian_s1_5_1280x1024", |b| {
        b.iter(|| {
            ws.gaussian_into(black_box(&src_f32), 1.5, &mut dst_f32)
                .unwrap();
            black_box(&dst_f32);
        });
    });

    c.bench_function("filter_gaussian_s12_1280x1024", |b| {
        b.iter(|| {
            ws.gaussian_into(black_box(&src_f32), 12.0, &mut dst_f32)
                .unwrap();
            black_box(&dst_f32);
        });
    });

    for radius in [1usize, 3, 7, 15] {
        let name = format!("filter_median_r{radius}_1280x1024");
        c.bench_function(&name, |b| {
            b.iter(|| {
                ws.median_into(black_box(&src_u8), radius, &mut dst_u8)
                    .unwrap();
                black_box(&dst_u8);
            });
        });
    }

    for radius in [1usize, 5, 15] {
        let name = format!("filter_erode_gray_r{radius}_1280x1024");
        c.bench_function(&name, |b| {
            b.iter(|| {
                ws.erode_gray_into(black_box(&src_u8), radius, &mut dst_u8)
                    .unwrap();
                black_box(&dst_u8);
            });
        });
    }

    c.bench_function("filter_open_gray_r5_1280x1024", |b| {
        b.iter(|| {
            ws.open_gray_into(black_box(&src_u8), 5, &mut dst_u8)
                .unwrap();
            black_box(&dst_u8);
        });
    });

    c.bench_function("filter_top_hat_r5_1280x1024", |b| {
        b.iter(|| {
            ws.top_hat_into(black_box(&src_u8), 5, &mut dst_u8).unwrap();
            black_box(&dst_u8);
        });
    });

    let src_u16 = Image::from_fn(w, h, |x, y| 16 * u16::from(src_u8.data()[y * w + x]));
    let mask = Image::from_fn(w, h, |x, y| u8::from((x ^ y) % 16 != 0));
    let mut stats = LocalStats::default();
    macro_rules! local_stats {
        ($name:expr, $src:expr, $mask:expr, $r:expr) => {
            c.bench_function(
                &format!("filter_local_stats_{}_r{}_1280x1024", $name, $r),
                |b| {
                    b.iter(|| {
                        ws.local_stats_into(
                            black_box(&$src),
                            $mask,
                            $r,
                            BorderMode::Clamp,
                            &mut stats,
                        )
                        .unwrap();
                        black_box(&stats);
                    });
                },
            );
        };
    }
    for r in [3usize, 15, 63] {
        local_stats!("u8", src_u8, None, r);
        local_stats!("u16", src_u16, None, r);
        local_stats!("f32", src_f32, None, r);
        local_stats!("f32_masked", src_f32, Some(mask.as_view()), r);
    }
}

criterion_group!(benches, bench_filter);
criterion_main!(benches);
