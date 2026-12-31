use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use vision_metrology::Image;
use vision_metrology::laser::{ColAccess, LaserExtractConfig, LaserExtractor, ScanAxis};

fn build_vertical_stripe(width: usize, height: usize, x_l: usize, x_r: usize) -> Image<u8> {
    let mut data = vec![0u8; width * height];
    for y in 0..height {
        for x in x_l..x_r {
            data[y * width + x] = 255;
        }
    }
    Image::from_vec(width, height, data).expect("valid image")
}

fn build_horizontal_stripe(width: usize, height: usize, y_l: usize, y_r: usize) -> Image<u8> {
    let mut data = vec![0u8; width * height];
    for y in y_l..y_r {
        for x in 0..width {
            data[y * width + x] = 255;
        }
    }
    Image::from_vec(width, height, data).expect("valid image")
}

fn bench_rows(c: &mut Criterion) {
    let img = build_vertical_stripe(1280, 512, 600, 606);
    let view = img.as_view();
    let mut ext = LaserExtractor::new();
    let cfg = LaserExtractConfig {
        axis: ScanAxis::Rows,
        ..LaserExtractConfig::default()
    };

    c.bench_function("laser_extract_rows_1280x512", |b| {
        b.iter(|| {
            let line = ext
                .extract_line(black_box(&view), 0..512, black_box(&cfg), None)
                .expect("valid extractor arguments");
            black_box(line.points().len());
        });
    });
}

fn bench_cols_gather(c: &mut Criterion) {
    let img = build_horizontal_stripe(512, 1280, 600, 606);
    let view = img.as_view();
    let mut ext = LaserExtractor::new();
    let cfg = LaserExtractConfig {
        axis: ScanAxis::Cols {
            access: ColAccess::Gather,
        },
        ..LaserExtractConfig::default()
    };

    c.bench_function("laser_extract_cols_gather_512x1280", |b| {
        b.iter(|| {
            let line = ext
                .extract_line(black_box(&view), 0..512, black_box(&cfg), None)
                .expect("valid extractor arguments");
            black_box(line.points().len());
        });
    });
}

/// The columns of a 5-megapixel image: a stripe on a dark ground, noise alone, and a lit chessboard
/// without a stripe.
fn bench_five_megapixels(c: &mut Criterion) {
    const W: usize = 2448;
    const H: usize = 2048;
    let mut state = 1u64;
    let mut noise = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (state >> 62) as u8
    };
    let mut image =
        |value: &dyn Fn(usize, usize) -> u8| Image::from_fn(W, H, |x, y| value(x, y) + noise());
    let scenes = [
        (
            "stripe",
            image(&|_, y| if (1000..1006).contains(&y) { 120 } else { 10 }),
        ),
        ("noise", image(&|_, _| 10)),
        (
            "chessboard",
            image(&|x, y| if (x / 60 + y / 60) % 2 == 0 { 120 } else { 30 }),
        ),
    ];
    let cfg = LaserExtractConfig {
        axis: ScanAxis::Cols {
            access: ColAccess::Gather,
        },
        ..LaserExtractConfig::default()
    };
    let mut ext = LaserExtractor::new();
    let mut group = c.benchmark_group("laser_2448x2048");
    group.sample_size(10);
    for (name, img) in &scenes {
        group.bench_function(*name, |b| {
            b.iter(|| {
                ext.extract_line(black_box(img), 0..W, &cfg, None)
                    .expect("valid extractor arguments")
            });
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_rows,
    bench_cols_gather,
    bench_five_megapixels
);
criterion_main!(benches);
