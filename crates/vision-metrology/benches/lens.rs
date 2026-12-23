//! `metric` lens-model benchmarks: point conversions and whole-image maps.
//!
//! Run with `cargo bench -p vision-metrology --bench lens`.
//!
//! A 1280×1024 camera, f = 1600 px, 500 mm above the plane. `mild` has tangential terms and
//! no fold near the image, `wide` is a strong barrel lens at f = 600 px. The point
//! benchmarks convert 1024 points spread over the image; divide by 1024 for the time of one.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use vision_metrology::Point2f;
use vision_metrology::metric::{
    BrownConrady5, CameraModel, PinholeIntrinsics, Plane3, PlaneGrid, Pose3, pixel_to_plane,
    plane_grid_map, plane_to_pixel, undistort_map, undistort_pixel,
};

fn camera(f: f32, distortion: BrownConrady5) -> CameraModel {
    CameraModel {
        intrinsics: PinholeIntrinsics {
            fx: f,
            fy: f,
            cx: 639.5,
            cy: 511.5,
            skew: 0.0,
        },
        distortion,
    }
}

fn bench(c: &mut Criterion) {
    let mild = BrownConrady5 {
        k1: -0.15,
        k2: 0.05,
        k3: 0.0,
        p1: 5e-4,
        p2: -4e-4,
    };
    let wide = BrownConrady5 {
        k1: -0.35,
        k2: 0.12,
        ..Default::default()
    };
    let pose = Pose3::translation(0.0, 0.0, 500.0);
    let pixels: Vec<Point2f> = (0..1024)
        .map(|i| Point2f::new((i % 32) as f32 * 41.0, (i / 32) as f32 * 33.0))
        .collect();
    for (name, cam) in [
        ("mild", camera(1600.0, mild)),
        ("wide", camera(600.0, wide)),
    ] {
        let on_plane: Vec<Point2f> = pixels
            .iter()
            .filter_map(|&p| pixel_to_plane(&cam, &pose, &Plane3::xy(), p))
            .collect();
        c.bench_function(&format!("undistort_pixel_1024_{name}"), |b| {
            b.iter(|| {
                black_box(&pixels)
                    .iter()
                    .map(|&p| undistort_pixel(&cam, p).x)
                    .sum::<f32>()
            })
        });
        c.bench_function(&format!("plane_to_pixel_1024_{name}"), |b| {
            b.iter(|| {
                black_box(&on_plane)
                    .iter()
                    .filter_map(|&p| plane_to_pixel(&cam, &pose, p))
                    .map(|p| p.x)
                    .sum::<f32>()
            })
        });
        c.bench_function(&format!("undistort_map_1280x1024_{name}"), |b| {
            b.iter(|| undistort_map(black_box(&cam), 1280, 1024))
        });
        let span = 1280.0 / cam.intrinsics.fx * 500.0;
        let grid = PlaneGrid {
            origin_mm: Point2f::new(-0.5 * span, -0.4 * span),
            mm_per_px: span / 1280.0,
            w: 1280,
            h: 1024,
        };
        c.bench_function(&format!("plane_grid_map_1280x1024_{name}"), |b| {
            b.iter(|| plane_grid_map(black_box(&cam), &pose, &grid))
        });
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);
