//! `metric::laser_line_to_profile` benchmarks: lifting one extracted line.
//!
//! Run with `cargo bench -p vision-metrology --bench laser_profile`.
//!
//! A 1280×1024 camera with Brown–Conrady distortion and a light sheet at about 27° to the
//! optical axis; a row-scan `LaserLine` of 1024 valid samples along a gently curved
//! stripe. Each sample is undistorted, cast, intersected, and given
//! its analytic conditioning figure; the `_pose` variant also maps the points into a
//! reference frame. Numbers are in `docs/performance.md`.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use vision_metrology::Vec3f;
use vision_metrology::laser::{LaserLine, LaserSample, LaserStripe, ScanAxis};
use vision_metrology::metric::{
    BrownConrady5, CameraModel, LaserPlane, LaserProfileConfig, PinholeIntrinsics, Pose3,
    laser_line_to_profile,
};

fn bench(c: &mut Criterion) {
    let camera = CameraModel {
        intrinsics: PinholeIntrinsics {
            fx: 1600.0,
            fy: 1600.0,
            cx: 639.5,
            cy: 511.5,
            skew: 0.0,
        },
        distortion: BrownConrady5 {
            k1: -0.15,
            k2: 0.05,
            k3: 0.0,
            p1: 5e-4,
            p2: -4e-4,
        },
    };
    let plane = LaserPlane::new(Vec3f::new(2.0, 0.0, 1.0), -520.0).unwrap();
    let samples = (0..1024)
        .map(|i| {
            let center = 880.0 + 20.0 * (i as f32 / 80.0).sin();
            LaserSample {
                scan_i: i,
                stripe: Some(LaserStripe {
                    center,
                    width: 3.5,
                    score: 1.0,
                    left: center - 1.75,
                    right: center + 1.75,
                }),
            }
        })
        .collect();
    let line = LaserLine {
        axis: ScanAxis::Rows,
        samples,
        points: Vec::new(),
    };
    let cfg = LaserProfileConfig::default();
    let pose = Pose3::new(Vec3f::new(0.0, 0.0, 400.0), Vec3f::new(3.1, 0.1, 0.0));

    c.bench_function("laser_profile_lift_1024", |b| {
        b.iter(|| {
            let p = laser_line_to_profile(&camera, &plane, black_box(&line), None, &cfg).unwrap();
            black_box(p.points().len())
        })
    });
    c.bench_function("laser_profile_lift_1024_pose", |b| {
        b.iter(|| {
            let p = laser_line_to_profile(&camera, &plane, black_box(&line), Some(&pose), &cfg)
                .unwrap();
            black_box(p.points().len())
        })
    });
}

criterion_group!(benches, bench);
criterion_main!(benches);
