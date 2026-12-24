//! Features of one laser profile of 1280 points, and a height map of 200 of them.
//!
//! Run with `cargo bench -p vision-metrology --bench profile`.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use vision_metrology::fit::{FitConfig, RobustLoss};
use vision_metrology::profile::{HeightGrid, HeightMap, PieceConfig, Profile, step};
use vision_metrology::{Image, Point2f, Point3f, Vec2f, Vec3f};

/// A step of 0.5 mm in the middle of 64 mm, each point up to 0.01 mm off.
fn section(k: usize) -> Vec<Point3f> {
    (0..1280)
        .map(|i| {
            let off = (((i + 7 * k) * 7919 % 101) as f32 / 101.0 - 0.5) * 0.02;
            let level = if i < 640 { 0.0 } else { 0.5 };
            Point3f::new(0.05 * i as f32, 0.0, level + off)
        })
        .collect()
}

fn bench(c: &mut Criterion) {
    let points = section(0);
    let profile = Profile::new(
        points
            .iter()
            .map(|p| Some(Point2f::new(p.x, p.z)))
            .collect(),
    );
    let robust = PieceConfig {
        fit: FitConfig {
            loss: RobustLoss::Tukey { c: 0.05 },
            ..FitConfig::default()
        },
        ..PieceConfig::default()
    };
    for (name, cfg) in [("plain", PieceConfig::default()), ("robust", robust)] {
        c.bench_function(&format!("profile_step_{name}"), |b| {
            b.iter(|| {
                let piece = |range| profile.line(range, black_box(&cfg)).unwrap().fit.unwrap();
                step(&piece(1.0..31.0), &piece(33.0..63.0), 0.05).unwrap()
            })
        });
    }

    let profiles: Vec<Vec<Point3f>> = (0..200).map(section).collect();
    let scan = || {
        let mut map = HeightMap::new(HeightGrid {
            origin: Point2f::new(0.0, 0.0),
            step: Vec2f::new(0.05, 0.1),
            width: 1280,
            height: 200,
        })
        .unwrap();
        for (k, points) in profiles.iter().enumerate() {
            map.add_at(points, Vec3f::new(0.0, 0.1, 0.0), k as f64);
        }
        map
    };
    c.bench_function("height_map_add_256k", |b| b.iter(|| black_box(scan())));
    let map = scan();
    let cfg = FitConfig::default();
    // The lower level.
    let plate = Image::from_fn(1280, 200, |x, _| if x < 630 { 255 } else { 0 });
    let plane = || map.plane(Some(plate.as_view()), &cfg).unwrap();
    c.bench_function("height_map_plane_126k", |b| b.iter(|| black_box(plane())));
    let plane = plane();
    c.bench_function("height_map_volume_256k", |b| {
        b.iter(|| black_box(&map).volume(&plane, None).unwrap())
    });
}

criterion_group!(benches, bench);
criterion_main!(benches);
