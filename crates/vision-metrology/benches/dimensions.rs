//! Fits of 32 edge points with a Tukey loss, plain line fits, and the dimensions between them.
use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use vision_metrology::fit::{
    FitConfig, RobustLoss, fit_circle, fit_ellipse, fit_line, fit_rect, fit_slot,
};
use vision_metrology::relate::{GapReference, gap};
use vision_metrology::{OrientedRect2f, Point2f, Vec2f};

/// Up to 0.05 px either way.
fn off(i: usize) -> f32 {
    ((i * 7919 % 101) as f32 / 101.0 - 0.5) * 0.1
}

fn along(a: Point2f, b: Point2f) -> Vec<Point2f> {
    let n = Vec2f::new(b.y - a.y, a.x - b.x).normalize();
    (0..8)
        .map(|i| a + (b - a) * (0.15 + 0.1 * i as f32) + n * off(i))
        .collect()
}

fn round(center: Point2f, (a, b): (f32, f32), from: f32, sweep: f32, n: usize) -> Vec<Point2f> {
    (0..n)
        .map(|i| {
            let (sin, cos) = (from + sweep * i as f32 / n as f32).sin_cos();
            center + Vec2f::new((a + off(i)) * cos, (b + off(i)) * sin)
        })
        .collect()
}

fn bench(c: &mut Criterion) {
    let cfg = FitConfig {
        loss: RobustLoss::Tukey { c: 0.2 },
        ..FitConfig::default()
    };
    let center = Point2f::new(300.0, 200.0);
    let rect = OrientedRect2f {
        center,
        half_size: Vec2f::new(80.0, 40.0),
        angle: 0.3,
    };
    let k = rect.corners();
    let sides: [Vec<Point2f>; 4] = std::array::from_fn(|i| along(k[(i + 3) % 4], k[i]));
    let tau = std::f32::consts::TAU;
    let circle = round(center, (80.0, 80.0), 0.0, tau, 32);
    let ellipse = round(center, (80.0, 50.0), 0.0, tau, 32);
    let (right, left) = (Point2f::new(340.0, 200.0), Point2f::new(260.0, 200.0));
    let ends = [(right, -1.2), (left, 1.9)].map(|(p, from)| round(p, (30.0, 30.0), from, 2.7, 8));
    let slot = [
        along(Point2f::new(340.0, 230.0), Point2f::new(260.0, 230.0)),
        along(Point2f::new(260.0, 170.0), Point2f::new(340.0, 170.0)),
    ];

    for n in [10, 32] {
        let points: Vec<Point2f> = (0..n)
            .map(|i| Point2f::new(i as f32 * 3.0, (i % 3) as f32 * 0.1))
            .collect();
        c.bench_function(&format!("fit_line_plain_{n}"), |b| {
            b.iter(|| fit_line(black_box(&points), &FitConfig::default()).unwrap())
        });
    }
    c.bench_function("fit_circle_32", |b| {
        b.iter(|| fit_circle(black_box(&circle), &cfg).unwrap())
    });
    c.bench_function("fit_ellipse_32", |b| {
        b.iter(|| fit_ellipse(black_box(&ellipse), &cfg).unwrap())
    });
    c.bench_function("fit_rect_32", |b| {
        b.iter(|| fit_rect(black_box(sides.each_ref().map(Vec::as_slice)), &cfg).unwrap())
    });
    c.bench_function("fit_slot_32", |b| {
        b.iter(|| {
            let (s, e) = (slot.each_ref(), ends.each_ref());
            fit_slot(black_box(s.map(Vec::as_slice)), e.map(Vec::as_slice), &cfg).unwrap()
        })
    });
    let fit = fit_ellipse(&ellipse, &cfg).unwrap();
    c.bench_function("covariance_ellipse", |b| {
        b.iter(|| black_box(&fit).covariance().unwrap())
    });
    let (one, two) = (fit_line(&sides[0], &cfg), fit_line(&sides[2], &cfg));
    let (one, two) = (one.unwrap(), two.unwrap());
    c.bench_function("gap", |b| {
        b.iter(|| gap(black_box(&one), &two, GapReference::Mean, 0.1).unwrap())
    });
}

criterion_group!(benches, bench);
criterion_main!(benches);
