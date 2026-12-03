//! `curve::Curve` benchmarks: building, resampling, frames, queries and offsets.
//!
//! Run with `cargo bench -p vision-metrology --bench curve`.
//!
//! The curve is a closed three-lobed outline, `r(θ) = 300 + 40·cos 3θ` px about
//! (640, 512), sampled at 1000 and at 10 000 vertices uniform in `θ`: a contour traced at
//! about 2 px and at about 0.2 px. `resample` writes as many vertices as it reads. The
//! frame window is 5 px. The `nearest` and `at` benches each run 100 queries: points on a
//! circle of radius 250 px, inside the outline, and arc lengths spread over the curve.
//! The offsets are 20 px inwards (`+n` points into the outline) and outwards with the
//! default round join (5°) and a miter (limit 2), and 200 px inwards, past the lobes'
//! 165 px radius of curvature, where the offset folds and crosses itself.
//!
//! ## Measured numbers (2026-12-02, Apple M4 Pro, release, `lto = "thin"`, `codegen-units = 1`)
//!
//! | Benchmark                         | 1000 vertices | 10 000 vertices |
//! |-----------------------------------|---------------|-----------------|
//! | `curve_build_{n}pts`              | ~2.0 µs       | ~20.5 µs        |
//! | `curve_resample_{n}pts`           | ~4.0 µs       | ~41 µs          |
//! | `curve_frames_{n}pts`             | ~33 µs        | ~413 µs         |
//! | `curve_nearest_100queries_{n}pts` | ~0.49 ms      | ~4.79 ms        |
//! | `curve_at_100queries_{n}pts`      | ~1.9 µs       | ~2.5 µs         |
//! | `curve_offset_round_in20_{n}pts`  | ~232 µs       | ~9.3 ms         |
//! | `curve_offset_round_out20_{n}pts` | ~281 µs       | ~12.1 ms        |
//! | `curve_offset_miter_out20_{n}pts` | ~268 µs       | ~7.9 ms         |
//! | `curve_offset_round_in200_{n}pts` | ~1.64 ms      | ~142 ms         |
//!
//! The offset rows were measured 2026-12-03 on the same machine.
//!
//! Building is one `hypot` a vertex, and the build bench also clones its input. A frame is
//! two binary searches for its chord ends, a `hypot` and an `atan2`: about 35 ns. A
//! nearest-point query visits every segment twice, once for the nearest point and once
//! for the ambiguity flag, at about 4.8 ns a segment, so it is linear in the vertex count:
//! resample a dense contour more coarsely before querying it many times. `at` is one
//! binary search, about 20 ns. An offset checks each output span against the source
//! segments within `|d|` of it, so its cost is the span count times the segments in `2|d|`
//! of arc: 20 at 1000 vertices and 200 at 10 000 for a 20 px offset, which is why the
//! larger outline costs 40 times more. Round joins add a point at every outer vertex.
//!
//! Re-run and update this table, and `docs/performance.md`, when the module's kernels
//! change.

use std::f64::consts::TAU;
use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use vision_metrology::Point2f;
use vision_metrology::curve::{Curve, Join, OffsetConfig};

fn outline(n: usize) -> Vec<Point2f> {
    (0..n)
        .map(|i| {
            let a = TAU * i as f64 / n as f64;
            let r = 300.0 + 40.0 * (3.0 * a).cos();
            Point2f::new((640.0 + r * a.cos()) as f32, (512.0 + r * a.sin()) as f32)
        })
        .collect()
}

fn bench(c: &mut Criterion) {
    for n in [1000usize, 10_000] {
        let points = outline(n);
        let curve = Curve::closed(points.clone()).unwrap();
        let queries: Vec<Point2f> = (0..100)
            .map(|i| {
                let a = TAU * i as f64 / 100.0 + 0.01;
                Point2f::new(
                    (640.0 + 250.0 * a.cos()) as f32,
                    (512.0 + 250.0 * a.sin()) as f32,
                )
            })
            .collect();
        let lengths: Vec<f32> = (0..100)
            .map(|i| curve.length() * (i as f32 + 0.37) / 100.0)
            .collect();

        c.bench_function(&format!("curve_build_{n}pts"), |b| {
            b.iter(|| black_box(Curve::closed(black_box(points.clone())).unwrap()))
        });
        c.bench_function(&format!("curve_resample_{n}pts"), |b| {
            b.iter(|| black_box(black_box(&curve).resample_count(n).unwrap()))
        });
        c.bench_function(&format!("curve_frames_{n}pts"), |b| {
            b.iter(|| black_box(black_box(&curve).frames(5.0).unwrap()))
        });
        c.bench_function(&format!("curve_nearest_100queries_{n}pts"), |b| {
            b.iter(|| {
                for &q in &queries {
                    black_box(curve.nearest(black_box(q), 0.5).unwrap());
                }
            })
        });
        c.bench_function(&format!("curve_at_100queries_{n}pts"), |b| {
            b.iter(|| {
                for &s in &lengths {
                    black_box(curve.at(black_box(s)));
                }
            })
        });
        let round = OffsetConfig::default();
        let miter = OffsetConfig {
            join: Join::Miter { limit: 2.0 },
        };
        for (name, d, cfg) in [
            ("round_in20", 20.0, round),
            ("round_out20", -20.0, round),
            ("miter_out20", -20.0, miter),
            ("round_in200", 200.0, round),
        ] {
            c.bench_function(&format!("curve_offset_{name}_{n}pts"), |b| {
                b.iter(|| black_box(black_box(&curve).offset(d, &cfg).unwrap()))
            });
        }
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);
