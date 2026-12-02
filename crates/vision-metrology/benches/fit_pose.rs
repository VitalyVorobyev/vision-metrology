//! `fit::fit_rigid` and `fit::fit_similarity` benchmarks.
//!
//! Run with `cargo bench -p vision-metrology --bench fit_pose`.
//!
//! The fixture is `tests/fit_pose/fixture.rs`: points scattered over a 100 × 80 box, a
//! known transform, 0.05 units of Gaussian noise per axis. The plain cases are one
//! closed-form solve and the covariance. The Tukey cases anneal the loss from the largest
//! residual, a dozen or so solves. The RANSAC cases replace 30% of the destinations with
//! uniform points and draw 200 two-pair hypotheses, each scored against every pair, which
//! is where their time goes. Pairs are generated once, outside the timed loop.
//!
//! Measured (Apple M4 Pro, single thread, release profile):
//!
//! | Case | Time |
//! |---|---|
//! | `fit_rigid_100` | 1.06 µs |
//! | `fit_similarity_100` | 1.08 µs |
//! | `fit_rigid_tukey_100` | 2.2 µs |
//! | `fit_rigid_1000` | 8.3 µs |
//! | `fit_rigid_ransac_tukey_100` | 20 µs |
//! | `fit_similarity_ransac_tukey_100` | 34 µs |
//! | `fit_rigid_ransac_tukey_1000` | 170 µs |
//! | `fit_similarity_ransac_tukey_1000` | 287 µs |

#[path = "../tests/fit_pose/fixture.rs"]
mod fixture;

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use fixture::Truth;
use vision_metrology::fit::{FitConfig, RansacConfig, RobustLoss, fit_rigid, fit_similarity};

fn bench(c: &mut Criterion) {
    let plain = FitConfig::default();
    let tukey = FitConfig {
        loss: RobustLoss::Tukey { c: 0.5 },
        ..FitConfig::default()
    };
    let ransac = FitConfig {
        ransac: Some(RansacConfig {
            iters: 200,
            inlier_tol: 0.25,
            min_inliers: 20,
            seed: 42,
        }),
        ..tukey
    };
    let rigid = Truth::rigid(0.4, 25.0, -10.0);
    let sim = Truth {
        scale: 1.2,
        ..rigid
    };

    for n in [100usize, 1000] {
        let src = fixture::scatter(n, 100.0, 80.0, (10.0, 5.0), 1);
        let (clean_r, _) = fixture::scene(&rigid, &src, 0.05, 0.0, 2);
        let (clean_s, _) = fixture::scene(&sim, &src, 0.05, 0.0, 2);
        let (dirty_r, _) = fixture::scene(&rigid, &src, 0.05, 0.3, 3);
        let (dirty_s, _) = fixture::scene(&sim, &src, 0.05, 0.3, 3);

        c.bench_function(&format!("fit_rigid_{n}"), |b| {
            b.iter(|| black_box(fit_rigid(black_box(&src), &clean_r, None, &plain).unwrap()))
        });
        if n == 100 {
            c.bench_function(&format!("fit_similarity_{n}"), |b| {
                b.iter(|| {
                    black_box(fit_similarity(black_box(&src), &clean_s, None, &plain).unwrap())
                })
            });
            c.bench_function(&format!("fit_rigid_tukey_{n}"), |b| {
                b.iter(|| black_box(fit_rigid(black_box(&src), &clean_r, None, &tukey).unwrap()))
            });
        }
        c.bench_function(&format!("fit_rigid_ransac_tukey_{n}"), |b| {
            b.iter(|| black_box(fit_rigid(black_box(&src), &dirty_r, None, &ransac).unwrap()))
        });
        c.bench_function(&format!("fit_similarity_ransac_tukey_{n}"), |b| {
            b.iter(|| black_box(fit_similarity(black_box(&src), &dirty_s, None, &ransac).unwrap()))
        });
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);
