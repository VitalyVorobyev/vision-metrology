//! Whether the two sides of a bar stay whole in noise at every angle: near 45° the axis along
//! which the edge detector suppresses is decided by noise.

use std::f64::consts::SQRT_2;

use vision_metrology::contour::{ContourBuildConfig, build_graph_from_edgels};
use vision_metrology::{Edge2DConfig, Edge2DDetector, Image};

use super::strip::quantize;
use super::{Measured, erf, mean_std};

const SIZE: usize = 300;
const ANGLES_DEG: [f64; 9] = [0.0, 20.0, 40.0, 43.0, 45.0, 47.0, 50.0, 70.0, 133.0];
const NOISES_DN: [f64; 3] = [0.0, 2.0, 5.0];
const SEEDS: u64 = 5;

/// A bar 40 px wide across the image, with a blur of σ 1 px, 120 grey levels brighter than its
/// surroundings. With `fades`, the contrast falls to a tenth along the bar.
fn bar(angle_deg: f64, noise_dn: f64, seed: u64, fades: bool) -> Image<u8> {
    let (sin, cos) = angle_deg.to_radians().sin_cos();
    let cdf = |d: f64| 0.5 * (1.0 + f64::from(erf((d / SQRT_2) as f32)));
    let clean: Vec<f64> = (0..SIZE * SIZE)
        .map(|i| {
            let half = SIZE as f64 / 2.0;
            let (x, y) = ((i % SIZE) as f64 - half, (i / SIZE) as f64 - half);
            let (across, along) = (cos * x + sin * y, cos * y - sin * x);
            let share = if fades {
                0.1f64.powf(((along + 130.0) / 260.0).clamp(0.0, 1.0))
            } else {
                1.0
            };
            60.0 + 120.0 * share * (cdf(across + 20.0) - cdf(across - 20.0))
        })
        .collect();
    Image::from_vec(SIZE, SIZE, quantize(&clean, noise_dn, seed)).expect("valid image")
}

/// Edges of the contour graph with all defaults, less the two there are.
pub(super) fn extra_edges() -> Measured {
    let mut det = Edge2DDetector::new();
    let mut cells = Vec::new();
    for angle_deg in ANGLES_DEG {
        for noise_dn in NOISES_DN {
            let extra: Vec<f32> = (0..SEEDS)
                .map(|seed| {
                    let img = bar(angle_deg, noise_dn, seed, false);
                    let edgels = det.detect(&img, &Edge2DConfig::default()).unwrap();
                    let cfg = ContourBuildConfig::default();
                    let graph = build_graph_from_edgels(SIZE, SIZE, &edgels, &cfg);
                    graph.edges.len() as f32 - 2.0
                })
                .collect();
            cells.push(mean_std(&extra));
        }
    }
    Measured::worst_of(cells.into_iter())
}

/// How much of a side has no edgel within 3 px, in percent, where the contrast of the bar
/// fades: the hysteresis can follow the faint end only along an edge without gaps.
pub(super) fn lost_faint_end() -> Measured {
    let mut det = Edge2DDetector::new();
    let mut cells = Vec::new();
    for angle_deg in ANGLES_DEG {
        let (sin, cos) = angle_deg.to_radians().sin_cos();
        let lost: Vec<f32> = (0..SEEDS)
            .map(|seed| {
                let img = bar(angle_deg, 1.5, seed, true);
                let edgels = det.detect(&img, &Edge2DConfig::default()).unwrap();
                let half = SIZE as f64 / 2.0;
                let mut found = [[false; 80]; 2];
                for e in &edgels {
                    let (x, y) = (f64::from(e.p.x) - half, f64::from(e.p.y) - half);
                    let (across, along) = (cos * x + sin * y, cos * y - sin * x);
                    let bin = ((along + 120.0) / 3.0).floor();
                    if (across.abs() - 20.0).abs() < 1.5 && (0.0..80.0).contains(&bin) {
                        found[usize::from(across > 0.0)][bin as usize] = true;
                    }
                }
                let missing = found.as_flattened().iter().filter(|&&hit| !hit).count();
                100.0 * missing as f32 / 160.0
            })
            .collect();
        cells.push(mean_std(&lost));
    }
    Measured::worst_of(cells.into_iter())
}
