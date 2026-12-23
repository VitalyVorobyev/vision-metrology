//! Laser profiles end to end: the scenes of `examples/common/laser_scene.rs` (a distorted
//! camera, a known light sheet, a tilted plane, a step and a cylinder) rendered, extracted
//! with `LaserExtractor` and lifted with `metric::laser_line_to_profile`.
//!
//! Cells: both stripe layouts (row and column scans) × {noise-free, 2 LSB uniform noise
//! over three seeds}. Only *clean* scan lines count (one crossing, away from the step's
//! riser), and every clean line must yield a point except a few next to it.
//!
//! - Position: the signed 3-D error `(P − P_true) · ĝ` in mm, `ĝ` the unit direction in
//!   which the point moves with the stripe centre. `P − P_true` lies along `ĝ` up to
//!   rounding, since both points are on the sheet and on the same scan line.
//! - Conditioning: `mm_per_px / fd − 1`, `fd` a central difference (±0.01 px) of the
//!   fixture's own `f64` lift at the sample's pixel. Dimensionless.
use super::{Measured, mean_std};
use vision_metrology::laser::{ColAccess, LaserExtractConfig, LaserExtractor, ScanAxis};
use vision_metrology::metric::{LaserProfileConfig, laser_line_to_profile};

#[path = "../../examples/common/laser_scene.rs"]
mod laser_scene;

use laser_scene::{Layout, Scene, Surface};

const LAYOUTS: [Layout; 2] = [Layout::Rows, Layout::Cols];
/// `(noise LSB, seeds)`.
const NOISE: [(f64, u64); 2] = [(0.0, 1), (2.0, 3)];

fn pixel(layout: Layout, scan_i: usize, center: f64) -> [f64; 2] {
    match layout {
        Layout::Rows => [center, scan_i as f64],
        Layout::Cols => [scan_i as f64, center],
    }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn norm(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

/// The fixture's `f64` lift moved by `±h` px along the scan line.
fn central(scene: &Scene, scan_i: usize, center: f64, h: f64) -> [f64; 3] {
    let lift = |c| laser_scene::lift(&scene.camera, scene.layout, pixel(scene.layout, scan_i, c));
    sub(lift(center + h), lift(center - h))
}

/// Per cell: position errors (mm) and conditioning ratios − 1.
fn run(surface: Surface, layout: Layout, noise: f64, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let scene = Scene::new(surface, layout);
    let img = scene.render(noise, seed);
    let cfg = LaserExtractConfig {
        axis: match layout {
            Layout::Rows => ScanAxis::Rows,
            Layout::Cols => ScanAxis::Cols {
                access: ColAccess::Gather,
            },
        },
        // The stripe scores about 80 and 2 LSB of noise under 2: without a floor, the
        // tracker follows the noise on the cylinder's unlit rows and misses the stripe.
        min_score: 20.0,
        ..LaserExtractConfig::default()
    };
    let line = LaserExtractor::new()
        .extract_line(img.as_view(), 0..scene.scan_len(), &cfg, None)
        .expect("extract");
    let profile = laser_line_to_profile(
        &scene.camera,
        &scene.plane,
        &line,
        None,
        &LaserProfileConfig::default(),
    )
    .expect("valid config");

    let (mut pos, mut cond) = (Vec::new(), Vec::new());
    let (mut clean, mut missed) = (0usize, 0usize);
    for (s, ps) in line.samples.iter().zip(profile.samples()) {
        assert_eq!(s.scan_i, ps.scan_i, "sample order is kept");
        let Some(truth) = scene.truth(s.scan_i).filter(|t| t.clean) else {
            continue;
        };
        clean += 1;
        let Ok(hit) = ps.outcome else {
            missed += 1;
            continue;
        };
        let p = [hit.point.x as f64, hit.point.y as f64, hit.point.z as f64];
        let g = central(&scene, s.scan_i, truth.center, 0.5);
        let gn = norm(g);
        let e = sub(p, truth.point);
        pos.push(((e[0] * g[0] + e[1] * g[1] + e[2] * g[2]) / gn) as f32);

        let h = 0.01;
        let center = s.stripe.expect("it was lifted").center;
        let fd = norm(central(&scene, s.scan_i, center as f64, h)) / (2.0 * h);
        cond.push((hit.mm_per_px as f64 / fd - 1.0) as f32);
    }
    assert!(
        clean > 100 && missed * 20 <= clean,
        "{surface:?}/{layout:?} noise {noise}: {missed} of {clean} clean scan lines unlifted"
    );
    (pos, cond)
}

fn position(surface: Surface) -> Measured {
    let mut cells = Vec::new();
    for layout in LAYOUTS {
        for (noise, seeds) in NOISE {
            let mut errs = Vec::new();
            for seed in 1..=seeds {
                errs.extend(run(surface, layout, noise, seed).0);
            }
            cells.push(mean_std(&errs));
        }
    }
    Measured::worst_of(cells.into_iter())
}

/// Tilted plane, mm.
pub(super) fn plane() -> Measured {
    position(Surface::Plane)
}

/// Step, mm (clean scan lines only).
pub(super) fn step() -> Measured {
    position(Surface::Step)
}

/// Cylinder, mm.
pub(super) fn cylinder() -> Measured {
    position(Surface::Cylinder)
}

/// The conditioning figure against a finite difference, over every noise-free cell.
pub(super) fn conditioning() -> Measured {
    let mut cells = Vec::new();
    for surface in [Surface::Plane, Surface::Step, Surface::Cylinder] {
        for layout in LAYOUTS {
            cells.push(mean_std(&run(surface, layout, 0.0, 1).1));
        }
    }
    Measured::worst_of(cells.into_iter())
}
