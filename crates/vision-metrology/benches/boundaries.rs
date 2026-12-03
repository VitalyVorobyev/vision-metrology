//! Region boundaries and iso-contours on a 1280×1024 field of washers.
//!
//! The fixture is a 40-px grid of anti-aliased washers (outer radius 14, bore radius 6):
//! 832 components, 1632 loops and 76,992 corners at C8.
//!
//! Measured on an Apple M4 Pro, single thread, Criterion defaults:
//!
//! | id | time |
//! |---|---|
//! | `boundaries_1280x1024` (labels given) | 1.72 ms |
//! | `boundaries_of_mask_1280x1024` (labelling included) | 4.41 ms |
//! | `iso_contours_f32_1280x1024` | 4.57 ms |

use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use vision_metrology::Image;
use vision_metrology::contour::Connectivity;
use vision_metrology::segment::{
    boundaries, boundaries_of_mask, iso_contours, label_connected_components,
};

const W: usize = 1280;
const H: usize = 1024;
const PITCH: f32 = 40.0;

/// Coverage in `[0, 1]` of a grid of washers, with a one-pixel linear edge.
fn washers() -> Image<f32> {
    Image::from_fn(W, H, |x, y| {
        let dx = (x as f32 + 0.3) % PITCH - PITCH / 2.0;
        let dy = (y as f32 + 0.7) % PITCH - PITCH / 2.0;
        let d = dx.hypot(dy);
        (14.0 - d + 0.5).clamp(0.0, 1.0) * (d - 6.0 + 0.5).clamp(0.0, 1.0)
    })
}

fn bench_boundaries(c: &mut Criterion) {
    let soft = washers();
    let mask = Image::from_fn(W, H, |x, y| u8::from(soft.data()[y * W + x] >= 0.5));
    let labels = label_connected_components(&mask, Connectivity::C8);
    let loops = boundaries(&labels, Connectivity::C8);
    let corners: usize = loops.iter().map(|l| l.points.len()).sum();
    eprintln!(
        "fixture: {} components, {} loops, {corners} corners",
        labels.num_labels,
        loops.len()
    );

    c.bench_function("boundaries_1280x1024", |b| {
        b.iter(|| boundaries(black_box(&labels), Connectivity::C8))
    });
    c.bench_function("boundaries_of_mask_1280x1024", |b| {
        b.iter(|| boundaries_of_mask(black_box(&mask), Connectivity::C8))
    });
    c.bench_function("iso_contours_f32_1280x1024", |b| {
        b.iter(|| iso_contours(black_box(&soft), 0.5))
    });
}

criterion_group!(benches, bench_boundaries);
criterion_main!(benches);
