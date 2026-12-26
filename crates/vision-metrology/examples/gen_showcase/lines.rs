//! Seven straight edges of `arduino_uno.png`, read by eye from an enlarged copy of the photo without
//! looking at the detections.

use vision_metrology::prelude::*;

pub fn config() -> LsdConfig {
    LsdConfig {
        downscale_levels: 0,
        min_length: 10.0,
        ..LsdConfig::default()
    }
}

/// Name, ends, and the least number of the 101 points of [`follow`] that must be covered: a few
/// under what is measured.
pub const EDGES: [(&str, [f32; 2], [f32; 2], usize); 7] = [
    ("board, top", [305.0, 70.8], [600.0, 71.3], 80),
    ("board, bottom", [120.0, 648.0], [400.0, 648.0], 85),
    ("board, left", [115.2, 305.0], [115.4, 440.0], 92),
    ("digital bar, top", [420.0, 176.6], [752.0, 178.5], 76),
    ("digital bar, bottom", [420.0, 180.5], [752.0, 181.9], 70),
    ("power bar, top", [412.0, 521.4], [625.0, 520.8], 58),
    ("power bar, bottom", [412.0, 525.4], [625.0, 525.4], 58),
];

/// At 101 points from `a` to `b`: how far off a segment lies that runs along the edge within 1.5 px,
/// the nearest one. `None` where there is none.
pub fn follow(segments: &[LineSegment2f], a: [f32; 2], b: [f32; 2]) -> Vec<Option<f32>> {
    let (a, b) = (Point2f::new(a[0], a[1]), Point2f::new(b[0], b[1]));
    let dir = (b - a).normalize();
    (0..=100)
        .map(|i| {
            let p = a + (b - a) * (i as f32 / 100.0);
            let offsets = segments.iter().filter_map(|s| {
                let axis = (s.p2 - s.p1) / s.length;
                let t = (p - s.p1).dot(&axis);
                let off = (p - s.p1).dot(&s.normal).abs();
                (axis.dot(&dir).abs() > 0.99 && (0.0..=s.length).contains(&t) && off < 1.5)
                    .then_some(off)
            });
            offsets.min_by(f32::total_cmp)
        })
        .collect()
}
