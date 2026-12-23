//! Detector tests on synthetic images with known edges.

use core::f32::consts::PI;

use vm_primitives::{Error, Image, PreSmooth};

use super::{LineSegment2f, LsdConfig, LsdDetector};

/// Endpoints must land on the true edge at every downscale level, on both
/// even and odd image widths.
#[test]
fn endpoints_are_unbiased_at_every_downscale_level() {
    // Vertical step: x < 60 dark, x >= 60 bright. Under the pixel-centre
    // convention the edge sits at 59.5.
    const TRUE_X: f32 = 59.5;

    for w in [128usize, 129] {
        for levels in [0u32, 1, 2] {
            for pre in [PreSmooth::None, PreSmooth::Binomial121] {
                let h = 128usize;
                let data: Vec<u8> = (0..w * h)
                    .map(|i| if (i % w) >= 60 { 200u8 } else { 20 })
                    .collect();
                let img = Image::from_vec(w, h, data).expect("valid image");

                let mut det = LsdDetector::new();
                let segs = det
                    .detect(
                        img.as_view(),
                        &LsdConfig {
                            downscale_levels: levels,
                            pre_smooth: pre,
                            ..LsdConfig::default()
                        },
                    )
                    .expect("a valid config");
                assert!(
                    !segs.is_empty(),
                    "w={w} levels={levels} pre={pre:?}: no segments"
                );

                let xs: Vec<f32> = segs.iter().flat_map(|s| [s.p1.x, s.p2.x]).collect();
                let mean = xs.iter().sum::<f32>() / xs.len() as f32;
                assert!(
                    (mean - TRUE_X).abs() < 0.05,
                    "w={w} levels={levels} pre={pre:?}: mean endpoint x {mean:.4}, \
                     expected {TRUE_X} (bias {:+.4})",
                    mean - TRUE_X
                );
            }
        }
    }
}

/// Build a synthetic binary step image with a horizontal edge at `edge_y`.
/// Upper half is black (0), lower half is white (255).
fn horizontal_step_image(w: usize, h: usize, edge_y: usize) -> Image<u8> {
    let data: Vec<u8> = (0..h)
        .flat_map(|y| {
            let v: u8 = if y >= edge_y { 255 } else { 0 };
            vec![v; w]
        })
        .collect();
    Image::from_vec(w, h, data).expect("valid image")
}

/// Build a synthetic binary step image with a vertical edge at `edge_x`.
fn vertical_step_image(w: usize, h: usize, edge_x: usize) -> Image<u8> {
    let mut data = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            data[y * w + x] = if x >= edge_x { 255 } else { 0 };
        }
    }
    Image::from_vec(w, h, data).expect("valid image")
}

/// Build a spatially uncorrelated noise image using a per-pixel hash.
///
/// Each pixel value is derived from a bijective integer hash of its linear
/// index so that adjacent pixels are statistically independent. This avoids
/// the sequential correlation that arises from a single LCG stream.
fn noise_image(w: usize, h: usize) -> Image<u8> {
    // Bijective 64-bit hash (finaliser from splitmix64).
    // Hashing the linear index gives spatially uncorrelated values.
    fn hash(mut x: u64) -> u8 {
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58476d1ce4e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d049bb133111eb);
        x ^= x >> 31;
        (x >> 56) as u8
    }
    let data: Vec<u8> = (0..w * h).map(|i| hash(i as u64 ^ 0xdeadbeef)).collect();
    Image::from_vec(w, h, data).expect("valid image")
}

#[test]
fn detects_horizontal_edge() {
    // A 128×64 image with a horizontal step at y=32 should yield at least one
    // near-horizontal segment whose midpoint y is close to 32.
    let w = 128usize;
    let h = 64usize;
    let edge_y = 32usize;
    let img = horizontal_step_image(w, h, edge_y);

    let mut det = LsdDetector::new();
    let cfg = LsdConfig {
        downscale_levels: 0, // full resolution so we stay in exact coordinates
        ..LsdConfig::default()
    };
    let segs = det.detect(img.as_view(), &cfg).expect("a valid config");

    // At least one segment should be found
    assert!(
        !segs.is_empty(),
        "no segments detected on horizontal step edge"
    );

    // Find segment most aligned to horizontal (small |angle|) and check its y position
    let best = segs
        .iter()
        .filter(|s| s.angle.abs() < 0.3) // near-horizontal
        .min_by(|a, b| {
            let ya = (a.p1.y + a.p2.y) * 0.5;
            let yb = (b.p1.y + b.p2.y) * 0.5;
            let da = (ya - edge_y as f32).abs();
            let db = (yb - edge_y as f32).abs();
            da.partial_cmp(&db).expect("finite")
        });

    assert!(best.is_some(), "no near-horizontal segment found");
    let seg = best.unwrap();
    let mid_y = (seg.p1.y + seg.p2.y) * 0.5;
    assert!(
        (mid_y - edge_y as f32).abs() < 2.0,
        "horizontal edge y={mid_y:.2}, expected near {edge_y}"
    );

    // The segment should be long enough to span most of the image width
    assert!(
        seg.length > w as f32 * 0.5,
        "segment too short: {}",
        seg.length
    );
}

#[test]
fn detects_vertical_edge() {
    // A 64×128 image with a vertical step at x=32 should yield at least one
    // near-vertical segment whose midpoint x is close to 32.
    let w = 64usize;
    let h = 128usize;
    let edge_x = 32usize;
    let img = vertical_step_image(w, h, edge_x);

    let mut det = LsdDetector::new();
    let cfg = LsdConfig {
        downscale_levels: 0,
        ..LsdConfig::default()
    };
    let segs = det.detect(img.as_view(), &cfg).expect("a valid config");

    assert!(!segs.is_empty(), "no segments on vertical step edge");

    let best = segs
        .iter()
        .filter(|s| s.angle.abs() > PI / 2.0 - 0.3) // near-vertical (|angle| ≈ π/2)
        .min_by(|a, b| {
            let xa = (a.p1.x + a.p2.x) * 0.5;
            let xb = (b.p1.x + b.p2.x) * 0.5;
            let da = (xa - edge_x as f32).abs();
            let db = (xb - edge_x as f32).abs();
            da.partial_cmp(&db).expect("finite")
        });

    assert!(best.is_some(), "no near-vertical segment found");
    let seg = best.unwrap();
    let mid_x = (seg.p1.x + seg.p2.x) * 0.5;
    assert!(
        (mid_x - edge_x as f32).abs() < 2.0,
        "vertical edge x={mid_x:.2}, expected near {edge_x}"
    );
}

#[test]
fn min_length_filter_rejects_short_segments() {
    // On a small 16×8 image the segments should be rejected by a large min_length.
    let img = horizontal_step_image(16, 8, 4);
    let mut det = LsdDetector::new();
    let cfg = LsdConfig {
        downscale_levels: 0,
        min_length: 200.0, // far larger than image dimensions
        ..LsdConfig::default()
    };
    let segs = det.detect(img.as_view(), &cfg).expect("a valid config");
    assert!(segs.is_empty(), "expected no segments, got {}", segs.len());
}

#[test]
fn noise_image_produces_few_or_no_segments() {
    // A noise-only image should have no statistically significant line segments
    // under the default NFA threshold.
    let img = noise_image(64, 64);
    let mut det = LsdDetector::new();
    let cfg = LsdConfig {
        downscale_levels: 0,
        log_eps: -1.0, // stricter threshold: NFA < 0.1
        ..LsdConfig::default()
    };
    let segs = det.detect(img.as_view(), &cfg).expect("a valid config");
    // Under strict NFA control, noise should not produce strong false detections.
    // We allow up to 2 to account for coincidental patterns in the deterministic hash.
    assert!(
        segs.len() <= 2,
        "too many false detections on noise image: {}",
        segs.len()
    );
}

#[test]
fn nfa_values_are_negative_for_real_edges() {
    // All accepted segments on a clean step image must have nfa < log_eps = 0.0
    let img = horizontal_step_image(64, 64, 32);
    let mut det = LsdDetector::new();
    let cfg = LsdConfig {
        downscale_levels: 0,
        ..LsdConfig::default()
    };
    let segs = det.detect(img.as_view(), &cfg).expect("a valid config");
    for s in &segs {
        assert!(
            s.nfa < cfg.log_eps,
            "segment with non-negative NFA survived: nfa={}",
            s.nfa
        );
    }
}

#[test]
fn detect_f32_consistent_with_detect_u8() {
    // detect_f32 on the same image (scaled to 0..1) should yield the same number
    // of segments as detect on the u8 version (gradients scale proportionally).
    let w = 64usize;
    let h = 64usize;
    let img_u8 = horizontal_step_image(w, h, 32);
    let img_f32_data: Vec<f32> = img_u8.data().iter().map(|&v| v as f32).collect();
    let img_f32 = Image::from_vec(w, h, img_f32_data).expect("valid f32 image");

    let mut det = LsdDetector::new();
    let cfg = LsdConfig {
        downscale_levels: 0,
        ..LsdConfig::default()
    };

    let segs_u8 = det.detect(img_u8.as_view(), &cfg).expect("a valid config");
    let segs_f32 = det.detect(img_f32.as_view(), &cfg).expect("a valid config");

    // Both should find at least one segment; counts should match (same data, same gradients)
    assert!(!segs_u8.is_empty());
    assert_eq!(
        segs_u8.len(),
        segs_f32.len(),
        "u8 and f32 paths produced different segment counts"
    );
}

#[test]
fn empty_image_returns_empty() {
    let img: Image<u8> = Image::from_vec(0, 0, vec![]).expect("valid empty");
    let mut det = LsdDetector::new();
    let segs = det
        .detect(img.as_view(), &LsdConfig::default())
        .expect("a valid config");
    assert!(segs.is_empty());
}

/// Full-resolution detection with the other fields at their defaults.
fn full_res() -> LsdConfig {
    LsdConfig {
        downscale_levels: 0,
        ..LsdConfig::default()
    }
}

/// A rejected region must cost only its own pixels: the strong speck comes first in the
/// seed order and is too short, and the long, weaker or equal edge must still be found.
#[test]
fn a_rejected_seed_does_not_hide_other_edges() {
    let img = Image::from_fn(64, 64, |x, y| {
        let speck = (5..=7).contains(&x) && (5..=7).contains(&y);
        if y >= 32 || speck { 100u8 } else { 0 }
    });
    let cfg = LsdConfig {
        min_length: 10.0,
        ..full_res()
    };
    let segs = LsdDetector::new()
        .detect(&img, &cfg)
        .expect("a valid config");
    assert_eq!(segs.len(), 1, "{segs:?}");
    assert!(segs[0].length > 60.0, "{segs:?}");
    assert!((segs[0].p1.y - 31.5).abs() < 0.05, "{segs:?}");
}

/// A bright line is two edges of opposite direction, not one wide one.
#[test]
fn a_thin_line_gives_one_segment_per_side() {
    let img = Image::from_fn(
        96,
        64,
        |_, y| if (30..34).contains(&y) { 180u8 } else { 40 },
    );
    let mut segs = LsdDetector::new()
        .detect(&img, &full_res())
        .expect("a valid config");
    segs.sort_by(|a, b| a.p1.y.total_cmp(&b.p1.y));
    assert_eq!(segs.len(), 2, "{segs:?}");
    for (s, y) in segs.iter().zip([29.5, 33.5]) {
        assert!(
            (s.p1.y - y).abs() < 0.05 && (s.p2.y - y).abs() < 0.05,
            "{s:?}"
        );
        assert!(s.length > 90.0 && s.width < 3.0, "{s:?}");
    }
}

/// The gradient floor follows the image's own range, so the unit of the pixels is free.
#[test]
fn detection_does_not_depend_on_the_intensity_scale() {
    let shape =
        |x: usize, y: usize| f32::from(u8::from((20..70).contains(&x) && (12..50).contains(&y)));
    let find = |gain: f32, offset: f32| {
        let img = Image::from_fn(96, 64, |x, y| offset + gain * shape(x, y));
        LsdDetector::new()
            .detect(&img, &full_res())
            .expect("a valid config")
    };
    let reference = find(200.0, 20.0);
    assert_eq!(reference.len(), 4, "{reference:?}");
    for (gain, offset) in [(0.1, 0.4), (1.0, 0.0), (40_000.0, 1000.0)] {
        let got = find(gain, offset);
        assert_eq!(got.len(), 4, "gain {gain}: {got:?}");
    }
}

/// Uncorrelated noise carries no lines, at any size and at the default threshold.
#[test]
fn noise_gives_at_most_one_false_alarm_per_image() {
    let mut det = LsdDetector::new();
    for (w, h) in [(64, 64), (200, 150), (320, 240)] {
        let segs = det
            .detect(noise_image(w, h), &full_res())
            .expect("a valid config");
        assert!(segs.len() <= 1, "{w}x{h}: {}", segs.len());
    }
}

/// A straight edge bent into a circle must come back as chords that stay on it.
#[test]
fn a_circle_is_split_into_chords() {
    let r = 40.0f32;
    let img = Image::from_fn(128, 128, |x, y| {
        let d = (x as f32 - 63.5).hypot(y as f32 - 63.5);
        (20.0 + 200.0 * (r + 0.5 - d).clamp(0.0, 1.0)) as u8
    });
    let segs: Vec<LineSegment2f> = LsdDetector::new()
        .detect(&img, &full_res())
        .expect("a valid config");
    assert!(segs.len() >= 8, "{segs:?}");
    for s in &segs {
        for p in [s.p1, s.p2] {
            let d = (p.x - 63.5).hypot(p.y - 63.5);
            assert!((d - r).abs() < 2.0, "{s:?} leaves the circle: {d}");
        }
    }
}

#[test]
fn a_flat_image_and_a_degenerate_size_return_nothing() {
    let mut det = LsdDetector::new();
    for (w, h) in [(40, 30), (1, 1), (1, 50), (50, 1), (2, 2)] {
        let segs = det
            .detect(Image::from_fn(w, h, |_, _| 90u8), &full_res())
            .expect("a valid config");
        assert!(segs.is_empty(), "{w}x{h}: {segs:?}");
    }
}

/// Reusing a detector across images must not change what it finds.
#[test]
fn a_reused_detector_repeats_itself() {
    let img = horizontal_step_image(80, 60, 30);
    let mut det = LsdDetector::new();
    let first = det.detect(&img, &full_res()).expect("a valid config");
    let _ = det
        .detect(noise_image(200, 150), &full_res())
        .expect("a valid config");
    assert_eq!(
        det.detect(&img, &full_res()).expect("a valid config"),
        first
    );
}

/// A setting that means nothing is an error, also on an image without a pixel.
#[test]
fn a_bad_config_is_an_error_and_not_an_empty_list() {
    let empty: Image<u8> = Image::from_vec(0, 0, vec![]).expect("valid empty");
    let flat = Image::from_vec(64, 48, vec![90u8; 64 * 48]).expect("valid image");
    let with = |change: fn(&mut LsdConfig)| {
        let mut cfg = LsdConfig::default();
        change(&mut cfg);
        cfg
    };
    for cfg in [
        with(|c| c.ang_th = f32::NAN),
        with(|c| c.log_eps = f32::NAN),
        with(|c| c.density_th = f32::NAN),
        with(|c| c.min_length = f32::NAN),
        with(|c| c.n_bins = 0),
    ] {
        for img in [&empty, &flat] {
            let got = LsdDetector::new().detect(img, &cfg);
            assert!(matches!(got, Err(Error::InvalidConfig(_))), "{cfg:?}");
        }
    }
    for img in [&empty, &flat] {
        let got = LsdDetector::new().detect(img, &LsdConfig::default());
        assert_eq!(got, Ok(vec![]));
    }
}
