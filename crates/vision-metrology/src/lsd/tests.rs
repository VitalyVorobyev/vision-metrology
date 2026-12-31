//! Detector tests on synthetic images with known edges.

use vm_primitives::{Error, Image, PreSmooth};

use super::{LineSegment2f, LsdConfig, LsdDetector};

/// The dark side ends at pixel 59, so the edge is at 59.5, at every downscale level and at
/// both parities of the width.
#[test]
fn endpoints_are_unbiased_at_every_downscale_level() {
    for w in [128usize, 129] {
        let img = Image::from_fn(w, 128, |x, _| if x >= 60 { 200u8 } else { 20 });
        for downscale_levels in [0u32, 1, 2] {
            for pre_smooth in [PreSmooth::None, PreSmooth::Binomial121] {
                let cfg = LsdConfig {
                    downscale_levels,
                    pre_smooth,
                    ..LsdConfig::default()
                };
                let segs = LsdDetector::new()
                    .detect(&img, &cfg)
                    .expect("a valid config");
                assert!(!segs.is_empty(), "{w} px wide, {cfg:?}");
                for x in segs.iter().flat_map(|s| [s.p1.x, s.p2.x]) {
                    assert!((x - 59.5).abs() < 0.05, "{w} px wide, {cfg:?}: {x}");
                }
            }
        }
    }
}

/// Pixels that are independent of each other: a hash of the index (splitmix64).
fn noise_image(w: usize, h: usize) -> Image<u8> {
    Image::from_fn(w, h, |x, y| {
        let mut z = (y * w + x) as u64 ^ 0xdead_beef;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 56) as u8
    })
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

/// Degrees are refused, not taken for radians. 90° passes, however it was converted.
#[test]
fn an_angle_tolerance_in_degrees_is_an_error() {
    let img = Image::from_fn(64, 64, |x, _| if x >= 32 { 200u8 } else { 20 });
    let detect = |angle_tolerance| {
        let cfg = LsdConfig {
            angle_tolerance,
            ..full_res()
        };
        LsdDetector::new().detect(&img, &cfg)
    };
    for bad in [22.5, 90.0, 1.58, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let Err(Error::InvalidConfig(why)) = detect(bad) else {
            panic!("{bad} was accepted");
        };
        assert!(why.contains("angle_tolerance") && why.contains("radians"));
    }
    let right = core::f32::consts::FRAC_PI_2;
    for good in [
        0.0,
        right,
        right.next_up(),
        90f32.to_radians(),
        90f64.to_radians() as f32,
    ] {
        assert!(detect(good).is_ok(), "{good}");
    }
}

/// A setting that means nothing is an error, also on an image without a pixel.
#[test]
fn a_bad_config_is_an_error_and_nothing_to_find_an_empty_list() {
    let empty: Image<u8> = Image::from_vec(0, 0, vec![]).expect("valid empty");
    let flat = Image::from_vec(64, 48, vec![90u8; 64 * 48]).expect("valid image");
    let with = |change: fn(&mut LsdConfig)| {
        let mut cfg = LsdConfig::default();
        change(&mut cfg);
        cfg
    };
    for cfg in [
        with(|c| c.angle_tolerance = 22.5),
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
    for (w, h) in [(0, 0), (40, 30), (1, 1), (1, 50), (50, 1), (2, 2)] {
        let got = LsdDetector::new().detect(Image::new_fill(w, h, 90u8), &full_res());
        assert_eq!(got, Ok(vec![]), "{w}x{h}");
    }
}
