//! `corr`: where a template is found, where a window went, and how well the image fixes that.
//!
//! The scenes are functions of real coordinates, so a moved and turned copy is exact. Shifts,
//! light, depth, strides, small images and bad pixels are in `tests/invariance/corr.rs`.

use core::f32::consts::{PI, TAU};
use nalgebra::Vector2;
use vision_metrology::corr::{
    CorrConfig, CorrMatch, CorrMetric, CorrPixel, CorrSearchTuning, CorrTemplate,
    CorrTemplateConfig, CorrTemplateTuning, Displacement, DisplacementConfig, DisplacementStatus,
    Refine, displacement, find, find_topk, masked_zncc,
};
use vision_metrology::{Error, Image, ImageView, Point2f, Rect2f};
use vm_primitives::wrap_angle;

// ── Scenes ────────────────────────────────────────────────────────────────

/// A value in `0..=1` that belongs to `(x, y)`.
fn hash01(x: i32, y: i32) -> f32 {
    let mut h = i64::from(x)
        .wrapping_mul(374_761_393)
        .wrapping_add(i64::from(y).wrapping_mul(668_265_263));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    ((h & 0xFFFF) as f32) / 65535.0
}

/// Standard normal noise at a pixel, one field per `seed`.
fn normal(x: usize, y: usize, seed: i32) -> f32 {
    let (x, y) = (x as i32 + 1000 * seed, y as i32 - 700 * seed);
    let radius = (-2.0 * hash01(x, y).max(1e-6).ln()).sqrt();
    radius * (TAU * hash01(y + 5000, x + 9000)).cos()
}

/// Smooth noise in `0..=1` with detail of `cell` px. It never repeats, so a template has one
/// best place.
fn value_noise(x: f32, y: f32, cell: f32) -> f32 {
    let (gx, gy) = (x / cell, y / cell);
    let (x0, y0) = (gx.floor(), gy.floor());
    let ease = |t: f32| t * t * (3.0 - 2.0 * t);
    let (sx, sy) = (ease(gx - x0), ease(gy - y0));
    let row = |y: i32| {
        let x = x0 as i32;
        hash01(x, y) * (1.0 - sx) + hash01(x + 1, y) * sx
    };
    row(y0 as i32) * (1.0 - sy) + row(y0 as i32 + 1) * sy
}

/// A texture in `-0.5..=0.5`.
fn texture(x: f32, y: f32) -> f32 {
    0.7 * value_noise(x, y, 9.0) + 0.3 * value_noise(x, y, 4.0) - 0.5
}

fn u8(v: f32) -> u8 {
    assert!((-0.5..255.5).contains(&v), "the scene saturates at {v}");
    v.round() as u8
}

/// The texture turned by `angle` about `at`, `span` grey levels around `base`.
fn posed<P: CorrPixel>(
    (w, h): (usize, usize),
    at: (f32, f32),
    angle: f32,
    (base, span): (f32, f32),
    store: fn(f32) -> P,
) -> Image<P> {
    let (sin, cos) = angle.sin_cos();
    Image::from_fn(w, h, |x, y| {
        let (dx, dy) = (x as f32 - at.0, y as f32 - at.1);
        store(base + span * texture(cos * dx + sin * dy, -sin * dx + cos * dy))
    })
}

const LIGHT: (f32, f32) = (60.0, 100.0);

/// A frame of 160 x 120 pixels whose texture moved by `(dx, dy)`.
fn moving(dx: f32, dy: f32, light: (f32, f32)) -> Image<u8> {
    posed((160, 120), (dx, dy), 0.0, light, u8)
}

/// Random cosines with the spectrum of white noise blurred by `sigma` px, moved by `(dx, dy)`:
/// detail down to a period of 2 px at a small sigma.
fn sharp_texture(size: usize, seed: i32, sigma: f32, (dx, dy): (f32, f32)) -> Image<u8> {
    let limit = (3.0 / sigma).min(PI);
    let cosines: Vec<[f32; 4]> = (0..120)
        .map(|k| {
            let random = |i: i32| hash01(1000 * seed + 4 * k + i, 77 + 13 * i);
            let kx = (2.0 * random(0) - 1.0) * limit;
            let ky = (2.0 * random(1) - 1.0) * limit;
            let amplitude = (-0.5 * sigma * sigma * (kx * kx + ky * ky)).exp();
            [kx, ky, TAU * random(2), amplitude]
        })
        .collect();
    let power: f32 = cosines.iter().map(|w| 0.5 * w[3] * w[3]).sum();
    Image::from_fn(size, size, |x, y| {
        let (x, y) = (x as f32 - dx, y as f32 - dy);
        let wave = |w: &[f32; 4]| w[3] * (w[0] * x + w[1] * y + w[2]).cos();
        let v: f32 = cosines.iter().map(wave).sum();
        (128.0 + 25.0 * v / power.sqrt()).round().clamp(0.0, 255.0) as u8
    })
}

fn window(x: f32, y: f32, width: f32, height: f32) -> Rect2f {
    Rect2f {
        x,
        y,
        width,
        height,
    }
}

const MIDDLE: Rect2f = Rect2f {
    x: 32.0,
    y: 32.0,
    width: 32.0,
    height: 32.0,
};

// ── The operators ─────────────────────────────────────────────────────────

fn taught<P: CorrPixel>(image: &Image<P>, window: Rect2f, rotation: bool) -> CorrTemplate<P> {
    let cfg = CorrTemplateConfig {
        rotation,
        ..Default::default()
    };
    CorrTemplate::from_image(image, window, &cfg).expect("textured")
}

fn turning(rotation: bool) -> CorrConfig {
    CorrConfig {
        rotation,
        ..Default::default()
    }
}

fn floor(min_score: f32) -> CorrConfig {
    CorrConfig {
        min_score: Some(min_score),
        ..Default::default()
    }
}

fn best<P: CorrPixel>(template: &CorrTemplate<P>, scene: &Image<P>, cfg: &CorrConfig) -> CorrMatch {
    find(scene, template, cfg)
        .expect("a valid config")
        .expect("a match")
}

fn track(window: Rect2f, refine: Refine) -> DisplacementConfig {
    DisplacementConfig {
        window,
        refine,
        ..Default::default()
    }
}

fn tracked<P: CorrPixel>(
    prev: &Image<P>,
    curr: &Image<P>,
    cfg: &DisplacementConfig,
) -> Displacement {
    displacement(prev, curr, cfg).expect("a valid config")
}

/// The shift of a displacement that has one.
fn by(d: &Displacement) -> Vector2<f32> {
    d.shift.expect("a shift")
}

// ── find ──────────────────────────────────────────────────────────────────

/// Any shape, angle and pixel type, near the origin and far from it.
#[test]
fn find_reports_a_subpixel_pose() {
    fn check<P: CorrPixel>(
        (w, h): (f32, f32),
        scene: (usize, usize),
        at: (f32, f32),
        angle: f32,
        store: fn(f32) -> P,
    ) {
        let light = (120.0, 100.0);
        let teach = posed((180, 160), (90.0, 80.0), 0.0, light, store);
        let area = window(90.0 - 0.5 * w, 80.0 - 0.5 * h, w, h);
        let image = posed(scene, at, angle, light, store);
        let m = best(&taught(&teach, area, true), &image, &turning(true));
        // The centre of an even number of pixels lies half a pixel before the texture's.
        let (sin, cos) = angle.sin_cos();
        let truth = Point2f::new(at.0 - 0.5 * cos + 0.5 * sin, at.1 - 0.5 * sin - 0.5 * cos);
        let radius = ((w * w + h * h) / 12.0).sqrt();
        let turned = wrap_angle(m.angle - angle).abs() * radius;
        let moved = (m.position - truth).norm();
        assert!(
            moved < 0.03 && turned < 0.03,
            "{w}x{h} at {at:?}, {angle}: off by {moved} px, turned by {turned} px"
        );
    }
    let (scene, at) = ((136, 128), (66.4, 64.7));
    for size in [(64.0, 64.0), (96.0, 24.0), (24.0, 96.0), (30.0, 30.0)] {
        for degrees in [0.0f32, 3.3, 90.0, -121.7, 179.9] {
            let angle = degrees.to_radians();
            check(size, scene, at, angle, u8);
        }
        check(size, scene, at, -2.1, |v| (200.0 * v).round() as u16);
        check(size, scene, at, -2.1, |v| 1.0e-3 * v - 0.2);
    }
    check((64.0, 64.0), (3000, 120), (2931.2, 60.55), 0.3, u8);
}

/// A copy that the image cuts by less than a pixel: the search cannot place the template there,
/// and the pose is where the copy is all the same.
#[test]
fn find_measures_past_the_image_edge() {
    let teach = posed((180, 160), (90.0, 80.0), 0.0, LIGHT, u8);
    let template = taught(&teach, window(66.0, 56.0, 49.0, 49.0), false);
    for (x, y) in [(23.6, 60.2), (60.2, 23.6), (95.4, 60.0), (23.7, 95.3)] {
        let scene = posed((120, 120), (x, y), 0.0, LIGHT, u8);
        let m = best(&template, &scene, &CorrConfig::default());
        let off = (m.position - Point2f::new(x, y)).norm();
        assert!(off < 0.05, "({x}, {y}): {m:?}, off by {off}");
    }
}

/// The score is that of the best whole pixel, so it does not depend on the refinement, and the
/// matches keep their order.
#[test]
fn scores_stay_those_of_the_search() {
    let teach = posed((180, 160), (90.0, 80.0), 0.0, LIGHT, u8);
    let scene = posed((180, 160), (90.5, 80.5), 0.0, LIGHT, u8);
    let template = taught(&teach, window(66.0, 56.0, 48.0, 48.0), false);
    let m = best(&template, &scene, &CorrConfig::default());
    // Half a pixel off on both axes, which costs a part of the score.
    let score = |x: usize, y: usize| {
        let part = |img: &Image<u8>, x: usize, y: usize| -> Vec<f64> {
            let rows = (y..y + 48).flat_map(|y| img.data()[y * 180 + x..][..48].to_vec());
            let v: Vec<f64> = rows.map(f64::from).collect();
            let mean = v.iter().sum::<f64>() / v.len() as f64;
            v.iter().map(|v| v - mean).collect()
        };
        let (a, b) = (part(&teach, 66, 56), part(&scene, x, y));
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        dot(&a, &b) / (dot(&a, &a) * dot(&b, &b)).sqrt()
    };
    let whole = (score(66, 56).max(score(67, 56))).max(score(66, 57).max(score(67, 57)));
    assert!(
        (f64::from(m.score) - whole).abs() < 1e-6 && whole < 0.99,
        "{m:?}, {whole}"
    );
    let all = find_topk(&scene, &template, 5, &CorrConfig::default()).expect("a valid config");
    assert!(all.len() > 1 && all[0] == m);
    assert!(all.is_sorted_by(|a, b| a.score >= b.score));
}

/// A template finds the place it was cut from, whatever its size, the texture's scale and the
/// floor. A coarse pyramid level scores that place lower, and the floor must not see it.
#[test]
fn find_recalls_a_copy_above_the_score_floor() {
    let mut lost = Vec::new();
    for sigma in [0.7f32, 1.5, 3.0] {
        let image = sharp_texture(160, 11, sigma, (0.0, 0.0));
        for side in [24.0f32, 32.0, 48.0, 64.0] {
            for (fx, fy) in [(0.13, 0.71), (0.52, 0.33), (0.9, 0.08)] {
                let area = window(
                    (fx * (160.0 - side)).floor(),
                    (fy * (160.0 - side)).floor(),
                    side,
                    side,
                );
                let template = taught(&image, area, false);
                let centre = area.center() - Vector2::new(0.5, 0.5);
                for score in [0.5, 0.8, 0.95] {
                    let at = |m: &CorrMatch| (m.position - centre).amax() < 0.5;
                    let one = find(&image, &template, &floor(score)).expect("a valid config");
                    let all = find_topk(&image, &template, 5, &floor(score)).expect("the same");
                    let kept = all.first().is_some_and(at) && all.iter().all(|m| m.score >= score);
                    if !(one.as_ref().is_some_and(at) && kept) {
                        lost.push((sigma, area, score));
                    }
                }
            }
        }
    }
    assert!(lost.is_empty(), "(sigma, window, floor): {lost:?}");
}

/// In `u16` a contrast of 0.4% of the range, which is one level of 8 bits; and in `f32` values
/// in 0..1, of either sign, far beyond 16 bits, and a height map in metres with 10 um of relief.
#[test]
fn find_uses_the_whole_range_of_a_type() {
    fn check<P: CorrPixel>(light: (f32, f32), store: fn(f32) -> P) {
        let (at, turn) = ((74.0, 66.0), 25f32.to_radians());
        let teach = posed((150, 130), at, 0.0, light, store);
        let template = taught(&teach, window(50.0, 42.0, 49.0, 49.0), true);
        let scene = posed((150, 130), at, turn, light, store);
        let m = best(&template, &scene, &turning(true));
        let off = (m.position - Point2f::new(at.0, at.1)).norm();
        assert!(
            off < 0.2 && (m.angle - turn).abs() < 0.02 && m.score > 0.98,
            "{light:?}: {m:?}"
        );
    }
    check((30_000.0, 260.0), |v| v.round() as u16);
    for light in [
        (0.5, 0.4),
        (0.5, 0.004),
        (0.0, 2.0),
        (-1.0e6, 1.0e5),
        (0.0, 1.0e-5),
    ] {
        check(light, |v| v);
    }
}

/// SSD is the mean over the template, so a floor does not depend on its size or angle.
#[test]
fn ssd_is_the_mean_squared_difference() {
    let [teach, scene] =
        [120.0, 123.0].map(|base| posed((200, 180), (100.0, 90.0), 0.0, (base, 100.0), |v| v));
    for side in [31.0, 64.0] {
        let cfg = CorrConfig {
            metric: CorrMetric::Ssd,
            ..Default::default()
        };
        let m = best(
            &taught(&teach, window(60.0, 50.0, side, side), true),
            &scene,
            &cfg,
        );
        assert!((m.score + 9.0).abs() < 0.01, "3 levels off is 9: {m:?}");
        let centre = 0.5 * (side - 1.0);
        let off = m.position - Point2f::new(60.0 + centre, 50.0 + centre);
        // The offset itself pulls the minimum along the texture's slope.
        assert!(off.norm() < 0.3, "{m:?}");
    }
}

/// Without rotation in the search, a rotated template gives what an upright one gives. The other
/// way round is an error.
#[test]
fn a_rotated_template_can_be_searched_upright() {
    let [image, turned] = [0.0, 0.05].map(|a| posed((160, 120), (80.0, 60.0), a, LIGHT, u8));
    let [with, without] = [true, false].map(|r| taught(&image, window(56.0, 36.0, 48.0, 48.0), r));
    for scene in [&image, &turned] {
        let m = best(&with, scene, &turning(false));
        assert_eq!(m, best(&without, scene, &turning(false)));
        assert_eq!(m.angle, 0.0);
    }
    let got = find(&image, &without, &turning(true));
    assert!(matches!(got, Err(Error::InvalidConfig(_))), "{got:?}");
}

/// What `find` cannot find is `None`, and `find_topk` returns an empty list.
#[test]
fn a_template_that_is_not_found_is_no_match() {
    let image = moving(0.0, 0.0, LIGHT);
    let area = window(40.0, 30.0, 48.0, 48.0);
    let template = taught(&image, area, false);
    let flat = Image::new_fill(160, 120, 90u8);
    let part = |x, y, w, h| image.as_view().subview(x, y, w, h).expect("inside");
    // A bad config is an error on every scene, also on one without a place for the template.
    let bad = floor(f32::NAN);
    for (name, scene) in [
        ("flat", flat.as_view()),
        ("smaller than the template", part(0, 0, 47, 48)),
        ("one pixel wide", part(9, 0, 1, 120)),
        ("empty", ImageView::from_slice(0, 0, 0, &[]).expect("empty")),
    ] {
        assert_eq!(find(scene, &template, &floor(0.5)), Ok(None), "{name}");
        let all = find_topk(scene, &template, 3, &floor(0.5));
        assert_eq!(all, Ok(vec![]), "{name}");
        let got = find(scene, &template, &bad);
        assert!(matches!(got, Err(Error::InvalidConfig(_))), "{name}");
    }
    // A pixel that swamps the copy next to it is not "no match": the copy is there.
    let mut spiked = Image::from_fn(160, 120, |x, y| f32::from(image.data()[y * 160 + x]));
    let template = taught(&spiked, area, false);
    for spike in [1e12, f32::MAX] {
        spiked.data_mut()[0] = spike;
        let got = find(&spiked, &template, &floor(0.5));
        assert!(
            matches!(got, Err(Error::Degenerate(_)) | Ok(Some(_))),
            "{spike}: {got:?}"
        );
    }
}

/// Templates and scenes of any small size give a result or an error, and never a panic.
#[test]
fn small_and_narrow_inputs() {
    let image = moving(0.0, 0.0, LIGHT);
    for (width, height) in [(1, 1), (2, 1), (1, 40), (40, 1), (2, 2), (3, 60), (60, 5)] {
        let area = window(60.0, 40.0, width as f32, height as f32);
        for rotation in [false, true] {
            let cfg = CorrTemplateConfig {
                rotation,
                ..Default::default()
            };
            let Ok(template) = CorrTemplate::from_image(&image, area, &cfg) else {
                assert_eq!((width, height), (1, 1), "only one pixel has no contrast");
                continue;
            };
            let m = best(&template, &image, &turning(rotation));
            assert!(m.score > 0.99, "{width}x{height}, {rotation}: {m:?}");
            for (w, h) in [(1, 1), (1, 9), (9, 1), (3, 3)] {
                let tiny = image.as_view().subview(0, 0, w, h).expect("inside");
                if let Some(m) = find(tiny, &template, &turning(rotation)).expect("valid") {
                    assert!(m.score.is_finite() && width.min(height) <= w.max(h));
                }
            }
        }
    }
}

// ── Settings ──────────────────────────────────────────────────────────────

/// A floor above every score is a mistake, and not a scene without the target.
#[test]
fn a_floor_that_no_score_reaches_is_an_error() {
    use CorrMetric::{Ssd, Zncc};
    let image = moving(0.0, 0.0, LIGHT);
    let area = window(40.0, 30.0, 48.0, 48.0);
    let template = taught(&image, area, false);
    let nan = f32::NAN;
    for (metric, floors) in [
        (Zncc, &[1.01, -1.01, 80.0, nan, f32::NEG_INFINITY][..]),
        (Ssd, &[1e-6, 0.8, nan, f32::NEG_INFINITY]),
    ] {
        for &min_score in floors {
            let cfg = CorrConfig {
                metric,
                ..floor(min_score)
            };
            let one = find(&image, &template, &cfg);
            assert!(matches!(one, Err(Error::InvalidConfig(_))), "{cfg:?}");
            let all = find_topk(&image, &template, 3, &cfg);
            assert!(matches!(all, Err(Error::InvalidConfig(_))), "{cfg:?}");
        }
    }
    for (metric, min_score, found) in [
        (Zncc, -1.0, true),
        (Zncc, 0.99, true),
        // Rounding decides whether a copy scores 1.
        (Zncc, 1.0, false),
        (Ssd, -5000.0, true),
        (Ssd, 0.0, true),
    ] {
        let cfg = CorrConfig {
            metric,
            ..floor(min_score)
        };
        let got = find(&image, &template, &cfg).expect("a valid config");
        assert!(got.is_some() || !found, "{cfg:?}");
    }
    let track = |floor| DisplacementConfig {
        min_score: Some(floor),
        ..track(area, Refine::default())
    };
    for floor in [1.01, -1.01, 80.0, f32::NAN, f32::INFINITY] {
        let moved = displacement(&image, &image, &track(floor));
        assert!(matches!(moved, Err(Error::InvalidConfig(_))), "{floor}");
    }
    for floor in [-1.0, 0.99, 1.0] {
        assert!(displacement(&image, &image, &track(floor)).is_ok());
    }
}

#[test]
fn bad_settings_are_errors() {
    let image = moving(0.0, 0.0, LIGHT);
    let area = window(40.0, 30.0, 48.0, 48.0);
    let (nan, inf) = (f32::NAN, f32::INFINITY);
    // 10 is what a step in degrees looks like, and the last coarse step is below the finest.
    let steps = [0.0, -1.0, nan, inf, 10.0, 0.001].map(|c| (Some(c), 0.01));
    let finest = [0.0, -1.0, nan, inf, 10.0].map(|m| (None, m));
    for (coarse_angle_step, min_angle_step) in steps.into_iter().chain(finest) {
        let cfg = CorrTemplateConfig {
            tuning: CorrTemplateTuning {
                coarse_angle_step,
                min_angle_step,
            },
            ..Default::default()
        };
        let got = CorrTemplate::from_image(&image, area, &cfg);
        assert!(matches!(got, Err(Error::InvalidConfig(_))), "{cfg:?}");
    }
    for bad in [nan, inf] {
        let at = |x, y| match (x, y) {
            (60, 50) => bad,
            _ => f32::from(image.data()[y * image.width() + x]),
        };
        let image = Image::from_fn(image.width(), image.height(), at);
        let got = CorrTemplate::from_image(&image, area, &CorrTemplateConfig::default());
        assert!(matches!(got, Err(Error::Degenerate(_))), "{bad}");
    }
    let template = taught(&image, area, false);
    for (beam_width, roi_radius, min_var_i) in [(0, 4, 0.0), (8, 0, 0.0), (8, 4, nan), (8, 4, -1.0)]
    {
        let cfg = CorrConfig {
            tuning: CorrSearchTuning {
                beam_width: Some(beam_width),
                roi_radius,
                min_var_i: Some(min_var_i),
                ..Default::default()
            },
            ..Default::default()
        };
        let got = find(&image, &template, &cfg);
        assert!(matches!(got, Err(Error::InvalidConfig(_))), "{cfg:?}");
    }
    let outside = track(window(1e4, 1e4, 40.0, 40.0), Refine::default());
    let got = displacement(&image, &image, &outside);
    assert!(matches!(got, Err(Error::InvalidConfig(_))), "{got:?}");
}

// ── displacement ──────────────────────────────────────────────────────────

/// Lucas-Kanade measures the same under another light, and far better than the peak alone.
#[test]
fn displacement_ignores_gain_and_offset() {
    let truth = Vector2::new(2.3f32, -1.6);
    // The largest error of either component over the windows.
    let worst = |contrast: f32, (gain, offset): (f32, f32), refine: Refine| {
        let prev = moving(0.0, 0.0, (60.0, contrast));
        let light = (gain * 60.0 + offset, gain * contrast);
        let curr = moving(truth.x, truth.y, light);
        [
            (20.0, 20.0),
            (60.0, 40.0),
            (100.0, 60.0),
            (40.0, 80.0),
            (110.0, 20.0),
        ]
        .into_iter()
        .map(|(x, y)| {
            let cfg = track(window(x, y, 24.0, 24.0), refine);
            (by(&tracked(&prev, &curr, &cfg)) - truth).amax()
        })
        .fold(0.0, f32::max)
    };
    let quadratic = worst(100.0, (1.0, 0.0), Refine::None);
    // Measured worst: 0.024 px after one iteration, 0.016 px after more. At a contrast of 10
    // grey levels rounding dominates: 0.15 px at gain 0.5, where five levels are left.
    for (contrast, limit_1, limit) in [(100.0, 0.035, 0.025), (10.0, 0.2, 0.2)] {
        for light in [(1.0, 0.0), (1.0, 100.0), (0.5, 60.0), (2.0, -20.0)] {
            for iters in [1, 2, 20] {
                let err = worst(contrast, light, Refine::LucasKanade { iters });
                let limit = if iters == 1 { limit_1 } else { limit };
                let case = format!("contrast {contrast}, light {light:?}, {iters} iterations");
                assert!(err < limit, "{case}: {err} px");
                assert!(
                    contrast < 100.0 || err < 0.3 * quadratic,
                    "{case}: {err} px"
                );
            }
        }
    }
}

/// Steps that overshoot on fine detail oscillate, so the error must be small after few
/// iterations and stay small after many.
#[test]
fn displacement_converges_on_sharp_texture() {
    let shifts = [(0.5f32, 0.25f32), (-0.4, 0.6), (1.3, -0.5), (0.1, -0.75)];
    for (sigma, limit) in [(0.3f32, 0.05), (0.5, 0.027), (1.0, 0.007)] {
        let pairs: Vec<_> = (0..4)
            .flat_map(|seed| shifts.map(|shift| (seed, shift)))
            .map(|(seed, shift)| {
                let at = |shift| sharp_texture(56, seed, sigma, shift);
                (at((0.0, 0.0)), at(shift), Vector2::new(shift.0, shift.1))
            })
            .collect();
        let errors = |iters: u32| -> Vec<Vector2<f32>> {
            let cfg = track(
                window(12.0, 12.0, 32.0, 32.0),
                Refine::LucasKanade { iters },
            );
            let error = |(a, b, truth): &(_, _, Vector2<f32>)| by(&tracked(a, b, &cfg)) - truth;
            pairs.iter().map(error).collect()
        };
        let converged = errors(50);
        for iters in [3, 4, 50] {
            let e = errors(iters);
            let n = 2.0 * e.len() as f32;
            let rms = (e.iter().map(|v| v.norm_squared()).sum::<f32>() / n).sqrt();
            let worst = e.iter().map(|v| v.amax()).fold(0.0, f32::max);
            let left = e.iter().zip(&converged).map(|(a, b)| (a - b).amax());
            let left = left.fold(0.0, f32::max);
            let case = format!("sigma {sigma}, {iters} iterations");
            assert!(
                rms < limit && worst < 2.5 * limit,
                "{case}: rms {rms} px, worst {worst} px"
            );
            assert!(
                sigma < 0.5 || left < 0.01,
                "{case}: {left} px short of convergence"
            );
        }
    }
}

/// Noise-free edges match equally well anywhere along themselves, also past the search radius.
/// Only the component across the edge is defined.
#[test]
fn displacement_accepts_a_tie_at_the_search_radius() {
    for (nx, ny) in [(1.0f32, 0.0f32), (1.0, 1.0)] {
        let edge = |moved: f32| {
            Image::from_fn(120, 120, |x, y| {
                let across = nx * x as f32 + ny * y as f32 - moved;
                u8(40.0 + 150.0 * value_noise(across, 0.0, 7.0))
            })
        };
        let cfg = track(window(44.0, 44.0, 32.0, 32.0), Refine::default());
        let d = tracked(&edge(0.0), &edge(1.3), &cfg);
        let across = nx * by(&d).x + ny * by(&d).y;
        assert!((across - 1.3).abs() < 0.03, "edge ({nx}, {ny}): {across}");
    }
}

#[test]
fn displacement_reaches_the_search_radius_and_no_further() {
    let prev = moving(0.0, 0.0, LIGHT);
    for refine in [Refine::None, Refine::default()] {
        let cfg = track(window(60.0, 40.0, 32.0, 32.0), refine);
        for size in [11.6f32, 12.0, 12.4, 12.6, 14.4] {
            for (dx, dy) in [(size, 0.3), (-size, 0.3), (0.3, size), (0.3, -size)] {
                let d = tracked(&prev, &moving(dx, dy, LIGHT), &cfg);
                if size < 12.5 {
                    // The nearest placement is within the radius.
                    assert_eq!(d.status, DisplacementStatus::Accepted, "({dx}, {dy})");
                    let err = (by(&d) - Vector2::new(dx, dy)).amax();
                    assert!(err < 0.1, "true ({dx}, {dy}): off by {err} px");
                } else {
                    // The best place that was searched, and that it is not the peak.
                    let status = DisplacementStatus::SearchBoundary;
                    assert_eq!(d.status, status, "({dx}, {dy})");
                    assert!(by(&d).amax() <= 12.0, "{d:?}");
                }
            }
        }
    }
}

/// A window 4 px from the left or right edge, whose content moves towards that edge. Once it
/// leaves the image the shift can only be too short, and the status has to say so.
#[test]
fn displacement_says_when_the_image_edge_cut_the_window_off() {
    let turned = |i: &Image<u8>| Image::from_fn(120, 160, |x, y| i.data()[y + 160 * x]);
    let prev = moving(0.0, 0.0, LIGHT);
    for size in [0.0f32, 3.0, 3.75, 4.5, 6.0] {
        let expected = if size > 3.5 {
            DisplacementStatus::ImageEdge
        } else {
            DisplacementStatus::Accepted
        };
        for (x, dx) in [(4.0, -size), (132.0, size)] {
            let curr = moving(dx, 0.4, LIGHT);
            for refine in [Refine::None, Refine::default()] {
                for y in [10.0, 42.0, 82.0] {
                    let d = tracked(&prev, &curr, &track(window(x, y, 24.0, 24.0), refine));
                    assert_eq!(d.status, expected, "{dx} px from ({x}, {y}): {d:?}");
                    // The same content, tracked along the other axis.
                    let cfg = track(window(y, x, 24.0, 24.0), refine);
                    let d = tracked(&turned(&prev), &turned(&curr), &cfg);
                    assert_eq!(d.status, expected, "{dx} px, transposed: {d:?}");
                }
            }
        }
    }
    // An axis that is not searched cannot run into an edge.
    let held = DisplacementConfig {
        search: (12, 0),
        ..track(window(60.0, 0.0, 24.0, 24.0), Refine::default())
    };
    let d = tracked(&prev, &moving(2.3, 0.0, LIGHT), &held);
    assert_eq!(d.status, DisplacementStatus::Accepted);
}

#[test]
fn displacement_accepts_any_search_radius() {
    let (prev, curr) = (moving(0.0, 0.0, LIGHT), moving(2.3, -1.6, LIGHT));
    let run = |search| {
        let cfg = DisplacementConfig {
            search,
            ..track(window(60.0, 40.0, 32.0, 32.0), Refine::default())
        };
        displacement(&prev, &curr, &cfg)
    };
    let expected = by(&run((12, 12)).expect("a valid config"));
    for search in [(i32::MAX, i32::MAX), (i32::MAX, 12), (12, 1_000_000)] {
        let moved = (by(&run(search).expect("cut to the image")) - expected).amax();
        assert!(moved < 1e-4, "search {search:?} moved the shift by {moved}");
    }
    for search in [(-1, 12), (12, -1), (i32::MIN, i32::MIN)] {
        let got = run(search);
        assert!(matches!(got, Err(Error::InvalidConfig(_))), "{search:?}");
    }
}

/// A straight ribbon fixes the shift across it and not along it. With the search radius along
/// it at 0, the shift across it is measured, up to a few degrees off the axis.
#[test]
fn displacement_measures_a_straight_ribbon_across_its_axis() {
    let ribbon = |deg: f32, shift: f32| {
        let (s, c) = deg.to_radians().sin_cos();
        Image::from_fn(160, 160, |x, y| {
            let d = (y as f32 - 80.0 - shift) * c - (x as f32 - 80.0) * s;
            u8(60.0 + 120.0 * (-d * d / 18.0).exp())
        })
    };
    let cfg = DisplacementConfig {
        search: (0, 12),
        ..track(window(48.0, 48.0, 64.0, 64.0), Refine::default())
    };
    for deg in [0.0, 1.0, -1.0, 3.0] {
        for shift in [-4.3, 0.4, 2.7] {
            let d = tracked(&ribbon(deg, 0.0), &ribbon(deg, shift), &cfg);
            assert_eq!(d.status, DisplacementStatus::Accepted);
            let (v, c) = (by(&d), d.covariance.expect("refined"));
            assert!(
                v.x == 0.0 && (v.y - shift).abs() < 0.05,
                "{deg} deg: {v} for {shift}"
            );
            assert!(
                c[(0, 0)] == 0.0 && c[(0, 1)] == 0.0 && c[(1, 1)] < 0.01,
                "{c}"
            );
        }
    }
}

/// What [`displacement`] cannot find is a status, with the evidence there is.
#[test]
fn a_window_that_is_not_found_is_a_status() {
    let prev = moving(0.0, 0.0, LIGHT);
    let unrelated = Image::from_fn(160, 120, |x, y| {
        (((y * 160 + x) * 2_654_435_761) % 256) as u8
    });
    let cfg = |min_score| DisplacementConfig {
        min_score,
        ..track(window(50.0, 30.0, 48.0, 48.0), Refine::default())
    };
    let d = tracked(&prev, &unrelated, &cfg(Some(0.9)));
    assert_eq!(d.status, DisplacementStatus::LowScore);
    assert_eq!(d.status.as_str(), "low_score");
    assert!(d.score.expect("a score") < 0.9 && by(&d).amax() <= 12.0);
    // Without a floor the same place is reported, at the same score.
    let free = tracked(&prev, &unrelated, &cfg(None));
    assert_ne!(free.status, DisplacementStatus::LowScore);
    assert_eq!(free.score, d.score);
    // A flat window, and a flat image to look for it in: no shift says more than another.
    let flat = Image::new_fill(160, 120, 90u8);
    for (a, b) in [(&flat, &prev), (&prev, &flat), (&flat, &flat)] {
        let d = tracked(a, b, &cfg(None));
        assert_eq!((d.shift, d.score), (None, None));
        assert_eq!(d.status, DisplacementStatus::LowTexture);
    }
}

/// `displacement` measures the same in `u8`, `u16` and `f32`, whatever the range.
#[test]
fn displacement_agrees_across_pixel_types() {
    fn shift<P: CorrPixel>(light: (f32, f32), store: fn(f32) -> P) -> Displacement {
        let frame = |at| posed((96, 96), at, 0.0, light, store);
        let cfg = track(MIDDLE, Refine::default());
        tracked(&frame((0.0, 0.0)), &frame((2.3, -1.6)), &cfg)
    }
    let whole = |v: f32| v.round() as u16;
    for d in [
        shift((120.0, 200.0), u8),
        shift((30_000.0, 50_000.0), whole),
        // 1 grey level in 8 bits.
        shift((30_000.0, 260.0), whole),
        shift((0.5, 0.8), |v| v),
        shift((-3e6, 1e6), |v| v),
        shift((0.25, 1e-5), |v| v),
    ] {
        assert_eq!(d.status, DisplacementStatus::Accepted, "{d:?}");
        let off = (by(&d) - Vector2::new(2.3, -1.6)).amax();
        assert!(off < 0.02, "{d:?}");
    }
    let eight = shift((117.0, 260.0 / 257.0), u8);
    assert_ne!(eight.status, DisplacementStatus::Accepted, "{eight:?}");
}

/// A pixel that is no number, or one of 1e12, which leaves no digits for a contrast of 1.
#[test]
fn a_swamped_displacement_is_an_error() {
    let prev = posed((64, 64), (0.0, 0.0), 0.0, (0.5, 1.0), |v| v);
    let cfg = track(window(20.0, 20.0, 24.0, 24.0), Refine::default());
    for wrong in [1e12, f32::NAN, f32::INFINITY] {
        let mut curr = prev.clone();
        curr.data_mut()[9 * 64 + 9] = wrong;
        let d = displacement(&prev, &curr, &cfg);
        assert!(matches!(d, Err(Error::Degenerate(_))), "{wrong}: {d:?}");
    }
}

/// A pixel that only the slope at the rim of the window reads, outside the searched region, does
/// not decide the result, and no variance is negative.
#[test]
fn a_bad_pixel_beside_the_window_changes_nothing() {
    let frame = |at| posed((80, 80), at, 0.0, (0.5, 1.0), |v| v);
    let (prev, curr) = (frame((0.0, 0.0)), frame((1.3, -0.6)));
    let cfg = DisplacementConfig {
        search: (2, 2),
        ..track(window(30.0, 30.0, 24.0, 24.0), Refine::default())
    };
    let with = |x: usize, wrong: f32| {
        let mut image = curr.clone();
        image.data_mut()[40 * 80 + x] = wrong;
        displacement(&prev, &image, &cfg)
    };
    let good = tracked(&prev, &curr, &cfg);
    assert_eq!(good.status, DisplacementStatus::Accepted);
    let g = good.covariance.expect("refined");
    for wrong in [f32::NAN, f32::INFINITY, f32::MAX, -1e12, 1e5, 1e3] {
        for x in [25usize, 26, 27, 57, 58] {
            let d = with(x, wrong).expect("a valid config");
            assert_eq!(d.status, good.status, "{wrong} at {x}");
            assert!((by(&d) - by(&good)).amax() < 1e-4, "{wrong} at {x}: {d:?}");
            let c = d.covariance.expect("refined");
            assert!(c.symmetric_eigenvalues().min() > 0.0, "{wrong} at {x}: {c}");
            assert!((c - g).amax() < 0.5 * g.amax(), "{wrong} at {x}: {c}, {g}");
        }
        // The interpolation of the window reads this one, also outside the searched region.
        match with(56, wrong) {
            Err(Error::Degenerate(_)) => assert!(wrong.is_nan() || wrong.abs() > 1e5, "{wrong}"),
            other => {
                let d = other.expect("a valid config");
                assert!(wrong.abs() <= 1e5, "{wrong}: {d:?}");
                assert_eq!(d.status, DisplacementStatus::NotFixed);
                let c = d.covariance.expect("refined");
                assert!(c.symmetric_eigenvalues().min() > 0.0, "{c}");
            }
        }
    }
}

// ── What the image fixes, and how well ────────────────────────────────────

/// A straight edge, a bar or stripes at `degrees`, moved by `by`, with noise of `sigma` levels.
fn one_way(kind: &str, degrees: f32, by: (f32, f32), sigma: f32, seed: i32) -> Image<u8> {
    let (sin, cos) = degrees.to_radians().sin_cos();
    Image::from_fn(96, 96, |x, y| {
        let u = (x as f32 - 48.0 - by.0) * cos + (y as f32 - 48.0 - by.1) * sin;
        let v = match kind {
            "edge" => (u / 1.2).tanh(),
            "bar" => 2.0 * (-(u / 3.0).powi(2)).exp() - 1.0,
            _ => (TAU * u / 11.0).sin(),
        };
        u8(128.0 + 40.0 * v + sigma * normal(x, y, seed))
    })
}

/// The scores are above 0.9, and nothing along the edge fixes the position. Across it both
/// operators measure.
#[test]
fn a_straight_edge_does_not_fix_a_position() {
    let moved = (0.6f32, -0.8f32);
    for kind in ["edge", "bar", "stripes"] {
        for degrees in [0.0f32, 21.0, 45.0, 90.0, 133.0] {
            for sigma in [0.5f32, 3.0] {
                let prev = one_way(kind, degrees, (0.0, 0.0), sigma, 1);
                let curr = one_way(kind, degrees, moved, sigma, 2);
                let case = format!("{kind} at {degrees} deg, noise {sigma}");
                let (sin, cos) = degrees.to_radians().sin_cos();
                let across = nalgebra::Vector2::new(f64::from(cos), f64::from(sin));
                let along = Vector2::new(-across.y, across.x);
                let stated = |c: nalgebra::Matrix2<f64>| {
                    let loose = c.symmetric_eigen();
                    let axis = loose.eigenvectors.column(loose.eigenvalues.imax());
                    assert!(axis.dot(&along).abs() > 0.99, "{case}: {axis} is loose");
                    let sigma = (along.transpose() * c * along)[0].sqrt();
                    assert!(sigma > 0.15, "{case}: {c}");
                };
                let measured = |v: Vector2<f32>| {
                    let off =
                        f64::from(v.x - moved.0) * across.x + f64::from(v.y - moved.1) * across.y;
                    // The stripes repeat after 11 px.
                    let repeats = f64::from(u8::from(kind == "stripes")) * (off / 11.0).round();
                    let off = off - 11.0 * repeats;
                    assert!(off.abs() < 0.07, "{case}: {off} px across");
                };
                let d = tracked(&prev, &curr, &track(MIDDLE, Refine::default()));
                assert!(d.score.expect("found") > 0.9, "{case}: {d:?}");
                // Along the edge the best place can lie on the search radius.
                if d.status != DisplacementStatus::SearchBoundary {
                    assert_eq!(d.status, DisplacementStatus::NotFixed, "{case}");
                    stated(d.covariance.expect("refined"));
                    measured(by(&d));
                }
                for rotation in [false, true] {
                    let m = best(&taught(&prev, MIDDLE, rotation), &curr, &turning(rotation));
                    assert!(m.score > 0.9 && !m.fixed, "{case}: {m:?}");
                    if !rotation {
                        let c = m.covariance.expect("found");
                        stated(c.fixed_view::<2, 2>(0, 0).into_owned());
                        measured(m.position - Point2f::new(47.5, 47.5));
                    }
                }
            }
        }
    }
}

/// On texture in two directions the stated standard deviation is the scatter over the noise.
#[test]
fn the_stated_covariance_is_the_scatter() {
    let truth = Vector2::new(2.3f32, -1.6);
    let light = (60.0, 60.0);
    let clean = [moving(0.0, 0.0, light), moving(truth.x, truth.y, light)];
    let noisy = |k: usize, seed: i32| {
        Image::from_fn(160, 120, |x, y| {
            u8(f32::from(clean[k].data()[y * 160 + x]) + 3.0 * normal(x, y, seed))
        })
    };
    let area = window(60.0, 40.0, 32.0, 32.0);
    let (mut scatter, mut stated) = ([0.0f64; 2], [0.0f64; 2]);
    for draw in 0..80 {
        let (prev, curr) = (noisy(0, 2 * draw), noisy(1, 2 * draw + 1));
        let d = tracked(&prev, &curr, &track(area, Refine::default()));
        assert_eq!(d.status, DisplacementStatus::Accepted);
        let m = best(&taught(&prev, area, false), &curr, &CorrConfig::default());
        assert!(m.fixed);
        let c = m.covariance.expect("found");
        let results = [
            (by(&d), d.covariance.expect("refined")),
            (
                m.position - Point2f::new(75.5, 55.5),
                c.fixed_view::<2, 2>(0, 0).into_owned(),
            ),
        ];
        for (k, (shift, c)) in results.into_iter().enumerate() {
            scatter[k] += f64::from((shift - truth).norm_squared());
            stated[k] += c.trace();
        }
    }
    for k in 0..2 {
        let ratio = (stated[k] / scatter[k]).sqrt();
        assert!((0.75..1.3).contains(&ratio), "stated / scatter = {ratio}");
    }
}

/// A round spot fixes its position and no angle. A square fixes both, at each quarter turn
/// alike.
#[test]
fn a_round_template_does_not_fix_its_angle_and_a_square_does() {
    let spot = |cx: f32, seed: i32| {
        Image::from_fn(120, 96, |x, y| {
            let r = (x as f32 - cx).hypot(y as f32 - 48.0);
            u8(120.0 + 50.0 * ((14.0 - r) / 1.5).tanh() + normal(x, y, seed))
        })
    };
    for rotation in [false, true] {
        let template = taught(&spot(48.0, 1), MIDDLE, rotation);
        let m = best(&template, &spot(56.4, 2), &turning(rotation));
        assert_eq!(m.fixed, !rotation, "{m:?}");
        let c = m.covariance.expect("found");
        assert_eq!(c[(2, 2)] > 0.0, rotation);
        assert!(rotation || c[(0, 0)].max(c[(1, 1)]).sqrt() < 0.05, "{c}");
    }

    let square = |turn: f32, seed: i32| {
        let (sin, cos) = turn.sin_cos();
        Image::from_fn(80, 80, |x, y| {
            let (u, v) = (x as f32 - 39.5, y as f32 - 39.5);
            let inside = |d: f32| 0.5 * (1.0 - ((d.abs() - 12.0) / 1.2).tanh());
            let grey = inside(cos * u + sin * v) * inside(cos * v - sin * u);
            u8(60.0 + 120.0 * grey + normal(x, y, seed))
        })
    };
    let template = taught(&square(0.0, 1), window(20.0, 20.0, 40.0, 40.0), true);
    let m = best(&template, &square(0.2, 2), &turning(true));
    let quarters = (m.angle - 0.2) / (0.5 * PI);
    let off = (quarters - quarters.round()).abs() * 0.5 * PI;
    assert!(m.fixed && off < 0.01, "{m:?}");
}

/// A target with next to nothing in it, one row or column of pixels, or a scene that is flat but
/// for one pixel, gives a finite covariance.
#[test]
fn almost_empty_targets_have_a_finite_covariance() {
    let one = |at: (usize, usize)| {
        Image::from_fn(40, 40, move |x, y| if (x, y) == at { 1.0f32 } else { 0.0 })
    };
    let ramp = Image::from_fn(40, 40, |x, _| x as f32 * 1e-6);
    let steps = Image::from_fn(40, 40, |x, _| (x % 7) as f32);
    for (image, w, h) in [
        (&one((3, 3)), 24.0, 24.0),
        (&one((39, 39)), 40.0, 40.0),
        (&ramp, 24.0, 24.0),
        (&steps, 24.0, 2.0),
        (&steps, 24.0, 1.0),
    ] {
        let area = window(0.0, 0.0, w, h);
        let template = taught(image, area, false);
        for m in find_topk(image, &template, 5, &CorrConfig::default()).expect("a valid config") {
            let c = m.covariance.expect("found");
            assert!(c.iter().all(|v| v.is_finite()), "{w}x{h}: {m:?}");
            assert!(!m.fixed || c[(0, 0)].max(c[(1, 1)]) <= 0.0225, "{m:?}");
        }
        if h >= 2.0 {
            let c = tracked(image, image, &track(area, Refine::default())).covariance;
            assert!(
                c.is_none_or(|c| c.iter().all(|v| v.is_finite())),
                "{w}x{h}: {c:?}"
            );
        }
    }
}

/// The mean over a pixel of a step across `u = 0`, behind a Gaussian blur of `sigma` px. `u` is
/// the pixel's distance from the edge, with normal `(cos, sin)`.
fn step_over_pixel(u: f64, (sin, cos): (f64, f64), sigma: f64) -> f64 {
    // The normal distribution to 1e-5, by the logistic series of Abramowitz and Stegun 26.2.17.
    let below = |z: f64| {
        let t = 1.0 / (1.0 + 0.33267 * z.abs());
        let tail = (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt()
            * (0.4361836 * t - 0.1201676 * t * t + 0.9372980 * t * t * t);
        if z > 0.0 { 1.0 - tail } else { tail }
    };
    let at = |k: usize| (k as f64 - 3.0) / 7.0;
    let parts = (0..49).map(|k| below((u + cos * at(k % 7) + sin * at(k / 7)) / sigma));
    2.0 * parts.sum::<f64>() / 49.0 - 1.0
}

/// An edge sharper than the pixels interpolates badly, and its error looked like texture along it.
#[test]
fn a_sharp_edge_does_not_fix_a_position() {
    let edge = |degrees: f64, by: (f64, f64), blur: f64, seed: i32| {
        let turn = degrees.to_radians().sin_cos();
        Image::from_fn(96, 96, |x, y| {
            let u = (x as f64 - 47.3 - by.0) * turn.1 + (y as f64 - 47.8 - by.1) * turn.0;
            let v = 128.0 + 90.0 * step_over_pixel(u, turn, blur);
            u8(v as f32 + normal(x, y, seed))
        })
    };
    let mut wrong = [0; 2];
    for case in 0..60 {
        let degrees = 6.1 * f64::from(case);
        let moved = (
            1.7 * (f64::from(case)).sin(),
            1.6 * (2.3 * f64::from(case)).cos(),
        );
        let blur = if case % 2 == 0 { 0.3 } else { 0.5 };
        let prev = edge(degrees, (0.0, 0.0), blur, 2 * case + 1);
        let curr = edge(degrees, moved, blur, 2 * case + 2);
        let far =
            |v: Vector2<f32>| (f64::from(v.x) - moved.0).hypot(f64::from(v.y) - moved.1) > 0.5;
        let d = tracked(&prev, &curr, &track(MIDDLE, Refine::default()));
        wrong[0] += usize::from(d.status == DisplacementStatus::Accepted && far(by(&d)));
        let m = best(&taught(&prev, MIDDLE, false), &curr, &CorrConfig::default());
        wrong[1] += usize::from(m.fixed && far(m.position - Point2f::new(47.5, 47.5)));
    }
    assert!(wrong[0] <= 1 && wrong[1] <= 1, "{wrong:?} of 60 are fixed");
}

/// `b` is `gain · a + offset` with noise of `s` grey levels, so the correlation is
/// `gain · d / hypot(gain · d, s)`, where `d` is the deviation of `a`. Nothing outside the masks
/// may count.
#[test]
fn masked_zncc_is_the_correlation_under_the_masks() {
    let size = 200;
    let a = Image::from_fn(size, size, |x, y| 40.0 * normal(x, y, 1));
    // The masks have 100 columns and 160 rows in common.
    let on_a = Image::from_fn(size, size, |x, _| if x < 150 { 255 } else { 0u8 });
    let on_b = Image::from_fn(size, size, |x, y| u8::from(x >= 50 && y < 160));
    let compare = |b: &Image<f32>| {
        let got = masked_zncc(&a, b, Some(&on_a.as_view()), Some(&on_b.as_view()));
        let got = got.expect("one size");
        assert_eq!(got.pixels, 100 * 160);
        got.zncc
    };
    for (gain, offset, s) in [
        (1.0, 0.0, 0.0),
        (0.2, 900.0, 0.0),
        (-3.0, 5.0, 0.0),
        (1.0, 0.0, 40.0),
        (0.5, -70.0, 60.0),
        (0.0, 0.0, 10.0),
    ] {
        let b = Image::from_fn(size, size, |x, y| {
            if on_a.data()[y * size + x] == 0 || on_b.data()[y * size + x] == 0 {
                return 1e4 * normal(x, y, 3);
            }
            gain * a.data()[y * size + x] + offset + s * normal(x, y, 2)
        });
        let want = f64::from(gain * 40.0) / f64::from((gain * 40.0).hypot(s));
        let got = compare(&b).expect("contrast");
        // 16000 pixels leave 1 / √16000 = 0.008 on a correlation of 0.
        let within = if s == 0.0 { 1e-6 } else { 0.03 };
        assert!(
            (got - want).abs() < within,
            "{gain}, {offset}, {s}: {got} != {want}"
        );
    }
    // 0.1 is no sum of powers of two, so a mean of it is rounded.
    assert_eq!(compare(&Image::new_fill(size, size, 0.1)), None);

    let small = Image::<f32>::zeros(size, size - 1);
    assert!(matches!(
        masked_zncc(&a, &small, None, None),
        Err(Error::SizeMismatch { .. })
    ));
    let nothing = Image::zeros(size, size);
    let none = masked_zncc(&a, &a, Some(&nothing.as_view()), None).expect("one size");
    assert_eq!((none.pixels, none.zncc), (0, None));
}
