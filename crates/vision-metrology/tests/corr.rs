//! `corr` module: wrapper-level correctness (position, angle, error paths)
//! independent of the coordinate-convention cross-check in
//! `tests/corrmatch_bridge.rs`.

use core::num::NonZeroUsize;

use vision_metrology::corr::{
    CorrConfig, CorrMatch, CorrMetric, CorrPixel, CorrSearchTuning, CorrTemplate,
    CorrTemplateConfig, CorrTemplateTuning, Displacement, DisplacementConfig, DisplacementStatus,
    Refine, displacement, find, find_topk,
};
use vision_metrology::{Error, Image, ImageView, Point2f, Rect2f};
use vm_primitives::wrap_angle;

const W: usize = 320;
const H: usize = 240;

/// Integer-hash pseudo-random value in `[0, 1)`; deterministic, no crate.
fn hash01(ix: i32, iy: i32) -> f32 {
    let mut h = (ix as i64)
        .wrapping_mul(374_761_393)
        .wrapping_add((iy as i64).wrapping_mul(668_265_263));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    ((h & 0xFFFF) as f32) / 65535.0
}

/// Smooth value noise (bilinear-interpolated integer-grid hash, Hermite
/// eased) at grid spacing `cell`. Aperiodic over any finite domain — unlike
/// a sum of sinusoids, it has no repeating false ZNCC peak.
fn value_noise(x: f32, y: f32, cell: f32) -> f32 {
    let gx = x / cell;
    let gy = y / cell;
    let x0 = gx.floor() as i32;
    let y0 = gy.floor() as i32;
    let fx = gx - x0 as f32;
    let fy = gy - y0 as f32;
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);
    let a = hash01(x0, y0) * (1.0 - sx) + hash01(x0 + 1, y0) * sx;
    let b = hash01(x0, y0 + 1) * (1.0 - sx) + hash01(x0 + 1, y0 + 1) * sx;
    a * (1.0 - sy) + b * sy
}

/// Two-octave noise pattern, rigidly rotated by `angle` about `(cx, cy)`:
/// enough local structure for ZNCC to have one sharp, unambiguous peak (a
/// periodic pattern would give it several near-equal ones), and non-flat
/// down to a coarse pyramid level (corrmatch rejects zero-variance patches
/// as degenerate).
fn textured(w: usize, h: usize, cx: f32, cy: f32, angle: f32) -> Image<u8> {
    let (sn, cs) = angle.sin_cos();
    let mut data = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let mx = cs * dx + sn * dy;
            let my = -sn * dx + cs * dy;
            let v = 128.0
                + 90.0 * (value_noise(mx, my, 9.0) - 0.5)
                + 40.0 * (value_noise(mx, my, 2.5) - 0.5);
            data[y * w + x] = v.clamp(0.0, 255.0) as u8;
        }
    }
    Image::from_vec(w, h, data).expect("valid image")
}

fn rect() -> Rect2f {
    Rect2f {
        x: 100.0,
        y: 70.0,
        width: 48.0,
        height: 48.0,
    }
}

/// The shift of a displacement that has one.
fn by(d: &Displacement) -> nalgebra::Vector2<f32> {
    d.shift.expect("a shift")
}

/// A shallow pyramid: enough for a 48x48 template searched near identity
/// shift, and avoids a coarse level (a handful of pixels after four 2x2
/// box-downsamples) where this fixture's periodic texture can alias down to
/// near-zero variance and corrmatch's own `DegenerateTemplate` check trips.
fn tpl_cfg(rotation: bool) -> CorrTemplateConfig {
    CorrTemplateConfig {
        rotation,
        max_levels: NonZeroUsize::new(3),
        ..Default::default()
    }
}

#[test]
fn find_recovers_a_pure_translation() {
    let reference = textured(W, H, W as f32 / 2.0, H as f32 / 2.0, 0.0);
    let r = rect();
    let template = CorrTemplate::from_image(reference.as_view(), r, &tpl_cfg(true))
        .expect("template compiles");
    assert_eq!(template.width(), 48);
    assert_eq!(template.height(), 48);

    let (dx, dy) = (7.0, -4.0);
    let scene = textured(W, H, W as f32 / 2.0 + dx, H as f32 / 2.0 + dy, 0.0);
    let m = find(&template, scene.as_view(), &CorrConfig::default())
        .expect("a valid config")
        .expect("a match");

    // The content moved by whole pixels, and the centre of the pixels `x` to `x + w - 1` is half
    // a pixel before that of the rectangle.
    let expected = r.center() + nalgebra::Vector2::new(dx - 0.5, dy - 0.5);
    assert!(
        (m.position - expected).norm() < 0.001,
        "position {:?} vs expected {:?}",
        m.position,
        expected
    );
    assert!(m.score > 0.9, "score {}", m.score);
}

#[test]
fn find_recovers_rotation_when_enabled() {
    let reference = textured(W, H, W as f32 / 2.0, H as f32 / 2.0, 0.0);
    let r = rect();
    let template = CorrTemplate::from_image(reference.as_view(), r, &tpl_cfg(true))
        .expect("template compiles");
    assert!(template.is_rotated());

    let truth_angle = 12f32.to_radians();
    let scene = textured(W, H, W as f32 / 2.0, H as f32 / 2.0, truth_angle);
    let search = CorrConfig {
        rotation: true,
        ..Default::default()
    };
    let m = find(&template, scene.as_view(), &search)
        .expect("a valid config")
        .expect("a match");

    assert!(
        (m.angle - truth_angle).abs() < 0.03,
        "angle {} vs truth {}",
        m.angle,
        truth_angle
    );
}

#[test]
fn rotation_search_without_a_rotated_template_is_an_error() {
    let reference = textured(W, H, W as f32 / 2.0, H as f32 / 2.0, 0.0);
    let template = CorrTemplate::from_image(reference.as_view(), rect(), &tpl_cfg(false))
        .expect("template compiles");
    assert!(!template.is_rotated());

    let scene = textured(W, H, W as f32 / 2.0, H as f32 / 2.0, 0.0);
    let search = CorrConfig {
        rotation: true,
        ..Default::default()
    };
    let err = find(&template, scene.as_view(), &search).unwrap_err();
    assert!(matches!(err, Error::InvalidConfig(_)));
}

/// A floor above every score is a mistake, and not a scene without the target.
#[test]
fn a_floor_that_no_score_reaches_is_an_error() {
    let image = textured(W, H, W as f32 / 2.0, H as f32 / 2.0, 0.0);
    let template =
        CorrTemplate::from_image(&image, rect(), &tpl_cfg(false)).expect("template compiles");
    let cfg = |metric, floor| CorrConfig {
        metric,
        min_score: Some(floor),
        ..Default::default()
    };
    for (metric, floor) in [
        (CorrMetric::Zncc, 1.01),
        (CorrMetric::Zncc, -1.01),
        (CorrMetric::Zncc, 80.0),
        (CorrMetric::Ssd, 1e-6),
        (CorrMetric::Ssd, 0.8),
        (CorrMetric::Zncc, f32::NAN),
        (CorrMetric::Zncc, f32::NEG_INFINITY),
        (CorrMetric::Ssd, f32::NAN),
        (CorrMetric::Ssd, f32::NEG_INFINITY),
    ] {
        let cfg = cfg(metric, floor);
        let one = find(&template, &image, &cfg);
        assert!(matches!(one, Err(Error::InvalidConfig(_))), "{cfg:?}");
        let all = find_topk(&template, &image, 3, &cfg);
        assert!(matches!(all, Err(Error::InvalidConfig(_))), "{cfg:?}");
    }
    for (metric, floor) in [
        (CorrMetric::Zncc, -1.0),
        (CorrMetric::Zncc, 0.99),
        (CorrMetric::Ssd, -5000.0),
        (CorrMetric::Ssd, 0.0),
    ] {
        let cfg = cfg(metric, floor);
        let found = find(&template, &image, &cfg).expect("a valid config");
        assert!(found.is_some(), "{cfg:?}");
    }
    for (metric, floor) in [(CorrMetric::Zncc, 1.0), (CorrMetric::Ssd, 0.0)] {
        assert!(find(&template, &image, &cfg(metric, floor)).is_ok());
    }

    let track = |floor| DisplacementConfig {
        window: rect(),
        min_score: Some(floor),
        ..Default::default()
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
fn find_topk_returns_scores_in_descending_order() {
    let reference = textured(W, H, W as f32 / 2.0, H as f32 / 2.0, 0.0);
    let template = CorrTemplate::from_image(reference.as_view(), rect(), &tpl_cfg(true))
        .expect("template compiles");
    let scene = textured(W, H, W as f32 / 2.0 + 2.0, H as f32 / 2.0, 0.0);
    let ms = find_topk(&template, scene.as_view(), 3, &CorrConfig::default())
        .expect("find_topk succeeds");
    assert!(!ms.is_empty());
    for pair in ms.windows(2) {
        assert!(pair[0].score >= pair[1].score);
    }
}

#[test]
fn displacement_recovers_a_subpixel_shift_with_lk() {
    let prev = textured(W, H, W as f32 / 2.0, H as f32 / 2.0, 0.0);
    let (dx, dy) = (2.3f32, -1.6f32);
    let curr = textured(W, H, W as f32 / 2.0 + dx, H as f32 / 2.0 + dy, 0.0);

    let cfg = DisplacementConfig {
        window: Rect2f {
            x: 100.0,
            y: 70.0,
            width: 100.0,
            height: 80.0,
        },
        search: (8, 8),
        refine: Refine::LucasKanade { iters: 5 },
        min_score: Some(0.5),
    };
    let d = displacement(prev.as_view(), curr.as_view(), &cfg).expect("displacement succeeds");
    assert!((by(&d).x - dx).abs() < 0.15, "shift.x {} vs {dx}", by(&d).x);
    assert!((by(&d).y - dy).abs() < 0.15, "shift.y {} vs {dy}", by(&d).y);
    assert!(d.score.expect("a score") > 0.5);
    assert_eq!(d.status, DisplacementStatus::Accepted);
}

#[test]
fn displacement_window_must_overlap_prev() {
    let prev = textured(W, H, W as f32 / 2.0, H as f32 / 2.0, 0.0);
    let curr = textured(W, H, W as f32 / 2.0, H as f32 / 2.0, 0.0);
    let cfg = DisplacementConfig {
        window: Rect2f {
            x: 10_000.0,
            y: 10_000.0,
            width: 40.0,
            height: 40.0,
        },
        ..Default::default()
    };
    let err = displacement(prev.as_view(), curr.as_view(), &cfg).unwrap_err();
    assert!(matches!(err, Error::InvalidConfig(_)));
}

/// What [`displacement`] cannot find is a status, with the evidence there is.
#[test]
fn a_window_that_is_not_found_is_a_status() {
    let prev = textured(W, H, W as f32 / 2.0, H as f32 / 2.0, 0.0);
    // Unrelated pattern: stage-1 ZNCC should score poorly.
    let noise = |x: usize, y: usize| (((y * W + x) * 2654435761) % 256) as u8;
    let changed = Image::from_fn(W, H, noise);
    let cfg = |min_score| DisplacementConfig {
        window: rect(),
        min_score,
        ..Default::default()
    };
    let d = displacement(&prev, &changed, &cfg(Some(0.9))).expect("a valid config");
    assert_eq!(d.status, DisplacementStatus::LowScore);
    assert_eq!(d.status.as_str(), "low_score");
    assert!(d.score.expect("a score") < 0.9 && by(&d).amax() <= 12.0);
    // Without a floor the same place is reported, at the same score.
    let free = displacement(&prev, &changed, &cfg(None)).expect("a valid config");
    assert_ne!(free.status, DisplacementStatus::LowScore);
    assert_eq!(free.score, d.score);

    // A flat window, and a flat image to look for it in: no shift says more than another.
    let flat = Image::from_vec(W, H, vec![90u8; W * H]).expect("valid image");
    for (a, b) in [(&flat, &prev), (&prev, &flat), (&flat, &flat)] {
        let d = displacement(a, b, &cfg(None)).expect("a valid config");
        assert_eq!((d.shift, d.score), (None, None));
        assert_eq!(d.status, DisplacementStatus::LowTexture);
    }
}

/// What `find` cannot find is `None`, and `find_topk` returns an empty list.
#[test]
fn a_template_that_is_not_found_is_no_match() {
    let image = textured(W, H, W as f32 / 2.0, H as f32 / 2.0, 0.0);
    let template = CorrTemplate::from_image(&image, rect(), &tpl_cfg(false)).expect("textured");
    let flat = Image::from_vec(W, H, vec![90u8; W * H]).expect("valid image");
    let floor = CorrConfig {
        min_score: Some(0.5),
        ..Default::default()
    };
    let no_copy = [
        ("flat", flat.as_view()),
        (
            "smaller than the template",
            image.as_view().subview(0, 0, 47, 48).expect("inside"),
        ),
        (
            "one pixel wide",
            image.as_view().subview(9, 0, 1, H).expect("inside"),
        ),
        ("empty", ImageView::from_slice(0, 0, 0, &[]).expect("empty")),
    ];
    for (name, scene) in no_copy {
        assert_eq!(find(&template, scene, &floor), Ok(None), "{name}");
        assert_eq!(find_topk(&template, scene, 3, &floor), Ok(vec![]), "{name}");
    }
    // A pixel that swamps the copy next to it is not "no match": the copy is there.
    let mut spiked = Image::from_fn(W, H, |x, y| f32::from(image.data()[y * W + x]));
    let template_f32 =
        CorrTemplate::from_image(&spiked, rect(), &tpl_cfg(false)).expect("textured");
    for spike in [1e12, f32::MAX] {
        spiked.data_mut()[0] = spike;
        let got = find(&template_f32, &spiked, &floor);
        assert!(
            matches!(got, Err(Error::Degenerate(_)) | Ok(Some(_))),
            "{spike}: {got:?}"
        );
    }

    // A bad config is an error on every scene, also on one without a place for the template.
    let bad = CorrConfig {
        min_score: Some(f32::NAN),
        ..Default::default()
    };
    for (name, scene) in no_copy {
        let got = find(&template, scene, &bad);
        assert!(matches!(got, Err(Error::InvalidConfig(_))), "{name}");
    }
}

// ── displacement: brightness, search limits ───────────────────────────────

/// How `moving` renders the texture.
#[derive(Clone, Copy)]
struct Look {
    /// Peak-to-peak grey-level range of the texture.
    contrast: f32,
    gain: f32,
    offset: f32,
}

const PLAIN: Look = Look {
    contrast: 100.0,
    gain: 1.0,
    offset: 0.0,
};

/// A 160x120 frame whose texture moved by `(dx, dy)`. The texture is evaluated
/// at the moved position, so a fractional shift is exact. Plain grey values
/// are within `60 +- contrast / 2`, so no tested gain or offset saturates.
fn moving(dx: f32, dy: f32, look: Look) -> Image<u8> {
    let (w, h) = (160usize, 120usize);
    let data = (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as f32 - dx, (i / w) as f32 - dy);
            let texture = 0.7 * value_noise(x, y, 9.0) + 0.3 * value_noise(x, y, 4.0) - 0.5;
            let v = look.gain * (60.0 + look.contrast * texture) + look.offset;
            assert!((0.0..=255.0).contains(&v), "the fixture saturates at {v}");
            v.round() as u8
        })
        .collect();
    Image::from_vec(w, h, data).expect("valid image")
}

fn track(x: f32, y: f32, size: f32, refine: Refine) -> DisplacementConfig {
    DisplacementConfig {
        window: Rect2f {
            x,
            y,
            width: size,
            height: size,
        },
        refine,
        ..Default::default()
    }
}

/// Largest error of either component over five 24 px windows.
fn worst_error(look: Look, refine: Refine) -> f32 {
    let truth = nalgebra::Vector2::new(2.3f32, -1.6);
    let prev = moving(
        0.0,
        0.0,
        Look {
            gain: 1.0,
            offset: 0.0,
            ..look
        },
    );
    let curr = moving(truth.x, truth.y, look);
    [
        (20.0, 20.0),
        (60.0, 40.0),
        (100.0, 60.0),
        (40.0, 80.0),
        (110.0, 20.0),
    ]
    .into_iter()
    .map(|(x, y)| {
        let d =
            displacement(&prev, &curr, &track(x, y, 24.0, refine)).expect("displacement succeeds");
        (by(&d) - truth).amax()
    })
    .fold(0.0, f32::max)
}

#[test]
fn displacement_ignores_gain_and_offset() {
    // Measured worst: 0.024 px after one iteration, 0.016 px after more. At a
    // contrast of 10 grey levels rounding dominates: 0.15 px at gain 0.5, where
    // five levels are left.
    for (contrast, limit_1, limit) in [(100.0, 0.035, 0.025), (10.0, 0.2, 0.2)] {
        for (gain, offset) in [
            (1.0, 0.0),
            (1.0, 10.0),
            (1.0, -10.0),
            (1.0, 100.0),
            (0.5, 0.0),
            (0.5, 60.0),
            (0.8, 0.0),
            (1.2, 0.0),
            (2.0, 0.0),
            (2.0, -20.0),
        ] {
            let look = Look {
                contrast,
                gain,
                offset,
            };
            for iters in [1, 2, 3, 5, 20] {
                let err = worst_error(look, Refine::LucasKanade { iters });
                let limit = if iters == 1 { limit_1 } else { limit };
                assert!(
                    err < limit,
                    "contrast {contrast}, gain {gain}, offset {offset}, {iters} iterations: \
                     {err} px"
                );
            }
        }
    }
}

#[test]
fn displacement_is_the_same_after_an_offset() {
    // An offset adds the same integer to every pixel, so nothing may change
    // beyond rounding.
    let (prev, plain) = (moving(0.0, 0.0, PLAIN), moving(2.3, -1.6, PLAIN));
    let cfg = track(60.0, 40.0, 24.0, Refine::LucasKanade { iters: 20 });
    let a = displacement(&prev, &plain, &cfg).expect("displacement succeeds");
    for offset in [-10.0, 10.0, 100.0] {
        let curr = moving(2.3, -1.6, Look { offset, ..PLAIN });
        let b = displacement(&prev, &curr, &cfg).expect("displacement succeeds");
        let moved = (by(&a) - by(&b)).amax();
        assert!(moved < 1e-4, "offset {offset} moved the shift by {moved}");
    }
}

#[test]
fn displacement_refinement_beats_the_quadratic_peak() {
    let quadratic = worst_error(PLAIN, Refine::None);
    for iters in [1, 3, 20] {
        let refined = worst_error(PLAIN, Refine::LucasKanade { iters });
        assert!(
            refined < 0.3 * quadratic,
            "{iters} iterations: {refined} px, quadratic {quadratic} px"
        );
    }
}

/// Random cosines with the spectrum of white noise blurred by `sigma` px, moved
/// by `(dx, dy)`: detail down to a period of 2 px at a small sigma.
fn sharp_texture(seed: i32, sigma: f32, dx: f32, dy: f32) -> Image<u8> {
    sharp_texture_of(56, seed, sigma, dx, dy)
}

fn sharp_texture_of(size: usize, seed: i32, sigma: f32, dx: f32, dy: f32) -> Image<u8> {
    use core::f32::consts::PI;
    let limit = (3.0 / sigma).min(PI);
    let cosines: Vec<[f32; 4]> = (0..120)
        .map(|k| {
            let random = |i: i32| hash01(1000 * seed + 4 * k + i, 77 + 13 * i);
            let kx = (2.0 * random(0) - 1.0) * limit;
            let ky = (2.0 * random(1) - 1.0) * limit;
            let amplitude = (-0.5 * sigma * sigma * (kx * kx + ky * ky)).exp();
            [kx, ky, 2.0 * PI * random(2), amplitude]
        })
        .collect();
    let power: f32 = cosines.iter().map(|w| 0.5 * w[3] * w[3]).sum();
    let data = (0..size * size)
        .map(|i| {
            let (x, y) = ((i % size) as f32 - dx, (i / size) as f32 - dy);
            let v: f32 = cosines
                .iter()
                .map(|w| w[3] * (w[0] * x + w[1] * y + w[2]).cos())
                .sum();
            (128.0 + 25.0 * v / power.sqrt()).round().clamp(0.0, 255.0) as u8
        })
        .collect();
    Image::from_vec(size, size, data).expect("valid image")
}

#[test]
fn displacement_converges_on_sharp_texture() {
    // Steps that overshoot on fine detail oscillate, so the error must be small
    // after few iterations and stay small after many.
    let shifts = [(0.5f32, 0.25f32), (-0.4, 0.6), (1.3, -0.5), (0.1, -0.75)];
    // Measured: 0.034, 0.018 and 0.005 px at worst; after three iterations 0.005 px
    // are left to go at sigma 0.5.
    for (sigma, limit) in [(0.3f32, 0.05), (0.5, 0.027), (1.0, 0.007)] {
        let errors = |iters: u32| -> Vec<nalgebra::Vector2<f32>> {
            (0..12)
                .flat_map(|seed| shifts.map(|shift| (seed, shift)))
                .map(|(seed, (dx, dy))| {
                    let d = displacement(
                        sharp_texture(seed, sigma, 0.0, 0.0),
                        sharp_texture(seed, sigma, dx, dy),
                        &track(12.0, 12.0, 32.0, Refine::LucasKanade { iters }),
                    )
                    .expect("displacement succeeds");
                    by(&d) - nalgebra::Vector2::new(dx, dy)
                })
                .collect()
        };
        let converged = errors(50);
        for iters in [3, 4, 20, 50] {
            let e = errors(iters);
            let n = 2.0 * e.len() as f32;
            let rms = (e.iter().map(|v| v.norm_squared()).sum::<f32>() / n).sqrt();
            let worst = e.iter().map(|v| v.amax()).fold(0.0, f32::max);
            let left = e.iter().zip(&converged).map(|(a, b)| (a - b).amax());
            let left = left.fold(0.0, f32::max);
            assert!(
                rms < limit && worst < 2.5 * limit,
                "sigma {sigma}, {iters} iterations: rms {rms} px, worst {worst} px"
            );
            assert!(
                sigma < 0.5 || left < 0.01,
                "sigma {sigma}, {iters} iterations: {left} px short of convergence"
            );
        }
    }
}

#[test]
fn displacement_accepts_a_tie_at_the_search_radius() {
    // Noise-free edges match equally well anywhere along themselves, also past
    // the search radius. Only the component across the edge is defined.
    let (vertical, falling) = ((1.0f32, 0.0f32), (1.0f32, 1.0f32));
    for (nx, ny) in [vertical, falling] {
        let edge = |moved: f32| {
            let data = (0..120 * 120)
                .map(|i| {
                    let across = nx * (i % 120) as f32 + ny * (i / 120) as f32 - moved;
                    (40.0 + 150.0 * value_noise(across, 0.0, 7.0)).round() as u8
                })
                .collect();
            Image::from_vec(120, 120, data).expect("valid image")
        };
        let d = displacement(
            edge(0.0),
            edge(1.3),
            &track(44.0, 44.0, 32.0, Refine::default()),
        )
        .expect("a tie is not a match outside the radius");
        let across = nx * by(&d).x + ny * by(&d).y;
        assert!((across - 1.3).abs() < 0.03, "edge ({nx}, {ny}): {across}");
    }
}

#[test]
fn displacement_reaches_the_search_radius_and_no_further() {
    let prev = moving(0.0, 0.0, PLAIN);
    for refine in [Refine::None, Refine::default()] {
        for size in [11.0f32, 11.6, 12.0, 12.4, 12.6, 13.0, 14.4] {
            for (dx, dy) in [(size, 0.3), (-size, 0.3), (0.3, size), (0.3, -size)] {
                let curr = moving(dx, dy, PLAIN);
                let got = displacement(&prev, &curr, &track(60.0, 40.0, 32.0, refine))
                    .expect("a valid config");
                if size < 12.5 {
                    // The nearest placement is within the radius.
                    assert_eq!(got.status, DisplacementStatus::Accepted, "({dx}, {dy})");
                    let d = got;
                    let err = (by(&d) - nalgebra::Vector2::new(dx, dy)).amax();
                    assert!(err < 0.1, "true ({dx}, {dy}): off by {err} px");
                } else {
                    // The best place that was searched, and that it is not the peak.
                    assert_eq!(
                        got.status,
                        DisplacementStatus::SearchBoundary,
                        "true ({dx}, {dy}) is past the radius, got {got:?}"
                    );
                    assert!(by(&got).amax() <= 12.0, "{got:?}");
                }
            }
        }
    }
}

/// A window 4 px from the left or right edge, whose content moves towards that edge. Once it
/// leaves the image the shift can only be too short, and the status has to say so.
#[test]
fn displacement_says_when_the_image_edge_cut_the_window_off() {
    let prev = moving(0.0, 0.0, PLAIN);
    for refine in [Refine::None, Refine::default()] {
        for size in [0.0f32, 1.5, 3.0, 3.75, 4.5, 5.25, 6.0] {
            for y in (10..86).step_by(8) {
                for (x, dx) in [(4.0, -size), (112.0 + 20.0, size)] {
                    let curr = moving(dx, 0.4, PLAIN);
                    let d = displacement(&prev, &curr, &track(x, y as f32, 24.0, refine))
                        .expect("most of the content is visible");
                    let expected = if size > 3.5 {
                        DisplacementStatus::ImageEdge
                    } else {
                        DisplacementStatus::Accepted
                    };
                    assert_eq!(d.status, expected, "{dx} px from ({x}, {y}): {d:?}");
                    // The same content, tracked along the other axis.
                    let turned =
                        |i: &Image<u8>| Image::from_fn(120, 160, |x, y| i.data()[y + 160 * x]);
                    let d = displacement(
                        turned(&prev),
                        turned(&curr),
                        &track(y as f32, x, 24.0, refine),
                    )
                    .expect("most of the content is visible");
                    assert_eq!(d.status, expected, "{dx} px, transposed: {d:?}");
                }
            }
        }
    }
    // An axis that is not searched cannot run into an edge.
    let held = DisplacementConfig {
        search: (12, 0),
        ..track(60.0, 0.0, 24.0, Refine::default())
    };
    let d = displacement(&prev, moving(2.3, 0.0, PLAIN), &held).expect("the shift is found");
    assert_eq!(d.status, DisplacementStatus::Accepted);
}

#[test]
fn displacement_accepts_any_search_radius() {
    let (prev, curr) = (moving(0.0, 0.0, PLAIN), moving(2.3, -1.6, PLAIN));
    let base = track(60.0, 40.0, 32.0, Refine::default());
    let expected = displacement(&prev, &curr, &base).expect("displacement succeeds");
    for search in [(i32::MAX, i32::MAX), (i32::MAX, 12), (12, 1_000_000)] {
        let cfg = DisplacementConfig {
            search,
            ..base.clone()
        };
        let d = displacement(&prev, &curr, &cfg).expect("clamped to the image");
        let moved = (by(&d) - by(&expected)).amax();
        assert!(moved < 1e-4, "search {search:?} moved the shift by {moved}");
    }
    for search in [(-1, 12), (12, -1), (i32::MIN, i32::MIN)] {
        let cfg = DisplacementConfig {
            search,
            ..base.clone()
        };
        let err = displacement(&prev, &curr, &cfg).unwrap_err();
        assert!(matches!(err, Error::InvalidConfig(_)), "search {search:?}");
    }
}

#[test]
fn displacement_holds_an_axis_that_is_not_searched() {
    // Vertical stripes with independent noise in each frame: nothing but noise
    // says anything about y.
    let stripes = |dx: f32, seed: i32| {
        let data = (0..160 * 120)
            .map(|i| {
                let (x, y) = (i % 160, i / 160);
                let noise = 10.0 * (hash01(x + 1000 * seed, y) - 0.5);
                (60.0 + 100.0 * value_noise(x as f32 - dx, 0.0, 6.0) + noise).round() as u8
            })
            .collect();
        Image::from_vec(160, 120, data).expect("valid image")
    };
    let (prev, curr) = (stripes(0.0, 1), stripes(2.3, 2));
    for iters in [1, 3, 20] {
        let cfg = DisplacementConfig {
            search: (12, 0),
            ..track(60.0, 40.0, 32.0, Refine::LucasKanade { iters })
        };
        let d = displacement(&prev, &curr, &cfg).expect("displacement succeeds");
        assert_eq!(by(&d).y, 0.0, "{iters} iterations moved the held axis");
        assert!((by(&d).x - 2.3).abs() < 0.1, "shift.x {}", by(&d).x);
    }
}

#[test]
fn displacement_ignores_stride_and_transposition() {
    let (prev, curr) = (moving(0.0, 0.0, PLAIN), moving(2.3, -1.6, PLAIN));
    let cfg = track(50.0, 30.0, 24.0, Refine::default());
    let whole = displacement(&prev, &curr, &cfg).expect("displacement succeeds");

    let crop = |img| ImageView::subview(img, 10, 10, 100, 80).expect("inside");
    let strided = displacement(
        crop(&prev.as_view()),
        crop(&curr.as_view()),
        &track(40.0, 20.0, 24.0, Refine::default()),
    )
    .expect("displacement succeeds");
    let moved = (by(&strided) - by(&whole)).amax();
    assert!(moved < 1e-4, "a strided view moved the shift by {moved}");

    let transposed = |img: &Image<u8>| {
        let (w, h) = (img.width(), img.height());
        let data = (0..w * h)
            .map(|i| *img.as_view().get(i / h, i % h).expect("inside"))
            .collect();
        Image::from_vec(h, w, data).expect("valid image")
    };
    let t = displacement(
        transposed(&prev),
        transposed(&curr),
        &track(30.0, 50.0, 24.0, Refine::default()),
    )
    .expect("displacement succeeds");
    let moved = (nalgebra::Vector2::new(by(&t).y, by(&t).x) - by(&whole)).amax();
    assert!(moved < 1e-4, "transposing moved the shift by {moved}");
}

/// A straight bead fixes the shift across it and not along it. With the search radius along
/// it at 0, the shift across it is measured, up to a few degrees off the axis.
#[test]
fn displacement_measures_a_straight_bead_across_its_axis() {
    let bead = |deg: f32, shift: f32| {
        let (s, c) = deg.to_radians().sin_cos();
        Image::from_fn(160, 160, |x, y| {
            let d = (y as f32 - 80.0 - shift) * c - (x as f32 - 80.0) * s;
            (60.0 + 120.0 * (-d * d / 18.0).exp()).round() as u8
        })
    };
    for deg in [0.0, 1.0, -1.0, 3.0] {
        for shift in [-4.3, 0.4, 2.7] {
            let (prev, curr) = (bead(deg, 0.0), bead(deg, shift));
            let cfg = DisplacementConfig {
                window: Rect2f {
                    x: 48.0,
                    y: 48.0,
                    width: 64.0,
                    height: 64.0,
                },
                search: (0, 12),
                ..DisplacementConfig::default()
            };
            let d = displacement(&prev, &curr, &cfg).unwrap();
            assert_eq!(by(&d).x, 0.0);
            assert!(
                (by(&d).y - shift).abs() < 0.05,
                "{deg} deg: {} for {shift}",
                by(&d).y
            );
            assert_eq!(d.status, DisplacementStatus::Accepted);
            let c = d.covariance.expect("refined");
            assert!(
                c[(0, 0)] == 0.0 && c[(0, 1)] == 0.0 && c[(1, 1)] < 0.01,
                "{c}"
            );
        }
    }
}

/// A template finds the place it was cut from, whatever its size, the texture's scale and the
/// floor. A coarse pyramid level scores that place lower, and the floor must not see it.
#[test]
fn find_recalls_a_copy_above_the_score_floor() {
    let mut lost = Vec::new();
    for sigma in [0.7f32, 1.5, 3.0] {
        let image = sharp_texture_of(160, 11, sigma, 0.0, 0.0);
        let (w, h) = (image.width(), image.height());
        for side in [24usize, 32, 48, 64] {
            for (fx, fy) in [(0.13, 0.71), (0.52, 0.33), (0.9, 0.08)] {
                let (x, y) = (
                    (fx * (w - side) as f32) as usize,
                    (fy * (h - side) as f32) as usize,
                );
                let rect = Rect2f {
                    x: x as f32,
                    y: y as f32,
                    width: side as f32,
                    height: side as f32,
                };
                let cfg = CorrTemplateConfig {
                    rotation: false,
                    ..Default::default()
                };
                let template = CorrTemplate::from_image(&image, rect, &cfg).expect("textured");
                let centre = |v: usize| v as f32 + 0.5 * (side - 1) as f32;
                for floor in [0.5, 0.8, 0.95] {
                    let cfg = CorrConfig {
                        min_score: Some(floor),
                        ..Default::default()
                    };
                    let at = |m: &CorrMatch| {
                        (m.position.x - centre(x)).abs() < 0.5
                            && (m.position.y - centre(y)).abs() < 0.5
                    };
                    let one =
                        find(&template, &image, &cfg).is_ok_and(|m| m.is_some_and(|m| at(&m)));
                    let many = find_topk(&template, &image, 5, &cfg).is_ok_and(|ms| {
                        ms.first().is_some_and(at) && ms.iter().all(|m| m.score >= floor)
                    });
                    if !(one && many) {
                        lost.push((sigma, side, x, y, floor));
                    }
                }
            }
        }
    }
    assert!(lost.is_empty(), "(sigma, side, x, y, floor): {lost:?}");
}

// ── Pixel types ───────────────────────────────────────────────────────────

/// The texture of `textured` with a peak-to-peak contrast of `span` on `base`, turned by
/// 25 degrees and moved. `store` turns a value into the pixel type.
fn scene_in<P: CorrPixel>(turn: f32, base: f32, span: f32, store: fn(f32) -> P) -> Image<P> {
    let (sin, cos) = turn.sin_cos();
    Image::from_fn(W, H, |x, y| {
        let (dx, dy) = (x as f32 - 150.0, y as f32 - 110.0);
        let (u, v) = (cos * dx + sin * dy, -sin * dx + cos * dy);
        let texture = 0.7 * value_noise(u, v, 9.0) + 0.3 * value_noise(u, v, 4.0) - 0.5;
        store(base + span * texture)
    })
}

/// Teaches 49 px about the content's centre and finds it turned, with the values given.
fn found_in<P: CorrPixel>(
    base: f32,
    span: f32,
    store: fn(f32) -> P,
    metric: CorrMetric,
) -> CorrMatch {
    let window = Rect2f {
        x: 126.0,
        y: 86.0,
        width: 49.0,
        height: 49.0,
    };
    let taught = scene_in(0.0, base, span, store);
    let template = CorrTemplate::from_image(&taught, window, &CorrTemplateConfig::default())
        .expect("textured");
    let cfg = CorrConfig {
        rotation: true,
        metric,
        ..Default::default()
    };
    let scene = scene_in(25f32.to_radians(), base, span, store);
    let m = find(&template, &scene, &cfg)
        .expect("a valid config")
        .expect("in the scene");
    let all = find_topk(&template, &scene, 3, &cfg).expect("in the scene");
    assert_eq!(all[0], m);
    m
}

fn is_the_turned_copy(m: &CorrMatch) -> bool {
    (m.position.x - 150.0).abs() < 0.2
        && (m.position.y - 110.0).abs() < 0.2
        && (m.angle - 25f32.to_radians()).abs() < 0.02
}

/// A contrast of 0.4 % of the range is 1 level in 8 bits, so a search that reduced the image
/// to 8 bits would see almost nothing.
#[test]
fn find_uses_every_bit_of_u16() {
    let m = found_in(30_000.0, 260.0, |v| v.round() as u16, CorrMetric::Zncc);
    assert!(is_the_turned_copy(&m) && m.score > 0.98, "{m:?}");
    let eight = found_in(117.0, 260.0 / 257.0, |v| v.round() as u8, CorrMetric::Zncc);
    assert!(
        !is_the_turned_copy(&eight),
        "the fixture is easy in 8 bits: {eight:?}"
    );
}

#[test]
fn find_takes_f32_of_any_range() {
    // In 0..1, of either sign, far beyond 16 bits, and a height map in metres with 10 um of
    // relief.
    for (base, span) in [
        (0.5, 0.4),
        (0.5, 0.004),
        (0.0, 2.0),
        (-1.0e6, 1.0e5),
        (0.0, 1.0e-5),
    ] {
        let m = found_in(base, span, |v| v, CorrMetric::Zncc);
        assert!(
            is_the_turned_copy(&m) && m.score > 0.98,
            "{base} {span}: {m:?}"
        );
    }
}

#[test]
fn find_agrees_across_pixel_types() {
    let stored = |v: f32| v.round();
    for metric in [CorrMetric::Zncc, CorrMetric::Ssd] {
        let a = found_in(120.0, 200.0, |v| v.round() as u8, metric);
        let b = found_in(120.0, 200.0, |v| v.round() as u16, metric);
        let c = found_in(120.0, 200.0, stored, metric);
        assert!(is_the_turned_copy(&a), "{metric:?}: {a:?}");
        // The turned template is rounded to the pixel type, so `f32` differs a little.
        assert_eq!(a, b, "{metric:?}");
        assert!(
            (a.position - c.position).norm() < 0.02,
            "{metric:?}: {a:?} {c:?}"
        );
        assert!((a.angle - c.angle).abs() < 0.002, "{metric:?}: {a:?} {c:?}");
    }
}

/// SSD is the mean over the template, so a floor does not depend on its size or angle.
#[test]
fn ssd_is_the_mean_squared_difference() {
    let taught = scene_in(0.0, 120.0, 100.0, |v| v);
    let scene = scene_in(0.0, 123.0, 100.0, |v| v);
    for side in [31.0, 64.0] {
        let window = Rect2f {
            x: 100.0,
            y: 80.0,
            width: side,
            height: side,
        };
        let template = CorrTemplate::from_image(&taught, window, &CorrTemplateConfig::default())
            .expect("textured");
        let cfg = CorrConfig {
            metric: CorrMetric::Ssd,
            ..Default::default()
        };
        let m = find(&template, &scene, &cfg)
            .expect("a valid config")
            .expect("in the scene");
        assert!((m.score + 9.0).abs() < 0.01, "3 levels off is 9: {m:?}");
        let centre = 0.5 * (side - 1.0);
        let off = m.position - nalgebra::Point2::new(100.0 + centre, 80.0 + centre);
        // The offset itself pulls the minimum along the texture's slope.
        assert!(off.norm() < 0.3, "{m:?}");
    }
}

#[test]
fn a_nan_or_infinite_pixel_is_refused() {
    let clean = scene_in(0.0, 0.5, 0.4, |v| v);
    let whole = CorrTemplateConfig::default();
    let template = CorrTemplate::from_image(&clean, rect(), &whole).expect("textured");
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut scene = clean.clone();
        scene.data_mut()[H / 2 * W + W / 2] = bad;
        let got = find(&template, &scene, &CorrConfig::default());
        assert!(matches!(got, Err(Error::Degenerate(_))), "{bad}: {got:?}");
        let covers = Rect2f {
            x: 140.0,
            y: 100.0,
            ..rect()
        };
        let got = CorrTemplate::from_image(&scene, covers, &whole);
        assert!(matches!(got, Err(Error::Degenerate(_))), "{bad}: {got:?}");
    }
}

// ── Template and search settings ──────────────────────────────────────────

/// `rotation: false` in the search gives what a template without rotation gives.
#[test]
fn a_rotated_template_can_be_searched_upright() {
    let image = textured(W, H, 160.0, 120.0, 0.0);
    let turned = textured(W, H, 160.0, 120.0, 0.05);
    for scene in [&image, &turned] {
        let [with, without] = [true, false].map(|rotation| {
            let cfg = CorrTemplateConfig {
                rotation,
                ..Default::default()
            };
            let template = CorrTemplate::from_image(&image, rect(), &cfg).expect("textured");
            find(&template, scene, &CorrConfig::default())
                .expect("a valid config")
                .expect("textured")
        });
        assert_eq!(with, without);
        assert_eq!(with.angle, 0.0);
    }
}

#[test]
fn bad_settings_are_errors() {
    let image = textured(W, H, 160.0, 120.0, 0.0);
    for (coarse, min) in [
        (Some(0.0), 0.5),
        (Some(-10.0), 0.5),
        (Some(f32::NAN), 0.5),
        (Some(f32::INFINITY), 0.5),
        (Some(0.1), 0.5),
        (None, 0.0),
        (None, -1.0),
        (None, f32::NAN),
        (None, f32::INFINITY),
    ] {
        let cfg = CorrTemplateConfig {
            tuning: CorrTemplateTuning {
                coarse_angle_step_deg: coarse,
                min_angle_step_deg: min,
            },
            ..Default::default()
        };
        let got = CorrTemplate::from_image(&image, rect(), &cfg);
        assert!(
            matches!(got, Err(Error::InvalidConfig(_))),
            "{coarse:?}, {min}: {got:?}"
        );
    }
    let template = CorrTemplate::from_image(&image, rect(), &tpl_cfg(false)).expect("textured");
    for (beam_width, roi_radius, min_var_i) in
        [(0, 4, 0.0), (8, 0, 0.0), (8, 4, f32::NAN), (8, 4, -1.0)]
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
        let got = find(&template, &image, &cfg);
        assert!(
            matches!(got, Err(Error::InvalidConfig(_))),
            "{cfg:?}: {got:?}"
        );
    }
}

/// Templates and scenes of any small size give a result or an error, and never a panic.
#[test]
fn small_and_narrow_inputs() {
    let image = textured(W, H, 160.0, 120.0, 0.0);
    for (width, height) in [(1, 1), (2, 1), (1, 40), (40, 1), (2, 2), (3, 60), (60, 5)] {
        let window = Rect2f {
            x: 90.0,
            y: 60.0,
            width: width as f32,
            height: height as f32,
        };
        for rotation in [false, true] {
            let cfg = CorrTemplateConfig {
                rotation,
                ..Default::default()
            };
            let Ok(template) = CorrTemplate::from_image(&image, window, &cfg) else {
                assert_eq!((width, height), (1, 1), "only one pixel has no contrast");
                continue;
            };
            let cfg = CorrConfig {
                rotation,
                ..Default::default()
            };
            let m = find(&template, &image, &cfg)
                .expect("valid")
                .expect("in the scene");
            assert!(m.score > 0.99, "{width}x{height}, {rotation}: {m:?}");
            for (w, h) in [(1, 1), (1, 9), (9, 1), (3, 3)] {
                let tiny = image.as_view().subview(0, 0, w, h).expect("inside");
                if let Some(m) = find(&template, tiny, &cfg).expect("valid") {
                    assert!(m.score.is_finite() && width.min(height) <= w.max(h));
                }
            }
        }
    }
}

// ── Subpixel poses of `find` ──────────────────────────────────────────────

/// A texture turned by `angle` about `at` and stored as `P`: `across` is seen along its own x,
/// and `both` adds detail along y.
fn posed<P: CorrPixel>(
    (w, h): (usize, usize),
    at: (f32, f32),
    angle: f32,
    both: f32,
    store: fn(f32) -> P,
) -> Image<P> {
    let (sin, cos) = angle.sin_cos();
    Image::from_fn(w, h, |x, y| {
        let (dx, dy) = (x as f32 - at.0, y as f32 - at.1);
        let (u, v) = (cos * dx + sin * dy, -sin * dx + cos * dy);
        store(120.0 + 90.0 * (value_noise(u, both * v, 7.0) - 0.5))
    })
}

/// Teaches `size` pixels about the middle of an upright image, and returns the errors in pixels
/// and in the rms movement of a turn, for a copy of it at `at` in a scene of `scene` pixels.
fn pose_error<P: CorrPixel>(
    size: (usize, usize),
    scene: (usize, usize),
    at: (f32, f32),
    angle: f32,
    store: fn(f32) -> P,
) -> (f32, f32) {
    let (w, h) = (size.0 as f32, size.1 as f32);
    let taught = posed((180, 160), (90.0, 80.0), 0.0, 1.0, store);
    let window = Rect2f {
        x: 90.0 - 0.5 * w,
        y: 80.0 - 0.5 * h,
        width: w,
        height: h,
    };
    let template = CorrTemplate::from_image(&taught, window, &tpl_cfg(true)).expect("textured");
    // The centre of an even number of pixels lies half a pixel before the texture's.
    let (sin, cos) = angle.sin_cos();
    let truth = Point2f::new(at.0 - 0.5 * cos + 0.5 * sin, at.1 - 0.5 * sin - 0.5 * cos);
    let cfg = CorrConfig {
        rotation: true,
        ..Default::default()
    };
    let image = posed(scene, at, angle, 1.0, store);
    let m = find(&template, &image, &cfg)
        .expect("a valid config")
        .expect("a copy");
    let radius = ((w * w + h * h) / 12.0).sqrt();
    let turn = wrap_angle(m.angle - angle).abs() * radius;
    ((m.position - truth).norm(), turn)
}

/// Any shape, angle and pixel type, near the origin and far from it.
#[test]
fn find_reports_a_subpixel_pose() {
    let check = |(position, turn): (f32, f32), what: &str| {
        assert!(
            position < 0.03 && turn < 0.03,
            "{what}: off by {position} px, turned by {turn} px"
        );
    };
    let (scene, at) = ((136, 128), (66.4, 64.7));
    for size in [(64, 64), (96, 24), (24, 96), (30, 30)] {
        for degrees in [0.0f32, 3.3, 45.0, 90.0, -121.7, 179.9] {
            let angle = degrees.to_radians();
            let what = format!("{size:?}, {degrees} deg");
            check(
                pose_error(size, scene, at, angle, |v| v.round() as u8),
                &what,
            );
            check(
                pose_error(size, scene, at, angle, |v| (200.0 * v).round() as u16),
                &what,
            );
            check(
                pose_error(size, scene, at, angle, |v| 1.0e-3 * v - 0.2),
                &what,
            );
        }
    }
    let far = pose_error((64, 64), (3000, 120), (2931.2, 60.55), 0.3, |v| {
        v.round() as u8
    });
    check(far, "far from the origin");
}

/// A copy that the image cuts by less than a pixel: the search cannot place the template there,
/// and the pose is where the copy is all the same.
#[test]
fn find_measures_past_the_image_edge() {
    let store = |v: f32| v.round() as u8;
    let taught = posed((180, 160), (90.0, 80.0), 0.0, 1.0, store);
    let window = Rect2f {
        x: 66.0,
        y: 56.0,
        width: 49.0,
        height: 49.0,
    };
    let template = CorrTemplate::from_image(&taught, window, &tpl_cfg(false)).expect("textured");
    for (x, y) in [(23.6, 60.2), (60.2, 23.6), (95.4, 60.0), (23.7, 95.3)] {
        let scene = posed((120, 120), (x, y), 0.0, 1.0, store);
        let m = find(&template, &scene, &CorrConfig::default())
            .expect("a valid config")
            .expect("a copy");
        let off = (m.position - Point2f::new(x, y)).norm();
        assert!(off < 0.05, "({x}, {y}): {m:?}, off by {off}");
    }
}

/// Texture in one direction fixes the pose across it only. There the match is exact, and along
/// it the match stays near the pixel that the search chose.
#[test]
fn find_on_texture_in_one_direction() {
    let store = |v: f32| v.round() as u8;
    for degrees in [0.0f32, 30.0, 45.0, 77.0] {
        let angle = degrees.to_radians();
        let taught = posed((140, 140), (70.0, 70.0), angle, 0.0, store);
        let window = Rect2f {
            x: 46.0,
            y: 46.0,
            width: 49.0,
            height: 49.0,
        };
        let template =
            CorrTemplate::from_image(&taught, window, &tpl_cfg(false)).expect("textured");
        for shift in [0.12f32, 0.37, 0.5, -0.41] {
            let (sin, cos) = angle.sin_cos();
            let at = (70.0 + shift * cos, 70.0 + shift * sin);
            let scene = posed((140, 140), at, angle, 0.0, store);
            let m = find(&template, &scene, &CorrConfig::default())
                .expect("a valid config")
                .expect("a match");
            let across = (m.position.x - at.0) * cos + (m.position.y - at.1) * sin;
            assert!(
                across.abs() < 0.02,
                "{degrees} deg, {shift}: {m:?}, {across} px across"
            );
            assert!((0.0..140.0).contains(&m.position.x) && (0.0..140.0).contains(&m.position.y));
        }
    }
}

/// The score is that of the best whole pixel, so it does not depend on the refinement, and the
/// matches keep their order.
#[test]
fn scores_stay_those_of_the_search() {
    let store = |v: f32| v.round() as u8;
    let taught = posed((180, 160), (90.0, 80.0), 0.0, 1.0, store);
    let scene = posed((180, 160), (90.5, 80.5), 0.0, 1.0, store);
    let window = Rect2f {
        x: 66.0,
        y: 56.0,
        width: 48.0,
        height: 48.0,
    };
    let template = CorrTemplate::from_image(&taught, window, &tpl_cfg(false)).expect("textured");
    let best = find(&template, &scene, &CorrConfig::default())
        .expect("a valid config")
        .expect("a copy");
    // Half a pixel off on both axes, which costs a part of the score.
    let score = |x: usize, y: usize| {
        let part = |img: &Image<u8>, x: usize, y: usize| -> Vec<f64> {
            let rows = (y..y + 48).flat_map(|y| img.data()[y * 180 + x..][..48].to_vec());
            let v: Vec<f64> = rows.map(f64::from).collect();
            let mean = v.iter().sum::<f64>() / v.len() as f64;
            v.iter().map(|v| v - mean).collect()
        };
        let (a, b) = (part(&taught, 66, 56), part(&scene, x, y));
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        dot(&a, &b) / (dot(&a, &a) * dot(&b, &b)).sqrt()
    };
    let whole = (score(66, 56).max(score(67, 56))).max(score(66, 57).max(score(67, 57)));
    assert!(
        (f64::from(best.score) - whole).abs() < 1e-6 && whole < 0.99,
        "{best:?}, {whole}"
    );
    let all = find_topk(&template, &scene, 5, &CorrConfig::default()).expect("a valid config");
    assert!(all.len() > 1 && all.is_sorted_by(|a, b| a.score >= b.score));
}

/// Standard normal noise at a pixel, one field per `seed`.
fn normal(x: usize, y: usize, seed: i32) -> f32 {
    let (x, y) = (x as i32 + 1000 * seed, y as i32 - 700 * seed);
    let radius = (-2.0 * hash01(x, y).max(1e-6).ln()).sqrt();
    radius * (std::f32::consts::TAU * hash01(y + 5000, x + 9000)).cos()
}

/// A straight edge, a bar or stripes at `degrees`, moved by `by`, with noise of `sigma` levels.
fn one_way(kind: &str, degrees: f32, by: (f32, f32), sigma: f32, seed: i32) -> Image<u8> {
    let (sin, cos) = degrees.to_radians().sin_cos();
    Image::from_fn(96, 96, |x, y| {
        let u = (x as f32 - 48.0 - by.0) * cos + (y as f32 - 48.0 - by.1) * sin;
        let v = match kind {
            "edge" => (u / 1.2).tanh(),
            "bar" => 2.0 * (-(u / 3.0).powi(2)).exp() - 1.0,
            _ => (std::f32::consts::TAU * u / 11.0).sin(),
        };
        (128.0 + 40.0 * v + sigma * normal(x, y, seed)).round() as u8
    })
}

const MIDDLE: Rect2f = Rect2f {
    x: 32.0,
    y: 32.0,
    width: 32.0,
    height: 32.0,
};

/// The scores are above 0.9, and nothing along the edge fixes the position.
#[test]
fn a_straight_edge_does_not_fix_a_position() {
    let moved = (0.6f32, -0.8f32);
    for kind in ["edge", "bar", "stripes"] {
        for degrees in [0.0f32, 21.0, 45.0, 77.0, 90.0, 133.0] {
            for sigma in [0.5f32, 1.0, 3.0] {
                let prev = one_way(kind, degrees, (0.0, 0.0), sigma, 1);
                let curr = one_way(kind, degrees, moved, sigma, 2);
                let case = format!("{kind} at {degrees} deg, noise {sigma}");
                let (sin, cos) = degrees.to_radians().sin_cos();
                let across = nalgebra::Vector2::new(f64::from(cos), f64::from(sin));
                let along = nalgebra::Vector2::new(-across.y, across.x);
                let stated = |c: nalgebra::Matrix2<f64>| {
                    let sigma = |v: nalgebra::Vector2<f64>| (v.transpose() * c * v)[0].sqrt();
                    let loose = c.symmetric_eigen();
                    let loose = loose
                        .eigenvectors
                        .column(loose.eigenvalues.imax())
                        .into_owned();
                    assert!(loose.dot(&along).abs() > 0.99, "{case}: {loose} is loose");
                    assert!(sigma(along) > 0.15, "{case}: {c}");
                };

                let cfg = DisplacementConfig {
                    window: MIDDLE,
                    ..DisplacementConfig::default()
                };
                let d = displacement(&prev, &curr, &cfg).expect("a valid config");
                assert!(d.score.expect("found") > 0.9, "{case}: {d:?}");
                // Along the edge the best place can lie on the search radius.
                if d.status != DisplacementStatus::SearchBoundary {
                    assert_eq!(d.status, DisplacementStatus::NotFixed, "{case}");
                    stated(d.covariance.expect("refined"));
                    let off = f64::from(by(&d).x - moved.0) * across.x
                        + f64::from(by(&d).y - moved.1) * across.y;
                    // The stripes repeat after 11 px.
                    let repeats = if kind == "stripes" {
                        (off / 11.0).round()
                    } else {
                        0.0
                    };
                    let off = off - 11.0 * repeats;
                    assert!(off.abs() < 0.07, "{case}: {off} px across");
                }

                for rotation in [false, true] {
                    let template =
                        CorrTemplate::from_image(&prev, MIDDLE, &tpl_cfg(rotation)).expect("ok");
                    let cfg = CorrConfig {
                        rotation,
                        ..Default::default()
                    };
                    let m = find(&template, &curr, &cfg)
                        .expect("a valid config")
                        .expect("a match");
                    assert!(m.score > 0.9 && !m.fixed, "{case}: {m:?}");
                    if !rotation {
                        let c = m.covariance.expect("found");
                        stated(c.fixed_view::<2, 2>(0, 0).into_owned());
                    }
                }
            }
        }
    }
}

/// On texture in two directions the stated standard deviation is the scatter over the noise.
#[test]
fn the_stated_covariance_is_the_scatter() {
    let truth = nalgebra::Vector2::new(2.3f32, -1.6);
    let look = Look {
        gain: 1.0,
        offset: 0.0,
        contrast: 60.0,
    };
    let clean = [moving(0.0, 0.0, look), moving(truth.x, truth.y, look)];
    let noisy = |k: usize, seed: i32| {
        let view = clean[k].as_view();
        Image::from_fn(160, 120, |x, y| {
            (f32::from(view.row(y)[x]) + 3.0 * normal(x, y, seed)).round() as u8
        })
    };
    let window = Rect2f {
        x: 60.0,
        y: 40.0,
        width: 32.0,
        height: 32.0,
    };
    let cfg = DisplacementConfig {
        window,
        ..DisplacementConfig::default()
    };
    let (mut scatter, mut stated) = ([0.0f64; 2], [0.0f64; 2]);
    for draw in 0..80 {
        let (prev, curr) = (noisy(0, 2 * draw), noisy(1, 2 * draw + 1));
        let d = displacement(&prev, &curr, &cfg).expect("a valid config");
        assert_eq!(d.status, DisplacementStatus::Accepted);
        let template = CorrTemplate::from_image(&prev, window, &tpl_cfg(false)).expect("textured");
        let m = find(&template, &curr, &CorrConfig::default())
            .expect("a valid config")
            .expect("a match");
        assert!(m.fixed);
        let c = [
            d.covariance,
            m.covariance
                .map(|c| c.fixed_view::<2, 2>(0, 0).into_owned()),
        ];
        let e = [
            by(&d) - truth,
            m.position - Point2f::new(75.5, 55.5) - truth,
        ];
        for k in 0..2 {
            scatter[k] += f64::from(e[k].norm_squared());
            stated[k] += c[k].expect("refined").trace();
        }
    }
    for k in 0..2 {
        let ratio = (stated[k] / scatter[k]).sqrt();
        assert!((0.75..1.3).contains(&ratio), "stated / scatter = {ratio}");
    }
}

/// A round spot fixes its position and no angle.
#[test]
fn a_round_template_does_not_fix_its_angle() {
    let spot = |cx: f32, seed: i32| {
        Image::from_fn(120, 96, |x, y| {
            let r = (x as f32 - cx).hypot(y as f32 - 48.0);
            (120.0 + 50.0 * ((14.0 - r) / 1.5).tanh() + normal(x, y, seed)).round() as u8
        })
    };
    let (taught, scene) = (spot(48.0, 1), spot(56.4, 2));
    for rotation in [false, true] {
        let template =
            CorrTemplate::from_image(&taught, MIDDLE, &tpl_cfg(rotation)).expect("textured");
        let cfg = CorrConfig {
            rotation,
            ..Default::default()
        };
        let m = find(&template, &scene, &cfg)
            .expect("a valid config")
            .expect("a match");
        assert_eq!(m.fixed, !rotation, "{m:?}");
        let c = m.covariance.expect("found");
        assert_eq!(c[(2, 2)] > 0.0, rotation);
        assert!(rotation || c[(0, 0)].max(c[(1, 1)]).sqrt() < 0.05, "{c}");
    }
}

/// `displacement` measures the same in `u8`, `u16` and `f32`, whatever the range.
#[test]
fn displacement_agrees_across_pixel_types() {
    fn shift<P: CorrPixel>(base: f32, span: f32, store: fn(f32) -> P) -> Displacement {
        let frame = |dx: f32, dy: f32| {
            Image::from_fn(96, 96, |x, y| {
                let (u, v) = (x as f32 - dx, y as f32 - dy);
                let texture = 0.7 * value_noise(u, v, 9.0) + 0.3 * value_noise(u, v, 4.0) - 0.5;
                store(base + span * texture)
            })
        };
        let cfg = DisplacementConfig {
            window: MIDDLE,
            ..DisplacementConfig::default()
        };
        displacement(frame(0.0, 0.0), frame(2.3, -1.6), &cfg).expect("a valid config")
    }
    let off = |d: &Displacement| (by(d) - nalgebra::Vector2::new(2.3, -1.6)).amax();
    let whole = |v: f32| v.round() as u16;
    for d in [
        shift(120.0, 200.0, |v| v.round() as u8),
        shift(30_000.0, 50_000.0, whole),
        // 1 grey level in 8 bits.
        shift(30_000.0, 260.0, whole),
        shift(0.5, 0.8, |v| v),
        shift(-3e6, 1e6, |v| v),
        shift(0.25, 1e-5, |v| v),
    ] {
        assert_eq!(d.status, DisplacementStatus::Accepted, "{d:?}");
        assert!(off(&d) < 0.02, "{d:?}");
    }
    let eight = shift(117.0, 260.0 / 257.0, |v| v.round() as u8);
    assert_ne!(eight.status, DisplacementStatus::Accepted, "{eight:?}");
    for wrong in [f32::NAN, f32::INFINITY] {
        let mut data = vec![0.5f32; 64 * 64];
        data[30 * 64 + 30] = wrong;
        let image = Image::from_vec(64, 64, data).expect("valid image");
        let cfg = track(20.0, 20.0, 24.0, Refine::default());
        assert!(matches!(
            displacement(&image, &image, &cfg),
            Err(vm_primitives::Error::Degenerate(_))
        ));
    }
}

/// One pixel of 1e12 leaves no digits for a contrast of 1.
#[test]
fn a_swamped_displacement_is_an_error() {
    let texture = |x: usize, y: usize| value_noise(x as f32, y as f32, 5.0);
    let prev = Image::from_fn(64, 64, texture);
    let curr = Image::from_fn(64, 64, |x, y| {
        if (x, y) == (9, 9) {
            1e12
        } else {
            texture(x, y)
        }
    });
    let d = displacement(&prev, &curr, &track(20.0, 20.0, 24.0, Refine::default()));
    assert!(matches!(d, Err(Error::Degenerate(_))), "{d:?}");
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
    for (image, size) in [
        (&one((3, 3)), (24.0, 24.0)),
        (&one((39, 39)), (40.0, 40.0)),
        (&ramp, (24.0, 24.0)),
        (&steps, (24.0, 2.0)),
        (&steps, (24.0, 1.0)),
    ] {
        let window = Rect2f {
            x: 0.0,
            y: 0.0,
            width: size.0,
            height: size.1,
        };
        let template = CorrTemplate::from_image(image, window, &tpl_cfg(false)).expect("textured");
        for m in find_topk(&template, image, 5, &CorrConfig::default()).expect("a valid config") {
            let c = m.covariance.expect("found");
            assert!(c.iter().all(|v| v.is_finite()), "{size:?}: {m:?}");
            assert!(!m.fixed || c[(0, 0)].max(c[(1, 1)]) <= 0.0225, "{m:?}");
        }
        if size.1 >= 2.0 {
            let cfg = DisplacementConfig {
                window,
                ..DisplacementConfig::default()
            };
            let d = displacement(image, image, &cfg).expect("a valid config");
            assert!(
                d.covariance.is_none_or(|c| c.iter().all(|v| v.is_finite())),
                "{d:?}"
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
            (v as f32 + normal(x, y, seed)).round() as u8
        })
    };
    let template_cfg = tpl_cfg(false);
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
        let far = |x: f32, y: f32| (f64::from(x) - moved.0).hypot(f64::from(y) - moved.1) > 0.5;
        let cfg = DisplacementConfig {
            window: MIDDLE,
            ..DisplacementConfig::default()
        };
        let d = displacement(&prev, &curr, &cfg).expect("a valid config");
        let accepted = d.status == DisplacementStatus::Accepted;
        wrong[0] += usize::from(accepted && far(by(&d).x, by(&d).y));
        let template = CorrTemplate::from_image(&prev, MIDDLE, &template_cfg).expect("textured");
        let m = find(&template, &curr, &CorrConfig::default())
            .expect("a valid config")
            .expect("a match");
        wrong[1] += usize::from(m.fixed && far(m.position.x - 47.5, m.position.y - 47.5));
    }
    assert!(wrong[0] <= 1 && wrong[1] <= 1, "{wrong:?} of 60 are fixed");
}

/// A pixel that only the slope at the rim of the window reads, outside the searched region, does
/// not decide the result, and no variance is negative.
#[test]
fn a_bad_pixel_beside_the_window_changes_nothing() {
    let frame = |dx: f32, dy: f32| {
        Image::from_fn(80, 80, |x, y| {
            value_noise(x as f32 - dx, y as f32 - dy, 5.0)
        })
    };
    let (prev, curr) = (frame(0.0, 0.0), frame(1.3, -0.6));
    let cfg = DisplacementConfig {
        window: Rect2f {
            x: 30.0,
            y: 30.0,
            width: 24.0,
            height: 24.0,
        },
        search: (2, 2),
        ..DisplacementConfig::default()
    };
    let good = displacement(&prev, &curr, &cfg).expect("a valid config");
    assert_eq!(good.status, DisplacementStatus::Accepted);
    for wrong in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        1e12,
        -1e12,
        1e5,
        1e4,
        1e3,
    ] {
        for x in [25usize, 26, 27, 57, 58] {
            let mut data = curr
                .as_view()
                .as_contiguous_slice()
                .expect("owned")
                .to_vec();
            data[40 * 80 + x] = wrong;
            let image = Image::from_vec(80, 80, data).expect("valid image");
            let d = displacement(&prev, &image, &cfg).expect("a valid config");
            assert_eq!(d.status, good.status, "{wrong} at {x}");
            assert!((by(&d) - by(&good)).amax() < 1e-4, "{wrong} at {x}: {d:?}");
            let (c, g) = (
                d.covariance.expect("refined"),
                good.covariance.expect("refined"),
            );
            assert!(c.symmetric_eigenvalues().min() > 0.0, "{wrong} at {x}: {c}");
            assert!(
                (c - g).amax() < 0.5 * g.amax(),
                "{wrong} at {x}: {c} for {g}"
            );
        }
        // The interpolation of the window reads this one, also outside the searched region.
        let mut data = curr
            .as_view()
            .as_contiguous_slice()
            .expect("owned")
            .to_vec();
        data[40 * 80 + 56] = wrong;
        let image = Image::from_vec(80, 80, data).expect("valid image");
        match displacement(&prev, &image, &cfg) {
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

/// Unlike a round one, a square fixes its angle, at each quarter turn alike.
#[test]
fn a_square_is_fixed_at_a_quarter_turn() {
    let square = |turn: f32, seed: i32| {
        let (sin, cos) = turn.sin_cos();
        Image::from_fn(80, 80, |x, y| {
            let (x, y) = (x as f32 - 39.5, y as f32 - 39.5);
            let (u, v) = (cos * x + sin * y, cos * y - sin * x);
            let inside = |d: f32| 0.5 * (1.0 - ((d.abs() - 12.0) / 1.2).tanh());
            let grey = 60.0 + 120.0 * inside(u) * inside(v);
            (grey + normal((x + 39.5) as usize, (y + 39.5) as usize, seed)).round() as u8
        })
    };
    let window = Rect2f {
        x: 20.0,
        y: 20.0,
        width: 40.0,
        height: 40.0,
    };
    let template =
        CorrTemplate::from_image(square(0.0, 1), window, &tpl_cfg(true)).expect("textured");
    let cfg = CorrConfig {
        rotation: true,
        ..Default::default()
    };
    let m = find(&template, square(0.2, 2), &cfg)
        .expect("a valid config")
        .expect("a match");
    let quarter = std::f32::consts::FRAC_PI_2;
    let off = (m.angle - 0.2) / quarter;
    assert!(
        m.fixed && (off - off.round()).abs() * quarter < 0.01,
        "{m:?}"
    );
}
