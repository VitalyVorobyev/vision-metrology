use super::*;
use crate::corr::fixtures::{bandpass, speckle};
use vm_primitives::Image;

fn texture(x: f64, y: f64) -> f32 {
    (100.0
        + 25.0 * (x * 0.17 + y * 0.13).sin()
        + 20.0 * (x * 0.08 - y * 0.21).cos()
        + 15.0 * (x * 0.31 + y * 0.07).sin()
        + 10.0 * (x * 0.03 + y * 0.39).cos()) as f32
}

/// The texture moved by `shift` and turned by `angle` about the middle of the image.
fn image(w: usize, h: usize, shift: [f64; 2], gain: f32, offset: f32, angle: f64) -> Image<f32> {
    let (s, c) = angle.sin_cos();
    let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
    Image::from_fn(w, h, |x, y| {
        let (u, v) = (x as f64 - shift[0] - cx, y as f64 - shift[1] - cy);
        gain * texture(c * u + s * v + cx, -s * u + c * v + cy) + offset
    })
}

type Masks<'a> = (Option<&'a Image<u8>>, Option<&'a Image<u8>>);

fn estimate(a: &Image<f32>, b: &Image<f32>, masks: Masks, cfg: &TranslationConfig) -> Translation {
    let views = (masks.0.map(Image::as_view), masks.1.map(Image::as_view));
    TranslationEstimator::new()
        .estimate(a, b, views.0.as_ref(), views.1.as_ref(), None, cfg)
        .unwrap()
}

/// How far the shift of `f` is from the true one.
fn off(f: &Translation, shift: [f64; 2]) -> f64 {
    let p = f.shift.unwrap();
    (f64::from(p.x) - shift[0]).hypot(f64::from(p.y) - shift[1])
}

#[test]
fn subpixel_photometry_and_closure() {
    let cfg = TranslationConfig::default();
    let a = image(161, 97, [0.0, 0.0], 1.0, 0.0, 0.0);
    for shift in [[0.7, -0.3], [-3.2, 1.8], [5.4, -2.6]] {
        let b = image(161, 97, shift, 1.3, 17.0, 0.0);
        let f = estimate(&a, &b, (None, None), &cfg);
        assert_eq!(f.status, TranslationStatus::Accepted, "{f:?}");
        let p = f.shift.unwrap();
        assert!(off(&f, shift) < 0.1, "{shift:?}: {f:?}");
        assert!((f.gain.unwrap() - 1.0 / 1.3).abs() < 0.02, "{f:?}");
        assert!((f.offset.unwrap() + 17.0 / 1.3).abs() < 1.0, "{f:?}");
        let r = estimate(&b, &a, (None, None), &cfg);
        assert_eq!(r.status, TranslationStatus::Accepted, "{r:?}");
        assert!((p + r.shift.unwrap()).norm() < 0.05, "closure: {f:?} {r:?}");
        let cov = f.covariance.unwrap();
        assert!(cov[0] >= 0.0 && cov[2] >= 0.0 && cov[0] * cov[2] >= cov[1] * cov[1]);
    }
}

#[test]
fn masks_exclude_static_distractors_and_nonfinite_pixels() {
    let mut a = image(160, 96, [0.0, 0.0], 1.0, 0.0, 0.0);
    let mut b = image(160, 96, [1.3, -0.7], 1.0, 0.0, 0.0);
    let mut mask = Image::new_fill(160, 96, 1u8);
    for y in 20..75 {
        for x in 40..125 {
            let i = y * 160 + x;
            mask.data_mut()[i] = 0;
            a.data_mut()[i] = f32::NAN;
            b.data_mut()[i] = 10000.0 * ((x + y) % 2) as f32;
        }
    }
    let f = estimate(
        &a,
        &b,
        (Some(&mask), Some(&mask)),
        &TranslationConfig::default(),
    );
    assert_eq!(f.status, TranslationStatus::Accepted, "{f:?}");
    assert!(off(&f, [1.3, -0.7]) < 0.1, "{f:?}");
    let mut p = Plane::default();
    p.load(&b.as_view(), Some(&mask.as_view())).unwrap();
    assert!(
        p.sample(39.0, 25.0).is_none(),
        "even zero-weight masked gradient taps are excluded"
    );
}

#[test]
fn failures_are_explicit() {
    let a = image(160, 96, [0.0, 0.0], 1.0, 0.0, 0.0);
    let flat = Image::new_fill(160, 96, 4.0f32);
    let far = image(160, 96, [12.0, 0.0], 1.0, 0.0, 0.0);
    let periodic = Image::from_fn(160, 96, |x, y| {
        ((x % 4) as f32 * 1.57).sin() + (y % 4) as f32
    });
    let none = Image::new_fill(160, 96, 0u8);
    let cfg = TranslationConfig::default();
    for (a, b, mask, status) in [
        (&flat, &flat, None, TranslationStatus::LowTexture),
        (&a, &a, Some(&none), TranslationStatus::InsufficientSupport),
        (&a, &far, None, TranslationStatus::SearchBoundary),
        (&periodic, &periodic, None, TranslationStatus::Ambiguous),
    ] {
        assert_eq!(estimate(a, b, (mask, None), &cfg).status, status);
    }
    let small = Image::new_fill(4, 4, 1u8);
    let small = small.as_view();
    let mut e = TranslationEstimator::new();
    assert!(e.estimate(&a, &a, Some(&small), None, None, &cfg).is_err());
    let nowhere = Some(Vec2f::new(f32::NAN, 0.0));
    assert!(e.estimate(&a, &a, None, None, nowhere, &cfg).is_err());
    // The images do not overlap anywhere in the search.
    for (x, y) in [(500.0, 0.0), (-500.0, 0.0), (0.0, 500.0), (-1e6, -1e6)] {
        let far = Some(Vec2f::new(x, y));
        let f = e.estimate(&a, &a, None, None, far, &cfg).unwrap();
        assert_eq!(f.status, TranslationStatus::InsufficientSupport);
    }
}

#[test]
fn observable_rotation_is_rejected() {
    let a = image(320, 97, [0.0, 0.0], 1.0, 0.0, 0.0);
    let b = image(320, 97, [1.2, 0.5], 1.0, 0.0, 0.01);
    let cfg = TranslationConfig {
        min_margin: 0.0,
        ..Default::default()
    };
    let f = estimate(&a, &b, (None, None), &cfg);
    assert_eq!(f.status, TranslationStatus::ModelMismatch, "{f:?}");
    assert!(f.region_error.unwrap() > 0.5);
}

#[test]
fn a_spent_refinement_budget_is_a_status() {
    let a = image(161, 97, [0.0, 0.0], 1.0, 0.0, 0.0);
    let b = image(161, 97, [0.7, -0.3], 1.3, 17.0, 0.0);
    let mut cfg = TranslationConfig::default();
    cfg.tuning.iterations = std::num::NonZeroUsize::new(1).unwrap();
    let f = estimate(&a, &b, (None, None), &cfg);
    assert_eq!(f.status, TranslationStatus::RefinementFailed);
}

#[test]
fn unrepresentable_photometry_is_a_failed_result_not_infinity() {
    let a = image(161, 97, [0.0, 0.0], 1e36, 0.0, 0.0);
    let b = image(161, 97, [0.7, -0.3], 1e-35, 0.0, 0.0);
    let f = estimate(&a, &b, (None, None), &TranslationConfig::default());
    assert_eq!(f.status, TranslationStatus::RefinementFailed);
    assert_eq!((f.gain, f.residual_rms), (None, None));
}

/// A masked DoG of a speckled mask, and shifts within 0.01 px of an integer: taps enter and leave
/// validity as the shift crosses pixel boundaries. Refinement over a set of observations that it
/// derived again at each step chattered here until its budget ran out.
#[test]
fn speckled_masks_near_integer_shifts_converge() {
    let (w, h) = (320, 97);
    let cfg = TranslationConfig {
        region_check: None,
        ..Default::default()
    };
    for k in 0..16u64 {
        // Within 0.01 px of an integer, or (from k = 12) of a half-integer.
        let half = if k >= 12 { 0.5 } else { 0.0 };
        let shift = [
            (k % 5) as f64 - 2.0 + half + 0.003 * (k as f64 - 6.0) / 6.0,
            (k % 3) as f64 - 1.0 + half - 0.004 * (k as f64 - 5.0) / 6.0,
        ];
        let (ma, mb) = (speckle(w, h, 0.1, 2 * k), speckle(w, h, 0.1, 2 * k + 1));
        let a = bandpass(&image(w, h, [0.0, 0.0], 1.0, 0.0, 0.0), &ma);
        let b = bandpass(&image(w, h, shift, 1.0, 0.0, 0.0), &mb);
        let f = estimate(&a, &b, (Some(&ma), Some(&mb)), &cfg);
        assert_eq!(f.status, TranslationStatus::Accepted, "{shift:?}: {f:?}");
        assert!(off(&f, shift) < 0.1, "{shift:?}: {f:?}");
    }
}

#[test]
fn tap_window_matches_a_brute_force_block_check() {
    let (w, h) = (23, 17);
    let mask = crate::corr::fixtures::speckle(w, h, 0.08, 5);
    let mut p = Plane::default();
    p.load(
        &Image::new_fill(w, h, 1.0f32).as_view(),
        Some(&mask.as_view()),
    )
    .unwrap();
    // Whole rows, moved out of the image on each side.
    for shift in [
        [0.3, -0.3],
        [-4.6, 3.5],
        [30.0, 0.0],
        [0.0, -30.0],
        [7.5, 20.2],
    ] {
        for y in 0..h {
            let (xs, flags) = p.window_row(shift, y, 2..w - 1);
            let row: Vec<bool> = (2..w - 1)
                .map(|x| xs.contains(&x) && flags[x - xs.start])
                .collect();
            let single = |x| p.window_valid(x as f64 + shift[0], y as f64 + shift[1]);
            assert_eq!(
                row,
                (2..w - 1).map(single).collect::<Vec<_>>(),
                "{shift:?} {y}"
            );
        }
    }
    for y in -2..h as i64 + 2 {
        for x in -2..w as i64 + 2 {
            // (x + 0.3, y - 0.3) rounds to (x, y): its block is [x-1, x+1] × [y-1, y+1].
            let brute = (y - 1..=y + 1).all(|yy| {
                (x - 1..=x + 1).all(|xx| {
                    xx >= 0
                        && yy >= 0
                        && xx < w as i64
                        && yy < h as i64
                        && p.valid[yy as usize * w + xx as usize]
                })
            });
            assert_eq!(
                p.window_valid(x as f64 + 0.3, y as f64 - 0.3),
                brute,
                "{x} {y}"
            );
            if brute {
                for (dx, dy) in [(-0.49, -0.49), (0.49, 0.49), (-0.49, 0.49)] {
                    let (sx, sy) = (x as f64 + 0.3 + dx, y as f64 - 0.3 + dy);
                    assert!(p.sample(sx, sy).is_some(), "{sx} {sy}");
                }
            }
        }
    }
}

/// Most pixels are exactly flat, so the median residual of all pixels is about 0. A Huber scale
/// taken from it treats every textured pixel as an outlier, and refinement creeps until its
/// budget ends.
#[test]
fn sparse_texture_on_a_flat_background_converges() {
    let (w, h) = (320, 97);
    let sparse = |shift: [f64; 2], seed: u64| {
        let mut img = image(w, h, shift, 1.0, 0.0, 0.0);
        for (i, v) in img.data_mut().iter_mut().enumerate() {
            // Noise on the texture only: the background stays exactly flat.
            let mut z = (i as u64 ^ (seed << 32)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            z ^= z >> 29;
            z = z.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let noise = (z >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
            let s = (*v - 140.0).max(0.0);
            *v = s + f32::from(s > 0.0) * noise;
        }
        img
    };
    let a = sparse([0.0, 0.0], 0);
    let flat = a.data().iter().filter(|v| **v == 0.0).count();
    assert!(flat * 10 > 6 * w * h, "most of the fixture is flat");
    let cfg = TranslationConfig {
        region_check: None,
        ..Default::default()
    };
    for shift in [[0.89, -0.63], [1.49, -0.78], [-0.37, 1.21]] {
        let f = estimate(&a, &sparse(shift, 1), (None, None), &cfg);
        assert_eq!(f.status, TranslationStatus::Accepted, "{shift:?}: {f:?}");
        assert!(off(&f, shift) < 0.08, "{shift:?}: {f:?}");
    }
}

/// A shift beyond the search radius is found from a prediction, in images of different sizes.
#[test]
fn the_search_starts_at_the_prediction() {
    let a = image(121, 75, [0.0, 0.0], 1.0, 0.0, 0.0);
    let b = Image::from_fn(151, 81, |x, y| texture(x as f64 - 20.7, y as f64 + 3.4));
    let predicted = Some(Vec2f::new(20.0, -3.0));
    let cfg = TranslationConfig::default();
    let f = TranslationEstimator::new().estimate(&a, &b, None, None, predicted, &cfg);
    let f = f.unwrap();
    assert_eq!(f.status, TranslationStatus::Accepted, "{f:?}");
    assert!(off(&f, [20.7, -3.4]) < 0.1, "{f:?}");
}

/// The covariance follows the noise, not the unit of the pixels.
#[test]
fn the_covariance_follows_the_noise() {
    let cfg = TranslationConfig::default();
    let a = image(161, 97, [0.0, 0.0], 1.0, 0.0, 0.0);
    let variance = |noise: f64, unit: f32| {
        let mut b = image(161, 97, [0.7, -0.3], 1.0, 0.0, 0.0);
        for (i, v) in b.data_mut().iter_mut().enumerate() {
            *v += (noise * ((i as f64 * 1.731).sin() + (i as f64 * 0.719).cos())) as f32;
        }
        let [a, b] = [&a, &b].map(|m| Image::from_fn(161, 97, |x, y| m.data()[y * 161 + x] * unit));
        f64::from(estimate(&a, &b, (None, None), &cfg).covariance.unwrap()[0])
    };
    let (one, two) = (variance(1.0, 1.0), variance(2.0, 1.0));
    assert!((3.0..5.0).contains(&(two / one)), "{one} {two}");
    assert!((variance(2.0, 1.0 / 255.0) / two - 1.0).abs() < 1e-3);
}

/// One region has nothing to be compared with.
#[test]
fn a_single_region_has_no_error() {
    let a = image(160, 96, [0.0, 0.0], 1.0, 0.0, 0.0);
    let mask = Image::from_fn(160, 96, |x, y| {
        u8::from((4..70).contains(&x) && (4..40).contains(&y))
    });
    let f = estimate(
        &a,
        &a,
        (Some(&mask), Some(&mask)),
        &TranslationConfig::default(),
    );
    assert_eq!(f.status, TranslationStatus::Accepted, "{f:?}");
    assert_eq!((f.regions, f.region_error), (1, None));
}

/// The search and the robust scale, against a loop over the pixels.
#[test]
fn row_kernels_match_a_loop_over_the_pixels() {
    // Wider than a block, of different sizes, with whole rows and masked ones.
    let load = |w: usize, h: usize, moved: f64, seed: u64| {
        let speckle = speckle(w, h, 0.04, seed);
        let mask = Image::from_fn(w, h, |x, y| {
            if y % 3 == 0 {
                1
            } else {
                speckle.data()[y * w + x]
            }
        });
        let img = image(w, h, [moved, -moved], 1.0, 0.0, 0.0);
        let mut p = Plane::default();
        p.load(&img.as_view(), Some(&mask.as_view())).unwrap();
        p
    };
    let (a, b) = (load(150, 31, 0.0, 3), load(141, 38, 2.4, 9));
    for shift in [[0, 0], [2, -2], [-7, 5], [9, 11], [-70, -20]] {
        let mut pairs = Vec::new();
        for (y, x) in (0..a.h).flat_map(|y| (0..a.w).map(move |x| (y, x))) {
            let (u, v) = (x as i32 + shift[0], y as i32 + shift[1]);
            if (0..b.w as i32).contains(&u) && (0..b.h as i32).contains(&v) {
                let (i, j) = (y * a.w + x, v as usize * b.w + u as usize);
                if a.valid[i] && b.valid[j] {
                    pairs.push([a.data[i], b.data[j]].map(f64::from));
                }
            }
        }
        let n = pairs.len() as f64;
        let mean = [0, 1].map(|k| pairs.iter().map(|p| p[k]).sum::<f64>() / n);
        let moment = |j: usize, k: usize| -> f64 {
            pairs
                .iter()
                .map(|p| (p[j] - mean[j]) * (p[k] - mean[k]))
                .sum()
        };
        let score = moment(0, 1) / (moment(0, 0) * moment(1, 1)).sqrt();
        let [x, y] = shift;
        let found = search::search(&a, &b, [x, x, y, y], 1, &mut Default::default());
        let found = found.ok().unwrap();
        assert_eq!(found.support, pairs.len(), "{shift:?}");
        assert!(
            (found.score - score).abs() < 1e-9,
            "{shift:?}: {} {score}",
            found.score
        );
    }

    let (p, region) = ([2.4, -2.4], [3, 147, 2, 29]);
    let mut scratch = refine::Workspace::default();
    let n = refine::freeze(&a, &b, p, region, &mut scratch.observations);
    let mut residuals = Vec::new();
    for (y, x) in (2..29).flat_map(|y| (3..147).map(move |x| (y, x))) {
        let at = [x as f64 + p[0], y as f64 + p[1]];
        if a.valid[y * a.w + x] && b.window_valid(at[0], at[1]) {
            let (v, ..) = b.sample(at[0], at[1]).unwrap();
            residuals.push((0.9 * v + 0.1 - f64::from(a.data[y * a.w + x])).abs());
        }
    }
    assert_eq!(n, residuals.len());
    residuals.sort_by(f64::total_cmp);
    let scale = refine::robust_scale(&a, &b, p, [0.9, 0.1], region, &mut scratch);
    let plain = 1.4826 * residuals[n / 2];
    assert!((scale - plain).abs() < 1e-5 * plain, "{scale} {plain}");
}
