use super::*;
use vm_primitives::{BorderMode, sample_bilinear};

/// A hash as noise, about −0.5 to 0.5.
fn noise(i: usize) -> f64 {
    let x = (i as u64 ^ (i as u64) << 21).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((x ^ (x >> 29)).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 40) as f64 / f64::from(1 << 24) - 0.5
}

/// A textured part with a bar and a disc, moved by `(dx, dy)`, one noise pattern per `seed`.
fn part(seed: usize, w: usize, h: usize, (dx, dy): (f64, f64)) -> Image<f32> {
    Image::from_fn(w, h, |x, y| {
        let (px, py) = (x as f64 - dx, y as f64 - dy);
        let step = |d: f64| 1.0 / (1.0 + (-d / 0.4).exp());
        let bar = step(px - 10.0) * step(20.0 - px);
        let disc = step(6.0 - ((px - 32.0).powi(2) + (py - 14.0).powi(2)).sqrt());
        let texture = 6.0 * (px * 0.31 + py * 0.17).sin();
        (100.0 + 60.0 * bar - 50.0 * disc + texture + 6.0 * noise((seed << 20) | (y * w + x)))
            as f32
    })
}

fn learn(n: usize, w: usize, h: usize, at: impl Fn(usize) -> (f64, f64)) -> ReferenceModel {
    let mut model = ReferenceModel::new(w, h).unwrap();
    for k in 0..n {
        model.add(part(k, w, h, at(k)), None).unwrap();
    }
    model
}

fn both(absolute: f32, relative: f32) -> InspectConfig {
    let limit = Some(Limit { absolute, relative });
    InspectConfig {
        bright: limit,
        dark: limit,
        ..Default::default()
    }
}

fn marked(i: &Image<u8>) -> usize {
    i.data().iter().filter(|&&v| v != 0).count()
}

const W: usize = 48;
const H: usize = 28;
const STILL: fn(usize) -> (f64, f64) = |_| (0.0, 0.0);

#[test]
fn the_marks_are_those_of_the_two_rules() {
    let model = learn(12, W, H, STILL);
    let (mean, spread) = (model.mean(), model.spread());
    let mut img = part(77, W, H, (0.0, 0.0));
    for (i, d) in [(200, 9.0), (500, -9.0), (700, 30.0), (900, -30.0)] {
        img.data_mut()[i] = mean.data()[i] + d;
    }
    for (abs, rel) in [(0.0, 2.0), (8.0, 0.0), (8.0, 4.0), (0.0, 0.0), (1e9, 1.0)] {
        let cfg = InspectConfig {
            dark: Some(Limit {
                absolute: 2.0 * abs,
                relative: rel,
            }),
            ..both(abs, rel)
        };
        let out = (SurfaceInspector::new(&model, &cfg).unwrap())
            .inspect(&img, None)
            .unwrap();
        assert_eq!(out.judged, W * H);
        for i in 0..W * H {
            let d = f64::from(img.data()[i]) - f64::from(mean.data()[i]);
            let limit = |a: f32| f64::from(a).max(f64::from(rel) * f64::from(spread.data()[i]));
            assert!((f64::from(out.deviation.data()[i]) - d).abs() < 2e-5);
            if (d - limit(abs)).abs() > 1e-4 {
                assert_eq!(
                    out.bright.data()[i] == 255,
                    d > limit(abs),
                    "{i}: {abs}, {rel}"
                );
            }
            if (d + limit(2.0 * abs)).abs() > 1e-4 {
                assert_eq!(out.dark.data()[i] == 255, d < -limit(2.0 * abs), "{i}");
            }
        }
        assert_eq!(marked(&out.mask()), marked(&out.bright) + marked(&out.dark));
    }
}

#[test]
fn one_side_alone_leaves_the_other_unmarked() {
    let model = learn(8, W, H, STILL);
    let mut img = part(50, W, H, (0.0, 0.0));
    img.data_mut()[300] += 90.0;
    img.data_mut()[301] -= 90.0;
    for (cfg, want) in [
        (
            InspectConfig {
                dark: None,
                ..both(40.0, 0.0)
            },
            (1, 0),
        ),
        (
            InspectConfig {
                bright: None,
                ..both(40.0, 0.0)
            },
            (0, 1),
        ),
        (both(40.0, 0.0), (1, 1)),
    ] {
        let out = SurfaceInspector::new(&model, &cfg)
            .unwrap()
            .inspect(&img, None)
            .unwrap();
        assert_eq!((marked(&out.bright), marked(&out.dark)), want);
    }
}

#[test]
fn an_identical_image_and_a_flat_pixel_raise_nothing() {
    let mut model = ReferenceModel::new(5, 5).unwrap();
    let img = Image::new_fill(5, 5, 0.1f32);
    for _ in 0..7 {
        model.add(&img, None).unwrap();
    }
    let mut inspector = SurfaceInspector::new(&model, &both(0.0, 0.0)).unwrap();
    let out = inspector.inspect(&img, None).unwrap();
    assert_eq!(marked(&out.mask()), 0);
    assert!(out.deviation.data().iter().all(|&d| d == 0.0));
}

#[test]
fn a_shift_within_the_tolerance_raises_nothing() {
    // Learned without a shift, inspected with one: the edges stand out without a tolerance.
    let model = learn(20, W, H, STILL);
    let inspect = |tolerance: f32, img: &Image<f32>| {
        let cfg = InspectConfig {
            shift_tolerance: tolerance,
            ..both(12.0, 6.0)
        };
        SurfaceInspector::new(&model, &cfg)
            .unwrap()
            .inspect(img, None)
            .unwrap()
    };
    for shift in [(0.8, 0.0), (-0.6, 0.9), (1.0, -1.0)] {
        let img = part(60, W, H, shift);
        assert!(marked(&inspect(0.0, &img).mask()) > 10, "{shift:?}");
        assert_eq!(marked(&inspect(1.0, &img).mask()), 0, "{shift:?}");
        // A defect still shows, by what it adds to the range.
        let mut bad = img.clone();
        for i in [14 * W + 4, 14 * W + 15, 20 * W + 40] {
            bad.data_mut()[i] -= 45.0;
        }
        assert_eq!(marked(&inspect(1.0, &bad).dark), 3, "{shift:?}");
    }
}

#[test]
fn the_range_is_that_of_the_interpolated_reference() {
    let model = learn(3, 17, 13, |k| (0.3 * k as f64, 0.0));
    let mean = model.mean();
    for t in [0.25f32, 0.5, 1.0, 1.75, 4.0] {
        let cfg = InspectConfig {
            shift_tolerance: t,
            ..both(0.0, 0.0)
        };
        let inspector = SurfaceInspector::new(&model, &cfg).unwrap();
        for (x, y) in [(8, 6), (0, 0), (16, 3), (10, 12), (3, 11)] {
            let [lo, hi] = inspector.range[y * 17 + x];
            let (mut a, mut b) = (f32::MAX, f32::MIN);
            for j in -40..=40 {
                for i in -40..=40 {
                    let (dx, dy) = (t * i as f32 / 40.0, t * j as f32 / 40.0);
                    let v = sample_bilinear(
                        &mean.as_view(),
                        x as f32 + dx,
                        y as f32 + dy,
                        BorderMode::Clamp,
                    );
                    (a, b) = (a.min(v), b.max(v));
                }
            }
            // The samples may miss an extreme at a whole pixel by a little, never pass it.
            assert!(
                lo <= a + 1e-3 && hi >= b - 1e-3,
                "({x}, {y}), {t}: {lo} {hi}, {a} {b}"
            );
            assert!(
                a - lo < 2.5 && hi - b < 2.5,
                "({x}, {y}), {t}: {lo} {hi}, {a} {b}"
            );
        }
    }
}

#[test]
fn light_is_fitted_past_a_large_defect() {
    let model = learn(15, W, H, STILL);
    let cfg = InspectConfig {
        fit_light: true,
        ..both(12.0, 6.0)
    };
    let mut inspector = SurfaceInspector::new(&model, &cfg).unwrap();
    for (gain, offset) in [(1.0, 0.0), (1.3, -20.0), (0.6, 45.0), (3.0, 1e4)] {
        let clean = part(90, W, H, (0.0, 0.0));
        let mut bad = clean.clone();
        // A stain over a fifth of the part.
        for i in (0..W * H).filter(|i| i % W >= 38) {
            bad.data_mut()[i] += 40.0;
        }
        let lit =
            |img: &Image<f32>| Image::from_fn(W, H, |x, y| gain * img.data()[y * W + x] + offset);
        let out = inspector.inspect(lit(&clean), None).unwrap();
        assert_eq!(marked(&out.mask()), 0, "{gain}, {offset}");
        let out = inspector.inspect(lit(&bad), None).unwrap();
        let light = out.light.unwrap();
        assert!((light.gain / gain - 1.0).abs() < 0.02, "{light:?}");
        assert!((light.offset - offset).abs() < 2.0 * gain, "{light:?}");
        assert!(
            light.used < W * H * 82 / 100 && light.used > W * H * 70 / 100,
            "{light:?}"
        );
        assert!((light.rms / gain - 1.75).abs() < 0.3, "{light:?}");
        assert_eq!(marked(&out.bright), 10 * H, "{gain}, {offset}");
        assert_eq!(marked(&out.dark), 0);
    }
    // Without the fit, the same change of light marks nearly everything.
    let mut plain = SurfaceInspector::new(&model, &both(12.0, 6.0)).unwrap();
    let img = Image::from_fn(W, H, |x, y| {
        1.3 * part(90, W, H, (0.0, 0.0)).data()[y * W + x]
    });
    assert!(marked(&plain.inspect(&img, None).unwrap().bright) > W * H / 2);
}

#[test]
fn a_flat_reference_gives_an_offset_and_keeps_the_gain_at_one() {
    let mut model = ReferenceModel::new(W, H).unwrap();
    let flat = |k: usize, level: f64| {
        Image::from_fn(W, H, |x, y| {
            (level + 4.0 * noise((k << 20) | (y * W + x))) as f32
        })
    };
    for k in 0..10 {
        model.add(flat(k, 80.0), None).unwrap();
    }
    let cfg = InspectConfig {
        fit_light: true,
        ..both(8.0, 5.0)
    };
    let mut inspector = SurfaceInspector::new(&model, &cfg).unwrap();
    let out = inspector.inspect(flat(40, 130.0), None).unwrap();
    let light = out.light.unwrap();
    assert_eq!(light.gain, 1.0);
    assert!((light.offset - 50.0).abs() < 0.1);
    assert_eq!(marked(&out.mask()), 0);
    // An inverted image is not a matter of light.
    let model = learn(6, W, H, STILL);
    let mut inspector = SurfaceInspector::new(&model, &cfg).unwrap();
    let inverted = Image::from_fn(W, H, |x, y| 255.0 - model.mean().data()[y * W + x]);
    assert!(matches!(
        inspector.inspect(&inverted, None),
        Err(Error::Degenerate(_))
    ));
}

#[test]
fn masks_and_unseen_pixels_are_not_judged() {
    let mut model = ReferenceModel::new(W, H).unwrap();
    // The left third was seen in two images only.
    let right = Image::from_fn(W, H, |x, _| u8::from(x >= 16));
    for k in 0..6 {
        let mask = (k >= 2).then(|| right.as_view());
        model.add(part(k, W, H, (0.0, 0.0)), mask).unwrap();
    }
    let mut inspector = SurfaceInspector::new(&model, &both(5.0, 0.0)).unwrap();
    assert_eq!(marked(inspector.region()), 32 * H);
    let top = Image::from_fn(W, H, |_, y| u8::from(y < 7));
    let mut img = Image::new_fill(W, H, 1000.0f32);
    let out = inspector.inspect(&img, Some(top.as_view())).unwrap();
    assert_eq!((out.judged, marked(&out.bright)), (32 * 7, 32 * 7));
    for i in 0..W * H {
        let on = i % W >= 16 && i / W < 7;
        assert_eq!(
            (out.bright.data()[i] == 255, out.deviation.data()[i] != 0.0),
            (on, on)
        );
    }
    // A NaN under the mask is an error, one outside it is nothing.
    img.data_mut()[20 * W + 40] = f32::NAN;
    assert_eq!(inspector.inspect(&img, Some(top.as_view())).unwrap(), out);
    assert!(matches!(
        inspector.inspect(&img, None),
        Err(Error::Degenerate(_))
    ));
}

#[test]
fn bad_settings_and_sizes_are_errors() {
    let model = learn(4, W, H, STILL);
    let base = both(1.0, 1.0);
    for bad in [
        both(-1.0, 1.0),
        both(1.0, f32::NAN),
        both(f32::INFINITY, 1.0),
        InspectConfig {
            shift_tolerance: -0.1,
            ..base.clone()
        },
        InspectConfig {
            shift_tolerance: 4.5,
            ..base.clone()
        },
        InspectConfig {
            shift_tolerance: f32::NAN,
            ..base.clone()
        },
        InspectConfig {
            min_images: 1,
            ..base.clone()
        },
    ] {
        let out = SurfaceInspector::new(&model, &bad);
        assert!(matches!(out, Err(Error::InvalidConfig(_))), "{bad:?}");
    }
    let need = InspectConfig {
        min_images: 5,
        ..base.clone()
    };
    assert_eq!(
        SurfaceInspector::new(&model, &need).unwrap_err(),
        Error::InsufficientData { need: 5, got: 4 }
    );
    let mut inspector = SurfaceInspector::new(&model, &base).unwrap();
    let turned = Image::new_fill(H, W, 1u8);
    assert!(matches!(
        inspector.inspect(&turned, None),
        Err(Error::SizeMismatch { .. })
    ));
    let img = Image::new_fill(W, H, 1u8);
    assert!(inspector.inspect(&img, Some(turned.as_view())).is_err());
    // A light needs pixels to be fitted to.
    let few = Image::from_fn(W, H, |x, y| u8::from(y == 0 && x < 7));
    let cfg = InspectConfig {
        fit_light: true,
        ..base
    };
    let mut inspector = SurfaceInspector::new(&model, &cfg).unwrap();
    assert_eq!(
        inspector.inspect(&img, Some(few.as_view())).unwrap_err(),
        Error::InsufficientData { need: 8, got: 7 }
    );
}

/// A dark part whose brighter area takes `bright` of it, stained on `stain` of that area.
fn stained(seed: usize, bright: f64, stain: f64, by: f64) -> Image<f32> {
    let edge = (H as f64 * bright).round() as usize;
    Image::from_fn(W, H, |x, y| {
        let level = if y < edge { 180.0 } else { 60.0 };
        let hit = y < edge && (x as f64) < stain * W as f64;
        let n = 6.0 * noise((seed << 20) | (y * W + x));
        (level + n + if hit { by } else { 0.0 }) as f32
    })
}

#[test]
fn a_stain_is_not_taken_for_light() {
    let mut refused = 0;
    for bright in [0.1, 0.2, 0.35, 0.5, 0.7] {
        let mut model = ReferenceModel::new(W, H).unwrap();
        for k in 0..12 {
            model.add(stained(k, bright, 0.0, 0.0), None).unwrap();
        }
        let cfg = InspectConfig {
            fit_light: true,
            ..both(12.0, 6.0)
        };
        let mut inspector = SurfaceInspector::new(&model, &cfg).unwrap();
        for stain in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7] {
            for by in [-100.0, -65.0, -30.0, 40.0] {
                for gain in [0.8f32, 1.0, 1.25] {
                    let img = stained(40, bright, stain, by);
                    let img = Image::from_fn(W, H, |x, y| gain * img.data()[y * W + x] + 5.0);
                    let what = format!("bright {bright}, stained {stain} by {by}, gain {gain}");
                    match inspector.inspect(&img, None) {
                        Ok(out) => {
                            let light = out.light.unwrap();
                            assert!((light.gain / gain - 1.0).abs() < 0.03, "{what}: {light:?}");
                        }
                        Err(Error::Degenerate(_)) if stain > 0.2 => refused += 1,
                        Err(e) => panic!("{what}: {e}"),
                    }
                }
            }
        }
    }
    assert!(refused > 100, "{refused}");
}

#[test]
fn an_unseen_neighbour_does_not_widen_the_tolerance() {
    let mut model = ReferenceModel::new(W, H).unwrap();
    let right = Image::from_fn(W, H, |x, _| u8::from(x >= 24));
    for k in 0..6 {
        (model.add(part(k, W, H, (0.0, 0.0)), Some(right.as_view()))).unwrap();
    }
    let cfg = InspectConfig {
        shift_tolerance: 1.0,
        ..both(20.0, 0.0)
    };
    let mut inspector = SurfaceInspector::new(&model, &cfg).unwrap();
    let mut img = part(50, W, H, (0.0, 0.0));
    // Unseen pixels have a mean of 0, which would hide a dark spot beside them.
    img.data_mut()[24 * W + 24] = 40.0;
    let out = inspector.inspect(&img, None).unwrap();
    assert_eq!((marked(&out.dark), marked(&out.bright)), (1, 0));
}

#[test]
fn rounding_alone_does_not_mark_an_integer_image() {
    // Nearly black: most pixels are 0 in every good image, a few are 1 now and then.
    let dark = |seed: usize| {
        Image::from_fn(W, H, |x, y| {
            u8::from(noise((seed << 20) | (y * W + x)) > 0.47)
        })
    };
    let mut model = ReferenceModel::new(W, H).unwrap();
    for k in 0..10 {
        model.add(dark(k), None).unwrap();
    }
    let mut inspector = SurfaceInspector::new(&model, &InspectConfig::default()).unwrap();
    let mut img = dark(50);
    assert_eq!(marked(&inspector.inspect(&img, None).unwrap().mask()), 0);
    img.data_mut()[700] = 9;
    assert_eq!(marked(&inspector.inspect(&img, None).unwrap().bright), 1);
}
