//! Linear filters, the median and grey morphology.

use vm_primitives::filter::*;
use vm_primitives::{BorderMode, Error, FilterWorkspace, Image};

use crate::relations::*;
use crate::scenes::TEXTURE;

const SIZE: Claim = No("its window is a number of pixels, whatever the scene's size");

/// A filter that returns intensities, and one that returns differences of them.
fn level<T: Copy + Into<f64>>(out: Result<Image<T>, Error>) -> Reading {
    out.map_or_else(Reading::refused, |i| Reading::field(&i, Unit::Level))
}
fn contrast(out: Result<Image<u8>, Error>) -> Reading {
    out.map_or_else(Reading::refused, |i| Reading::field(&i, Unit::Contrast))
}
fn spread(out: Result<Image<f32>, Error>) -> Reading {
    out.map_or_else(Reading::refused, |i| Reading::field(&i, Unit::Contrast))
}

/// The constant border takes the light of the image: `with_border` must not invent an edge.
fn plane(f: &Frame) -> BorderMode<u8> {
    BorderMode::Constant((50.0 * f.gain + f.offset) as u8)
}

/// Twice a mean that was rounded half up is not the rounded mean of twice the values.
const ROUNDED: Claim = No("the 8-bit result is rounded, before the gain or after it");

/// Every filter reads `reach` pixels around a pixel: the radius, twice that for an opening,
/// `ceil(3σ)` for the Gaussian, and the sum of three box radii for its cascade.
///
/// `gaussian` sums at most 2·6 + 1 products a pass, each rounded once: under 13 steps of the
/// result a pass, two passes. The cascade keeps running sums in integers.
/// `local_stats` rounds its mean to `f32` once.
#[rustfmt::skip]
pub const TABLE: &[OnImage] = &[
    //       operator                           scene      reach  run                                                         shift     scale turn      gain     offset    depth     stride tiny   poison
    OnImage("filter::box_mean",                 &TEXTURE,  2, |i, _| level(box_mean(i.u8(), 2)),                              [Exact,    SIZE, Exact,    ROUNDED, Exact,    U8_ONLY,  Exact, Exact, U8_ONLY]),
    OnImage("filter::box_mean_with_border",     &TEXTURE,  2, |i, f| level(box_mean_with_border(i.u8(), 2, plane(f))),        [Exact,    SIZE, Exact,    ROUNDED, Exact,    U8_ONLY,  Exact, Exact, U8_ONLY]),
    OnImage("filter::binomial",                 &TEXTURE,  2, |i, _| level(binomial(i.u8(), 4)),                              [Exact,    SIZE, Exact,    ROUNDED, Exact,    U8_ONLY,  Exact, Exact, U8_ONLY]),
    OnImage("filter::binomial_with_border",     &TEXTURE,  2, |i, f| level(binomial_with_border(i.u8(), 4, plane(f))),        [Exact,    SIZE, Exact,    ROUNDED, Exact,    U8_ONLY,  Exact, Exact, U8_ONLY]),
    OnImage("filter::gaussian",                 &TEXTURE,  6, |i, _| on_any_depth!(i, |v| level(gaussian(v, 2.0))),           [Exact,    SIZE, Ulps(26), Exact,   Ulps(26), Exact,    Exact, Exact, Exact]),
    OnImage("filter::gaussian_with_border",     &TEXTURE,  6, |i, _| on_any_depth!(i, |v| level(gaussian_with_border(v, 2.0, BorderMode::Reflect101))), [Exact, SIZE, Ulps(26), Exact, Ulps(26), Exact, Exact, Exact, Exact]),
    OnImage("filter::gaussian (cascade)",       &TEXTURE, 27, |i, _| on_any_depth!(i, |v| level(gaussian(v, 9.0))),           [Ulps(26), SIZE, Ulps(26), Exact,   Ulps(26), Exact,    Exact, Exact, SPREAD]),
    OnImage("filter::median",                   &TEXTURE,  2, |i, _| level(median(i.u8(), 2)),                                [Exact,    SIZE, Exact,    Exact,   Exact,    U8_ONLY,  Exact, Exact, U8_ONLY]),
    OnImage("filter::median_with_border",       &TEXTURE,  9, |i, f| level(median_with_border(i.u8(), 9, plane(f))),          [Exact,    SIZE, Exact,    Exact,   Exact,    U8_ONLY,  Exact, Exact, U8_ONLY]),
    OnImage("filter::erode_gray",               &TEXTURE,  3, |i, _| level(erode_gray(i.u8(), 3)),                            [Exact,    SIZE, Exact,    Exact,   Exact,    U8_ONLY,  Exact, Exact, U8_ONLY]),
    OnImage("filter::erode_gray_with_border",   &TEXTURE,  3, |i, f| level(erode_gray_with_border(i.u8(), 3, plane(f))),      [Exact,    SIZE, Exact,    Exact,   Exact,    U8_ONLY,  Exact, Exact, U8_ONLY]),
    OnImage("filter::dilate_gray",              &TEXTURE,  3, |i, _| level(dilate_gray(i.u8(), 3)),                           [Exact,    SIZE, Exact,    Exact,   Exact,    U8_ONLY,  Exact, Exact, U8_ONLY]),
    OnImage("filter::dilate_gray_with_border",  &TEXTURE,  3, |i, f| level(dilate_gray_with_border(i.u8(), 3, plane(f))),     [Exact,    SIZE, Exact,    Exact,   Exact,    U8_ONLY,  Exact, Exact, U8_ONLY]),
    OnImage("filter::open_gray",                &TEXTURE,  6, |i, _| level(open_gray(i.u8(), 3)),                             [Exact,    SIZE, Exact,    Exact,   Exact,    U8_ONLY,  Exact, Exact, U8_ONLY]),
    OnImage("filter::open_gray_with_border",    &TEXTURE,  6, |i, f| level(open_gray_with_border(i.u8(), 3, plane(f))),       [Exact,    SIZE, Exact,    Exact,   Exact,    U8_ONLY,  Exact, Exact, U8_ONLY]),
    OnImage("filter::close_gray",               &TEXTURE,  6, |i, _| level(close_gray(i.u8(), 3)),                            [Exact,    SIZE, Exact,    Exact,   Exact,    U8_ONLY,  Exact, Exact, U8_ONLY]),
    OnImage("filter::close_gray_with_border",   &TEXTURE,  6, |i, f| level(close_gray_with_border(i.u8(), 3, plane(f))),      [Exact,    SIZE, Exact,    Exact,   Exact,    U8_ONLY,  Exact, Exact, U8_ONLY]),
    OnImage("filter::morph_gradient",           &TEXTURE,  3, |i, _| contrast(morph_gradient(i.u8(), 3)),                     [Exact,    SIZE, Exact,    Exact,   Exact,    U8_ONLY,  Exact, Exact, U8_ONLY]),
    OnImage("filter::morph_gradient_with_border", &TEXTURE, 3, |i, f| contrast(morph_gradient_with_border(i.u8(), 3, plane(f))), [Exact, SIZE, Exact,    Exact,   Exact,    U8_ONLY,  Exact, Exact, U8_ONLY]),
    OnImage("filter::top_hat",                  &TEXTURE,  6, |i, _| contrast(top_hat(i.u8(), 3)),                            [Exact,    SIZE, Exact,    Exact,   Exact,    U8_ONLY,  Exact, Exact, U8_ONLY]),
    OnImage("filter::top_hat_with_border",      &TEXTURE,  6, |i, f| contrast(top_hat_with_border(i.u8(), 3, plane(f))),      [Exact,    SIZE, Exact,    Exact,   Exact,    U8_ONLY,  Exact, Exact, U8_ONLY]),
    OnImage("filter::black_hat",                &TEXTURE,  6, |i, _| contrast(black_hat(i.u8(), 3)),                          [Exact,    SIZE, Exact,    Exact,   Exact,    U8_ONLY,  Exact, Exact, U8_ONLY]),
    OnImage("filter::black_hat_with_border",    &TEXTURE,  6, |i, f| contrast(black_hat_with_border(i.u8(), 3, plane(f))),    [Exact,    SIZE, Exact,    Exact,   Exact,    U8_ONLY,  Exact, Exact, U8_ONLY]),
    OnImage("filter::local_stats (mean)",       &TEXTURE,  3, |i, _| on_any_depth!(i, |v| level(local_stats(v, 3, None).map(|s| s.mean))), [Exact, SIZE, Exact, Exact, Ulps(1), Exact, Exact, Exact, Exact]),
    OnImage("filter::local_stats (std)",        &TEXTURE,  3, |i, _| on_any_depth!(i, |v| spread(local_stats(v, 3, None).map(|s| s.std))), [Exact, SIZE, Exact, Exact, Exact, Exact, Exact, Exact, Exact]),
    OnImage("filter::local_stats_with_border",  &TEXTURE,  3, |i, _| on_any_depth!(i, |v| level(local_stats_with_border(v, 3, None, BorderMode::Reflect101).map(|s| s.mean))), [Exact, SIZE, Exact, Exact, Ulps(1), Exact, Exact, Exact, Exact]),
    OnImage("filter::FilterWorkspace",          &TEXTURE,  6, reused,                                                         [Exact,    SIZE, Ulps(26), Exact,   Ulps(26), Exact,    Exact, Exact, Exact]),
];

const SPREAD: Claim = Defect("the running sums carry one bad pixel over the image");

/// The workspace after it filtered an image of another size and σ: nothing may be left over.
fn reused(i: &Raster, _: &Frame) -> Reading {
    let mut ws = FilterWorkspace::new();
    let other = Image::from_fn(33, 47, |x, y| (x * y) as f32);
    ws.gaussian(&other, 3.0).expect("a valid sigma");
    on_any_depth!(i, |v| level(ws.gaussian(v, 2.0)))
}

#[test]
fn the_table_holds() {
    image_table(TABLE);
}

#[test]
#[ignore = "defect: from sigma 8 one bad pixel spreads over the image (in the backlog)"]
fn a_wide_gaussian_with_a_bad_pixel() {
    image_defect(TABLE, "filter::gaussian (cascade)", I::Poison, Exact);
}

type Bordered = fn(&Image<u8>, BorderMode<u8>) -> Image<f32>;
fn whole(out: Result<Image<u8>, Error>) -> Image<f32> {
    let out = out.expect("a valid radius");
    Image::from_fn(out.width(), out.height(), |x, y| {
        f32::from(out.data()[y * out.width() + x])
    })
}
fn smooth(i: &Image<u8>, sigma: f32, border: BorderMode<u8>) -> Image<f32> {
    let border = match border {
        BorderMode::Constant(c) => BorderMode::Constant(f32::from(c)),
        BorderMode::Reflect101 => BorderMode::Reflect101,
        _ => BorderMode::Clamp,
    };
    gaussian_with_border(i, sigma, border).expect("a valid sigma")
}

/// The index inside `0..n` that a border mode reads for `x`, written out from its
/// documentation; `None` is the constant.
fn continued(x: i64, n: i64, border: BorderMode<u8>) -> Option<usize> {
    let inside = match border {
        BorderMode::Constant(_) if !(0..n).contains(&x) => return None,
        BorderMode::Reflect101 if n > 1 => {
            let x = x.rem_euclid(2 * (n - 1));
            x.min(2 * (n - 1) - x)
        }
        _ => x.clamp(0, n - 1),
    };
    Some(inside as usize)
}

/// A filter with a border is the filter of the image continued by that border, everywhere:
/// also in the outermost pixels, which the table above leaves out.
#[test]
fn a_border_continues_the_image() {
    // With `Clamp` a second pass continues the result of the first, not the image.
    let one_pass: &[(&str, i64, Bordered)] = &[
        ("box_mean", 2, |i, b| whole(box_mean_with_border(i, 2, b))),
        ("binomial", 3, |i, b| whole(binomial_with_border(i, 6, b))),
        ("median", 2, |i, b| whole(median_with_border(i, 2, b))),
        ("median, wide", 9, |i, b| whole(median_with_border(i, 9, b))),
        ("erode_gray", 3, |i, b| {
            whole(erode_gray_with_border(i, 3, b))
        }),
        ("dilate_gray", 3, |i, b| {
            whole(dilate_gray_with_border(i, 3, b))
        }),
        ("morph_gradient", 3, |i, b| {
            whole(morph_gradient_with_border(i, 3, b))
        }),
        ("gaussian", 6, |i, b| smooth(i, 2.0, b)),
        ("gaussian, cascade", 27, |i, b| smooth(i, 9.0, b)),
    ];
    let two_passes: &[(&str, i64, Bordered)] = &[
        ("open_gray", 6, |i, b| whole(open_gray_with_border(i, 3, b))),
        ("close_gray", 6, |i, b| {
            whole(close_gray_with_border(i, 3, b))
        }),
        ("top_hat", 6, |i, b| whole(top_hat_with_border(i, 3, b))),
        ("black_hat", 6, |i, b| whole(black_hat_with_border(i, 3, b))),
    ];
    let mut report = Report::default();
    let constant = [BorderMode::Constant(0), BorderMode::Constant(130)];
    for (filters, borders) in [
        (
            one_pass,
            vec![
                BorderMode::Clamp,
                BorderMode::Reflect101,
                constant[0],
                constant[1],
            ],
        ),
        (
            two_passes,
            vec![BorderMode::Reflect101, constant[0], constant[1]],
        ),
    ] {
        for (w, h) in [(1, 1), (1, 23), (23, 1), (24, 17), (70, 64)] {
            let scene = TEXTURE.render(&STILL, w, h);
            let src = Image::from_fn(w, h, |x, y| scene.data()[y * w + x] as u8);
            for &border in &borders {
                for &(name, reach, filter) in filters {
                    let (cw, ch) = (w + 2 * reach as usize, h + 2 * reach as usize);
                    let larger = Image::from_fn(cw, ch, |x, y| {
                        let x = continued(x as i64 - reach, w as i64, border);
                        let y = continued(y as i64 - reach, h as i64, border);
                        match (x, y, border) {
                            (Some(x), Some(y), _) => src.data()[y * w + x],
                            (_, _, BorderMode::Constant(c)) => c,
                            _ => unreachable!("only the constant has no index"),
                        }
                    });
                    let (got, want) = (filter(&src, border), filter(&larger, border));
                    // Of the Gaussians only: the table's 26 roundings, in both results.
                    let tol = if name.starts_with("gaussian") {
                        52.0 * ulp(255.0)
                    } else {
                        0.0
                    };
                    let off = (0..w * h).find(|k| {
                        let at = (k / w + reach as usize) * cw + k % w + reach as usize;
                        f64::from((got.data()[*k] - want.data()[at]).abs()) > tol
                    });
                    let result =
                        off.map_or(Ok(()), |k| Err(format!("pixel ({}, {})", k % w, k / w)));
                    report.note(name, &format!("{w}x{h}, {border:?}"), result);
                }
            }
        }
    }
    report.finish();
}

/// `gaussian` over any mix of borders and sizes keeps a flat image flat: the weights sum to 1.
#[test]
fn a_flat_image_stays_flat() {
    for (w, h) in [(1, 1), (1, 40), (40, 1), (5, 5), (40, 33)] {
        for sigma in [0.5, 2.0, 7.9, 9.0, 30.0] {
            let out = gaussian(Image::new_fill(w, h, 77.0f32), sigma).expect("valid");
            let worst = out
                .data()
                .iter()
                .map(|v| (v - 77.0).abs())
                .fold(0.0, f32::max);
            // The weights are rounded once each: two passes of up to 2·3σ + 1 of them.
            let tol = 77.0 * f32::EPSILON * (6.0 * sigma + 1.0) * 2.0;
            assert!(
                worst <= tol,
                "{w}x{h}, sigma {sigma}: off by {worst}, allowed {tol}"
            );
        }
    }
}

/// Opening never raises a pixel and closing never lowers one, and doing either twice changes
/// nothing more: with every border, for windows up to larger than the image.
#[test]
fn grey_opening_and_closing_are_idempotent() {
    let borders = [
        BorderMode::Clamp,
        BorderMode::Reflect101,
        BorderMode::Constant(0),
        BorderMode::Constant(70),
        BorderMode::Constant(255),
    ];
    for (w, h) in [(1, 1), (1, 23), (23, 1), (24, 17)] {
        let img = Raster::new(&TEXTURE.render(&STILL, w, h), Depth::U8, 3);
        for border in borders {
            for r in [1, 2, 5, 30] {
                let case = format!("{w}x{h}, {border:?}, radius {r}");
                let src = Image::from_fn(w, h, |x, y| *img.u8().get(x, y).expect("inside"));
                let open = open_gray_with_border(&src, r, border).expect("valid");
                let close = close_gray_with_border(&src, r, border).expect("valid");
                let ordered = |a: &Image<u8>, b: &Image<u8>| {
                    a.data().iter().zip(b.data()).all(|(a, b)| a <= b)
                };
                assert!(ordered(&open, &src), "opening raised a pixel: {case}");
                assert!(ordered(&src, &close), "closing lowered a pixel: {case}");
                assert_eq!(
                    open_gray_with_border(&open, r, border).expect("valid"),
                    open,
                    "opening twice: {case}"
                );
                assert_eq!(
                    close_gray_with_border(&close, r, border).expect("valid"),
                    close,
                    "closing twice: {case}"
                );
            }
        }
    }
}

const BAD_SIGMA: &[Setting] = &[Setting(
    "filter::gaussian sigma",
    |v| level(gaussian(TEXTURE.render(&STILL, 30, 30), v)),
    [Exact, Exact, Exact],
)];

#[test]
fn bad_settings() {
    settings(BAD_SIGMA);
}
