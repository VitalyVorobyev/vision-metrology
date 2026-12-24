//! Image arithmetic, histograms, shading correction and the checks of a frame.

use vm_primitives::prep::*;
use vm_primitives::{Error, Image, ImageView, Pixel};

use crate::relations::*;
use crate::scenes::{PART, TEXTURE, noise};

const DRAWN: Claim = No("it reads pixels, and the scene is drawn anew at each size");
const CROWD: Claim = No("it counts pixels, and another window holds others");
const BLACK: Claim = No("a gain per pixel takes black as 0, as documented");
const TABLED: Claim = No("the table is one of absolute values");

const WHOLE: Claim =
    No("f32::MAX is a value and moves a mean over the image; the others are refused: see below");

/// The light of a station: smooth, and defined on the whole plane.
static LIGHT: Scene = Scene {
    w: 96,
    h: 88,
    margin: 20,
    on: (48, 44),
    level: |x, y, _| 70.0 + 50.0 * noise(x, y, 60.0),
};

/// The sharpness is a `Size` only to be rounded at its own size: it is a sum over the pixels in
/// scan order. The corrected image takes three `f32` operations after the gain's own rounding,
/// and luma is a sum of three rounded products.
#[rustfmt::skip]
pub const TABLE: &[OnImage] = &[
    //       operator                              scene     reach run         shift    scale  turn     gain     offset   depth    stride tiny   poison
    OnImage("prep::combine_images",                &TEXTURE, 0, two_images,   [Exact,   DRAWN, Exact,   Exact,   Exact,   Exact,   Exact, Exact, Exact]),
    OnImage("prep::combine_with_value",            &TEXTURE, 0, with_value,   [Exact,   DRAWN, Exact,   Exact,   Exact,   Exact,   Exact, Exact, Exact]),
    OnImage("prep::linear_map",                    &TEXTURE, 0, linear,       [Exact,   DRAWN, Exact,   Exact,   Exact,   Exact,   Exact, Exact, Exact]),
    OnImage("prep::apply_lut",                     &TEXTURE, 0, table,        [Exact,   DRAWN, Exact,   TABLED,  TABLED,  U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("prep::ColorView",                     &TEXTURE, 0, coloured,     [Exact,   DRAWN, Exact,   Ulps(2), Ulps(2), Exact,   Exact, Exact, Exact]),
    OnImage("prep::histogram",                     &PART,    0, median,       [CROWD,   CROWD, Exact,   Ulps(1), Ulps(1), Ulps(1), Exact, Exact, Exact]),
    OnImage("prep::stretch_contrast",              &PART,    0, stretched,    [CROWD,   CROWD, Exact,   Exact,   Exact,   Exact,   Exact, Exact, Exact]),
    OnImage("prep::check_image",                   &PART,    0, checked,      [CROWD,   CROWD, Ulps(1), Ulps(1), Ulps(1), Ulps(1), Exact, Exact, WHOLE]),
    OnImage("prep::ShadingCorrection::from_flat",  &TEXTURE, 0, by_flat,      [Ulps(4), DRAWN, Ulps(4), Ulps(4), BLACK,   Ulps(4), Exact, Exact, Ulps(4)]),
    OnImage("prep::ShadingCorrection::from_image", &TEXTURE, 0, by_quadric,   [CROWD,   DRAWN, Ulps(4), Ulps(4), BLACK,   Ulps(4), Exact, Exact, WHOLE]),
];

fn field<T: Copy + Into<f64>>(out: Result<Image<T>, Error>, unit: Unit) -> Reading {
    out.map_or_else(Reading::refused, |i| Reading::field(&i, unit))
}
fn flat<P: Pixel>(like: &ImageView<'_, P>, v: f64) -> Image<P> {
    Image::new_fill(like.width(), like.height(), P::from_f32_sat(v as f32))
}

fn two_images(i: &Raster, f: &Frame) -> Reading {
    let level = 60.0 * f.gain + f.offset;
    on_any_depth!(i, |v| field(
        combine_images(v, ImageOp::AbsDiff, flat(&v, level)),
        Unit::Contrast
    ))
}
fn with_value(i: &Raster, f: &Frame) -> Reading {
    let level = (60.0 * f.gain + f.offset) as f32;
    on_any_depth!(i, |v| field(
        combine_with_value(v, ImageOp::Max, level),
        Unit::Level
    ))
}
fn linear(i: &Raster, f: &Frame) -> Reading {
    let offset = f.contrast(3.0) - 0.5 * f.offset as f32;
    on_any_depth!(i, |v| field(
        linear_map::<_, f32>(v, 0.5, offset),
        Unit::Contrast
    ))
}
/// The image as red beside two even planes, in both orders and with padded rows. The weights
/// add up to 1 and keep integers whole.
fn coloured(i: &Raster, f: &Frame) -> Reading {
    fn run<P: Pixel + Into<f64>>(red: ImageView<'_, P>, f: &Frame) -> Reading {
        let [green, blue] = [60.0, 80.0].map(|v| P::from_f32_sat((v * f.gain + f.offset) as f32));
        let (w, h) = (red.width(), red.height());
        let luma = [ChannelOrder::Rgb, ChannelOrder::Bgr].map(|order| {
            let mut data = Vec::new();
            for y in 0..h {
                for &red in red.row(y) {
                    data.extend(match order {
                        ChannelOrder::Bgr => [blue, green, red],
                        _ => [red, green, blue],
                    });
                }
                data.extend([P::from_f32_sat(9.0); 2]);
            }
            let img = ColorView::from_slice(w, h, 3 * w + 2, &data, order).expect("a padded image");
            for (x, y) in (0..h).flat_map(|y| (0..w).map(move |x| (x, y))) {
                let at = |c| img.plane(c).data()[y * w + x];
                if (x * 7 + y) % 101 == 0 {
                    let same = |a: P, b: P| a == b || a.to_f32().is_nan() && b.to_f32().is_nan();
                    assert!(same(at(Channel::Red), red.row(y)[x]));
                    assert!(at(Channel::Green) == green && at(Channel::Blue) == blue);
                }
            }
            field(img.to_luma([1.0, -1.0, 1.0]), Unit::Level)
        });
        let [rgb, bgr] = luma;
        assert_eq!(format!("{rgb:?}"), format!("{bgr:?}"));
        rgb
    }
    on_any_depth!(i, |v| run(v, f))
}
fn table(i: &Raster, _: &Frame) -> Reading {
    let negative: Vec<u8> = (0..=255).rev().collect();
    field(apply_lut(i.u8(), &negative), Unit::Plain)
}
fn median(i: &Raster, f: &Frame) -> Reading {
    let at = |v: f64| (v * f.gain + f.offset) as f32;
    let bins = HistogramBins::Range {
        min: at(0.0),
        max: at(128.0),
        count: 128,
    };
    let h = match on_any_depth!(i, |v| histogram(v, bins, None)) {
        Ok(h) => h,
        Err(e) => return Reading::refused(e),
    };
    let middle = h.percentile(50.0).expect("a valid percentage");
    Reading::of(middle.map(|v| Feature::default().with(Unit::Level, v)))
}
fn stretched(i: &Raster, _: &Frame) -> Reading {
    on_any_depth!(i, |v| field(
        stretch_contrast(v, 5.0, 95.0, None),
        Unit::Plain
    ))
}
fn checked(i: &Raster, f: &Frame) -> Reading {
    let levels = [21.0, 119.0].map(|v| (v * f.gain + f.offset) as f32);
    let c = match on_any_depth!(i, |v| check_image(v, levels, None)) {
        Ok(c) => c,
        Err(e) => return Reading::refused(e),
    };
    Reading::of([Feature::default()
        .with(Unit::Level, c.percentile_1)
        .with(Unit::Level, c.median)
        .with(Unit::Level, c.percentile_99)
        .with(Unit::Level, c.mean)
        .with(Unit::Plain, c.clipped_dark)
        .with(Unit::Plain, c.clipped_bright)
        .with(Unit::Size, c.sharpness.unwrap_or(0.0))])
}

/// The image divided by its light: what the correction gives, before the level.
fn even<P: Pixel>(img: ImageView<'_, P>, c: Result<ShadingCorrection, Error>) -> Reading {
    let c = match c {
        Ok(c) => c,
        Err(e) => return Reading::refused(e),
    };
    // In `f32`, so that a rounded pixel does not hide the rest.
    let img: Image<f32> = linear_map(img, 1.0, 0.0).expect("finite");
    let out = c.apply(&img).expect("its size");
    let share = Image::from_fn(out.width(), out.height(), |x, y| {
        out.data()[y * out.width() + x] / c.level()
    });
    Reading::field(&share, Unit::Plain)
}
fn by_flat(i: &Raster, f: &Frame) -> Reading {
    let light = LIGHT.render(f, i.w, i.h);
    on_any_depth!(i, |v| even(
        v,
        ShadingCorrection::from_flat(&light, None, 4.0)
    ))
}
fn by_quadric(i: &Raster, _: &Frame) -> Reading {
    on_any_depth!(i, |v| even(
        v,
        ShadingCorrection::from_image(v, ShadingModel::Quadric, None, 4.0)
    ))
}

#[test]
fn the_table_holds() {
    image_table(TABLE);
}

fn part() -> Image<f32> {
    PART.render(&STILL, PART.w, PART.h)
}
fn corrected(c: Result<ShadingCorrection, Error>) -> Reading {
    c.map_or_else(Reading::refused, |c| {
        Reading::of([Feature::default().with(Unit::Level, c.level())])
    })
}

const ANY: Claim = No("a negative number is one like any other");

#[rustfmt::skip]
const SETTINGS: &[Setting] = &[
    //       setting                           run                                                                        NaN    +inf   −1
    Setting("combine_with_value value",        |v| field(combine_with_value(part(), ImageOp::Add, v), Unit::Level),      [Exact, Exact, ANY   ]),
    Setting("linear_map gain",                 |v| field(linear_map::<_, f32>(part(), v, 0.0), Unit::Level),             [Exact, Exact, ANY   ]),
    Setting("stretch_contrast low_percent",    |v| field(stretch_contrast(part(), v, 99.0, None), Unit::Plain),          [Exact, Exact, Exact]),
    Setting("ShadingCorrection max_gain",      |v| corrected(ShadingCorrection::from_flat(part(), None, v)),             [Exact, Exact, Exact]),
    Setting("ShadingModel::Gaussian sigma",      |sigma| corrected(ShadingCorrection::from_image(part(), ShadingModel::Gaussian { sigma }, None, 4.0)), [Exact, Exact, Exact]),
];

#[test]
fn bad_settings() {
    settings(SETTINGS);
}

/// A pixel that is no number is refused by what sums over the whole image, and left alone by
/// what a mask hides it from.
#[test]
fn a_bad_pixel_is_refused_or_masked() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut img = part();
        img.data_mut()[5 * PART.w + 5] = bad;
        let mask = Image::from_fn(PART.w, PART.h, |x, y| u8::from((x, y) != (5, 5)));
        let mask = Some(mask.as_view());
        for (mask, fine) in [(None, false), (mask.as_ref(), true)] {
            let check = check_image(&img, [0.0, 255.0], mask);
            let light = ShadingCorrection::from_image(&img, ShadingModel::Plane, mask, 4.0);
            assert_eq!((check.is_ok(), light.is_ok()), (fine, fine), "{bad}");
        }
    }
}
