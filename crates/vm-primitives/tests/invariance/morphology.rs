//! Binary morphology, thinning, the distance transform and the pyramid.

use vm_primitives::Image;
use vm_primitives::morph::*;
use vm_primitives::pyr::{PreSmooth, Pyramid, PyramidConfig, base_to_level};

use crate::relations::*;
use crate::scenes::{MASK, TEXTURE};

const DISK: StructuringElement = StructuringElement::Disk(3);
const SIZE: Claim = No("its element is a number of pixels, whatever the scene's size");
const MASKED: Claim = No("it takes a mask, and an offset leaves no background");

fn mask(out: Image<u8>) -> Reading {
    Reading::field(&out, Unit::Plain)
}

#[rustfmt::skip]
pub const TABLE: &[OnImage] = &[
    //       operator                    scene  reach run                                      shift  scale turn   gain   offset  depth    stride tiny   poison
    OnImage("morph::erode_binary",       &MASK, 3, |i, _| mask(erode_binary(i.u8(), &DISK)),  [Exact, SIZE, Exact, Exact, MASKED, U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("morph::dilate_binary",      &MASK, 3, |i, _| mask(dilate_binary(i.u8(), &DISK)), [Exact, SIZE, Exact, Exact, MASKED, U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("morph::open_binary",        &MASK, 6, |i, _| mask(open_binary(i.u8(), &DISK)),   [Exact, SIZE, Exact, Exact, MASKED, U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("morph::close_binary",       &MASK, 6, |i, _| mask(close_binary(i.u8(), &DISK)),  [Exact, SIZE, Exact, Exact, MASKED, U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("morph::thin_binary",        &MASK, 1, |i, _| mask(thin_binary(i.u8())),          [Exact, SIZE, THIN,  Exact, MASKED, U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("morph::chamfer_distance",   &MASK, 1, distance,                                  [Exact, GRID, Exact, Exact, MASKED, U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("morph::euclidean_distance", &MASK, 1, exact,                                     [Exact, GRID2, Exact, Exact, MASKED, U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("pyr::Pyramid",              &TEXTURE, 6, pyramid,                                [BLOCK, SIZE, Exact, Exact, Exact,  Exact,   Exact, Exact, HOLDS]),
];
const THIN: Claim = No("each pass peels the south-east side before the north-west one");
const GRID: Claim = No("steps of 1 and 4/3 px are not the straight line");
const GRID2: Claim = No("the mask is drawn anew, on other pixels, at each size");
const BLOCK: Claim = No("a level averages blocks of 2x2, so only even shifts hold: see below");
const HOLDS: Claim = No("a block that holds a bad pixel is bad, and no other: see below");

fn distance(i: &Raster, _: &Frame) -> Reading {
    // Outside the largest true distance in the scene lies only the "no foreground" value.
    Reading::field(&chamfer_distance(i.u8()), Unit::Plain)
}

fn exact(i: &Raster, _: &Frame) -> Reading {
    Reading::field(&euclidean_distance(i.u8()), Unit::Plain)
}

/// Level 1, read at the blocks that hold given base pixels.
fn pyramid(i: &Raster, f: &Frame) -> Reading {
    let mut pyr = Pyramid::new();
    let cfg = PyramidConfig {
        pre_smooth: PreSmooth::Binomial5,
    };
    on_any_depth!(i, |v| pyr.build_with(v, 2, &cfg));
    let Some(level) = pyr.level(1) else {
        return Reading::refused("too small for a second level");
    };
    let blocks = (0..80u16).map(|k| (10 + 8 * (k % 10), 10 + 8 * (k / 10)));
    Reading::of(blocks.filter_map(|(x, y)| {
        let p = f.at(f32::from(x) + 0.5, f32::from(y) + 0.5);
        let (lx, ly) = (base_to_level(p.x, 1), base_to_level(p.y, 1));
        assert_eq!(
            (lx.fract(), ly.fract()),
            (0.0, 0.0),
            "a block's centre is a pixel of level 1"
        );
        let v = level.as_view().get(lx as usize, ly as usize).copied()?;
        Some(Feature::at(p).with(Unit::Level, v))
    }))
}

#[test]
fn the_table_holds() {
    image_table(TABLE);
}

/// Level `l` is the same picture after a shift by `2^l` pixels, one pixel over.
#[test]
fn a_pyramid_level_moves_with_its_blocks() {
    let build = |dx: f64| {
        let img = TEXTURE.render(
            &Frame {
                shift: [dx, 0.0],
                ..STILL
            },
            104,
            88,
        );
        let mut pyr = Pyramid::new();
        pyr.build(&img, 4);
        pyr.level(3).expect("four levels").clone()
    };
    let (still, moved) = (build(0.0), build(8.0));
    for y in 0..11 {
        assert_eq!(
            still.as_view().row(y)[..12],
            moved.as_view().row(y)[1..13],
            "row {y}"
        );
    }
}

/// A NaN reaches the blocks whose pixels the pre-filter averages it into, and no further.
#[test]
fn a_bad_pixel_stays_in_its_blocks() {
    let clean = TEXTURE.render(&STILL, 96, 88);
    let mut dirty = clean.clone();
    dirty.data_mut()[41 * 96 + 41] = f32::NAN;
    let level = |img: &Image<f32>| {
        let mut pyr = Pyramid::new();
        pyr.build_with(
            img,
            3,
            &PyramidConfig {
                pre_smooth: PreSmooth::Binomial5,
            },
        );
        pyr.level(2).expect("three levels").clone()
    };
    let (clean, dirty) = (level(&clean), level(&dirty));
    for (i, (c, d)) in clean.data().iter().zip(dirty.data()).enumerate() {
        // Two pixels of filter at each of two levels: under two blocks of level 2.
        let near = (i % 24).abs_diff(10).max((i / 24).abs_diff(10)) <= 2;
        assert!(
            c == d || near,
            "level 2, pixel ({}, {}): {d} instead of {c}",
            i % 24,
            i / 24
        );
    }
}

/// Opening never adds foreground and closing never removes it, and doing either twice
/// changes nothing more. Also for regions on the border and elements larger than the image.
#[test]
fn opening_and_closing_are_idempotent() {
    let subset = |a: &Image<u8>, b: &Image<u8>| {
        a.data()
            .iter()
            .zip(b.data())
            .all(|(&a, &b)| a == 0 || b > 0)
    };
    for (w, h) in [(1, 1), (1, 9), (9, 1), (31, 22)] {
        for threshold in [40.0, 70.0, 90.0] {
            let texture = TEXTURE.render(&STILL, w, h);
            let src = Image::from_fn(w, h, |x, y| {
                if texture.data()[y * w + x] > threshold {
                    255u8
                } else {
                    0
                }
            });
            for se in [
                StructuringElement::Square(1),
                StructuringElement::Square(4),
                StructuringElement::Disk(2),
                StructuringElement::Disk(12),
            ] {
                let case = format!("{w}x{h} above {threshold}, {se:?}");
                let (open, close) = (open_binary(&src, &se), close_binary(&src, &se));
                assert!(subset(&open, &src), "opening added a pixel: {case}");
                assert!(subset(&src, &close), "closing removed a pixel: {case}");
                assert_eq!(open_binary(&open, &se), open, "opening twice: {case}");
                assert_eq!(close_binary(&close, &se), close, "closing twice: {case}");
                assert_eq!(
                    erode_binary(&src, &StructuringElement::Square(0)),
                    src,
                    "an element of one pixel: {case}"
                );
            }
            let thin = thin_binary(&src);
            assert!(subset(&thin, &src), "thinning added a pixel");
            assert_eq!(thin_binary(&thin), thin, "thinning twice");
        }
    }
}
