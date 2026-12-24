//! Resampling through a coordinate map.

use vision_metrology::warp::{Interp, Map};
use vision_metrology::{Affine2f, BorderMode, Pixel, Projective2f};

use crate::relations::*;
use crate::scenes::TEXTURE;

const W: usize = 40;
const H: usize = 30;

/// Where destination pixel `(x, y)` reads the base image: a scale and a turn whose
/// coordinates are exact in `f32`, so that rounding a position is not in the way.
fn source(x: f32, y: f32) -> (f32, f32) {
    (30.0 + 0.75 * x - 0.5 * y, 20.0 + 0.5 * x + 0.75 * y)
}

/// The same map from a frame's image, as a matrix.
fn matrix(f: &Frame) -> nalgebra::Matrix3<f32> {
    let at = |x, y| {
        let (x, y) = source(x, y);
        f.at(x, y)
    };
    let (o, u, v) = (at(0.0, 0.0), at(1.0, 0.0), at(0.0, 1.0));
    nalgebra::Matrix3::new(
        u.x - o.x,
        v.x - o.x,
        o.x,
        u.y - o.y,
        v.y - o.y,
        o.y,
        0.0,
        0.0,
        1.0,
    )
}

/// Every destination pixel, placed where it read.
fn apply(
    i: &Raster,
    f: &Frame,
    map: &Map,
    interp: Interp,
    at: impl Fn(f32, f32) -> (f32, f32),
) -> Reading {
    let values: Vec<f32> = on_any_depth!(i, |v| {
        let mut dst = vec![Default::default(); W * H];
        let mut mask = vec![0u8; W * H];
        map.apply_with_mask(
            v,
            &mut dst,
            &mut mask,
            interp,
            BorderMode::Constant(Default::default()),
        )
        .expect("its size");
        dst.iter()
            .zip(&mask)
            .map(|(v, &m)| if m > 0 { v.to_f32() } else { f32::NAN })
            .collect()
    });
    Reading::of(
        values
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .map(|(k, &v)| {
                let (x, y) = at((k % W) as f32, (k / W) as f32);
                Feature::at(f.at(x, y)).with(Unit::Level, v)
            }),
    )
}

fn affine(i: &Raster, f: &Frame) -> Reading {
    apply(
        i,
        f,
        &Map::affine(W, H, &Affine2f::from_matrix_unchecked(matrix(f))),
        Interp::Bilinear,
        source,
    )
}
fn bicubic(i: &Raster, f: &Frame) -> Reading {
    let map = Map::affine(W, H, &Affine2f::from_matrix_unchecked(matrix(f)));
    apply(i, f, &map, Interp::Bicubic, source)
}
fn projective(i: &Raster, f: &Frame) -> Reading {
    apply(
        i,
        f,
        &Map::projective(W, H, &Projective2f::from_matrix_unchecked(matrix(f))),
        Interp::Bilinear,
        source,
    )
}
fn from_fn(i: &Raster, f: &Frame) -> Reading {
    let map = Map::from_fn(W, H, |x, y| {
        let p = f.at(source(x, y).0, source(x, y).1);
        (p.x, p.y)
    });
    apply(i, f, &map, Interp::Nearest, source)
}

/// Position `(x, y)` of a polar map about the scene's centre, whose radius is `r(v)`.
fn ring(x: f32, y: f32, r: impl Fn(f32) -> f32) -> (f32, f32) {
    let a = (x + 0.5) / W as f32 * 6.0;
    let r = r((y + 0.5) / H as f32);
    (48.0 + r * a.cos(), 44.0 + r * a.sin())
}
fn polar(i: &Raster, f: &Frame) -> Reading {
    let map = Map::polar(f.at(48.0, 44.0), 4.0..22.0, 0.0..6.0, W, H);
    apply(i, f, &map, Interp::Bilinear, |x, y| {
        ring(x, y, |v| 4.0 + 18.0 * v)
    })
}
fn log_polar(i: &Raster, f: &Frame) -> Reading {
    let map = Map::log_polar(f.at(48.0, 44.0), 4.0..22.0, 0.0..6.0, W, H);
    apply(i, f, &map, Interp::Bilinear, |x, y| {
        ring(x, y, |v| 4.0 * 5.5f32.powf(v))
    })
}

/// A polar map's positions are rounded, and the levels it reads move with them.
#[rustfmt::skip]
pub const TABLE: &[OnImage] = &[
    //       operator                  scene     reach run         shift     scale  turn   gain   offset  depth  stride tiny   poison
    OnImage("warp::Map::affine",       &TEXTURE, 5, affine,        [Exact,    DRAWN, Exact, Exact, Exact,  WHOLE, Exact, Exact, BLENDED]),
    OnImage("warp::Map (bicubic)",     &TEXTURE, 6, bicubic,       [Exact,    DRAWN, Ulps(4), Exact, Ulps(4), WHOLE, Exact, Exact, BLENDED]),
    OnImage("warp::Map::projective",   &TEXTURE, 5, projective,    [Exact,    DRAWN, Exact, Exact, Exact,  WHOLE, Exact, Exact, BLENDED]),
    OnImage("warp::Map::from_fn",      &TEXTURE, 5, from_fn,       [Exact,    DRAWN, TIES,  Exact, Exact,  Exact, Exact, Exact, BLENDED]),
    OnImage("warp::Map::polar",        &TEXTURE, 5, polar,         [Ulps(1), DRAWN, SWEEP, Exact, Ulps(2), WHOLE, Exact, Exact, BLENDED]),
    OnImage("warp::Map::log_polar",    &TEXTURE, 5, log_polar,     [Ulps(1), DRAWN, SWEEP, Exact, Ulps(2), WHOLE, Exact, Exact, BLENDED]),
];
const DRAWN: Claim = No("it reads pixels, and the scene is drawn anew at each size");
const WHOLE: Claim = No("the result has the type of the source: a blend is rounded in u8 and u16");
const TIES: Claim = No("a tie rounds to the other side after a quarter turn");
const SWEEP: Claim = No("its angle runs from +x to +y, and a turn moves its start");
const BLENDED: Claim = No("a pixel that is not finite is copied and blended like any other");

#[test]
fn the_table_holds() {
    image_table(TABLE);
}

/// A polar map reads where its documentation says: columns from +x towards +y, rows outwards.
/// The table places its results by the same formula in every frame, so an error in the map
/// that the formula does not have shows there only if it does not move with the image.
#[test]
fn a_polar_map_starts_at_x_and_turns_towards_y() {
    let centre = vision_metrology::Point2f::new(48.0, 44.0);
    let maps = [
        (
            "polar",
            Map::polar(centre, 4.0..22.0, 0.0..6.0, W, H),
            (|v| 4.0 + 18.0 * v) as fn(f32) -> f32,
        ),
        (
            "log_polar",
            Map::log_polar(centre, 4.0..22.0, 0.0..6.0, W, H),
            |v| 4.0 * 5.5f32.powf(v),
        ),
    ];
    // Images whose value is a coordinate say where a pixel was read.
    let ramps = [0, 1]
        .map(|axis| vision_metrology::Image::from_fn(96, 88, |x, y| [x as f32, y as f32][axis]));
    for (name, map, r) in maps {
        let read = [&ramps[0], &ramps[1]].map(|ramp| {
            let mut dst = vec![0f32; W * H];
            map.apply(ramp, &mut dst, Interp::Bilinear, BorderMode::Constant(-1.0))
                .expect("its size");
            dst
        });
        for k in 0..W * H {
            let (x, y) = ring((k % W) as f32, (k / W) as f32, r);
            let off = (read[0][k] - x).hypot(read[1][k] - y);
            // The angle, the radius and the blend are each a few roundings at 70 px.
            assert!(
                off < 1e-4,
                "{name} read ({}, {}) for ({x}, {y})",
                read[0][k],
                read[1][k]
            );
        }
    }
}

/// A positive scale of a homography changes nothing. Its sign says which side of the horizon
/// is visible, and a destination pixel on the horizon or beyond it has no source.
#[test]
fn a_homography_shows_one_side_of_its_horizon() {
    let image = vision_metrology::Image::new_fill(400, 400, 9u8);
    // The horizon crosses the destination in column 4, and along a diagonal.
    for row in [[-0.25, 0.0, 1.0], [0.5, -0.5, 0.0]] {
        for side in [1.0, -1.0] {
            let [a, b, c] = row.map(|v| side * v);
            let m = nalgebra::Matrix3::new(1.0, 0.0, 30.0, 0.0, 1.0, 20.0, a, b, c);
            let map = |s: f32| Map::projective(12, 9, &Projective2f::from_matrix_unchecked(m * s));
            for s in [2.0, 0.125, 1024.0] {
                assert_eq!(map(s), map(1.0), "{row:?} times {s}");
            }
            let (mut dst, mut mask) = (vec![0u8; 108], vec![0u8; 108]);
            for interp in [Interp::Nearest, Interp::Bilinear, Interp::Bicubic] {
                map(1.0)
                    .apply_with_mask(&image, &mut dst, &mut mask, interp, BorderMode::Constant(1))
                    .expect("its size");
                for k in 0..108 {
                    let (x, y) = ((k % 12) as f32, (k / 12) as f32);
                    // The sources of the visible side all lie inside the image.
                    let want = if a * x + b * y + c > 0.0 {
                        (9, 255)
                    } else {
                        (1, 0)
                    };
                    let at = format!("{row:?} times {side}, ({x}, {y}), {interp:?}");
                    assert_eq!((dst[k], mask[k]), want, "{at}");
                }
            }
        }
    }
}
