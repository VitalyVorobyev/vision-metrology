//! Scenes for the invariance tables: each is defined on the whole plane, in pixels of the
//! base image, with plain background outside its content.
#![allow(dead_code)] // each crate uses some of them

use crate::relations::Scene;

/// From 0 inside to 1 outside of a boundary at signed distance `d`, over 2.4 px.
fn soft(d: f32, px: f32) -> f32 {
    let t = (d / (2.4 * px) + 0.5).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Signed distance to a box with half-sizes `(a, b)`, negative inside.
fn boxed(x: f32, y: f32, a: f32, b: f32) -> f32 {
    let (dx, dy) = (x.abs() - a, y.abs() - b);
    dx.max(0.0).hypot(dy.max(0.0)) + dx.max(dy).min(0.0)
}

/// An L with a round hole, turned by 0.2 rad: no symmetry, straight and curved edges.
fn part_distance(x: f32, y: f32) -> f32 {
    let (s, c) = 0.2f32.sin_cos();
    let (x, y) = (x - 52.0, y - 48.0);
    let (x, y) = (c * x + s * y, -s * x + c * y);
    let foot = boxed(x, y - 12.0, 24.0, 10.0);
    let stem = boxed(x + 14.0, y, 10.0, 22.0);
    let hole = 5.0 - (x - 12.0).hypot(y - 12.0);
    foot.min(stem).max(hole)
}

/// A bright part on a dark background.
pub static PART: Scene = Scene {
    w: 104,
    h: 96,
    margin: 18,
    on: (47, 24),
    level: |x, y, px| 120.0 - 100.0 * soft(part_distance(x, y), px),
};

/// The same part as a mask: 100 on 0.
pub static MASK: Scene = Scene {
    w: 104,
    h: 96,
    margin: 18,
    on: (47, 24),
    level: |x, y, _| {
        if part_distance(x, y) < 0.0 {
            100.0
        } else {
            0.0
        }
    },
};

/// Four separate regions as a mask, one of them a ring and one touching another at a corner.
pub static REGIONS: Scene = Scene {
    w: 96,
    h: 80,
    margin: 16,
    on: (20, 20),
    level: |x, y, _| {
        let disc = (x - 30.0).hypot(y - 28.0) < 11.3;
        let ring = (5.0..9.6).contains(&(x - 65.0).hypot(y - 48.0));
        let square = (28.0..42.0).contains(&x) && (46.0..58.0).contains(&y);
        let corner = (42.0..50.0).contains(&x) && (58.0..63.0).contains(&y);
        if disc || ring || square || corner {
            100.0
        } else {
            0.0
        }
    },
};

fn hash(ix: f32, iy: f32) -> f32 {
    let mut h = (ix as i64)
        .wrapping_mul(374_761_393)
        .wrapping_add((iy as i64).wrapping_mul(668_265_263));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    ((h ^ (h >> 16)) & 0xFFFF) as f32 / 65535.0
}

/// Smooth value noise with features of `cell` pixels.
pub fn noise(x: f32, y: f32, cell: f32) -> f32 {
    let (gx, gy) = (x / cell, y / cell);
    let (x0, y0) = (gx.floor(), gy.floor());
    let ease = |t: f32| t * t * (3.0 - 2.0 * t);
    let (tx, ty) = (ease(gx - x0), ease(gy - y0));
    let top = hash(x0, y0) * (1.0 - tx) + hash(x0 + 1.0, y0) * tx;
    let bottom = hash(x0, y0 + 1.0) * (1.0 - tx) + hash(x0 + 1.0, y0 + 1.0) * tx;
    top * (1.0 - ty) + bottom * ty
}

/// A texture that never repeats and fills the plane.
pub static TEXTURE: Scene = Scene {
    w: 96,
    h: 88,
    margin: 20,
    on: (48, 44),
    level: |x, y, _| 20.0 + 100.0 * (0.6 * noise(x, y, 7.0) + 0.4 * noise(x + 91.0, y - 37.0, 3.0)),
};

/// The centre line of [`RIBBON`] at `x`, and the range of `x` it covers.
pub fn ribbon_line(x: f32) -> f32 {
    48.0 + 6.0 * (x * 0.04).sin()
}
pub const RIBBON_ENDS: (f32, f32) = (30.0, 130.0);
pub const RIBBON_WIDTH: f32 = 14.0;

/// A bright ribbon 14 px wide, 100 px long, along a sine.
pub static RIBBON: Scene = Scene {
    w: 160,
    h: 96,
    margin: 22,
    on: (80, 41),
    level: |x, y, px| {
        let slope = 0.24 * (x * 0.04).cos();
        let across = (y - ribbon_line(x)).abs() / slope.hypot(1.0) - RIBBON_WIDTH / 2.0;
        let along = (RIBBON_ENDS.0 - x).max(x - RIBBON_ENDS.1);
        120.0 - 100.0 * soft(across.max(along), px)
    },
};

/// The centre line of [`STRIPE`] at row `y`, and the rows it covers.
pub fn stripe_line(y: f32) -> f32 {
    40.0 + 0.15 * (y - 40.0)
}
pub const STRIPE_ROWS: (usize, usize) = (24, 56);

/// A bright laser stripe 5 px wide, crossing rows 18 to 62.
pub static STRIPE: Scene = Scene {
    w: 80,
    h: 80,
    margin: 18,
    on: (40, 40),
    level: |x, y, px| {
        let across = (x - stripe_line(y)).abs() - 2.5;
        let along = (18.0 - y).max(y - 62.0);
        120.0 - 100.0 * soft(across.max(along), px)
    },
};
