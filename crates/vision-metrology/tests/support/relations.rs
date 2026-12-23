//! The relations that `tests/invariance.rs` checks, and the two kinds of table row they are
//! checked on: an operator on an image ([`OnImage`]) and an operator on points ([`OnPoints`]).
//!
//! A row runs its operator on a base input and on the same input moved by a [`Frame`]. The
//! operator returns a [`Reading`]; the base reading, moved by the same frame, must be the
//! reading of the moved input. A [`Claim`] says how closely, or why it is not so.
#![allow(dead_code)] // `vm-primitives` and `vision-metrology` use different halves.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc;
use std::time::Duration;

use vm_primitives::{Image, ImageView, Point2f, Vec2f};

// ---------------------------------------------------------------------------------------
// Claims
// ---------------------------------------------------------------------------------------

/// What a table cell says about one relation of one operator.
#[derive(Debug, Clone, Copy)]
pub enum Claim {
    /// It holds bit for bit.
    Exact,
    /// It holds within this many `f32` steps at the largest coordinate of the moved result.
    /// An intensity may be off by as many steps of its own, and by what the image's steepest
    /// edge makes of the position's.
    Ulps(u32),
    /// It holds within this distance, in pixels of the moved result. Only where the relation
    /// resamples the scene, so that rounding is not what limits it.
    Px(f64),
    /// It does not hold, or does not arise, by design: the reason.
    No(&'static str),
    /// It should hold and does not. The table skips it and an ignored test shows it.
    Defect(&'static str),
}
pub use Claim::{Defect, Exact, No, Px, Ulps};

/// Reasons that several tables share.
pub const U8_ONLY: Claim = No("it takes 8-bit images only");

// ---------------------------------------------------------------------------------------
// Frames
// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Turn {
    None,
    /// `(x, y) → (y, x)`: a mirror image, so signed quantities change sign.
    Transpose,
    /// `(x, y) → (−y, x)`: a quarter turn.
    Quarter,
}

/// How an input was moved: scaled, then turned, then shifted. The gain and offset act on
/// the intensities.
#[derive(Debug, Clone, Copy)]
pub struct Frame {
    pub scale: f64,
    pub turn: Turn,
    pub shift: [f64; 2],
    pub gain: f64,
    pub offset: f64,
    /// The points came in the opposite order.
    pub reversed: bool,
}

pub const STILL: Frame = Frame {
    scale: 1.0,
    turn: Turn::None,
    shift: [0.0, 0.0],
    gain: 1.0,
    offset: 0.0,
    reversed: false,
};

impl Frame {
    /// Where the base point `(x, y)` is after the move.
    pub fn map(&self, [x, y]: [f64; 2]) -> [f64; 2] {
        let (x, y) = (x * self.scale, y * self.scale);
        let (x, y) = match self.turn {
            Turn::None => (x, y),
            Turn::Transpose => (y, x),
            Turn::Quarter => (-y, x),
        };
        [x + self.shift[0], y + self.shift[1]]
    }

    /// The base point that the move brings to `(x, y)`.
    pub fn unmap(&self, [x, y]: [f64; 2]) -> [f64; 2] {
        let (x, y) = (x - self.shift[0], y - self.shift[1]);
        let (x, y) = match self.turn {
            Turn::None => (x, y),
            Turn::Transpose => (y, x),
            Turn::Quarter => (y, -x),
        };
        [x / self.scale, y / self.scale]
    }

    /// The moved position of a base point, to place an operator there.
    pub fn at(&self, x: f32, y: f32) -> Point2f {
        let [x, y] = self.map([f64::from(x), f64::from(y)]);
        Point2f::new(x as f32, y as f32)
    }

    /// The moved direction of a base direction, at its own length.
    pub fn dir(&self, x: f32, y: f32) -> Vec2f {
        match self.turn {
            Turn::None => Vec2f::new(x, y),
            Turn::Transpose => Vec2f::new(y, x),
            Turn::Quarter => Vec2f::new(-y, x),
        }
    }

    /// The moved length of a base length.
    pub fn len(&self, l: f32) -> f32 {
        (f64::from(l) * self.scale) as f32
    }

    /// The moved value of a base intensity difference, to scale a threshold with the gain.
    pub fn contrast(&self, c: f32) -> f32 {
        (f64::from(c) * self.gain) as f32
    }

    /// The same move under the base lighting.
    pub fn unlit(&self) -> Frame {
        Frame {
            gain: 1.0,
            offset: 0.0,
            ..*self
        }
    }

    fn mirrors(&self) -> bool {
        (self.turn == Turn::Transpose) != self.reversed
    }
}

// ---------------------------------------------------------------------------------------
// Readings
// ---------------------------------------------------------------------------------------

/// What a number is, and so how a move changes it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Unit {
    /// A count, a ratio, a score: unchanged.
    Plain,
    /// A length: scales.
    Length,
    /// A length that the operator states apart from any position, such as a radius or a
    /// standard deviation: scales, and is rounded at its own size.
    Size,
    /// A length whose sign is the direction of a turn: scales, and a mirror flips it. Areas
    /// are given as signed roots and curvatures as signed radii.
    Turned,
    /// An intensity: takes the gain and the offset.
    Level,
    /// An intensity difference: takes the gain.
    Contrast,
    /// A region number: any renaming that is one to one.
    Label,
}

/// One thing an operator found: its points, then its numbers. Features are matched by their
/// first point, whatever order they come in.
#[derive(Debug, Clone, Default)]
pub struct Feature {
    pub points: Vec<[f64; 2]>,
    pub numbers: Vec<(f64, Unit)>,
}

impl Feature {
    pub fn at(p: Point2f) -> Self {
        Feature::default().and(p)
    }
    pub fn and(mut self, p: Point2f) -> Self {
        self.points.push([f64::from(p.x), f64::from(p.y)]);
        self
    }
    pub fn with(mut self, unit: Unit, v: impl Into<f64>) -> Self {
        self.numbers.push((v.into(), unit));
        self
    }
}

/// An image that an operator returned, over the window it was given.
#[derive(Debug, Clone)]
pub struct Field {
    pub w: usize,
    pub h: usize,
    pub values: Vec<f64>,
    pub unit: Unit,
}

/// What an operator returned: nothing for "refused" or "not found", else features or a field.
#[derive(Debug, Clone, Default)]
pub struct Reading {
    pub features: Vec<Feature>,
    pub field: Option<Field>,
    /// The error, when the operator refused the input.
    pub refused: Option<String>,
}

impl Reading {
    pub fn of(features: impl IntoIterator<Item = Feature>) -> Self {
        Reading {
            features: features.into_iter().collect(),
            ..Default::default()
        }
    }
    pub fn refused(why: impl std::fmt::Debug) -> Self {
        Reading {
            refused: Some(format!("{why:?}")),
            ..Default::default()
        }
    }
    pub fn field<T: Copy + Into<f64>>(img: &Image<T>, unit: Unit) -> Self {
        Reading {
            field: Some(Field {
                w: img.width(),
                h: img.height(),
                values: img.data().iter().map(|&v| v.into()).collect(),
                unit,
            }),
            ..Default::default()
        }
    }
    fn is_empty(&self) -> bool {
        self.features.is_empty() && self.field.is_none()
    }
    fn first_non_finite(&self) -> Option<String> {
        self.features.iter().find_map(|f| {
            let bad = f.points.iter().flatten().any(|v| !v.is_finite())
                || f.numbers.iter().any(|(v, _)| !v.is_finite());
            bad.then(|| format!("{f:?}"))
        })
    }
}

/// The distance to the next `f32` above `v`.
pub fn ulp(v: f64) -> f64 {
    let v = (v.abs() as f32).max(f32::MIN_POSITIVE);
    f64::from(v.next_up()) - f64::from(v)
}

fn moved_number(frame: &Frame, (v, unit): (f64, Unit)) -> f64 {
    match unit {
        Unit::Plain | Unit::Label => v,
        Unit::Length | Unit::Size => v * frame.scale,
        Unit::Turned if frame.mirrors() => -v * frame.scale,
        Unit::Turned => v * frame.scale,
        Unit::Level => v * frame.gain + frame.offset,
        Unit::Contrast => v * frame.gain,
    }
}

/// Is `got` the reading `base`, moved by `frame`? `reach` is how far from the edge of its
/// window a pixel of a field must be to count.
fn agree(
    claim: Claim,
    base: &Reading,
    got: &Reading,
    frame: &Frame,
    reach: usize,
) -> Result<(), String> {
    if base.is_empty() {
        return Err(format!("the base case finds nothing: {base:?}"));
    }
    if let Some(e) = &got.refused {
        return Err(format!("refused: {e}"));
    }
    if let (Some(b), Some(g)) = (&base.field, &got.field) {
        return fields_agree(claim, b, g, frame, reach);
    }
    let want: Vec<Feature> = base
        .features
        .iter()
        .map(|f| Feature {
            points: f.points.iter().map(|&p| frame.map(p)).collect(),
            numbers: f
                .numbers
                .iter()
                .map(|&n| (moved_number(frame, n), n.1))
                .collect(),
        })
        .collect();
    if want.len() != got.features.len() {
        return Err(format!(
            "{} features instead of {}",
            got.features.len(),
            want.len()
        ));
    }
    let size = want
        .iter()
        .flat_map(|f| {
            let lengths = f
                .numbers
                .iter()
                .filter(|n| matches!(n.1, Unit::Length | Unit::Size | Unit::Turned));
            f.points
                .iter()
                .flatten()
                .copied()
                .chain(lengths.map(|n| n.0))
        })
        .fold(0.0f64, |m, v| m.max(v.abs()));
    let tolerance = |unit: Unit, v: f64| match (claim, unit) {
        (Exact, _) => 0.0,
        (Ulps(n), Unit::Size) => f64::from(n) * ulp(v),
        (Ulps(n), Unit::Level | Unit::Contrast) => {
            // Read at a position that is rounded, from values that are rounded.
            let value = ulp(BRIGHTEST * frame.gain + frame.offset);
            f64::from(n) * (value + STEEPEST * frame.gain * ulp(size))
        }
        (Ulps(n), _) => f64::from(n) * ulp(size),
        (Px(t), _) => t,
        (No(_) | Defect(_), _) => unreachable!("not a claim to check"),
    };
    let mut free: Vec<&Feature> = got.features.iter().collect();
    for w in &want {
        let key = |f: &Feature| match (f.points.first(), w.points.first()) {
            (Some(a), Some(b)) => (a[0] - b[0]).hypot(a[1] - b[1]),
            (None, None) => 0.0,
            _ => f64::INFINITY,
        };
        let near = (0..free.len())
            .min_by(|&a, &b| key(free[a]).total_cmp(&key(free[b])))
            .expect("as many as wanted");
        let g = free.remove(near);
        if g.points.len() != w.points.len() || g.numbers.len() != w.numbers.len() {
            return Err(format!("got {g:?}\n      instead of {w:?}"));
        }
        for (g, w) in g.points.iter().flatten().zip(w.points.iter().flatten()) {
            let tol = tolerance(Unit::Length, size);
            if !within(g - w, tol) {
                return Err(format!(
                    "coordinate {g} instead of {w}: off by {:.2e}, allowed {tol:.2e}",
                    (g - w).abs()
                ));
            }
        }
        for (i, (g, w)) in g.numbers.iter().zip(&w.numbers).enumerate() {
            let tol = tolerance(w.1, w.0);
            if !within(g.0 - w.0, tol) && g.0.to_bits() != w.0.to_bits() {
                return Err(format!(
                    "number {i} ({:?}) is {} instead of {}: off by {:.2e}, allowed {tol:.2e}",
                    w.1,
                    g.0,
                    w.0,
                    (g.0 - w.0).abs()
                ));
            }
        }
    }
    Ok(())
}

/// NaN is within no tolerance.
fn within(difference: f64, tol: f64) -> bool {
    difference.abs() <= tol
}

fn fields_agree(
    claim: Claim,
    base: &Field,
    got: &Field,
    frame: &Frame,
    reach: usize,
) -> Result<(), String> {
    let inside = |f: &Field, x: i64, y: i64| {
        let r = reach as i64;
        x >= r && y >= r && x < f.w as i64 - r && y < f.h as i64 - r
    };
    let (mut to, mut from) = (
        std::collections::HashMap::new(),
        std::collections::HashMap::new(),
    );
    let mut compared = 0;
    for y in 0..got.h as i64 {
        for x in 0..got.w as i64 {
            let [bx, by] = frame.unmap([x as f64, y as f64]);
            let (bx, by) = (bx.round() as i64, by.round() as i64);
            if !inside(got, x, y) || !inside(base, bx, by) {
                continue;
            }
            compared += 1;
            let g = got.values[y as usize * got.w + x as usize];
            let b = base.values[by as usize * base.w + bx as usize];
            if base.unit == Unit::Label {
                let one_to_one = *to.entry(b.to_bits()).or_insert(g) == g
                    && *from.entry(g.to_bits()).or_insert(b) == b;
                if !one_to_one {
                    return Err(format!(
                        "pixel ({x}, {y}): region {g} is not region {b} renamed"
                    ));
                }
                continue;
            }
            let w = moved_number(frame, (b, base.unit));
            let tol = match claim {
                Exact => 0.0,
                Ulps(n) => f64::from(n) * ulp(w.abs().max(frame.offset.abs())),
                Px(t) => t,
                No(_) | Defect(_) => unreachable!("not a claim to check"),
            };
            if !within(g - w, tol) && g.to_bits() != w.to_bits() {
                return Err(format!(
                    "pixel ({x}, {y}) is {g} instead of {w}, allowed {tol:.2e}"
                ));
            }
        }
    }
    if compared == 0 {
        return Err("no pixel to compare".into());
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------
// Running
// ---------------------------------------------------------------------------------------

/// Run `f` on its own thread, so that a panic and a hang are both answers.
pub fn guarded(f: impl FnOnce() -> Reading + Send + 'static) -> Result<Reading, String> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let r = catch_unwind(AssertUnwindSafe(f)).map_err(|e| {
            let text = e.downcast_ref::<String>().map(String::as_str);
            let text = text.or(e.downcast_ref::<&str>().copied());
            format!("panicked: {}", text.unwrap_or("?"))
        });
        let _ = tx.send(r);
    });
    // Far above any case here, so a slow machine does not fail it.
    rx.recv_timeout(Duration::from_secs(60))
        .unwrap_or_else(|_| Err("still running after 60 s".into()))
}

/// Collects failures, so that one run shows every broken row.
#[derive(Default)]
pub struct Report(Vec<String>);

impl Report {
    pub fn note(&mut self, op: &str, case: &str, result: Result<(), String>) {
        if let Err(e) = result {
            self.0.push(format!("{op}, {case}:\n      {e}"));
        }
    }
    pub fn finish(self) {
        let n = self.0.len();
        assert!(
            n == 0,
            "{n} relations do not hold:\n  {}",
            self.0.join("\n  ")
        );
    }
}

// ---------------------------------------------------------------------------------------
// Operators on images
// ---------------------------------------------------------------------------------------

/// The largest value of a scene, and its steepest slope in levels per pixel: an edge of 100
/// levels that is 2.4 px wide.
const BRIGHTEST: f64 = 120.0;
const STEEPEST: f64 = 63.0;

/// A synthetic scene, defined on the whole plane.
pub struct Scene {
    pub w: usize,
    pub h: usize,
    /// Pixels of plain background on every side of the content.
    pub margin: usize,
    /// A pixel on the edge that the operators measure.
    pub on: (usize, usize),
    /// The intensity at `(x, y)`, for a pixel of size `px`. From 20 to 120, so that
    /// twice the value plus ten still fits 8 bits. The renderer rounds it.
    pub level: fn(f32, f32, f32) -> f32,
}

impl Scene {
    /// The content in `frame`, on a window of `w` by `h` pixels.
    pub fn render(&self, frame: &Frame, w: usize, h: usize) -> Image<f32> {
        let px = (1.0 / frame.scale) as f32;
        Image::from_fn(w, h, |x, y| {
            let [bx, by] = frame.unmap([x as f64, y as f64]);
            let v = (self.level)(bx as f32, by as f32, px).round();
            (f64::from(v) * frame.gain + frame.offset) as f32
        })
    }
}

/// An image of any pixel type, with padding between its rows.
#[derive(Debug, Clone)]
pub enum Pixels {
    U8(Vec<u8>),
    U16(Vec<u16>),
    F32(Vec<f32>),
}

#[derive(Debug, Clone)]
pub struct Raster {
    pub w: usize,
    pub h: usize,
    pub stride: usize,
    pub pixels: Pixels,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Depth {
    U8,
    U16,
    F32,
}

impl Raster {
    /// `img` stored as `depth`. The padding holds the largest value, or NaN: reading it shows.
    pub fn new(img: &Image<f32>, depth: Depth, padding: usize) -> Self {
        fn pad<T: Copy>(
            img: &Image<f32>,
            padding: usize,
            fill: T,
            to: impl Fn(f32) -> T,
        ) -> Vec<T> {
            let mut out = Vec::new();
            for row in img.data().chunks(img.width().max(1)) {
                out.extend(row.iter().map(|&v| to(v)));
                out.extend(std::iter::repeat_n(fill, padding));
            }
            out
        }
        let pixels = match depth {
            Depth::U8 => Pixels::U8(pad(img, padding, u8::MAX, |v| v as u8)),
            Depth::U16 => Pixels::U16(pad(img, padding, u16::MAX, |v| v as u16)),
            Depth::F32 => Pixels::F32(pad(img, padding, f32::NAN, |v| v)),
        };
        Raster {
            w: img.width(),
            h: img.height(),
            stride: img.width() + padding,
            pixels,
        }
    }

    /// The 8-bit view, for an operator that takes nothing else.
    pub fn u8(&self) -> ImageView<'_, u8> {
        match &self.pixels {
            Pixels::U8(d) => self.view(d),
            _ => panic!("the table gives this operator 8-bit images only"),
        }
    }

    pub fn view<'a, T>(&self, data: &'a [T]) -> ImageView<'a, T> {
        ImageView::from_slice(self.w, self.h, self.stride, data).expect("valid layout")
    }
}

/// Evaluate `$body` with `$v` bound to the raster's view in its own pixel type.
#[macro_export]
macro_rules! on_any_depth {
    ($raster:expr, |$v:ident| $body:expr) => {{
        let r = $raster;
        match &r.pixels {
            $crate::relations::Pixels::U8(d) => {
                let $v = r.view(d);
                $body
            }
            $crate::relations::Pixels::U16(d) => {
                let $v = r.view(d);
                $body
            }
            $crate::relations::Pixels::F32(d) => {
                let $v = r.view(d);
                $body
            }
        }
    }};
}

/// The columns of an image table, in order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ImageRelation {
    /// The content moves by whole pixels, up to 1900 px away and up to `reach` from the edge.
    Shift,
    /// The content is drawn at half and at twice its size.
    Scale,
    /// The image is transposed, and turned by a quarter.
    Turn,
    /// Every value is multiplied by 2⁻⁸ and 2⁸ (`f32`), or by 2 (`u8`). Thresholds follow.
    Gain,
    /// Every value grows by 10, and by 1000 where the pixel type allows.
    Offset,
    /// The same values as `u8`, `u16` and `f32`.
    Depth,
    /// Rows with padding between them.
    Stride,
    /// Images from 0×0 to 3×3 and one pixel wide: no panic, nothing non-finite.
    Tiny,
    /// A NaN, an infinity and `f32::MAX`. Far from the content it changes nothing beyond
    /// `reach`. On the content it is refused, or it leaves the result within a pixel.
    Poison,
}
pub use ImageRelation as I;
pub const IMAGE_RELATIONS: [ImageRelation; 9] = [
    I::Shift,
    I::Scale,
    I::Turn,
    I::Gain,
    I::Offset,
    I::Depth,
    I::Stride,
    I::Tiny,
    I::Poison,
];

/// One operator on an image: its name, its scene, how far around the content it reads, how
/// to run it on an image in a given frame, and one claim per [`ImageRelation`].
pub struct OnImage(
    pub &'static str,
    pub &'static Scene,
    pub usize,
    pub fn(&Raster, &Frame) -> Reading,
    pub [Claim; 9],
);

impl OnImage {
    fn depth(&self) -> Depth {
        // A row that takes 8-bit images only says so in its `Depth` cell.
        match self.4[I::Depth as usize] {
            No(why) if matches!(U8_ONLY, No(only) if only == why) => Depth::U8,
            _ => Depth::F32,
        }
    }

    fn run(&self, raster: Raster, frame: Frame) -> Result<Reading, String> {
        let op = self.3;
        guarded(move || op(&raster, &frame))
    }

    /// The operator on the scene in `frame`, on a window of `w` by `h`.
    fn on_scene(
        &self,
        frame: Frame,
        w: usize,
        h: usize,
        depth: Depth,
        padding: usize,
    ) -> Result<Reading, String> {
        self.run(
            Raster::new(&self.1.render(&frame, w, h), depth, padding),
            frame,
        )
    }

    /// Check one relation as `claim` states it.
    pub fn check(&self, relation: ImageRelation, claim: Claim, report: &mut Report) {
        let &OnImage(op, scene, reach, ..) = self;
        let (w, h, depth) = (scene.w, scene.h, self.depth());
        let base = match self.on_scene(STILL, w, h, depth, 0) {
            Ok(r) => r,
            Err(e) => return report.note(op, "the base case", Err(e)),
        };
        let mut compare =
            |case: &str, frame: Frame, w: usize, h: usize, depth: Depth, padding: usize| {
                let got = self.on_scene(frame, w, h, depth, padding);
                report.note(
                    op,
                    case,
                    got.and_then(|g| agree(claim, &base, &g, &frame, reach)),
                );
            };
        match relation {
            I::Shift => {
                for (dx, dy) in [(1, 0), (0, 1), (37, 11), (1900, 3)] {
                    let frame = Frame {
                        shift: [f64::from(dx), f64::from(dy)],
                        ..STILL
                    };
                    compare(
                        &format!("shifted by ({dx}, {dy})"),
                        frame,
                        w + dx as usize,
                        h + dy as usize,
                        depth,
                        0,
                    );
                }
                let cut = scene.margin.saturating_sub(reach);
                let frame = Frame {
                    shift: [-(cut as f64); 2],
                    ..STILL
                };
                compare(
                    &format!("{reach} px from every edge"),
                    frame,
                    w - 2 * cut,
                    h - 2 * cut,
                    depth,
                    0,
                );
            }
            I::Scale => {
                for s in [0.5, 2.0] {
                    let size = |n: usize| (n as f64 * s) as usize;
                    compare(
                        &format!("at {s} times the size"),
                        Frame { scale: s, ..STILL },
                        size(w),
                        size(h),
                        depth,
                        0,
                    );
                }
            }
            I::Turn => {
                compare(
                    "transposed",
                    Frame {
                        turn: Turn::Transpose,
                        ..STILL
                    },
                    h,
                    w,
                    depth,
                    0,
                );
                let quarter = Frame {
                    turn: Turn::Quarter,
                    shift: [h as f64 - 1.0, 0.0],
                    ..STILL
                };
                compare("turned by a quarter", quarter, h, w, depth, 0);
            }
            I::Gain => {
                let gains: &[f64] = if depth == Depth::U8 {
                    &[2.0]
                } else {
                    &[1.0 / 256.0, 256.0]
                };
                for &gain in gains {
                    compare(
                        &format!("times {gain}"),
                        Frame { gain, ..STILL },
                        w,
                        h,
                        depth,
                        0,
                    );
                }
            }
            I::Offset => {
                let offsets: &[f64] = if depth == Depth::U8 {
                    &[10.0]
                } else {
                    &[10.0, 1000.0]
                };
                for &offset in offsets {
                    compare(
                        &format!("plus {offset}"),
                        Frame { offset, ..STILL },
                        w,
                        h,
                        depth,
                        0,
                    );
                }
            }
            I::Depth => {
                compare("as u8", STILL, w, h, Depth::U8, 0);
                compare("as u16", STILL, w, h, Depth::U16, 0);
            }
            I::Stride => compare("with padded rows", STILL, w, h, depth, 7),
            I::Tiny => self.tiny(report),
            I::Poison => self.poison(claim, &base, report),
        }
    }

    fn tiny(&self, report: &mut Report) {
        for (w, h) in [
            (0, 0),
            (0, 5),
            (5, 0),
            (1, 1),
            (2, 2),
            (3, 3),
            (1, 7),
            (7, 1),
            (1, 64),
            (64, 1),
            (2, 64),
            (64, 2),
        ] {
            let img = Image::from_fn(w, h, |x, y| 20.0 + ((x * 37 + y * 53) % 100) as f32);
            let got = self.run(Raster::new(&img, self.depth(), 0), STILL);
            let result = got.and_then(|g| match g.first_non_finite() {
                Some(f) => Err(format!("a value that is not finite: {f}")),
                None => Ok(()),
            });
            report.note(self.0, &format!("on {w}x{h} pixels"), result);
        }
    }

    fn poison(&self, claim: Claim, base: &Reading, report: &mut Report) {
        let &OnImage(op, scene, reach, ..) = self;
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
            for (place, (px, py)) in [("far from", (5, 5)), ("on", scene.on)] {
                let mut img = scene.render(&STILL, scene.w, scene.h);
                img.data_mut()[py * scene.w + px] = bad;
                let got = self.run(Raster::new(&img, Depth::F32, 0), STILL);
                let result = got.and_then(|g| {
                    if let (Some(b), Some(f)) = (&base.field, &g.field) {
                        // A field may be bad within `reach` of the pixel and nowhere else.
                        let mut b = b.clone();
                        for (i, v) in f.values.iter().enumerate() {
                            if (i % f.w).abs_diff(px).max((i / f.w).abs_diff(py)) <= reach {
                                b.values[i] = *v;
                            }
                        }
                        return fields_agree(claim, &b, f, &STILL, 0);
                    }
                    if let Some(f) = g.first_non_finite() {
                        return Err(format!("a value that is not finite: {f}"));
                    }
                    // `f32::MAX` is a value: next to it, a finite result is an honest one.
                    if g.refused.is_some() || (place == "on" && (g.is_empty() || bad == f32::MAX)) {
                        return Ok(());
                    }
                    if place == "far from" {
                        return agree(claim, base, &g, &STILL, reach);
                    }
                    let stray = g.features.iter().find(|f| {
                        !base
                            .features
                            .iter()
                            .any(|b| match (f.points.first(), b.points.first()) {
                                (Some(f), Some(b)) => (f[0] - b[0]).hypot(f[1] - b[1]) <= 1.0,
                                _ => true,
                            })
                    });
                    stray.map_or(Ok(()), |f| {
                        Err(format!("a wrong result without a word: {f:?}"))
                    })
                });
                report.note(op, &format!("{bad} {place} the content"), result);
            }
        }
    }
}

/// Check every cell of an image table that makes a claim.
pub fn image_table(rows: &[OnImage]) {
    let mut report = Report::default();
    for row in rows {
        for (relation, claim) in IMAGE_RELATIONS.into_iter().zip(row.4) {
            if !matches!(claim, No(_) | Defect(_)) {
                row.check(relation, claim, &mut report);
            }
        }
    }
    report.finish();
}

/// Check a cell that the table marks as a defect, as if it claimed `claim`.
pub fn image_defect(rows: &[OnImage], op: &str, relation: ImageRelation, claim: Claim) {
    let row = rows.iter().find(|r| r.0 == op).expect("a row of that name");
    assert!(
        matches!(row.4[relation as usize], Defect(_)),
        "{op} is not marked as a defect"
    );
    let mut report = Report::default();
    row.check(relation, claim, &mut report);
    report.finish();
}

// ---------------------------------------------------------------------------------------
// Operators on points
// ---------------------------------------------------------------------------------------

/// The columns of a point table, in order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PointRelation {
    /// The points move by up to 8000 px. They lie on a grid of 2⁻⁸ px, so that `f32` holds
    /// the moved ones exactly and only the operator can lose precision.
    Shift,
    /// The points and every length of the config change unit, by 2⁻¹⁰ to 2¹⁰.
    Unit,
    /// The points alone grow and shrink, by 2⁻⁴ and 2⁵: 100 px to 6 px and 3200 px.
    Size,
    /// The points are transposed, and turned by a quarter.
    Turn,
    /// The points come in the opposite order.
    Reverse,
    /// One coordinate is NaN or infinite: refused, or nothing found.
    Poison,
}
pub use PointRelation as P;
pub const POINT_RELATIONS: [PointRelation; 6] =
    [P::Shift, P::Unit, P::Size, P::Turn, P::Reverse, P::Poison];

/// One operator on points: its name, its input, how to run it with the config's lengths in
/// a given unit, and one claim per [`PointRelation`].
pub struct OnPoints(
    pub &'static str,
    pub fn() -> Vec<Point2f>,
    pub fn(&[Point2f], f32) -> Reading,
    pub [Claim; 6],
);

impl OnPoints {
    pub fn check(&self, relation: PointRelation, claim: Claim, report: &mut Report) {
        let &OnPoints(op, points, run, _) = self;
        // On the grid of 2⁻⁸: see `PointRelation::Shift`.
        let grid = |v: f32| (v * 256.0).round() / 256.0;
        let pts: Vec<Point2f> = points()
            .iter()
            .map(|p| Point2f::new(grid(p.x), grid(p.y)))
            .collect();
        let base = {
            let pts = pts.clone();
            match guarded(move || run(&pts, 1.0)) {
                Ok(r) => r,
                Err(e) => return report.note(op, "the base case", Err(e)),
            }
        };
        let mut compare = |case: String, frame: Frame, unit: f32| {
            let mut moved: Vec<Point2f> = pts.iter().map(|p| frame.at(p.x, p.y)).collect();
            if frame.reversed {
                moved.reverse();
            }
            let got = guarded(move || run(&moved, unit));
            report.note(
                op,
                &case,
                got.and_then(|g| agree(claim, &base, &g, &frame, 0)),
            );
        };
        match relation {
            P::Shift => {
                for (dx, dy) in [
                    (3.0, 0.0),
                    (1000.0, 700.0),
                    (8000.0, -8000.0),
                    (-8000.0, 8000.0),
                ] {
                    compare(
                        format!("shifted by ({dx}, {dy})"),
                        Frame {
                            shift: [dx, dy],
                            ..STILL
                        },
                        1.0,
                    );
                }
            }
            P::Unit => {
                for exponent in [-10, -4, 5, 10] {
                    let scale = 2f64.powi(exponent);
                    compare(
                        format!("in units of 2^{exponent}"),
                        Frame { scale, ..STILL },
                        scale as f32,
                    );
                }
            }
            P::Size => {
                for exponent in [-4, 5] {
                    let scale = 2f64.powi(exponent);
                    compare(
                        format!("at {scale} times the size"),
                        Frame { scale, ..STILL },
                        1.0,
                    );
                }
            }
            P::Turn => {
                compare(
                    "transposed".into(),
                    Frame {
                        turn: Turn::Transpose,
                        ..STILL
                    },
                    1.0,
                );
                compare(
                    "turned by a quarter".into(),
                    Frame {
                        turn: Turn::Quarter,
                        ..STILL
                    },
                    1.0,
                );
            }
            P::Reverse => compare(
                "reversed".into(),
                Frame {
                    reversed: true,
                    ..STILL
                },
                1.0,
            ),
            P::Poison => {
                for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    for at in [0, pts.len() / 2, pts.len() - 1] {
                        let mut pts = pts.clone();
                        pts[at].y = bad;
                        let result = guarded(move || run(&pts, 1.0)).and_then(|g| {
                            if g.is_empty() {
                                Ok(())
                            } else {
                                Err(format!("an answer: {:?}", g.features.first()))
                            }
                        });
                        report.note(op, &format!("{bad} in point {at}"), result);
                    }
                }
            }
        }
    }
}

/// Check every cell of a point table that makes a claim.
pub fn point_table(rows: &[OnPoints]) {
    let mut report = Report::default();
    for row in rows {
        for (relation, claim) in POINT_RELATIONS.into_iter().zip(row.3) {
            if !matches!(claim, No(_) | Defect(_)) {
                row.check(relation, claim, &mut report);
            }
        }
    }
    report.finish();
}

/// Check a cell that the table marks as a defect, as if it claimed `claim`.
pub fn point_defect(rows: &[OnPoints], op: &str, relation: PointRelation, claim: Claim) {
    let row = rows.iter().find(|r| r.0 == op).expect("a row of that name");
    assert!(
        matches!(row.3[relation as usize], Defect(_)),
        "{op} is not marked as a defect"
    );
    let mut report = Report::default();
    row.check(relation, claim, &mut report);
    report.finish();
}

// ---------------------------------------------------------------------------------------
// Configs
// ---------------------------------------------------------------------------------------

/// One setting of an operator: its name, the operator with that setting, and what NaN, an
/// infinity and −1 must do.
pub struct Setting(pub &'static str, pub fn(f32) -> Reading, pub [Claim; 3]);

/// `Exact`: the operator refuses the value, or finds nothing. `No`: it takes the value, for
/// the reason given, and the result must still be finite.
pub fn settings(rows: &[Setting]) {
    check_settings(rows, false);
}

/// Check the cells of a table of settings that are marked as defects, as if they claimed
/// `Exact`.
pub fn setting_defects(rows: &[Setting]) {
    check_settings(rows, true);
}

fn check_settings(rows: &[Setting], defects: bool) {
    let mut report = Report::default();
    for &Setting(name, run, claims) in rows {
        for (bad, claim) in [f32::NAN, f32::INFINITY, -1.0].into_iter().zip(claims) {
            if matches!(claim, Defect(_)) != defects {
                continue;
            }
            let refuse = !matches!(claim, No(_));
            let result = guarded(move || run(bad)).and_then(|g| {
                if let Some(f) = g.first_non_finite() {
                    return Err(format!("a value that is not finite: {f}"));
                }
                if refuse && !g.is_empty() {
                    return Err(format!("an answer: {:?}", g.features.first()));
                }
                Ok(())
            });
            report.note(name, &format!("set to {bad}"), result);
        }
    }
    report.finish();
}

// ---------------------------------------------------------------------------------------
// Completeness
// ---------------------------------------------------------------------------------------

/// The public functions of every `pub mod` of a crate, as `module::function`: the lower-case
/// names that the module's `mod.rs` re-exports, and the functions it defines itself.
pub fn public_functions(src: &std::path::Path) -> Vec<String> {
    let read = |p: std::path::PathBuf| {
        std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{p:?}: {e}"))
    };
    let modules = |text: &str| -> Vec<String> {
        let names = text.lines().filter_map(|l| {
            l.trim()
                .strip_prefix("pub mod ")?
                .strip_suffix(';')
                .map(String::from)
        });
        names.collect()
    };
    let mut out = Vec::new();
    let mut open: Vec<String> = modules(&read(src.join("lib.rs")));
    while let Some(module) = open.pop() {
        let dir = src.join(module.replace("::", "/"));
        let file = if dir.join("mod.rs").exists() {
            dir.join("mod.rs")
        } else {
            dir.with_extension("rs")
        };
        let text = read(file);
        let text = text.split("#[cfg(test)]").next().unwrap_or_default();
        open.extend(modules(text).into_iter().map(|m| format!("{module}::{m}")));
        let uses = text
            .split("\npub use ")
            .skip(1)
            .filter_map(|u| u.split(';').next());
        let exported = uses.flat_map(|u| {
            let names = u.rsplit_once("::").map_or(u, |(_, names)| names);
            names
                .split([',', '{', '}', ' ', '\n'])
                .map(str::to_owned)
                .collect::<Vec<_>>()
        });
        let own = text
            .split("\npub fn ")
            .skip(1)
            .filter_map(|f| f.split(['(', '<']).next().map(str::to_owned));
        let functions = exported
            .chain(own)
            .filter(|n| n.starts_with(|c: char| c.is_ascii_lowercase()));
        out.extend(functions.map(|f| format!("{module}::{f}")));
        out.push(format!("{module}::"));
    }
    out.sort();
    out.dedup();
    out
}

/// Every public module, and every public function, must be the start of a row's name.
pub fn assert_complete(src: &std::path::Path, rows: &[&str]) {
    let covers = |wanted: &str, row: &str| {
        row.strip_prefix(wanted).is_some_and(|rest| {
            wanted.ends_with("::") || !rest.starts_with(|c: char| c.is_alphanumeric() || c == '_')
        })
    };
    let missing: Vec<String> = public_functions(src)
        .into_iter()
        .filter(|f| !rows.iter().any(|r| covers(f, r)))
        .collect();
    assert!(missing.is_empty(), "no row for: {}", missing.join(", "));
}
