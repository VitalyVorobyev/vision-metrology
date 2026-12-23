//! The relations that `tests/invariance.rs` checks, and the two kinds of table row they are
//! checked on: an operator on an image ([`OnImage`]) and an operator on points ([`OnPoints`]).
//!
//! A row runs its operator on a base input and on the same input moved by a [`Frame`]. The
//! operator returns a [`Reading`]; the base reading, moved by the same frame, must be the
//! reading of the moved input. A [`Claim`] says how closely, or why it is not so.
#![allow(dead_code)] // `vm-primitives` and `vision-metrology` use different halves.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use vm_primitives::{Image, ImageView, Point2f, Vec2f};

#[path = "relations/complete.rs"]
mod complete;
#[macro_use]
#[path = "relations/images.rs"]
mod images;
#[path = "relations/points.rs"]
mod points;
#[path = "relations/settings.rs"]
mod settings;
pub use {ImageRelation as I, PointRelation as P};
pub use {complete::*, images::*, points::*, settings::*};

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
    /// It does not hold, or does not arise, by design. The reason is in the operator's
    /// documentation, or follows from its definition or from how the row builds its input.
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

/// Run `f` on its own thread, so that a panic and a hang are both answers. After a hang
/// nothing more is run: the first one is the finding, and every other would wait as long.
pub fn guarded(f: impl FnOnce() -> Reading + Send + 'static) -> Result<Reading, String> {
    static HUNG: AtomicBool = AtomicBool::new(false);
    if HUNG.load(Ordering::Relaxed) {
        return Err("not run, because another case hangs".into());
    }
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
    rx.recv_timeout(Duration::from_secs(30))
        .unwrap_or_else(|_| {
            HUNG.store(true, Ordering::Relaxed);
            Err("HANGS: still running after 30 s".into())
        })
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
