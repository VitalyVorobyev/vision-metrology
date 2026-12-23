//! Operators on images: scenes, rasters of every pixel type, and the rows of an image table.

use super::*;

/// The largest value of a scene, and its steepest slope in levels per pixel: an edge of 100
/// levels that is 2.4 px wide.
pub(super) const BRIGHTEST: f64 = 120.0;
pub(super) const STEEPEST: f64 = 63.0;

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
    /// Every value grows by 10, and by 1000 and −1000 in `f32`: the last makes all negative.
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

/// Does the relation move the content against the window's border?
fn moves_window(relation: ImageRelation) -> bool {
    !matches!(relation, I::Shift | I::Scale | I::Poison)
}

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
                // Where the window moves with the content, its border does too.
                let reach = if moves_window(relation) { 0 } else { reach };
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
                    &[10.0, 1000.0, -1000.0]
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
                // Values that 8 bits do not hold. Times 256 fills the range, and times 4 is
                // lost also by an operator that keeps the high byte.
                for gain in [4.0, 256.0] {
                    compare(
                        &format!("as u16, times {gain}"),
                        Frame { gain, ..STILL },
                        w,
                        h,
                        Depth::U16,
                        0,
                    );
                }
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
