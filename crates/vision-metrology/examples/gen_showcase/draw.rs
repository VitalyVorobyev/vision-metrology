//! Figures for `gen_showcase`: a scaled crop of a photo with anti-aliased overlays drawn
//! in the photo's own pixel coordinates.
//!
//! Every figure uses the same colours: [`CYAN`] for what the caller supplies, [`GREEN`]
//! for the result, [`AMBER`] for measured points and secondary results, [`ROSE`] for what
//! was rejected, missed, false or excluded, and [`WHITE`] for a reference drawn beside the result.
//! Figures carry no text; the captions explain them.

use std::path::Path;

use anyhow::{Context, Result};
use image::imageops::{self, FilterType};
use image::{Rgb, RgbImage};
use vision_metrology::prelude::*;

pub const GREEN: [u8; 3] = [61, 220, 132];
pub const CYAN: [u8; 3] = [51, 198, 227];
pub const AMBER: [u8; 3] = [242, 169, 61];
pub const ROSE: [u8; 3] = [255, 107, 107];
pub const VIOLET: [u8; 3] = [196, 130, 255];
pub const WHITE: [u8; 3] = [255, 255, 255];
pub const BACKGROUND: Rgb<u8> = Rgb([11, 20, 38]);

/// Every showcase image has this size, so the README grid lines up.
pub const WIDTH: u32 = 960;
pub const HEIGHT: u32 = 640;

/// Save `img` as `docs/assets/<name>`.
pub fn save_asset(img: &RgbImage, name: &str) -> Result<()> {
    anyhow::ensure!(img.dimensions() == (WIDTH, HEIGHT), "{name} is not 3:2");
    let path = Path::new("docs/assets").join(name);
    img.save(&path)
        .with_context(|| format!("saving {}", path.display()))?;
    println!("  wrote {}", path.display());
    Ok(())
}

/// Convert a grayscale image to RGB, with `gain` applied for display.
pub fn gray_to_rgb(img: &Image<u8>, gain: f32) -> RgbImage {
    let v = img.as_view();
    RgbImage::from_fn(img.width() as u32, img.height() as u32, |x, y| {
        let g = (f32::from(v.row(y as usize)[x as usize]) * gain).min(255.0) as u8;
        Rgb([g, g, g])
    })
}

/// Four half-size panels: top left, top right, bottom left, bottom right.
pub fn grid(panels: [&Figure; 4]) -> RgbImage {
    let mut out = RgbImage::from_pixel(WIDTH, HEIGHT, BACKGROUND);
    for (i, panel) in panels.into_iter().enumerate() {
        let (x, y) = (i as u32 % 2 * (WIDTH / 2), i as u32 / 2 * (HEIGHT / 2));
        imageops::replace(&mut out, &panel.canvas, i64::from(x), i64::from(y));
    }
    // A thin cross separates the panels.
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            if x.abs_diff(WIDTH / 2) < 2 || y.abs_diff(HEIGHT / 2) < 2 {
                out.put_pixel(x, y, BACKGROUND);
            }
        }
    }
    out
}

/// A crop of a photo, enlarged. All coordinates and radii below are in source pixels;
/// line thicknesses are in output pixels.
pub struct Figure {
    pub canvas: RgbImage,
    origin: Vec2f,
    scale: f32,
}

impl Figure {
    /// The `size.0 / scale` wide crop of `src` whose top-left pixel is `(x, y)`, with its
    /// brightness multiplied by `gain` so that overlays stand out.
    pub fn new(
        src: &RgbImage,
        (x, y): (u32, u32),
        scale: f32,
        gain: f32,
        size: (u32, u32),
    ) -> Self {
        let w = (size.0 as f32 / scale).round() as u32;
        let h = (size.1 as f32 / scale).round() as u32;
        assert!(
            x + w <= src.width() && y + h <= src.height(),
            "crop leaves the photo"
        );
        let crop = imageops::crop_imm(src, x, y, w, h).to_image();
        let mut canvas = if scale == 1.0 {
            crop
        } else {
            imageops::resize(&crop, size.0, size.1, FilterType::CatmullRom)
        };
        for v in canvas.iter_mut() {
            *v = (f32::from(*v) * gain) as u8;
        }
        Self {
            canvas,
            origin: Vec2f::new(x as f32, y as f32),
            scale,
        }
    }

    /// Source pixel centres to output pixel centres.
    fn map(&self, p: Point2f) -> Point2f {
        let half = Vec2f::new(0.5, 0.5);
        Point2f::from((p - self.origin + half).coords * self.scale - half)
    }

    pub fn line(&mut self, a: Point2f, b: Point2f, thickness: f32, color: [u8; 3]) {
        let (a, b) = (self.map(a), self.map(b));
        stroke(&mut self.canvas, a, b, thickness, color);
    }

    pub fn polyline(&mut self, points: &[Point2f], thickness: f32, color: [u8; 3]) {
        for pair in points.windows(2) {
            self.line(pair[0], pair[1], thickness, color);
        }
    }

    pub fn polygon(&mut self, corners: &[Point2f], thickness: f32, color: [u8; 3]) {
        self.polyline(corners, thickness, color);
        if let [first, .., last] = corners {
            self.line(*last, *first, thickness, color);
        }
    }

    pub fn rect(&mut self, r: Rect2f, thickness: f32, color: [u8; 3]) {
        let (x1, y1) = (r.x + r.width, r.y + r.height);
        let corners = [(r.x, r.y), (x1, r.y), (x1, y1), (r.x, y1)];
        self.polygon(&corners.map(|(x, y)| Point2f::new(x, y)), thickness, color);
    }

    /// A line with an arrow head at both ends.
    pub fn arrow(&mut self, a: Point2f, b: Point2f, color: [u8; 3]) {
        self.line(a, b, 2.4, color);
        let along = (b - a).normalize() * (13.5 / self.scale);
        let across = Vec2f::new(-along.y, along.x) * 0.45;
        for (tip, back) in [(a, along), (b, -along)] {
            for side in [across, -across] {
                self.line(tip, tip + back + side, 2.4, color);
            }
        }
    }

    /// Dashes of `dash` output pixels.
    pub fn dashed(&mut self, a: Point2f, b: Point2f, dash: f32, thickness: f32, color: [u8; 3]) {
        let n = ((b - a).norm() * self.scale / (2.0 * dash)).ceil().max(1.0);
        for i in 0..n as usize {
            let at = |t: f32| a + (b - a) * ((i as f32 + t) / n);
            self.line(at(0.0), at(0.5), thickness, color);
        }
    }

    pub fn arc(
        &mut self,
        circle: &Circle2f,
        start: f32,
        sweep: f32,
        thickness: f32,
        color: [u8; 3],
    ) {
        let n = (circle.radius * self.scale * sweep.abs() / 3.0)
            .ceil()
            .max(8.0) as usize;
        let points: Vec<Point2f> = (0..=n)
            .map(|i| {
                let (sin, cos) = (start + sweep * i as f32 / n as f32).sin_cos();
                circle.center + Vec2f::new(cos, sin) * circle.radius
            })
            .collect();
        self.polyline(&points, thickness, color);
    }

    /// A filled dot with a radius in output pixels.
    pub fn dot(&mut self, p: Point2f, radius: f32, color: [u8; 3]) {
        let p = self.map(p);
        stroke(&mut self.canvas, p, p, 2.0 * radius, color);
    }

    /// A cross with an arm length in output pixels.
    pub fn cross(&mut self, p: Point2f, arm: f32, thickness: f32, color: [u8; 3]) {
        let p = self.map(p);
        for d in [Vec2f::new(arm, 0.0), Vec2f::new(0.0, arm)] {
            stroke(&mut self.canvas, p - d, p + d, thickness, color);
        }
    }

    /// Diagonal hatching over `r`.
    pub fn hatch(&mut self, r: Rect2f, color: [u8; 3]) {
        let (a, b) = (
            self.map(Point2f::new(r.x, r.y)),
            self.map(Point2f::new(r.x + r.width, r.y + r.height)),
        );
        for y in a.y.max(0.0) as u32..(b.y as u32).min(self.canvas.height()) {
            for x in a.x.max(0.0) as u32..(b.x as u32).min(self.canvas.width()) {
                let alpha = if (x + y) % 12 < 3 { 0.9 } else { 0.35 };
                blend(&mut self.canvas, x, y, color, alpha);
            }
        }
    }
}

fn blend(canvas: &mut RgbImage, x: u32, y: u32, color: [u8; 3], alpha: f32) {
    let px = canvas.get_pixel_mut(x, y);
    for (v, c) in px.0.iter_mut().zip(color) {
        *v = ((1.0 - alpha) * f32::from(*v) + alpha * f32::from(c)).round() as u8;
    }
}

/// An anti-aliased line with round ends, in output pixels.
fn stroke(canvas: &mut RgbImage, a: Point2f, b: Point2f, thickness: f32, color: [u8; 3]) {
    let half = (0.5 * thickness).max(0.5);
    let pad = half + 1.0;
    let range = |u: f32, v: f32, n: u32| {
        let lo = (u.min(v) - pad).floor().max(0.0) as u32;
        let hi = (u.max(v) + pad).ceil().min(n as f32 - 1.0);
        lo..(hi + 1.0).max(0.0) as u32
    };
    let d = b - a;
    let len2 = d.norm_squared();
    for y in range(a.y, b.y, canvas.height()) {
        for x in range(a.x, b.x, canvas.width()) {
            let p = Point2f::new(x as f32, y as f32);
            let t = if len2 > 0.0 {
                ((p - a).dot(&d) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let coverage = (half + 0.5 - (p - (a + d * t)).norm()).clamp(0.0, 1.0);
            if coverage > 0.0 {
                blend(canvas, x, y, color, coverage);
            }
        }
    }
}
