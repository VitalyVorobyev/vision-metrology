//! Anti-aliased overlay rendering and image I/O helpers for `gen_showcase`.

#![allow(dead_code)]

use std::path::Path;

use anyhow::{Context, Result};
use image::{ImageReader, Rgb, RgbImage};
use vision_metrology::prelude::*;

pub const GREEN: [u8; 3] = [61, 220, 132];
pub const CYAN: [u8; 3] = [51, 198, 227];
pub const AMBER: [u8; 3] = [242, 169, 61];
pub const ROSE: [u8; 3] = [255, 107, 107];
pub const BLUE: [u8; 3] = [91, 157, 255];
pub const WHITE: [u8; 3] = [238, 244, 251];
pub const BG_DARK: Rgb<u8> = Rgb([11, 20, 38]);

/// Loaded RGB photograph paired with BT.601 luma `Image<u8>`.
pub struct Photo {
    pub rgb: RgbImage,
    pub luma: Image<u8>,
}

/// Load a PNG from `docs/assets/sources/<name>` into RGB + `Image<u8>` luma.
pub fn load_source(name: &str) -> Result<Photo> {
    let path = Path::new("docs/assets/sources").join(name);
    let dyn_img = ImageReader::open(&path)
        .with_context(|| format!("opening {}", path.display()))?
        .decode()
        .with_context(|| format!("decoding {}", path.display()))?;
    let rgb = dyn_img.to_rgb8();
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    let mut luma_buf = Vec::with_capacity(w * h);
    for p in rgb.pixels() {
        let y = (0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2]))
            .round()
            .clamp(0.0, 255.0) as u8;
        luma_buf.push(y);
    }
    let luma = Image::from_vec(w, h, luma_buf).context("building luma Image<u8>")?;
    Ok(Photo { rgb, luma })
}

/// Save an `RgbImage` into `docs/assets/<name>`.
pub fn save_asset(img: &RgbImage, name: &str) -> Result<()> {
    let path = Path::new("docs/assets").join(name);
    img.save(&path)
        .with_context(|| format!("saving {}", path.display()))?;
    println!(
        "  wrote {} ({}x{})",
        path.display(),
        img.width(),
        img.height()
    );
    Ok(())
}

/// Dim a copy of an RGB photo by `gain` (e.g. `0.55`) so colorful overlays pop.
pub fn dimmed(src: &RgbImage, gain: f32) -> RgbImage {
    let mut out = src.clone();
    for p in out.pixels_mut() {
        p[0] = (f32::from(p[0]) * gain).round().clamp(0.0, 255.0) as u8;
        p[1] = (f32::from(p[1]) * gain).round().clamp(0.0, 255.0) as u8;
        p[2] = (f32::from(p[2]) * gain).round().clamp(0.0, 255.0) as u8;
    }
    out
}

/// Convert grayscale `Image<u8>` into an `RgbImage`.
pub fn gray_to_rgb(img: &Image<u8>) -> RgbImage {
    let (w, h) = (img.width() as u32, img.height() as u32);
    let mut out = RgbImage::new(w, h);
    let v = img.as_view();
    for y in 0..h {
        let row = v.row(y as usize);
        for x in 0..w {
            let g = row[x as usize];
            out.put_pixel(x, y, Rgb([g, g, g]));
        }
    }
    out
}

/// Blend an `rgb` pixel at integer `(x, y)` with `alpha` in `[0, 1]`.
pub fn blend_px(canvas: &mut RgbImage, x: i32, y: i32, color: [u8; 3], alpha: f32) {
    if alpha <= 0.0 || x < 0 || y < 0 || x >= canvas.width() as i32 || y >= canvas.height() as i32 {
        return;
    }
    let a = alpha.clamp(0.0, 1.0);
    let px = canvas.get_pixel_mut(x as u32, y as u32);
    for c in 0..3 {
        let v = (1.0 - a) * f32::from(px[c]) + a * f32::from(color[c]);
        px[c] = v.round().clamp(0.0, 255.0) as u8;
    }
}

/// Anti-aliased line segment with soft edge feathering.
pub fn aa_line(
    canvas: &mut RgbImage,
    p0: Point2f,
    p1: Point2f,
    thickness: f32,
    color: [u8; 3],
    alpha: f32,
) {
    let (dx, dy) = (p1.x - p0.x, p1.y - p0.y);
    let len2 = dx * dx + dy * dy;
    let half = (thickness * 0.5).max(0.5);
    let pad = (half + 1.5).ceil() as i32;
    let min_x = p0.x.min(p1.x).floor() as i32 - pad;
    let max_x = p0.x.max(p1.x).ceil() as i32 + pad;
    let min_y = p0.y.min(p1.y).floor() as i32 - pad;
    let max_y = p0.y.max(p1.y).ceil() as i32 + pad;
    let min_x = min_x.max(0);
    let min_y = min_y.max(0);
    let max_x = max_x.min(canvas.width() as i32 - 1);
    let max_y = max_y.min(canvas.height() as i32 - 1);

    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let px = x as f32 - p0.x;
            let py = y as f32 - p0.y;
            let t = if len2 > 1e-6 {
                ((px * dx + py * dy) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let cx = p0.x + t * dx - x as f32;
            let cy = p0.y + t * dy - y as f32;
            let dist = (cx * cx + cy * cy).sqrt();
            let cov = (half + 0.6 - dist).clamp(0.0, 1.0);
            if cov > 0.0 {
                blend_px(canvas, x, y, color, alpha * cov);
            }
        }
    }
}

/// Anti-aliased polyline.
pub fn aa_polyline(
    canvas: &mut RgbImage,
    pts: &[Point2f],
    closed: bool,
    thickness: f32,
    color: [u8; 3],
    alpha: f32,
) {
    if pts.len() < 2 {
        return;
    }
    for win in pts.windows(2) {
        aa_line(canvas, win[0], win[1], thickness, color, alpha);
    }
    if closed {
        aa_line(canvas, pts[pts.len() - 1], pts[0], thickness, color, alpha);
    }
}

/// Anti-aliased dashed line.
pub fn aa_dashed_line(
    canvas: &mut RgbImage,
    p0: Point2f,
    p1: Point2f,
    dash_px: f32,
    thickness: f32,
    color: [u8; 3],
    alpha: f32,
) {
    let total = (p1 - p0).norm();
    if total < 1e-3 {
        return;
    }
    let dir = (p1 - p0) / total;
    let step = dash_px * 1.8;
    let mut s = 0.0;
    while s < total {
        let e = (s + dash_px).min(total);
        aa_line(canvas, p0 + dir * s, p0 + dir * e, thickness, color, alpha);
        s += step;
    }
}

/// Anti-aliased circular arc or full circle (`sweep_rad = 2*PI`).
#[allow(clippy::too_many_arguments)]
pub fn aa_arc(
    canvas: &mut RgbImage,
    center: Point2f,
    radius: f32,
    start_angle: f32,
    sweep_angle: f32,
    thickness: f32,
    color: [u8; 3],
    alpha: f32,
) {
    let steps = ((radius * sweep_angle.abs()) / 3.0)
        .ceil()
        .clamp(16.0, 360.0) as usize;
    let mut prev = Point2f::new(
        center.x + radius * start_angle.cos(),
        center.y + radius * start_angle.sin(),
    );
    for i in 1..=steps {
        let a = start_angle + sweep_angle * (i as f32 / steps as f32);
        let cur = Point2f::new(center.x + radius * a.cos(), center.y + radius * a.sin());
        aa_line(canvas, prev, cur, thickness, color, alpha);
        prev = cur;
    }
}

/// Filled anti-aliased disc marker.
pub fn aa_disc(canvas: &mut RgbImage, center: Point2f, radius: f32, color: [u8; 3], alpha: f32) {
    let pad = (radius + 1.5).ceil() as i32;
    let min_x = (center.x.floor() as i32 - pad).max(0);
    let max_x = (center.x.ceil() as i32 + pad).min(canvas.width() as i32 - 1);
    let min_y = (center.y.floor() as i32 - pad).max(0);
    let max_y = (center.y.ceil() as i32 + pad).min(canvas.height() as i32 - 1);
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let d = ((x as f32 - center.x).powi(2) + (y as f32 - center.y).powi(2)).sqrt();
            let cov = (radius + 0.6 - d).clamp(0.0, 1.0);
            if cov > 0.0 {
                blend_px(canvas, x, y, color, alpha * cov);
            }
        }
    }
}

/// Crosshair marker at subpixel position.
pub fn aa_cross(canvas: &mut RgbImage, c: Point2f, arm: f32, thickness: f32, color: [u8; 3]) {
    aa_line(
        canvas,
        Point2f::new(c.x - arm, c.y),
        Point2f::new(c.x + arm, c.y),
        thickness,
        color,
        0.95,
    );
    aa_line(
        canvas,
        Point2f::new(c.x, c.y - arm),
        Point2f::new(c.x, c.y + arm),
        thickness,
        color,
        0.95,
    );
}

/// Draw a dark translucent rectangle badge for captions / callouts.
pub fn fill_rect_alpha(
    canvas: &mut RgbImage,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    color: [u8; 3],
    alpha: f32,
) {
    let x0 = x.max(0);
    let y0 = y.max(0);
    let x1 = (x + w).min(canvas.width() as i32);
    let y1 = (y + h).min(canvas.height() as i32);
    for py in y0..y1 {
        for px in x0..x1 {
            blend_px(canvas, px, py, color, alpha);
        }
    }
}

/// Blit `src` cropped rectangle `(sx, sy, sw, sh)` zoomed by integer `zoom` at `(dx, dy)`.
#[allow(clippy::too_many_arguments)]
pub fn blit_zoom_inset(
    dst: &mut RgbImage,
    src: &RgbImage,
    sx: i32,
    sy: i32,
    sw: usize,
    sh: usize,
    dx: i32,
    dy: i32,
    zoom: usize,
    border: [u8; 3],
) {
    let pw = sw * zoom;
    let ph = sh * zoom;
    for y in 0..ph {
        for x in 0..pw {
            let ux = (sx + (x / zoom) as i32).clamp(0, src.width() as i32 - 1) as u32;
            let uy = (sy + (y / zoom) as i32).clamp(0, src.height() as i32 - 1) as u32;
            let tx = dx + x as i32;
            let ty = dy + y as i32;
            if tx >= 0 && ty >= 0 && tx < dst.width() as i32 && ty < dst.height() as i32 {
                dst.put_pixel(tx as u32, ty as u32, *src.get_pixel(ux, uy));
            }
        }
    }
    let tl = Point2f::new(dx as f32, dy as f32);
    let tr = Point2f::new((dx + pw as i32) as f32, dy as f32);
    let br = Point2f::new((dx + pw as i32) as f32, (dy + ph as i32) as f32);
    let bl = Point2f::new(dx as f32, (dy + ph as i32) as f32);
    aa_polyline(dst, &[tl, tr, br, bl], true, 2.0, border, 0.95);
}

/// Clean 5×7 glyph bitmap for readable scaled badges and panel titles.
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x08],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '>' => [0x10, 0x08, 0x04, 0x02, 0x04, 0x08, 0x10],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        ' ' => [0x00; 7],
        _ => [0x00; 7],
    }
}

/// Draw scaled uppercase ASCII text with a dark drop shadow.
pub fn draw_text(canvas: &mut RgbImage, x: i32, y: i32, text: &str, scale: u32, color: [u8; 3]) {
    let s = scale.max(1) as i32;
    let mut cx = x;
    for raw in text.chars() {
        let ch = raw.to_ascii_uppercase();
        let rows = glyph_5x7(ch);
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (bits & (1 << (4 - rx))) != 0 {
                    for sy in 0..s {
                        for sx in 0..s {
                            let px = cx + rx * s + sx;
                            let py = y + ry as i32 * s + sy;
                            blend_px(canvas, px + 1, py + 1, [6, 10, 20], 0.85);
                            blend_px(canvas, px, py, color, 0.98);
                        }
                    }
                }
            }
        }
        cx += 6 * s;
    }
}

/// Draw a dark rounded-style badge pill with scaled label text.
pub fn draw_pill(canvas: &mut RgbImage, x: i32, y: i32, text: &str, scale: u32, color: [u8; 3]) {
    let s = scale.max(1) as i32;
    let pad_x = 6 * s;
    let pad_y = 4 * s;
    let tw = (text.chars().count() as i32) * 6 * s - s;
    let th = 7 * s;
    let w = tw + 2 * pad_x;
    let h = th + 2 * pad_y;
    fill_rect_alpha(canvas, x, y, w, h, [8, 14, 28], 0.84);
    let p0 = Point2f::new(x as f32, y as f32);
    let p1 = Point2f::new((x + w) as f32, y as f32);
    let p2 = Point2f::new((x + w) as f32, (y + h) as f32);
    let p3 = Point2f::new(x as f32, (y + h) as f32);
    aa_polyline(canvas, &[p0, p1, p2, p3], true, 1.2, color, 0.7);
    draw_text(canvas, x + pad_x, y + pad_y, text, scale, color);
}
