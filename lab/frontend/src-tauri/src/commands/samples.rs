//! Deterministic synthetic metrology sample suite (`load_samples`).
//!
//! Produces six realistic-contrast synthetic PNGs so the Lab works out of the box
//! for teaching, matching, caliper measurement, motion tracking, laser extraction,
//! and shape/contour/filter inspection — with zero external files and zero RNG.

use std::io::Cursor;

use crate::error::{AppError, AppResult};
use crate::state::AppState;
use crate::types::ImageOut;

fn encode_gray_png(w: usize, h: usize, data: Vec<u8>) -> AppResult<Vec<u8>> {
    let img = image::GrayImage::from_raw(w as u32, h as u32, data)
        .ok_or_else(|| AppError("invalid sample buffer dimensions".to_string()))?;
    let mut buf = Vec::new();
    img.write_to(&mut Cursor::new(&mut buf), image::ImageFormat::Png)?;
    Ok(buf)
}

fn aa_step(signed_inside: f32) -> f32 {
    (signed_inside + 0.5).clamp(0.0, 1.0)
}

fn render_flange(
    cx: f32,
    cy: f32,
    angle_rad: f32,
    grad_bias: f32,
    scale: f32,
) -> AppResult<Vec<u8>> {
    let (w, h) = (256, 256);
    let mut data = vec![0u8; w * h];
    let (ca, sa) = (angle_rad.cos(), angle_rad.sin());
    let inv_s = 1.0 / scale;
    for y in 0..h {
        for x in 0..w {
            let px = x as f32 - cx;
            let py = y as f32 - cy;
            // Transform into flange-local coordinates.
            let lx = (px * ca + py * sa) * inv_s;
            let ly = (-px * sa + py * ca) * inv_s;
            let r = lx.hypot(ly);

            // Outer disc (R=72), minus bore (R=26), minus 4 bolt holes (R=10 at R_orb=50).
            let mut sd = 72.0 - r;
            sd = sd.min(r - 26.0);
            for (hx, hy) in [(50.0, 0.0), (-50.0, 0.0), (0.0, 50.0), (0.0, -50.0)] {
                let d_hole = (lx - hx).hypot(ly - hy);
                sd = sd.min(d_hole - 10.0);
            }
            // Keyway notch at the top of the flange (breaks 90-degree symmetry).
            let notch_dx = 9.0 - lx.abs();
            let notch_dy = (-54.0 - ly).min(ly + 76.0);
            let in_notch = notch_dx.min(notch_dy);
            sd = sd.min(-in_notch);

            let fg = aa_step(sd * scale);
            let bg =
                30.0 + grad_bias * ((x as f32 / w as f32) * 28.0 + (y as f32 / h as f32) * 16.0);
            let val =
                bg * (1.0 - fg) + (212.0 + grad_bias * 12.0 * (x as f32 / w as f32 - 0.5)) * fg;
            data[y * w + x] = val.round().clamp(0.0, 255.0) as u8;
        }
    }
    encode_gray_png(w, h, data)
}

fn hash01(ix: i64, iy: i64) -> f64 {
    let mut h = (ix.wrapping_mul(374_761_393)).wrapping_add(iy.wrapping_mul(668_265_263)) as u64;
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0xFFFF) as f64 / 65535.0
}

fn value_noise(x: f64, y: f64, cell: f64) -> f64 {
    let (gx, gy) = (x / cell, y / cell);
    let (x0, y0) = (gx.floor() as i64, gy.floor() as i64);
    let (fx, fy) = (gx - x0 as f64, gy - y0 as f64);
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);
    let a = hash01(x0, y0) * (1.0 - sx) + hash01(x0 + 1, y0) * sx;
    let b = hash01(x0, y0 + 1) * (1.0 - sx) + hash01(x0 + 1, y0 + 1) * sx;
    a * (1.0 - sy) + b * sy
}

fn render_texture(dx: f64, dy: f64) -> AppResult<Vec<u8>> {
    let (w, h) = (160, 160);
    let mut data = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let sx = x as f64 - dx;
            let sy = y as f64 - dy;
            let v = 128.0
                + 90.0 * (value_noise(sx, sy, 9.0) - 0.5)
                + 40.0 * (value_noise(sx, sy, 2.5) - 0.5);
            data[y * w + x] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
    encode_gray_png(w, h, data)
}

fn render_laser_stripe() -> AppResult<Vec<u8>> {
    let (w, h) = (256, 192);
    let mut data = vec![0u8; w * h];
    let sigma = 2.2_f32;
    let inv2s2 = 1.0 / (2.0 * sigma * sigma);
    for x in 0..w {
        let xf = x as f32;
        let bump = if (100..156).contains(&x) {
            let t0 = ((xf - 100.0) / 4.0).clamp(0.0, 1.0);
            let t1 = ((156.0 - xf) / 4.0).clamp(0.0, 1.0);
            -14.0 * t0.min(t1)
        } else {
            0.0
        };
        let yc = 96.0 + 18.0 * (xf / 38.0).sin() + 6.0 * (xf / 19.0).cos() + bump;
        for y in 0..h {
            let dy = y as f32 - yc;
            let stripe = 212.0 * (-dy * dy * inv2s2).exp();
            let bg = 18.0 + 4.0 * (xf * 0.12).sin() * (y as f32 * 0.12).cos();
            data[y * w + x] = (bg + stripe).round().clamp(0.0, 255.0) as u8;
        }
    }
    encode_gray_png(w, h, data)
}

fn render_shapes() -> AppResult<Vec<u8>> {
    let (w, h) = (256, 256);
    let mut data = vec![0u8; w * h];
    let angle = 0.45_f32;
    let (ca, sa) = (angle.cos(), angle.sin());
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f32, y as f32);
            // Rectangle (30..108, 36..96)
            let rect_sd = (fx - 30.0).min(108.0 - fx).min(fy - 36.0).min(96.0 - fy);
            // Tilted ellipse around (184, 74)
            let ex = (fx - 184.0) * ca + (fy - 74.0) * sa;
            let ey = -(fx - 184.0) * sa + (fy - 74.0) * ca;
            let norm_r = ((ex / 38.0).powi(2) + (ey / 20.0).powi(2)).sqrt();
            let ell_sd = (1.0 - norm_r) * 24.0;
            // Ring around (78, 182)
            let cr = (fx - 78.0).hypot(fy - 182.0);
            let ring_sd = (36.0 - cr).min(cr - 14.0);
            // Parallel diagonal gauge bars near (184, 184)
            let bx = (fx - 184.0) * 0.94 + (fy - 184.0) * 0.34;
            let by = -(fx - 184.0) * 0.34 + (fy - 184.0) * 0.94;
            let mut bars_sd = -10.0_f32;
            for cy_off in [-24.0_f32, 0.0, 24.0] {
                let sd = (36.0 - bx.abs()).min(5.0 - (by - cy_off).abs());
                bars_sd = bars_sd.max(sd);
            }

            let fg = aa_step(rect_sd.max(ell_sd).max(ring_sd).max(bars_sd));
            let val = 28.0 * (1.0 - fg) + 216.0 * fg;
            data[y * w + x] = val.round().clamp(0.0, 255.0) as u8;
        }
    }
    encode_gray_png(w, h, data)
}

fn render_bead_ribbon() -> AppResult<Vec<u8>> {
    let (w, h) = (256, 192);
    let mut data = vec![0u8; w * h];
    let hw = 9.0_f32;
    for x in 0..w {
        let xf = x as f32;
        let yc = 96.0 + 20.0 * (xf / 42.0).sin();
        let bg = 26.0 + 10.0 * (xf / w as f32);
        for y in 0..h {
            let fg = aa_step(hw - (y as f32 - yc).abs());
            let val = bg * (1.0 - fg) + 214.0 * fg;
            data[y * w + x] = val.round().clamp(0.0, 255.0) as u8;
        }
    }
    encode_gray_png(w, h, data)
}

/// Register the built-in synthetic sample suite if not already present (idempotent by filename).
pub fn load_samples(state: &AppState) -> AppResult<Vec<ImageOut>> {
    let specs: [(&str, AppResult<Vec<u8>>); 8] = [
        (
            "sample_flange_ref.png",
            render_flange(128.0, 128.0, 0.0, 0.0, 1.0),
        ),
        (
            "sample_flange_scene.png",
            render_flange(140.5, 118.25, 23.0_f32.to_radians(), 1.0, 1.0),
        ),
        (
            "sample_flange_scaled.png",
            render_flange(132.0, 124.0, 15.0_f32.to_radians(), 0.5, 1.25),
        ),
        ("sample_motion_a.png", render_texture(0.0, 0.0)),
        ("sample_motion_b.png", render_texture(4.5, -2.75)),
        ("sample_laser_stripe.png", render_laser_stripe()),
        ("sample_bead_ribbon.png", render_bead_ribbon()),
        ("sample_shapes.png", render_shapes()),
    ];

    let existing = super::images::images_list(state);
    let mut out = Vec::with_capacity(specs.len());
    for (filename, bytes_res) in specs {
        if let Some(found) = existing.iter().find(|e| e.filename == filename) {
            out.push(found.clone());
        } else {
            let bytes = bytes_res?;
            out.push(state.add_image_from_bytes(filename.to_string(), &bytes)?);
        }
    }
    Ok(out)
}
