//! Deterministic synthetic metrology scenes for the interactive playbook.

use serde::Serialize;

pub const SCENE_W: usize = 384;
pub const SCENE_H: usize = 288;

/// Metadata returned with a generated scene so UI overlays know useful defaults.
#[derive(Debug, Clone, Serialize)]
pub struct ScenePayload {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
    pub roi: [f32; 4],
    pub caliper: [f32; 5],
    pub prior: Vec<[f32; 2]>,
}

struct Lcg(u64);

impl Lcg {
    fn next_unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        let bits = ((self.0 >> 40) as u32) as f32 / (1u32 << 24) as f32;
        bits * 2.0 - 1.0
    }
}

fn aa_step(signed_dist: f32) -> f32 {
    if signed_dist <= -0.5 {
        1.0
    } else if signed_dist >= 0.5 {
        0.0
    } else {
        0.5 - signed_dist
    }
}

fn dist_to_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let vx = bx - ax;
    let vy = by - ay;
    let wx = px - ax;
    let wy = py - ay;
    let len2 = vx * vx + vy * vy;
    let t = if len2 > 1e-6 {
        (wx * vx + wy * vy) / len2
    } else {
        0.0
    }
    .clamp(0.0, 1.0);
    (px - (ax + t * vx)).hypot(py - (ay + t * vy))
}

fn rounded_rect_sdf(px: f32, py: f32, cx: f32, cy: f32, hx: f32, hy: f32, rad: f32) -> f32 {
    let dx = (px - cx).abs() - (hx - rad);
    let dy = (py - cy).abs() - (hy - rad);
    let out = dx.max(0.0).hypot(dy.max(0.0));
    let inside = dx.max(dy).min(0.0);
    out + inside - rad
}

fn finalize_pixels(raw: &[f32], w: usize, h: usize, noise_dn: f32, grad_dn: f32) -> Vec<u8> {
    let mut rng = Lcg(0x5EED_CAFE_1234_5678);
    let mut out = Vec::with_capacity(w * h);
    let denom = (w.saturating_sub(1)).max(1) as f32;
    let denom_y = (h.saturating_sub(1)).max(1) as f32;
    for y in 0..h {
        let fy = (y as f32 / denom_y) - 0.5;
        for x in 0..w {
            let fx = (x as f32 / denom) - 0.5;
            let ramp = grad_dn * (0.7 * fx + 0.3 * fy);
            let n = noise_dn * rng.next_unit();
            let v = (raw[y * w + x] + ramp + n).clamp(0.0, 255.0);
            out.push(v.round() as u8);
        }
    }
    out
}

/// Generate one of the six built-in synthetic scenes with deterministic noise and lighting tilt.
pub fn generate_scene(kind: &str, noise_dn: f32, grad_dn: f32) -> ScenePayload {
    let (w, h) = (SCENE_W, SCENE_H);
    let mut raw = vec![34.0_f32; w * h];
    let mut roi = [32.0, 44.0, 130.0, 130.0];
    let caliper;
    let mut prior = Vec::new();

    match kind {
        "blobs" => {
            raw.fill(38.0);
            for y in 0..h {
                for x in 0..w {
                    let (px, py) = (x as f32, y as f32);
                    // Main notched disk.
                    let d_disk = ((px - 98.0).hypot(py - 96.0) - 38.0)
                        .max(-((px - 128.0).hypot(py - 96.0) - 14.0));
                    // Rounded rectangle bar.
                    let d_bar = rounded_rect_sdf(px, py, 240.0, 92.0, 54.0, 24.0, 10.0);
                    // Tilted capsule.
                    let (dx, dy) = (px - 150.0, py - 210.0);
                    let ang = 0.42_f32;
                    let lx = dx * ang.cos() + dy * ang.sin();
                    let ly = -dx * ang.sin() + dy * ang.cos();
                    let d_cap = dist_to_segment(lx, ly, -38.0, 0.0, 38.0, 0.0) - 16.0;
                    // Clean circular boss.
                    let d_circ = (px - 302.0).hypot(py - 208.0) - 34.0;

                    let d_all = d_disk.min(d_bar).min(d_cap).min(d_circ);
                    raw[y * w + x] += 165.0 * aa_step(d_all);
                }
            }
            caliper = [302.0, 174.0, 90.0, 30.0, 6.0];
        }
        "laser" => {
            raw.fill(26.0);
            for y in 0..h {
                let fy = y as f32;
                // Stepped profile displacement along x as function of row y.
                let cx = if y < 95 {
                    155.0 + 0.08 * fy
                } else if y < 195 {
                    188.0 + 0.14 * (fy - 95.0) * (1.0 - (fy - 95.0) / 140.0)
                } else {
                    166.0 + 0.05 * (fy - 195.0)
                };
                let width_sigma = if (115..165).contains(&y) { 2.6 } else { 1.9 };
                for x in 0..w {
                    let dx = x as f32 - cx;
                    // Faint ambient machined step on background.
                    let bg = if (x as f32) > 210.0 { 44.0 } else { 26.0 };
                    let peak = 285.0 * (-0.5 * (dx / width_sigma).powi(2)).exp();
                    raw[y * w + x] = (bg + peak).min(255.0);
                }
            }
            caliper = [175.0, 144.0, 0.0, 30.0, 4.0];
        }
        "ribbon" => {
            raw.fill(46.0);
            for i in 0..=48 {
                let x = 30.0 + i as f32 * 6.8;
                let y = 144.0 + 36.0 * ((x - 30.0) * 0.021).sin();
                prior.push([x, y + 3.5]);
            }
            for y in 0..h {
                for x in 0..w {
                    let (px, py) = (x as f32, y as f32);
                    // True S-curve ribbon with a physical gap around x in [188, 224].
                    let y_curve = 144.0 + 36.0 * ((px - 30.0) * 0.021).sin();
                    let in_span = (34.0..=350.0).contains(&px) && !(188.0..=224.0).contains(&px);
                    let mut val = 46.0;
                    if (34.0..=125.0).contains(&px) && py < y_curve - 14.0 {
                        // Nearby step edge distractor beside first quarter of the ribbon.
                        val += 78.0 * aa_step(y_curve - 18.0 - py);
                    }
                    if in_span {
                        let d_ribbon = (py - y_curve).abs() - 6.5;
                        val += 155.0 * aa_step(d_ribbon);
                    }
                    raw[y * w + x] = val;
                }
            }
            caliper = [140.0, 165.0, 90.0, 26.0, 5.0];
        }
        "matching" => {
            raw.fill(32.0);
            // Reference bracket inside [24..148] x [60..192].
            // Second rotated/translated instance around (282, 178) tilted +36 deg, plus clutter bar.
            let instances = [
                (86.0_f32, 126.0_f32, 0.0_f32),
                (276.0, 162.0, 36.0_f32.to_radians()),
            ];
            for y in 0..h {
                for x in 0..w {
                    let (px, py) = (x as f32, y as f32);
                    let mut mask = 0.0_f32;
                    for &(cx, cy, ang) in &instances {
                        let (dx, dy) = (px - cx, py - cy);
                        let lx = dx * ang.cos() + dy * ang.sin();
                        let ly = -dx * ang.sin() + dy * ang.cos();
                        let body = rounded_rect_sdf(lx, ly, 0.0, 0.0, 42.0, 28.0, 8.0);
                        let hole1 = (lx + 18.0).hypot(ly) - 10.0;
                        let hole2 = (lx - 18.0).hypot(ly) - 7.5;
                        let part = body.max(-hole1).max(-hole2);
                        mask = mask.max(aa_step(part));
                    }
                    // Clutter circle & strut that does not match the bracket.
                    let clutter = (px - 220.0).hypot(py - 54.0) - 20.0;
                    mask = mask.max(0.75 * aa_step(clutter));
                    raw[y * w + x] += 168.0 * mask;
                }
            }
            roi = [34.0, 84.0, 104.0, 84.0];
            caliper = [86.0, 98.0, 90.0, 28.0, 6.0];
        }
        "ellipse" => {
            raw.fill(34.0);
            let (cx, cy, a, b, ang) = (192.0_f32, 144.0_f32, 86.0_f32, 48.0_f32, 0.48_f32);
            let (ca, sa) = (ang.cos(), ang.sin());
            for y in 0..h {
                for x in 0..w {
                    let (dx, dy) = (x as f32 - cx, y as f32 - cy);
                    let lx = dx * ca + dy * sa;
                    let ly = -dx * sa + dy * ca;
                    let norm_r = ((lx / a).powi(2) + (ly / b).powi(2)).sqrt();
                    let approx_grad = ((lx / (a * a)).hypot(ly / (b * b))).max(1e-6);
                    let sdf = (norm_r - 1.0) / (norm_r.max(1e-3) * approx_grad / norm_r.max(1e-3));
                    let exactish = if norm_r < 1e-4 {
                        -b
                    } else {
                        ((lx / a).powi(2) + (ly / b).powi(2) - 1.0) * 0.5 / approx_grad
                    };
                    let _ = sdf;
                    // Outlier bright speck cluster in top-left corner.
                    let outlier = (x as f32 - 58.0).hypot(y as f32 - 58.0) - 14.0;
                    let d = exactish.min(outlier);
                    raw[y * w + x] += 172.0 * aa_step(d);
                }
            }
            caliper = [265.0, 180.0, 28.0, 32.0, 6.0];
        }
        _ => {
            // Default "plate" scene: machined plate with two bores, chamfers, and rounded corner fillets.
            raw.fill(30.0);
            for y in 0..h {
                for x in 0..w {
                    let (px, py) = (x as f32, y as f32);
                    let outer = rounded_rect_sdf(px, py, 192.0, 144.0, 134.0, 88.0, 22.0);
                    let bore_l = (px - 122.0).hypot(py - 144.0) - 34.0;
                    let bore_r = (px - 252.0).hypot(py - 144.0) - 24.0;
                    let slot = rounded_rect_sdf(px, py, 192.0, 88.0, 28.0, 10.0, 6.0);
                    let part = outer.max(-bore_l).max(-bore_r).max(-slot);
                    raw[y * w + x] += 174.0 * aa_step(part);
                }
            }
            caliper = [156.0, 144.0, 0.0, 34.0, 8.0];
        }
    }

    ScenePayload {
        width: w,
        height: h,
        pixels: finalize_pixels(&raw, w, h, noise_dn, grad_dn),
        roi,
        caliper,
        prior,
    }
}
