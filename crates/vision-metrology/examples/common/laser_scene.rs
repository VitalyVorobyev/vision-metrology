//! A synthetic laser-triangulation scene with exact 3-D truth.
//!
//! **Geometry.** A distorted pinhole camera (`fx = fy = 800`, principal point at the image
//! centre, `k1 = −0.15`, `k2 = 0.05`, `p1 = 5·10⁻⁴`, `p2 = −4·10⁻⁴`) at the camera-frame
//! origin looks along `+z` at a surface about 400 mm away. A light sheet `2c + z = 520`
//! (millimetres, camera frame) cuts it, where `c` is the *across* coordinate (`x` for a
//! [`Layout::Rows`] scene, `y` for [`Layout::Cols`]); the surface varies along the other
//! one, `a`. The sheet meets the optical axis's neighbourhood at about 27°.
//!
//! **Surfaces**, as depth `z(a)`:
//! - [`Surface::Plane`]: `z = 400 + 0.15·a`, a tilted plane;
//! - [`Surface::Step`]: `z = 400` for `a < 20`, a riser at `a = 20` from 400 to 370 mm, then
//!   `z = 370`, a 30 mm block nearer the camera;
//! - [`Surface::Cylinder`]: the near side of a cylinder of radius 60 mm whose axis runs
//!   along `c` at `a = 0, z = 450`, lit over `|a| ≤ 48` only, so the scan lines past its
//!   ends carry no stripe.
//!
//! **Image.** The sheet/surface curve is sampled every 0.05 mm, projected through the lens
//! (in `f64`, independently of the library) and drawn as a Gaussian stripe of σ =
//! [`STRIPE_SIGMA_PX`] around the projected polyline, by the pixel's distance to it:
//! `I = 20 + 180·exp(−d²/2σ²)`, plus optional seeded uniform noise, quantised to `u8`. The
//! stripe width is constant in pixels, a simplification that does not move its centre.
//!
//! **Truth.** [`Scene::truth`] returns, for a scan line, where the projected curve crosses
//! it (the true stripe centre) and the 3-D curve point there, interpolated between the
//! samples. A scan line is *clean* when every line within ±6 of it crosses the curve
//! exactly once at an angle under 45° to the line's normal: the rows around the step's
//! riser are not clean.
#![allow(dead_code)]

use vision_metrology::metric::{BrownConrady5, CameraModel, LaserPlane, PinholeIntrinsics};
use vision_metrology::{Image, Vec3f};

/// σ of the drawn stripe, pixels (a FWHM of about 3.5 px).
pub const STRIPE_SIGMA_PX: f64 = 1.5;
const W: usize = 640;
const H: usize = 480;
const SAMPLE_MM: f64 = 0.05;
const CLEAN_BAND: usize = 6;

/// The surface the sheet falls on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Surface {
    Plane,
    Step,
    Cylinder,
}

/// Which way the stripe runs: [`Layout::Rows`] gives a near-vertical stripe for a row
/// scan, [`Layout::Cols`] a near-horizontal one for a column scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    Rows,
    Cols,
}

/// The truth on one scan line.
#[derive(Debug, Clone, Copy)]
pub struct Truth {
    /// The true stripe centre along the scan line, pixels.
    pub center: f64,
    /// The 3-D surface point there, camera frame, mm.
    pub point: [f64; 3],
    /// See the module docs.
    pub clean: bool,
}

pub struct Scene {
    pub camera: CameraModel,
    pub plane: LaserPlane,
    pub layout: Layout,
    pub w: usize,
    pub h: usize,
    /// The sheet/surface curve, camera frame, mm.
    curve: Vec<[f64; 3]>,
    /// The curve projected into the (distorted) image.
    pixels: Vec<[f64; 2]>,
    /// Per scan line, every crossing: `(centre, 3-D point, |d centre / d line|)`.
    crossings: Vec<Vec<(f64, [f64; 3], f64)>>,
}

pub fn camera() -> CameraModel {
    CameraModel {
        intrinsics: PinholeIntrinsics {
            fx: 800.0,
            fy: 800.0,
            cx: (W as f32 - 1.0) / 2.0,
            cy: (H as f32 - 1.0) / 2.0,
            skew: 0.0,
        },
        distortion: BrownConrady5 {
            k1: -0.15,
            k2: 0.05,
            k3: 0.0,
            p1: 5e-4,
            p2: -4e-4,
        },
    }
}

/// The light sheet of `layout`, as `(n, d)` with `n · X + d = 0` (not normalised).
pub fn sheet(layout: Layout) -> ([f64; 3], f64) {
    match layout {
        Layout::Rows => ([2.0, 0.0, 1.0], -520.0),
        Layout::Cols => ([0.0, 2.0, 1.0], -520.0),
    }
}

/// Depth profile samples `(a, z)` of `surface`, every [`SAMPLE_MM`].
fn profile(surface: Surface, a_max: f64) -> Vec<(f64, f64)> {
    let along = |lo: f64, hi: f64, z: &dyn Fn(f64) -> f64| {
        let n = ((hi - lo) / SAMPLE_MM).round() as usize;
        (0..=n)
            .map(|i| {
                let a = lo + (hi - lo) * i as f64 / n as f64;
                (a, z(a))
            })
            .collect::<Vec<_>>()
    };
    match surface {
        Surface::Plane => along(-a_max, a_max, &|a| 400.0 + 0.15 * a),
        Surface::Step => {
            let mut v = along(-a_max, 20.0, &|_| 400.0);
            let n = (30.0 / SAMPLE_MM).round() as usize;
            v.extend((1..n).map(|i| (20.0, 400.0 - 30.0 * i as f64 / n as f64)));
            v.extend(along(20.0, a_max, &|_| 370.0));
            v
        }
        Surface::Cylinder => along(-48.0, 48.0, &|a| 450.0 - (60.0f64 * 60.0 - a * a).sqrt()),
    }
}

/// Forward lens model in `f64`: camera-frame point to distorted pixel.
pub fn project(cam: &CameraModel, p: [f64; 3]) -> [f64; 2] {
    let (x, y) = (p[0] / p[2], p[1] / p[2]);
    let d = &cam.distortion;
    let (k1, k2, k3, p1, p2) = (
        d.k1 as f64,
        d.k2 as f64,
        d.k3 as f64,
        d.p1 as f64,
        d.p2 as f64,
    );
    let r2 = x * x + y * y;
    let radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
    let xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
    let yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
    let k = &cam.intrinsics;
    [
        k.fx as f64 * xd + k.skew as f64 * yd + k.cx as f64,
        k.fy as f64 * yd + k.cy as f64,
    ]
}

/// Inverse lens model and sheet intersection in `f64`: a pixel lifted onto the sheet of
/// `layout`. Independent of the library's `f32` path.
pub fn lift(cam: &CameraModel, layout: Layout, px: [f64; 2]) -> [f64; 3] {
    let k = &cam.intrinsics;
    let yd = (px[1] - k.cy as f64) / k.fy as f64;
    let xd = (px[0] - k.cx as f64 - k.skew as f64 * yd) / k.fx as f64;
    let d = &cam.distortion;
    let (k1, k2, k3, p1, p2) = (
        d.k1 as f64,
        d.k2 as f64,
        d.k3 as f64,
        d.p1 as f64,
        d.p2 as f64,
    );
    let (mut x, mut y) = (xd, yd);
    for _ in 0..100 {
        let r2 = x * x + y * y;
        let radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
        let dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
        let dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
        x = (xd - dx) / radial;
        y = (yd - dy) / radial;
    }
    let (n, off) = sheet(layout);
    let t = -off / (n[0] * x + n[1] * y + n[2]);
    [t * x, t * y, t]
}

impl Scene {
    pub fn new(surface: Surface, layout: Layout) -> Self {
        let camera = camera();
        let (n, d) = sheet(layout);
        let plane = LaserPlane::new(Vec3f::new(n[0] as f32, n[1] as f32, n[2] as f32), d as f32)
            .expect("the fixture's sheet is valid");
        let a_max = match layout {
            Layout::Rows => 140.0,
            Layout::Cols => 180.0,
        };
        let curve: Vec<[f64; 3]> = profile(surface, a_max)
            .into_iter()
            .map(|(a, z)| {
                let c = (520.0 - z) / 2.0;
                match layout {
                    Layout::Rows => [c, a, z],
                    Layout::Cols => [a, c, z],
                }
            })
            .collect();
        let pixels: Vec<[f64; 2]> = curve.iter().map(|&p| project(&camera, p)).collect();
        let scan_len = match layout {
            Layout::Rows => H,
            Layout::Cols => W,
        };
        // `(along the scan line, scan line coordinate)` of a projected sample.
        let split = |p: [f64; 2]| match layout {
            Layout::Rows => (p[0], p[1]),
            Layout::Cols => (p[1], p[0]),
        };
        let mut crossings = vec![Vec::new(); scan_len];
        for i in 0..pixels.len() - 1 {
            let (c0, l0) = split(pixels[i]);
            let (c1, l1) = split(pixels[i + 1]);
            if l0 == l1 {
                continue;
            }
            // Scan lines in the half-open [min, max), so a shared vertex counts once.
            let first = l0.min(l1).ceil().max(0.0) as usize;
            let last = l0.max(l1).ceil().min(scan_len as f64);
            for (s, line) in crossings
                .iter_mut()
                .enumerate()
                .take(last.max(0.0) as usize)
                .skip(first)
            {
                let f = (s as f64 - l0) / (l1 - l0);
                let (p0, p1) = (curve[i], curve[i + 1]);
                let point = [0, 1, 2].map(|k| p0[k] + f * (p1[k] - p0[k]));
                line.push((c0 + f * (c1 - c0), point, ((c1 - c0) / (l1 - l0)).abs()));
            }
        }
        Self {
            camera,
            plane,
            layout,
            w: W,
            h: H,
            curve,
            pixels,
            crossings,
        }
    }

    /// Scan lines in the image: rows for [`Layout::Rows`], columns for [`Layout::Cols`].
    pub fn scan_len(&self) -> usize {
        match self.layout {
            Layout::Rows => self.h,
            Layout::Cols => self.w,
        }
    }

    /// The truth on scan line `scan_i`, or `None` where the curve does not cross it once.
    pub fn truth(&self, scan_i: usize) -> Option<Truth> {
        let here = &self.crossings[scan_i];
        if here.len() != 1 {
            return None;
        }
        let lo = scan_i.saturating_sub(CLEAN_BAND);
        let hi = (scan_i + CLEAN_BAND).min(self.scan_len() - 1);
        let clean = (lo..=hi).all(|j| {
            let c = &self.crossings[j];
            c.len() == 1 && c[0].2 < 1.0
        });
        Some(Truth {
            center: here[0].0,
            point: here[0].1,
            clean,
        })
    }

    /// The stripe image, with uniform noise in `[−noise_lsb, noise_lsb]` from `seed`.
    pub fn render(&self, noise_lsb: f64, seed: u64) -> Image<u8> {
        let (w, h) = (self.w, self.h);
        let mut dist2 = vec![f64::INFINITY; w * h];
        let reach = 5.0 * STRIPE_SIGMA_PX;
        for seg in self.pixels.windows(2) {
            let (a, b) = (seg[0], seg[1]);
            let x0 = (a[0].min(b[0]) - reach).floor().max(0.0) as usize;
            let x1 = (a[0].max(b[0]) + reach).ceil().min(w as f64 - 1.0);
            let y0 = (a[1].min(b[1]) - reach).floor().max(0.0) as usize;
            let y1 = (a[1].max(b[1]) + reach).ceil().min(h as f64 - 1.0);
            if x1 < 0.0 || y1 < 0.0 {
                continue;
            }
            let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
            let len2 = (ex * ex + ey * ey).max(1e-18);
            for y in y0..=y1 as usize {
                for x in x0..=x1 as usize {
                    let (px, py) = (x as f64 - a[0], y as f64 - a[1]);
                    let t = ((px * ex + py * ey) / len2).clamp(0.0, 1.0);
                    let (dx, dy) = (px - t * ex, py - t * ey);
                    let d2 = dx * dx + dy * dy;
                    let slot = &mut dist2[y * w + x];
                    if d2 < *slot {
                        *slot = d2;
                    }
                }
            }
        }
        let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut data = vec![0u8; w * h];
        for (out, &d2) in data.iter_mut().zip(&dist2) {
            let mut v = 20.0 + 180.0 * (-0.5 * d2 / (STRIPE_SIGMA_PX * STRIPE_SIGMA_PX)).exp();
            if noise_lsb > 0.0 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let u = (rng >> 11) as f64 / (1u64 << 53) as f64;
                v += (2.0 * u - 1.0) * noise_lsb;
            }
            *out = v.round().clamp(0.0, 255.0) as u8;
        }
        Image::from_vec(w, h, data).expect("sized to the image")
    }
}
