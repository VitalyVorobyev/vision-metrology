//! A synthetic laser scanner that renders images, with exact truth.
//!
//! **Geometry**, millimetres, in the frame of a table: `x` along the profile, `y` along the feed,
//! `z` up. The laser stands at `(0, 0, 300)` and fans out in the plane `y = 0`. The camera, a
//! pinhole without distortion, stands 300 mm from the origin at the *angle of triangulation* from
//! the sheet, in the plane `x = 0`, and looks at the origin. The stripe runs along the image rows,
//! so the scan is by columns.
//!
//! **Surface.** Any height `z(x, y)`, or `None` where there is nothing.
//!
//! **Image.** The sheet has a Gaussian thickness. The lit surface is sampled at a third of a pixel
//! in `x` and `y`. Each sample is as bright as a matt surface at its slope, is dropped where the
//! part hides it from the laser or from the camera, and is spread over the pixels around its
//! projection. The whole is blurred by the lens, multiplied by speckle, and gets shot and read
//! noise, saturation and 8-bit rounding. So the widening of the stripe on a slope, its ends at a
//! sharp edge and its fading on a rounding come from the geometry and are not drawn.
#![allow(dead_code)]

use nalgebra::{Matrix3, Rotation3, Translation3, UnitQuaternion};
use vision_metrology::laser::{
    ColAccess, LaserExtractConfig, LaserExtractTuning, LaserExtractor, ScanAxis,
};
use vision_metrology::metric::{
    BrownConrady5, CameraModel, LaserPlane, LaserProfile, LaserProfileConfig, PinholeIntrinsics,
    Pose3, laser_line_to_profile,
};
use vision_metrology::{Image, Vec3f};

const DISTANCE: f64 = 300.0;

/// A second, false stripe: the surface seen `rise` mm higher over a part of the profile.
#[derive(Debug, Clone, Copy)]
pub struct Ghost {
    pub from: f64,
    pub to: f64,
    pub rise: f64,
    /// Brightness over that of the stripe.
    pub strength: f64,
}

/// A streak of the surface that sends back less light.
#[derive(Debug, Clone, Copy)]
pub struct Streak {
    pub from: f64,
    pub to: f64,
    /// Brightness over that of the rest.
    pub light: f64,
}

#[derive(Debug, Clone)]
pub struct Scanner {
    /// Angle between the sheet and the optical axis, degrees.
    pub angle: f64,
    /// Millimetres per pixel at the origin, across the optical axis.
    pub mm_per_px: f64,
    pub w: usize,
    pub h: usize,
    /// Thickness of the sheet, one σ, mm.
    pub sheet: f64,
    /// Blur of the lens, one σ, px.
    pub blur: f64,
    /// Grey level of the stripe on a level surface, above the background. Above 235 it saturates.
    pub peak: f64,
    pub background: f64,
    /// Read noise, grey levels.
    pub noise: f64,
    /// Contrast of the speckle: its σ over the mean brightness.
    pub speckle: f64,
    pub ghost: Option<Ghost>,
    pub streak: Option<Streak>,
    /// Trace the shadows. Off for surfaces that have none.
    pub shadows: bool,
}

impl Default for Scanner {
    fn default() -> Self {
        Self {
            angle: 30.0,
            mm_per_px: 0.05,
            w: 640,
            h: 200,
            sheet: 0.1,
            blur: 0.7,
            peak: 160.0,
            background: 12.0,
            noise: 1.5,
            speckle: 0.1,
            ghost: None,
            streak: None,
            shadows: false,
        }
    }
}

/// Seeded noise.
pub struct Noise(u64);

impl Noise {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x2545_F491_4F6C_DD1D | 1)
    }

    /// Uniform in `[0, 1)`.
    pub fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Standard normal.
    pub fn normal(&mut self) -> f64 {
        let (u, v) = (1.0 - self.unit(), self.unit());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

fn blur(img: &mut [f64], (w, h): (usize, usize), sigma: f64) {
    if sigma <= 0.0 {
        return;
    }
    let r = (4.0 * sigma).ceil() as isize;
    let mut k: Vec<f64> = (-r..=r)
        .map(|i| (-0.5 * (i as f64 / sigma).powi(2)).exp())
        .collect();
    let sum: f64 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= sum);
    let mut tmp = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            tmp[y * w + x] = (k.iter().enumerate())
                .map(|(i, c)| {
                    let xi = (x as isize + i as isize - r).clamp(0, w as isize - 1);
                    c * img[y * w + xi as usize]
                })
                .sum();
        }
    }
    for y in 0..h {
        let row = &mut img[y * w..(y + 1) * w];
        row.fill(0.0);
        for (i, c) in k.iter().enumerate() {
            let yi = (y as isize + i as isize - r).clamp(0, h as isize - 1) as usize;
            for (o, v) in row.iter_mut().zip(&tmp[yi * w..(yi + 1) * w]) {
                *o += c * v;
            }
        }
    }
}

impl Scanner {
    fn focal(&self) -> f64 {
        DISTANCE / self.mm_per_px
    }

    fn sin_cos(&self) -> (f64, f64) {
        self.angle.to_radians().sin_cos()
    }

    /// Camera from table.
    pub fn pose(&self) -> Pose3 {
        let (s, c) = self.sin_cos();
        let r = Matrix3::new(1.0, 0.0, 0.0, 0.0, -c, -s, 0.0, s, -c);
        let q = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(r));
        Pose3::from_parts(
            Translation3::new(0.0, 0.0, DISTANCE as f32),
            q.cast::<f32>(),
        )
    }

    pub fn camera(&self) -> CameraModel {
        CameraModel {
            intrinsics: PinholeIntrinsics {
                fx: self.focal() as f32,
                fy: self.focal() as f32,
                cx: (self.w as f32 - 1.0) / 2.0,
                cy: (self.h as f32 - 1.0) / 2.0,
                skew: 0.0,
            },
            distortion: BrownConrady5::default(),
        }
    }

    /// The sheet in the camera frame.
    pub fn plane(&self) -> LaserPlane {
        let (s, c) = self.sin_cos();
        LaserPlane::new(Vec3f::new(0.0, -c as f32, s as f32), (-s * DISTANCE) as f32)
            .expect("a sheet in front of the camera")
    }

    fn project(&self, [x, y, z]: [f64; 3]) -> [f64; 2] {
        let (s, c) = self.sin_cos();
        let depth = s * y - c * z + DISTANCE;
        let f = self.focal() / depth;
        [
            f * x + (self.w as f64 - 1.0) / 2.0,
            f * (-c * y - s * z) + (self.h as f64 - 1.0) / 2.0,
        ]
    }

    /// The light that arrives at each pixel, on no particular scale.
    fn light(&self, surface: &dyn Fn(f64, f64) -> Option<f64>) -> Vec<f64> {
        let (s, c) = self.sin_cos();
        let camera = [0.0, -s * DISTANCE, c * DISTANCE];
        let step = self.mm_per_px / 3.0;
        let (nx, ny) = (
            (self.w as f64 / 2.0 * 1.1 * 3.0) as isize,
            (3.0 * self.sheet / step).ceil() as isize,
        );
        let mut top = f64::NEG_INFINITY;
        if self.shadows {
            // Over the whole lit band: a surface that rises along the feed is higher beside its middle.
            // What is higher still, but beside the band, throws no shadow.
            for i in -nx..=nx {
                for j in -ny..=ny {
                    top = top.max(surface(i as f64 * step, j as f64 * step).unwrap_or(top));
                }
            }
        }
        let hidden = |p: [f64; 3], eye: [f64; 3]| {
            let rise = eye[2] - p[2];
            let (dx, dy) = ((eye[0] - p[0]) / rise, (eye[1] - p[1]) / rise);
            let n = 60;
            (1..=n).any(|i| {
                let t = (top - p[2]) * i as f64 / n as f64;
                surface(p[0] + dx * t, p[1] + dy * t).is_some_and(|z| z > p[2] + t + 1e-6)
            })
        };
        let mut out = vec![0.0; self.w * self.h];
        let mut splat = |p: [f64; 3], v: f64| {
            let [u, w] = self.project(p);
            let (iu, iw) = (u.floor(), w.floor());
            for (dx, fx) in [(0, 1.0 - (u - iu)), (1, u - iu)] {
                for (dy, fy) in [(0, 1.0 - (w - iw)), (1, w - iw)] {
                    let (x, y) = (iu as isize + dx, iw as isize + dy);
                    if (0..self.w as isize).contains(&x) && (0..self.h as isize).contains(&y) {
                        out[y as usize * self.w + x as usize] += v * fx * fy;
                    }
                }
            }
        };
        for i in -nx..=nx {
            let x = i as f64 * step;
            for j in -ny..=ny {
                let y = j as f64 * step;
                let Some(z) = surface(x, y) else { continue };
                let p = [x, y, z];
                let slope = |ax: f64, ay: f64| {
                    let e = 0.2 * step;
                    let hi = surface(x + ax * e, y + ay * e).unwrap_or(z);
                    let lo = surface(x - ax * e, y - ay * e).unwrap_or(z);
                    ((hi - lo) / (2.0 * e)).clamp(-50.0, 50.0)
                };
                let normal = [-slope(1.0, 0.0), -slope(0.0, 1.0), 1.0];
                let to = [camera[0] - x, camera[1] - y, camera[2] - z];
                let dot: f64 = normal.iter().zip(&to).map(|(a, b)| a * b).sum();
                let len = |v: &[f64; 3]| v.iter().map(|c| c * c).sum::<f64>().sqrt();
                let matt = dot / (len(&normal) * len(&to));
                if matt <= 0.0
                    || (self.shadows && (hidden(p, camera) || hidden(p, [0.0, 0.0, DISTANCE])))
                {
                    continue;
                }
                let dull = self.streak.filter(|s| (s.from..s.to).contains(&x));
                let v =
                    matt * (-0.5 * (y / self.sheet).powi(2)).exp() * dull.map_or(1.0, |s| s.light);
                splat(p, v);
                if let Some(g) = self.ghost.filter(|g| (g.from..g.to).contains(&x)) {
                    splat([x, y, z + g.rise], v * g.strength);
                }
            }
        }
        out
    }

    /// The image of `surface`, with the noise of `seed`.
    pub fn render(&self, surface: &dyn Fn(f64, f64) -> Option<f64>, seed: u64) -> Image<u8> {
        let size = (self.w, self.h);
        let mut img = self.light(surface);
        blur(&mut img, size, self.blur);
        // Exposure: the peak of a level surface, from the Gaussian that the sheet and the lens
        // make.
        let c = self.sin_cos().1;
        let spread = (self.sheet * c / self.mm_per_px).hypot(self.blur);
        let step = self.mm_per_px / 3.0;
        let per_column = 3.0 * c * self.sheet * std::f64::consts::TAU.sqrt() / step;
        let gain = self.peak * spread * std::f64::consts::TAU.sqrt() / per_column;
        let mut noise = Noise::new(seed);
        let grain = 1.0;
        let mut speckle: Vec<f64> = (0..img.len()).map(|_| noise.normal()).collect();
        blur(&mut speckle, size, grain);
        // The σ that is left of white noise after the blur.
        let left = 1.0 / (2.0 * grain * std::f64::consts::PI.sqrt());
        let data = img
            .iter()
            .zip(&speckle)
            .map(|(v, g)| {
                let v = v * gain * (1.0 + self.speckle * g / left).max(0.0);
                // Shot noise of a sensor with 40 electrons per grey level.
                let shot = (v.max(0.0) / 40.0).sqrt();
                let v = v + self.background + noise.normal() * self.noise.hypot(shot);
                v.round().clamp(0.0, 255.0) as u8
            })
            .collect();
        Image::from_vec(self.w, self.h, data).expect("sized to the image")
    }

    /// Settings of the extractor for this head: a lead of 3 and a jump of any size.
    pub fn extraction(&self) -> LaserExtractConfig {
        LaserExtractConfig {
            axis: ScanAxis::Cols {
                access: ColAccess::Gather,
            },
            max_width: 20.0,
            tuning: LaserExtractTuning {
                max_jump_px: 60.0,
                max_gap_scans: 2,
                min_lead: 3.0,
                ..LaserExtractTuning::default()
            },
            ..LaserExtractConfig::default()
        }
    }

    /// The stripe of `img` in the frame of the table.
    pub fn profile(&self, img: &Image<u8>, cfg: &LaserExtractConfig) -> LaserProfile {
        let line = LaserExtractor::new()
            .extract_line(img.as_view(), 0..self.w, cfg, None)
            .expect("the columns are in the image");
        laser_line_to_profile(
            &self.camera(),
            &self.plane(),
            &line,
            Some(&self.pose()),
            &LaserProfileConfig::default(),
        )
        .expect("the default config is valid")
    }

    /// Millimetres of height for one pixel of error of the stripe.
    pub fn height_per_px(&self) -> f64 {
        self.mm_per_px / self.sin_cos().0
    }

    /// Render, extract and lift.
    pub fn scan(&self, surface: &dyn Fn(f64, f64) -> Option<f64>, seed: u64) -> LaserProfile {
        self.profile(&self.render(surface, seed), &self.extraction())
    }
}
