//! Point pairs with a known transform, shared by the pose-fit tests, the accuracy rows and
//! the bench.
//!
//! A scene is a source support, the truth `q = s·R(θ)·p + t` applied to it in `f64`,
//! seeded Gaussian noise of `sigma` per axis on the destination, and a fraction of pairs
//! whose destination is replaced by a point drawn uniformly over the destination's
//! bounding box (a wrong match). Units are arbitrary: read them as millimetres.
#![allow(dead_code)]

use vision_metrology::Point2f;

/// The truth `q = scale · R(theta) · p + (tx, ty)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Truth {
    pub theta: f64,
    pub scale: f64,
    pub tx: f64,
    pub ty: f64,
}

impl Truth {
    pub fn rigid(theta: f64, tx: f64, ty: f64) -> Self {
        Self {
            theta,
            scale: 1.0,
            tx,
            ty,
        }
    }

    pub fn apply(&self, p: (f64, f64)) -> (f64, f64) {
        let (s, c) = self.theta.sin_cos();
        (
            self.scale * (c * p.0 - s * p.1) + self.tx,
            self.scale * (s * p.0 + c * p.1) + self.ty,
        )
    }

    pub fn map(&self, src: &[Point2f]) -> Vec<Point2f> {
        src.iter()
            .map(|p| {
                let q = self.apply((p.x as f64, p.y as f64));
                Point2f::new(q.0 as f32, q.1 as f32)
            })
            .collect()
    }
}

/// Seeded xorshift64* with Box–Muller normals (invariant 12).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    /// Uniform in `(0, 1)`.
    pub fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.unit(), self.unit());
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// An `nx × ny` grid at `pitch`, its first point at `origin`.
pub fn grid(nx: usize, ny: usize, pitch: f32, origin: (f32, f32)) -> Vec<Point2f> {
    (0..nx * ny)
        .map(|i| {
            Point2f::new(
                origin.0 + (i % nx) as f32 * pitch,
                origin.1 + (i / nx) as f32 * pitch,
            )
        })
        .collect()
}

/// `n` points uniform over a `width × height` box whose corner is `origin`.
pub fn scatter(n: usize, width: f64, height: f64, origin: (f64, f64), seed: u64) -> Vec<Point2f> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| {
            Point2f::new(
                (origin.0 + width * rng.unit()) as f32,
                (origin.1 + height * rng.unit()) as f32,
            )
        })
        .collect()
}

/// Destination points for `src` under `truth`, and which pairs are true matches.
///
/// Every destination gets Gaussian noise of `sigma` per axis. `outliers` of the pairs
/// (rounded down), chosen at seeded random, get a destination drawn uniformly over the
/// bounding box of the true destinations instead.
pub fn scene(
    truth: &Truth,
    src: &[Point2f],
    sigma: f64,
    outliers: f64,
    seed: u64,
) -> (Vec<Point2f>, Vec<bool>) {
    let mut rng = Rng::new(seed);
    let exact: Vec<(f64, f64)> = src
        .iter()
        .map(|p| truth.apply((p.x as f64, p.y as f64)))
        .collect();
    let (mut lo, mut hi) = (
        (f64::INFINITY, f64::INFINITY),
        (f64::NEG_INFINITY, f64::NEG_INFINITY),
    );
    for q in &exact {
        lo = (lo.0.min(q.0), lo.1.min(q.1));
        hi = (hi.0.max(q.0), hi.1.max(q.1));
    }

    let n = src.len();
    let mut is_inlier = vec![true; n];
    let mut left = (outliers * n as f64).floor() as usize;
    while left > 0 {
        let k = ((rng.unit() * n as f64) as usize).min(n - 1);
        if is_inlier[k] {
            is_inlier[k] = false;
            left -= 1;
        }
    }

    let dst = exact
        .iter()
        .zip(&is_inlier)
        .map(|(q, &ok)| {
            let (nx, ny) = (rng.normal() * sigma, rng.normal() * sigma);
            let (ux, uy) = (rng.unit(), rng.unit());
            if ok {
                Point2f::new((q.0 + nx) as f32, (q.1 + ny) as f32)
            } else {
                Point2f::new(
                    (lo.0 + (hi.0 - lo.0) * ux) as f32,
                    (lo.1 + (hi.1 - lo.1) * uy) as f32,
                )
            }
        })
        .collect();
    (dst, is_inlier)
}
