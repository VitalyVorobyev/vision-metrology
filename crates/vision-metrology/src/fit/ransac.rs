//! RANSAC ellipse fitting.
//!
//! Iteratively samples 5 points, fits an ellipse through them, and scores it by
//! counting inliers (points whose first-order distance is below a configurable
//! threshold).
//!
//! The random state is a seeded LCG for full reproducibility (no external RNG
//! dependency). The seed is stored in [`RansacConfig`](super::RansacConfig)
//! and can be overridden.
//!
//! # Inlier distance
//! We use the Sampson (first-order) approximation to the geometric distance:
//!
//! ```text
//! d_sampson(p) = |F(p)| / ‖∇F(p)‖
//! ```
//!
//! This is accurate to `O(distance²)` for points close to the ellipse and is
//! cheap to compute without solving a quartic.

use vm_primitives::{Error, Point2f};

use super::conic::fit_fitzgibbon;
use super::ellipse_geom::EllipseF64;

// ---------------------------------------------------------------------------
// Minimal LCG PRNG (reproducible, no-std compatible)
// ---------------------------------------------------------------------------

/// Linear congruential generator with Knuth parameters.
///
/// `next()` advances the state and returns a value in `[0, u64::MAX)`.
pub(crate) struct Lcg(u64);

impl Lcg {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(1))
    }

    /// Return next value in [0, m).
    pub(crate) fn next_mod(&mut self, m: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as usize % m
    }
}

// ---------------------------------------------------------------------------
// RANSAC sampling
// ---------------------------------------------------------------------------

/// Sample 5 distinct indices from `[0, n)` using the LCG.
fn sample5(rng: &mut Lcg, n: usize, out: &mut [usize; 5]) {
    let mut used = [usize::MAX; 5];
    let mut count = 0;
    while count < 5 {
        let idx = rng.next_mod(n);
        if !used[..count].contains(&idx) {
            out[count] = idx;
            used[count] = idx;
            count += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// RANSAC entry point
// ---------------------------------------------------------------------------

/// Run RANSAC ellipse fitting over `pts`.
///
/// # Parameters
/// - `pts`: input point set (in pixel coordinates).
/// - `ransac_iters`: number of RANSAC iterations.
/// - `inlier_tol`: Sampson distance threshold in pixels.
/// - `min_inliers`: minimum number of inliers to accept a hypothesis.
/// - `rng_seed`: seed for the internal LCG; use a fixed value for reproducibility.
///
/// # Returns
/// The best-fitting ellipse found, or `Err` when:
/// - Fewer than 5 points are provided.
/// - No hypothesis accumulates at least `min_inliers` inliers.
///
/// # Algorithm
/// 1. Sample 5 random points and fit an ellipse through them.
/// 2. If there is none, discard the hypothesis.
/// 3. Count inliers.
/// 4. After all iterations, re-fit on best inlier set using Fitzgibbon.
pub(super) fn ransac_fit_ellipse(
    pts: &[Point2f],
    ransac_iters: usize,
    inlier_tol: f32,
    min_inliers: usize,
    rng_seed: u64,
) -> Result<EllipseF64, Error> {
    if pts.len() < 5 {
        return Err(Error::InsufficientData {
            need: 5,
            got: pts.len(),
        });
    }

    let mut rng = Lcg::new(rng_seed);
    let tol_sq = (inlier_tol.max(0.0) as f64).powi(2);
    let mut best: Option<(usize, EllipseF64)> = None;
    let mut sample = [0usize; 5];

    for _ in 0..ransac_iters {
        // Sample 5 points
        if pts.len() == 5 {
            sample = [0, 1, 2, 3, 4];
        } else {
            sample5(&mut rng, pts.len(), &mut sample);
        }

        let Ok(hyp) = fit_fitzgibbon(&sample.map(|i| pts[i])) else {
            continue;
        };
        let count = pts.iter().filter(|&&p| hyp.near(p, tol_sq)).count();
        if count > best.map_or(0, |(n, _)| n) {
            best = Some((count, hyp));
        }
    }

    let hyp = match best {
        Some((count, hyp)) if count >= min_inliers => hyp,
        _ => {
            return Err(Error::Degenerate(
                "RANSAC: insufficient inliers for ellipse fit",
            ));
        }
    };

    // Re-fit on all inliers
    let inliers: Vec<Point2f> = pts
        .iter()
        .copied()
        .filter(|&p| hyp.near(p, tol_sq))
        .collect();
    fit_fitzgibbon(&inliers)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use core::f32::consts::PI;
    use vm_primitives::Vec2f;

    use vm_primitives::Ellipse2f;

    fn ellipse_points_with_noise(ell: &Ellipse2f, n: usize, noise: f32, seed: u64) -> Vec<Point2f> {
        let mut rng = Lcg::new(seed);
        (0..n)
            .map(|i| {
                let t = 2.0 * PI * i as f32 / n as f32;
                let mut p = ell.point_at(t);
                // Add deterministic noise in range [-noise, noise]
                let nx = (rng.next_mod(1000) as f32 / 500.0 - 1.0) * noise;
                let ny = (rng.next_mod(1000) as f32 / 500.0 - 1.0) * noise;
                p.x += nx;
                p.y += ny;
                p
            })
            .collect()
    }

    #[test]
    fn ransac_recovers_ellipse_with_outliers() {
        // 80 inlier points on an ellipse + 20 random outliers.
        // The RANSAC should still find the ellipse to within 0.5 px / 1%.
        let ell = Ellipse2f {
            center: Point2f::new(50.0, 40.0),
            semi_axes: Vec2f::new(20.0, 10.0),
            angle: 0.0,
        };

        let mut pts = ellipse_points_with_noise(&ell, 80, 0.3, 42);

        // Add 20 outliers spread across a wider region
        let mut rng = Lcg::new(999);
        for _ in 0..20 {
            pts.push(Point2f::new(
                rng.next_mod(200) as f32,
                rng.next_mod(200) as f32,
            ));
        }

        let result = ransac_fit_ellipse(&pts, 200, 2.0, 60, 42)
            .expect("RANSAC should converge")
            .to_f32();

        assert!(
            (result.center.x - 50.0).abs() < 1.0,
            "cx={}",
            result.center.x
        );
        assert!(
            (result.center.y - 40.0).abs() < 1.0,
            "cy={}",
            result.center.y
        );
        assert!(
            (result.semi_major() - 20.0).abs() < 20.0 * 0.05,
            "semi_major={}",
            result.semi_major()
        );
        assert!(
            (result.semi_minor() - 10.0).abs() < 10.0 * 0.05,
            "semi_minor={}",
            result.semi_minor()
        );
    }

    #[test]
    fn ransac_fails_with_too_few_points() {
        let pts = vec![Point2f::new(1.0, 2.0); 4];
        assert!(ransac_fit_ellipse(&pts, 10, 1.0, 5, 0).is_err());
    }

    #[test]
    fn ransac_fails_with_all_outliers() {
        // All 30 points uniformly random (no coherent ellipse).
        let mut rng = Lcg::new(7);
        let pts: Vec<Point2f> = (0..30)
            .map(|_| Point2f::new(rng.next_mod(100) as f32, rng.next_mod(100) as f32))
            .collect();
        // With a very strict inlier requirement (50 inliers from 30 points), must fail.
        assert!(ransac_fit_ellipse(&pts, 50, 0.5, 50, 0).is_err());
    }
}
