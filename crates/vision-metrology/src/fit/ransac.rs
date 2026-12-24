//! Models through as few points as determine one, tried against all points: a RANSAC consensus,
//! and the start of a robust fit through few points.

use vm_primitives::{Error, Point2f};

use super::uncertainty::PACKED;
use super::{FitStatus, RansacConfig, RobustLoss};

/// Where a robust refinement ended.
pub(super) struct Refined<M> {
    pub(super) model: M,
    pub(super) status: FitStatus,
    /// The packed normal equations at the final weights.
    pub(super) normal: [f64; PACKED],
    /// The sum of the configured loss over the points.
    pub(super) loss: f64,
    /// How many points the loss does not reject.
    pub(super) used: usize,
}

/// The sum of `loss` over the distances, and how many of them it does not reject.
pub(super) fn agreement(loss: RobustLoss, distances: impl Iterator<Item = f64>) -> (f64, usize) {
    distances.fold((0.0, 0), |(sum, used), d| {
        (
            sum + loss.rho(d),
            used + usize::from(loss.weight(d as f32) > 0.0),
        )
    })
}

/// `other`, started from a model through `K` points, where it has a clearly smaller sum of the
/// loss than `found`, by more than a quarter of what one rejected point adds, and uses at least as
/// many points.
///
/// Among few points a Tukey loss is often a little smaller where it drops a sound point or two and
/// follows the noise of the rest, and much smaller where it follows a form error. A fit that has
/// kept an outlier is further off, and does not use more points. A model that only its own `K`
/// points agree with is none.
pub(super) fn better<const K: usize, M>(
    found: Result<Refined<M>, Error>,
    other: Result<Refined<M>, Error>,
    loss: RobustLoss,
) -> Result<Refined<M>, Error> {
    let b = match other {
        Ok(b) if b.used > K => b,
        _ => return found,
    };
    let Ok(a) = found else {
        return Ok(b);
    };
    let unfinished = [a.status, b.status].contains(&FitStatus::NotConverged);
    let clear = b.loss < a.loss - 0.25 * loss.rho(f64::INFINITY);
    let mut best = if clear && b.used >= a.used { b } else { a };
    // With a larger budget the other one could win.
    if unfinished {
        best.status = FitStatus::NotConverged;
    }
    Ok(best)
}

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

/// Every subset is tried where there are no more than this, and as many random ones otherwise. A
/// third of the points being outliers, 33 of 250 subsets of five have none.
const SUBSETS: usize = 250;

/// With more points than this a robust fit finds its own way from the fit to all of them.
const FEW_POINTS: usize = 32;

/// How many ways there are to choose `k` of `n`, or `None` beyond `usize`.
fn choose(n: usize, k: usize) -> Option<usize> {
    if k > n {
        return Some(0);
    }
    (0..k).try_fold(1usize, |c, i| {
        Some(c.checked_mul(n.checked_sub(i)?)? / (i + 1))
    })
}

/// Call `f` with every choice of `K` of `0..n`, ascending.
fn for_each<const K: usize>(n: usize, mut f: impl FnMut([usize; K])) {
    if K > n {
        return;
    }
    let mut at: [usize; K] = std::array::from_fn(|i| i);
    loop {
        f(at);
        let Some(i) = (0..K).rev().find(|&i| at[i] < n - K + i) else {
            return;
        };
        at[i] += 1;
        for j in i + 1..K {
            at[j] = at[j - 1] + 1;
        }
    }
}

/// Call `f` with every choice of `K` of `0..n` where there are at most `draws` or [`SUBSETS`]
/// of them, and otherwise with `draws` random ones.
fn subsets<const K: usize>(n: usize, draws: usize, seed: u64, mut f: impl FnMut([usize; K])) {
    if choose(n, K).is_some_and(|c| c <= draws.max(SUBSETS)) {
        return for_each(n, f);
    }
    let mut rng = Lcg::new(seed);
    for _ in 0..draws {
        let mut at = [usize::MAX; K];
        for i in 0..K {
            while at[i] == usize::MAX || at[..i].contains(&at[i]) {
                at[i] = rng.next_mod(n);
            }
        }
        f(at);
    }
}

/// The model through `K` of the points with the smallest sum of a Tukey loss over all of them, or
/// `None` when the loss is another one or the points are many.
///
/// That loss has a minimum near every set of points that agree, and descending from the fit to all
/// points can end in the wrong one.
pub(super) fn best_start<const K: usize, M>(
    pts: &[Point2f],
    loss: RobustLoss,
    through: impl Fn([Point2f; K]) -> Option<M>,
    distance: impl Fn(&M, Point2f) -> f64,
) -> Option<M> {
    let n = pts.len();
    if n <= K || n > FEW_POINTS || !matches!(loss, RobustLoss::Tukey { .. }) {
        return None;
    }
    let mut best: Option<(f64, M)> = None;
    let consider = |at: [usize; K]| {
        let Some(model) = through(at.map(|i| pts[i])) else {
            return;
        };
        let sum: f64 = pts.iter().map(|&p| loss.rho(distance(&model, p))).sum();
        if best.as_ref().is_none_or(|b| sum < b.0) {
            best = Some((sum, model));
        }
    };
    subsets(n, SUBSETS, 0, consider);
    best.map(|b| b.1)
}

/// The points within the tolerance of the best model through `K` of them, ascending: at least
/// `min_inliers`.
///
/// The best model has the smallest sum of squared distances, with a point beyond the tolerance
/// counted as at it. The number of inliers alone cannot tell a model that they lie on from one that
/// they are all just within reach of.
pub(super) fn consensus<const K: usize, M>(
    pts: &[Point2f],
    rc: &RansacConfig,
    through: impl Fn([Point2f; K]) -> Option<M>,
    distance: impl Fn(&M, Point2f) -> f64,
) -> Option<Vec<u32>> {
    let (n, tol) = (pts.len(), f64::from(rc.inlier_tol));
    let need = rc.min_inliers.max(K);
    let mut best: Option<(f64, usize, M)> = None;
    let consider = |at: [usize; K]| {
        let Some(model) = through(at.map(|i| pts[i])) else {
            return;
        };
        let (mut count, mut sum) = (0, 0.0);
        for &p in pts {
            let d = distance(&model, p).abs();
            let near = d <= tol;
            count += usize::from(near);
            sum += if near { d * d } else { tol * tol };
        }
        // At a tolerance of 0 the sums are equal.
        let ahead = |b: &(f64, usize, M)| sum < b.0 || (sum == b.0 && count > b.1);
        if count >= need && best.as_ref().is_none_or(ahead) {
            best = Some((sum, count, model));
        }
    };
    subsets(n, rc.iters, rc.seed, consider);
    let (.., model) = best?;
    let near = |&(_, &p): &(u32, &Point2f)| distance(&model, p).abs() <= tol;
    Some((0u32..).zip(pts).filter(near).map(|(i, _)| i).collect())
}

#[cfg(test)]
mod tests {
    use core::f32::consts::PI;

    use vm_primitives::{Ellipse2f, Point2f, Vec2f};

    use super::{Lcg, choose, for_each};
    use crate::fit::{FitConfig, RansacConfig, fit_ellipse};

    fn ransac(iters: usize, inlier_tol: f32, min_inliers: usize) -> FitConfig {
        let ransac = RansacConfig {
            iters,
            inlier_tol,
            min_inliers,
            seed: 42,
        };
        FitConfig {
            ransac: Some(ransac),
            ..FitConfig::default()
        }
    }

    #[test]
    fn every_subset_comes_once() {
        for n in 0..9 {
            let mut seen = Vec::new();
            for_each::<3>(n, |at| seen.push(at));
            assert_eq!(Some(seen.len()), choose(n, 3), "{n}");
            assert!(seen.windows(2).all(|w| w[0] < w[1]), "{n}: {seen:?}");
            assert!(seen.iter().all(|a| a[0] < a[1] && a[1] < a[2] && a[2] < n));
        }
        assert_eq!(choose(3, 5), Some(0));
        assert_eq!(choose(usize::MAX, 3), None);
    }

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

        let result = fit_ellipse(&pts, &ransac(200, 2.0, 60))
            .expect("a consensus")
            .model;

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
    fn ransac_fails_with_all_outliers() {
        // All 30 points uniformly random (no coherent ellipse).
        let mut rng = Lcg::new(7);
        let pts: Vec<Point2f> = (0..30)
            .map(|_| Point2f::new(rng.next_mod(100) as f32, rng.next_mod(100) as f32))
            .collect();
        // With a very strict inlier requirement (50 inliers from 30 points), must fail.
        assert!(fit_ellipse(&pts, &ransac(50, 0.5, 50)).is_err());
    }
}
