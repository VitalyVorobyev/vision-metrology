//! Rigid and similarity transforms from point correspondences.
//!
//! [`fit_rigid`] and [`fit_similarity`] take matched point pairs and return the
//! transform `T` with `dst ≈ T · src`, the residual statistics, the pairs the
//! fit used and a parameter covariance. The pairs come from the caller: a
//! matcher, fiducials or measured features. Nothing here detects or matches.
//!
//! # Units
//!
//! The points are in the caller's units, and so are the residuals, the
//! translation and every length in [`FitConfig`] (`RobustLoss` constants,
//! `RansacConfig::inlier_tol`, `tol`). Metric-plane coordinates (millimetres on
//! the part's plane) are the intended use. Pixels are valid when the camera
//! looks straight at the plane, so that a planar motion of the part is a rigid
//! motion of the image.
//!
//! # Method
//!
//! A weighted closed form (Procrustes for the rigid fit, Umeyama for the
//! similarity) gives the least-squares transform. In 2-D it is a rotation by
//! construction, so a reflection is never returned. A [`RobustLoss`] reweights
//! that solve iteratively, and [`RansacConfig`] first finds a consensus set
//! from two-pair hypotheses.
//!
//! # Limits
//!
//! - The fit sees only the pairs. A part with a symmetry or a repeated pattern,
//!   matched consistently wrong (every feature paired with its neighbour one
//!   period along), gives a consistent transform with small residuals. It is
//!   the wrong pose, and nothing in the correspondences can show it.
//! - Mirrored correspondences have no rotation that explains them. The result is
//!   an error when the rotation is undetermined or RANSAC finds no consensus,
//!   and otherwise a rotation whose residuals are as large as the part.
//! - A projective or affine map is not fitted here.

use nalgebra::{Matrix2, Matrix3, Matrix4, SMatrix, Vector2};
use vm_primitives::{Error, Isometry2f, Point2f, Similarity2f, Vec2f};

use super::ransac::Lcg;
use super::uncertainty::{Evidence, Influence};
use super::{Fit, FitConfig, FitStatus, RansacConfig, RobustLoss};

/// A support whose spread is below this fraction of its coordinate magnitude is
/// coincident: about eight `f32` steps, under which the spread is rounding.
const COINCIDENT_REL: f64 = 8.0 * f32::EPSILON as f64;
/// The rotation is undetermined when the cross-correlation of the two supports
/// is below this fraction of the product of their spreads. True pairs give
/// about 1 and unrelated ones about `1/√n`; `f32` rounding of a support with
/// no correlation at all leaves about 1e-7 times its distance from the origin
/// in spreads.
const ROTATION_REL: f64 = 1e-4;
/// Rounds of refit-and-recollect on the RANSAC consensus.
const CONSENSUS_ROUNDS: usize = 3;

/// A rigid transform fitted to point pairs, with its covariance.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RigidFit {
    /// The transform `dst ≈ model · src`, and the statistics of the residual
    /// `‖dst − model · src‖` over the pairs used, in the units of the points.
    pub fit: Fit<Isometry2f>,
    /// Covariance of `(θ, tx, ty)`: the rotation angle in radians and the
    /// transform's translation, which is where the origin of `src` lands. Units
    /// are rad², the points' unit squared, and their products.
    ///
    /// It is the inverse of the normal equations at the final weights, scaled
    /// by the residual variance: `Σ w r² / (2·n_used − 3)`, corrected for what a
    /// robust loss does to the residuals. It describes random
    /// error in the pairs used. It does not cover a wrong matching. It is as
    /// accurate for a support far from the origin as for one at it.
    ///
    /// `None` when the fit did not converge, or when a Tukey radius lies inside the noise.
    pub covariance: Option<Matrix3<f64>>,
}

impl RigidFit {
    /// Covariance of the mapped point `model · p`, from [`covariance`](Self::covariance).
    /// `None` when `covariance` is.
    ///
    /// The translation's own variance grows with the distance from the support
    /// to the origin of `src`, because a rotation error swings it. This gives
    /// the uncertainty where it is needed.
    pub fn point_covariance(&self, p: Point2f) -> Option<Matrix2<f64>> {
        let cov = self.covariance?;
        let u = (self.fit.model * p).coords - self.fit.model.translation.vector;
        let (ux, uy) = (u.x as f64, u.y as f64);
        let j = SMatrix::<f64, 2, 3>::new(-uy, 1.0, 0.0, ux, 0.0, 1.0);
        Some(j * cov * j.transpose())
    }
}

/// A similarity transform fitted to point pairs, with its covariance.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SimilarityFit {
    /// The transform `dst ≈ model · src`, and the statistics of the residual
    /// `‖dst − model · src‖` over the pairs used, in the units of the points.
    pub fit: Fit<Similarity2f>,
    /// Covariance of `(θ, tx, ty, ln s)`: the rotation angle in radians, the
    /// transform's translation (where the origin of `src` lands) and the
    /// natural logarithm of the scale, whose standard deviation is the
    /// relative error of the scale.
    ///
    /// It is the inverse of the normal equations at the final weights, scaled
    /// by the residual variance: `Σ w r² / (2·n_used − 4)`, corrected for what a
    /// robust loss does to the residuals. `None` when the fit
    /// used two pairs: they determine a similarity exactly and leave no
    /// residual to estimate a variance from. Also `None` when the fit did not converge, or when
    /// a Tukey radius lies inside the noise.
    pub covariance: Option<Matrix4<f64>>,
}

impl SimilarityFit {
    /// Covariance of the mapped point `model · p`, from [`covariance`](Self::covariance).
    /// `None` when `covariance` is.
    pub fn point_covariance(&self, p: Point2f) -> Option<Matrix2<f64>> {
        let cov = self.covariance?;
        let u = (self.fit.model * p).coords - self.fit.model.isometry.translation.vector;
        let (ux, uy) = (u.x as f64, u.y as f64);
        let j = SMatrix::<f64, 2, 4>::new(-uy, 1.0, 0.0, ux, ux, 0.0, 1.0, uy);
        Some(j * cov * j.transpose())
    }
}

/// Fit the rigid transform (rotation and translation) with `dst ≈ T · src`.
///
/// `src[i]` and `dst[i]` are one pair. `weights`, when given, holds one
/// non-negative weight per pair, proportional to the inverse variance of that
/// pair's position error. Only their ratios matter, and a pair of weight zero
/// takes no part. `cfg` is read as by the other fitters, with its lengths in
/// the units of the points: `loss` reweights the residual `‖dst − T · src‖`,
/// and `ransac` draws two-pair hypotheses first.
///
/// Collinear points are a valid support. Two pairs are enough.
///
/// # Errors
/// - [`Error::SizeMismatch`] when `dst` or `weights` is not as long as `src`.
/// - [`Error::InsufficientData`] with fewer than two pairs of positive weight.
/// - [`Error::InvalidConfig`] for a negative or non-finite weight.
/// - [`Error::Degenerate`] for a non-finite coordinate; when the points of
///   either side coincide, also once the robust loss has discarded the rest;
///   when the rotation is undetermined; and when RANSAC finds fewer than
///   `min_inliers` consistent pairs.
///
/// # Example
/// ```
/// use vision_metrology::fit::{FitConfig, RansacConfig, RobustLoss, fit_rigid};
/// use vision_metrology::{Isometry2f, Point2f, Vec2f};
///
/// // Reference positions of six features on the part, in millimetres...
/// let src = [
///     Point2f::new(0.0, 0.0), Point2f::new(40.0, 0.0), Point2f::new(80.0, 0.0),
///     Point2f::new(0.0, 25.0), Point2f::new(40.0, 25.0), Point2f::new(80.0, 25.0),
/// ];
/// // ...and where they were measured in this frame. The last pair is a wrong match.
/// let truth = Isometry2f::new(Vec2f::new(120.0, 45.0), 0.35);
/// let mut dst: Vec<Point2f> = src.iter().map(|p| truth * p).collect();
/// dst[5] = Point2f::new(10.0, 300.0);
///
/// let cfg = FitConfig {
///     loss: RobustLoss::Tukey { c: 0.5 },
///     ransac: Some(RansacConfig { iters: 100, inlier_tol: 0.2, min_inliers: 4, seed: 1 }),
///     ..Default::default()
/// };
/// let pose = fit_rigid(&src, &dst, None, &cfg).unwrap();
/// assert!((pose.fit.model.rotation.angle() - 0.35).abs() < 1e-4);
/// assert_eq!(pose.fit.inliers, [0, 1, 2, 3, 4]);
/// assert!(pose.fit.rms < 1e-3);
/// ```
pub fn fit_rigid(
    src: &[Point2f],
    dst: &[Point2f],
    weights: Option<&[f32]>,
    cfg: &FitConfig,
) -> Result<RigidFit, Error> {
    let s = fit_pose(false, src, dst, weights, cfg)?;
    let unit = s.levers.covariance(false)?;
    let cov = (s.variance(3)).map(|v| unit.fixed_view::<3, 3>(0, 0) * v);
    let model = Isometry2f::new(s.pose.translation(), s.pose.theta() as f32);
    Ok(RigidFit {
        fit: s.into_fit(model),
        covariance: cov,
    })
}

/// Fit the similarity transform (rotation, uniform scale and translation) with
/// `dst ≈ T · src`.
///
/// The arguments, the support it accepts and the errors are those of
/// [`fit_rigid`]. Use it when the scale between the two point sets is not
/// known, for example reference coordinates in millimetres against uncalibrated
/// pixels. When the scale is known, [`fit_rigid`] on points brought to one unit
/// is the tighter fit.
///
/// With RANSAC, pairs that all end near one point are no consensus, because a similarity
/// can shrink every source onto it: the RMS distance of the destinations from their mean
/// must exceed `inlier_tol`.
///
/// # Errors
/// As [`fit_rigid`].
///
/// # Example
/// ```
/// use vision_metrology::fit::{FitConfig, fit_similarity};
/// use vision_metrology::{Point2f, Similarity2f, Vec2f};
///
/// let truth = Similarity2f::new(Vec2f::new(5.0, 40.0), -0.2, 1.5);
/// let src: Vec<Point2f> = (0..8)
///     .map(|i| Point2f::new((i % 4) as f32 * 10.0, (i / 4) as f32 * 15.0))
///     .collect();
/// let dst: Vec<Point2f> = src.iter().map(|p| truth * p).collect();
///
/// let pose = fit_similarity(&src, &dst, None, &FitConfig::default()).unwrap();
/// assert!((pose.fit.model.scaling() - 1.5).abs() < 1e-5);
/// ```
pub fn fit_similarity(
    src: &[Point2f],
    dst: &[Point2f],
    weights: Option<&[f32]>,
    cfg: &FitConfig,
) -> Result<SimilarityFit, Error> {
    let s = fit_pose(true, src, dst, weights, cfg)?;
    let unit = s.levers.covariance(true)?;
    let cov = s.variance(4).map(|v| unit * v);
    let model = Similarity2f::new(
        s.pose.translation(),
        s.pose.theta() as f32,
        s.pose.scale as f32,
    );
    Ok(SimilarityFit {
        fit: s.into_fit(model),
        covariance: cov,
    })
}

/// `q = scale · R · p + t`, held in `f64` between solves.
#[derive(Debug, Clone, Copy)]
struct Pose {
    cos: f64,
    sin: f64,
    scale: f64,
    t: Vector2<f64>,
}

impl Pose {
    /// `scale · R · p`: the mapped point without the translation.
    #[inline]
    fn lever(&self, p: Point2f) -> Vector2<f64> {
        let (x, y) = (p.x as f64, p.y as f64);
        Vector2::new(self.cos * x - self.sin * y, self.sin * x + self.cos * y) * self.scale
    }

    #[inline]
    fn residual_sq(&self, p: Point2f, q: Point2f) -> f64 {
        (self.lever(p) + self.t - Vector2::new(q.x as f64, q.y as f64)).norm_squared()
    }

    #[inline]
    fn residual(&self, p: Point2f, q: Point2f) -> f64 {
        self.residual_sq(p, q).sqrt()
    }

    fn theta(&self) -> f64 {
        self.sin.atan2(self.cos)
    }

    fn translation(&self) -> Vec2f {
        Vec2f::new(self.t.x as f32, self.t.y as f32)
    }
}

/// One weighted solve: the pose, the source centroid and the source's weighted
/// RMS spread about it.
struct Solve {
    pose: Pose,
    centroid: Point2f,
    spread: f64,
}

/// The weighted sums of the levers `u = scale · R · p` that the normal equations hold:
/// their total weight, their mean and their scatter `Σ w ‖u − ū‖²` about it.
struct Levers {
    weight: f64,
    mean: Vector2<f64>,
    scatter: f64,
}

impl Levers {
    /// The inverse of the normal equations over `(θ, tx, ty, ln s)`, for a unit residual
    /// variance; without the scale its row and column are zero.
    ///
    /// The rows are `J = [perp(u) | I | u]`. About the mean lever the sums of `u` vanish:
    /// the angle, the logarithm of the scale and the mean's own image are uncorrelated,
    /// with variances `1/scatter`, `1/scatter` and `I/weight`. The translation is that
    /// image less the mean lever, `δt = δc − perp(ū) δθ − ū δln s`. Inverting the sums
    /// about the origin instead loses the scatter under `weight · ‖ū‖²`.
    fn covariance(&self, similarity: bool) -> Result<Matrix4<f64>, Error> {
        if !(self.scatter > 0.0 && self.weight > 0.0) {
            return Err(Error::Degenerate(
                "pose fit: the normal equations are singular",
            ));
        }
        let turn = 1.0 / self.scatter;
        let grow = if similarity { turn } else { 0.0 };
        let (x, y) = (self.mean.x, self.mean.y);
        let (xx, xy, yy) = (x * x, (grow - turn) * x * y, y * y);
        let own = 1.0 / self.weight;
        let (tx, ty) = (own + turn * yy + grow * xx, own + turn * xx + grow * yy);
        #[rustfmt::skip]
        let cov = Matrix4::new(
            turn,      turn * y,  -turn * x, 0.0,
            turn * y,  tx,        xy,        -grow * x,
            -turn * x, xy,        ty,        -grow * y,
            0.0,       -grow * x, -grow * y, grow,
        );
        Ok(cov)
    }
}

/// What both public fits share: the pose, the pairs used, their residual sums
/// and the levers behind the covariance.
struct Solved {
    pose: Pose,
    status: FitStatus,
    used: Vec<u32>,
    influence: Influence,
    /// The sum of the loss weights, over both coordinates of each pair.
    weight: f64,
    rms: f32,
    max_dev: f32,
    levers: Levers,
}

impl Solved {
    /// The variance of one coordinate, for a model of `params` parameters. `None` when no
    /// residual is left for it, or the fit is not one to state it for.
    fn variance(&self, params: usize) -> Option<f64> {
        let n = 2 * self.used.len();
        if n <= params || self.status != FitStatus::Converged {
            return None;
        }
        let mean_sq = self.influence.mean_sq(self.weight, n, params);
        Some(mean_sq * n as f64 / (n - params) as f64).filter(|v| v.is_finite())
    }

    fn into_fit<M>(self, model: M) -> Fit<M> {
        Fit {
            model,
            status: self.status,
            rms: self.rms,
            max_dev: self.max_dev,
            n_used: self.used.len(),
            inliers: self.used,
            // `RigidFit` and `SimilarityFit` hold the covariance.
            evidence: Evidence::NONE,
        }
    }
}

fn fit_pose(
    similarity: bool,
    src: &[Point2f],
    dst: &[Point2f],
    weights: Option<&[f32]>,
    cfg: &FitConfig,
) -> Result<Solved, Error> {
    cfg.validate()?;
    let active = validate(src, dst, weights)?;
    let support = match &cfg.ransac {
        Some(rc) => consensus(similarity, src, dst, weights, &active, rc)?,
        None => active,
    };
    let (p, q, base) = gather(src, dst, weights, &support);

    let mut w = base.clone();
    let mut sol = solve(similarity, &p, &q, &w)?;
    let residuals = |pose: Pose| p.iter().zip(&q).map(move |(&a, &b)| pose.residual(a, b));
    let max_resid = residuals(sol.pose).fold(0.0f64, f64::max) as f32;

    // The closed form is the best fit without a loss.
    let mut status = FitStatus::Converged;
    if cfg.loss != RobustLoss::None {
        status = FitStatus::NotConverged;
        for iter in 0..cfg.max_iters {
            // Annealed as in the other fitters: a small Tukey radius on a contaminated
            // start would reject the inliers.
            let loss = cfg.loss.annealed(iter, max_resid);
            for ((wi, &b), r) in w.iter_mut().zip(&base).zip(residuals(sol.pose)) {
                *wi = b * loss.weight(r as f32);
            }
            let next = solve(similarity, &p, &q, &w)?;
            // How far the fit moved, as a length at the edge of the support.
            let c = sol.centroid;
            let shift = (next.pose.lever(c) + next.pose.t - sol.pose.lever(c) - sol.pose.t).norm();
            let turn = (next.pose.sin * sol.pose.cos - next.pose.cos * sol.pose.sin).abs()
                * sol.pose.scale
                + (next.pose.scale - sol.pose.scale).abs();
            let moved = shift + turn * sol.spread;
            sol = next;
            if loss == cfg.loss {
                status = FitStatus::after(moved, cfg.tol, sol.spread * sol.pose.scale);
            }
            if moved < cfg.tol as f64 && loss == cfg.loss {
                break;
            }
        }
        for ((wi, &b), r) in w.iter_mut().zip(&base).zip(residuals(sol.pose)) {
            *wi = b * cfg.loss.weight(r as f32);
        }
    }

    let pose = sol.pose;
    let mut used = Vec::with_capacity(support.len());
    let (mut sum_r2, mut max_dev) = (0.0f64, 0.0f64);
    let (mut influence, mut loss_weight) = (Influence::default(), 0.0f64);
    let (mut weight, mut mean) = (0.0f64, Vector2::<f64>::zeros());
    for (k, &i) in support.iter().enumerate() {
        if w[k] <= 0.0 {
            continue;
        }
        used.push(i);
        let r2 = pose.residual_sq(p[k], q[k]);
        // A residual has two coordinates. Along itself a change of it moves the influence by the
        // slope of the loss, and across itself, where it only turns, by the weight.
        let (lw, r2_base) = (w[k] / base[k], base[k] * r2);
        let slope = cfg.loss.slope(lw);
        influence.square += lw * lw * r2_base;
        influence.slope += slope + lw;
        influence.slope_sq += slope * slope + lw * lw;
        loss_weight += 2.0 * lw;
        sum_r2 += r2;
        max_dev = max_dev.max(r2);
        weight += w[k];
        mean += pose.lever(p[k]) * w[k];
    }
    let max_dev = max_dev.sqrt();
    if used.len() < 2 {
        return Err(Error::Degenerate(
            "pose fit: fewer than two pairs survive the robust loss",
        ));
    }
    let mean = mean / weight;
    let scatter = (p.iter().zip(&w))
        .filter(|&(_, &w)| w > 0.0)
        .map(|(&p, &w)| w * (pose.lever(p) - mean).norm_squared())
        .sum();
    Ok(Solved {
        pose,
        status,
        rms: (sum_r2 / used.len() as f64).sqrt() as f32,
        max_dev: max_dev as f32,
        used,
        influence,
        weight: loss_weight,
        levers: Levers {
            weight,
            mean,
            scatter,
        },
    })
}

/// Check the inputs and list the pairs of positive weight, ascending.
fn validate(src: &[Point2f], dst: &[Point2f], weights: Option<&[f32]>) -> Result<Vec<u32>, Error> {
    if dst.len() != src.len() {
        return Err(Error::SizeMismatch {
            expected: src.len(),
            actual: dst.len(),
        });
    }
    if let Some(w) = weights {
        if w.len() != src.len() {
            return Err(Error::SizeMismatch {
                expected: src.len(),
                actual: w.len(),
            });
        }
        if w.iter().any(|&v| !(v.is_finite() && v >= 0.0)) {
            return Err(Error::InvalidConfig(
                "pose fit: weights must be finite and non-negative",
            ));
        }
    }
    let finite = |p: &Point2f| p.x.is_finite() && p.y.is_finite();
    if !(src.iter().all(finite) && dst.iter().all(finite)) {
        return Err(Error::Degenerate("pose fit: input points must be finite"));
    }
    let active: Vec<u32> = (0..src.len() as u32)
        .filter(|&i| weights.is_none_or(|w| w[i as usize] > 0.0))
        .collect();
    if active.len() < 2 {
        return Err(Error::InsufficientData {
            need: 2,
            got: active.len(),
        });
    }
    Ok(active)
}

fn gather(
    src: &[Point2f],
    dst: &[Point2f],
    weights: Option<&[f32]>,
    idx: &[u32],
) -> (Vec<Point2f>, Vec<Point2f>, Vec<f64>) {
    let at = |i: &u32| *i as usize;
    (
        idx.iter().map(|i| src[at(i)]).collect(),
        idx.iter().map(|i| dst[at(i)]).collect(),
        idx.iter()
            .map(|i| weights.map_or(1.0, |w| w[at(i)] as f64))
            .collect(),
    )
}

/// The weighted closed form. With centred points `p'`, `q'`, the rotation
/// maximises `Σ w q'ᵀ R p'`, which in 2-D is the angle of
/// `(Σ w p'·q', Σ w p'×q')`: a rotation whatever the data, never a reflection.
/// The similarity's scale is that correlation over the source's spread.
// Invariant 20: every sum is `f64`.
fn solve(similarity: bool, p: &[Point2f], q: &[Point2f], w: &[f64]) -> Result<Solve, Error> {
    let (mut sw, mut mp, mut mq) = (0.0f64, Vector2::<f64>::zeros(), Vector2::<f64>::zeros());
    let (mut mag_p, mut mag_q) = (0.0f64, 0.0f64);
    let wide = |a: Point2f| Vector2::new(a.x as f64, a.y as f64);
    for ((&a, &b), &wi) in p.iter().zip(q).zip(w) {
        if wi <= 0.0 {
            continue;
        }
        let (a, b) = (wide(a), wide(b));
        sw += wi;
        mp += a * wi;
        mq += b * wi;
        mag_p = mag_p.max(a.amax());
        mag_q = mag_q.max(b.amax());
    }
    if sw <= 0.0 {
        return Err(Error::Degenerate("pose fit: all pairs were down-weighted"));
    }
    let (mp, mq) = (mp / sw, mq / sw);

    let (mut dot, mut cross, mut spp, mut sqq) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for ((&a, &b), &wi) in p.iter().zip(q).zip(w) {
        let (a, b) = (wide(a) - mp, wide(b) - mq);
        dot += wi * a.dot(&b);
        cross += wi * (a.x * b.y - a.y * b.x);
        spp += wi * a.norm_squared();
        sqq += wi * b.norm_squared();
    }
    let coincident = |s: f64, mag: f64| s <= sw * (COINCIDENT_REL * mag).powi(2);
    if coincident(spp, mag_p) {
        return Err(Error::Degenerate(
            "pose fit: the source points are coincident",
        ));
    }
    if coincident(sqq, mag_q) {
        return Err(Error::Degenerate(
            "pose fit: the destination points are coincident",
        ));
    }
    let rho = dot.hypot(cross);
    if rho <= ROTATION_REL * (spp * sqq).sqrt() {
        return Err(Error::Degenerate("pose fit: the rotation is undetermined"));
    }
    let (cos, sin) = (dot / rho, cross / rho);
    let scale = if similarity { rho / spp } else { 1.0 };
    let turned = Vector2::new(cos * mp.x - sin * mp.y, sin * mp.x + cos * mp.y) * scale;
    Ok(Solve {
        pose: Pose {
            cos,
            sin,
            scale,
            t: mq - turned,
        },
        centroid: Point2f::new(mp.x as f32, mp.y as f32),
        spread: (spp / sw).sqrt(),
    })
}

/// Mean squared distance of points from their mean.
fn spread_sq(pts: impl Iterator<Item = Point2f> + Clone) -> f64 {
    let wide = |p: Point2f| Vector2::new(f64::from(p.x), f64::from(p.y));
    let n = pts.clone().count().max(1) as f64;
    let mean = pts.clone().map(wide).sum::<Vector2<f64>>() / n;
    pts.map(|p| (wide(p) - mean).norm_squared()).sum::<f64>() / n
}

/// RANSAC over two-pair hypotheses, returning the consensus indices, ascending.
///
/// The best hypothesis is then refitted on its own consensus and the consensus
/// recollected, while that grows: a two-pair pose carries the noise of its two
/// pairs, and would otherwise leave true pairs far from them outside the
/// tolerance.
fn consensus(
    similarity: bool,
    src: &[Point2f],
    dst: &[Point2f],
    weights: Option<&[f32]>,
    active: &[u32],
    rc: &RansacConfig,
) -> Result<Vec<u32>, Error> {
    let tol = rc.inlier_tol as f64;
    let tol_sq = tol * tol;
    let inlier = |pose: &Pose, i: u32| pose.residual_sq(src[i as usize], dst[i as usize]) <= tol_sq;
    // A similarity can shrink all sources onto one scene point, and then every pair that ends
    // there agrees with it, whatever its source.
    let collapsed = |pose: &Pose| {
        let ends = |k: &&u32| inlier(pose, **k);
        let ends = active.iter().filter(ends).map(|&k| dst[k as usize]);
        similarity && spread_sq(ends) <= tol_sq
    };
    let mut rng = Lcg::new(rc.seed);
    let mut best: Option<(usize, Pose)> = None;

    for _ in 0..rc.iters {
        let i = active[rng.next_mod(active.len())] as usize;
        let j = active[rng.next_mod(active.len())] as usize;
        if i == j {
            continue;
        }
        // A rigid motion keeps lengths: two inliers cannot disagree by more than 2·tol.
        if !similarity
            && ((src[j] - src[i]).norm() - (dst[j] - dst[i]).norm()).abs() as f64 > 2.0 * tol
        {
            continue;
        }
        let Ok(hyp) = solve(
            similarity,
            &[src[i], src[j]],
            &[dst[i], dst[j]],
            &[1.0, 1.0],
        ) else {
            continue;
        };
        let count = active.iter().filter(|&&k| inlier(&hyp.pose, k)).count();
        if best.is_none_or(|(n, _)| count > n) && !collapsed(&hyp.pose) {
            best = Some((count, hyp.pose));
        }
    }

    let no_consensus = Error::Degenerate("pose fit: RANSAC found no consensus");
    let Some((_, pose)) = best else {
        return Err(no_consensus);
    };
    let collect = |pose: &Pose| -> Vec<u32> {
        active
            .iter()
            .copied()
            .filter(|&k| inlier(pose, k))
            .collect()
    };
    let mut inliers = collect(&pose);
    for _ in 0..CONSENSUS_ROUNDS {
        let (p, q, w) = gather(src, dst, weights, &inliers);
        let Ok(refit) = solve(similarity, &p, &q, &w) else {
            break;
        };
        let next = collect(&refit.pose);
        if next.len() <= inliers.len() {
            break;
        }
        inliers = next;
    }
    if inliers.len() < rc.min_inliers.max(2) {
        return Err(no_consensus);
    }
    Ok(inliers)
}

#[cfg(test)]
mod tests {
    use super::{Pose, solve};
    use nalgebra::Vector2;
    use vm_primitives::Point2f;

    fn grid() -> Vec<Point2f> {
        (0..12)
            .map(|i| Point2f::new((i % 4) as f32 * 7.0 - 3.0, (i / 4) as f32 * 5.0 + 2.0))
            .collect()
    }

    fn apply(pose: &Pose, p: &[Point2f]) -> Vec<Point2f> {
        p.iter()
            .map(|&a| {
                let m = pose.lever(a) + pose.t;
                Point2f::new(m.x as f32, m.y as f32)
            })
            .collect()
    }

    #[test]
    fn closed_form_recovers_both_models() {
        let truth = Pose {
            cos: 0.7f64.cos(),
            sin: 0.7f64.sin(),
            scale: 1.0,
            t: Vector2::new(4.0, -9.0),
        };
        let p = grid();
        let w = vec![1.0; p.len()];
        let rigid = solve(false, &p, &apply(&truth, &p), &w).unwrap().pose;
        assert!((rigid.theta() - 0.7).abs() < 1e-6, "{}", rigid.theta());
        assert!((rigid.t - truth.t).norm() < 1e-4, "{:?}", rigid.t);

        let scaled = Pose {
            scale: 2.5,
            ..truth
        };
        let sim = solve(true, &p, &apply(&scaled, &p), &w).unwrap().pose;
        assert!((sim.scale - 2.5).abs() < 1e-6, "{}", sim.scale);
        assert!((sim.theta() - 0.7).abs() < 1e-6);
    }

    /// The closed form has no reflection to return: on an exact mirror image of
    /// an isotropic support the correlation vanishes and the solve says so.
    #[test]
    fn a_mirrored_square_has_no_rotation() {
        let p = [
            Point2f::new(1.0, 1.0),
            Point2f::new(-1.0, 1.0),
            Point2f::new(-1.0, -1.0),
            Point2f::new(1.0, -1.0),
        ];
        let q: Vec<Point2f> = p.iter().map(|a| Point2f::new(a.x, -a.y)).collect();
        assert!(solve(false, &p, &q, &[1.0; 4]).is_err());
        assert!(solve(true, &p, &q, &[1.0; 4]).is_err());
    }
}
