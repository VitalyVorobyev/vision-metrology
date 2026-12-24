//! Robust fitting of geometric primitives to point sets.
//!
//! Every fit returns a [`Fit<M>`] carrying not just the model but the
//! **residual statistics** a metrology user actually gates on: `rms` and
//! `max_dev` in the unit of the points, and which input points were used. A measurement without
//! a residual is not a measurement — it is a number.
//!
//! # What separates these from an algebraic fit
//!
//! Algebraic fits minimise `Σ F(pᵢ)²` for some implicit polynomial `F`, which
//! is fast, closed-form, and **biased**: points where `‖∇F‖` is large are
//! weighted more heavily, so a partial arc pulls the centre in. Each fitter here
//! uses the algebraic solution as an *initial guess* and then refines it against
//! the true orthogonal (geometric) distance. On a 90° arc of a 100 px circle
//! with 0.2 px noise that is the difference between ~0.4 px and ~0.02 px of
//! radius bias.
//!
//! # Robustness
//!
//! [`RobustLoss`] applies iteratively-reweighted least squares on top of the
//! geometric refinement — Huber for mild contamination, Tukey to reject
//! outliers outright. For gross contamination (a wrong contour, a second edge),
//! enable [`RansacConfig`] as well: RANSAC finds the consensus set, then the
//! robust refinement polishes it.
//!
//! # Shapes of several parts
//!
//! [`fit_rect`] and [`fit_slot`] fit one shape to points whose side is known, and report
//! each side alone beside it.
//!
//! # Planes
//!
//! [`fit_plane`] fits a height `z(x, y)` to points in space, such as the surface that a laser scanner sees.
//!
//! # Transforms from point pairs
//!
//! [`fit_rigid`] and [`fit_similarity`] fit the transform `dst ≈ T · src` to
//! matched points, with the same [`FitConfig`]. Their residual is the distance
//! between a destination and its mapped source, in the units of the points,
//! and they add a parameter covariance ([`RigidFit`], [`SimilarityFit`]).
//!
//! # Numerics
//!
//! Points are stored as `f32` (pixel coordinates never need more), but every
//! accumulation — normal equations, moments, residual sums — runs in `f64`.
//! Summing 10 000 squared coordinates near 2000 px overflows `f32`'s 24-bit
//! mantissa long before the fit converges.
//!
//! # Invalid points
//!
//! A NaN or infinite coordinate is an [`Error::Degenerate`] from every fitter, with or
//! without RANSAC. No fitter skips the point, because a point that could not be measured is
//! the caller's to handle.
//!
//! # Example
//! ```
//! use vision_metrology::fit::{FitConfig, fit_circle};
//! use vision_metrology::{Circle2f, Point2f};
//!
//! let truth = Circle2f { center: Point2f::new(50.0, 40.0), radius: 25.0 };
//! let pts: Vec<Point2f> = (0..40)
//!     .map(|i| truth.point_at(i as f32 * core::f32::consts::TAU / 40.0))
//!     .collect();
//!
//! let fit = fit_circle(&pts, &FitConfig::default()).unwrap();
//! assert!((fit.model.radius - 25.0).abs() < 1e-3);
//! assert!(fit.rms < 1e-3);
//! ```

mod circle;
mod conic;
mod ellipse;
mod ellipse_geom;
mod joint;
mod line;
mod plane;
mod pose;
mod ransac;
mod rect;
mod slot;
pub(crate) mod uncertainty;

pub use circle::fit_circle;
pub use ellipse::fit_ellipse;
pub use line::fit_line;
pub use plane::{PlaneFit, fit_plane};
pub use pose::{RigidFit, SimilarityFit, fit_rigid, fit_similarity};
pub use rect::{RectFit, fit_rect};
pub use slot::{SlotFit, fit_slot};

use uncertainty::{Evidence, PACKED, Used};
use vm_primitives::{Error, Point2f};

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// Down-weighting applied to large residuals during refinement.
///
/// The tuning constant is in the **unit of the points**, not in units of σ: metrology residuals
/// have a physical scale, and a fixed threshold is easier to reason about than one that moves
/// with the data. For points in millimetres, 0.3 px at 0.05 mm per pixel is 0.015.
///
/// Every fitter returns [`Error::InvalidConfig`] for a constant that is NaN or negative,
/// and for a Tukey radius of 0, which would reject every point. An infinite constant is
/// plain least squares.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub enum RobustLoss {
    /// Plain least squares. Every point counts fully.
    #[default]
    None,
    /// Quadratic within `k`, linear beyond. Reduces the pull of moderate
    /// outliers without discarding them.
    Huber {
        /// Transition radius, in the unit of the points. At 0, the fit minimises the sum of the distances
        /// instead of their squares; points within 1e-6 px still count fully.
        k: f32,
    },
    /// Zero weight beyond `c`. Rejects outliers outright.
    ///
    /// The fit to all the points is a poor start among few points, where one outlier pulls it
    /// far. So a line, a circle or an ellipse through up to 32 points is also refined from the
    /// best curve through as few of them as determine one. That result is returned where it fits
    /// clearly better and uses at least as many points.
    /// That needs a few more sound points than the 2, 3 or 5 parameters call for: ten points of
    /// which two are outliers are enough for a circle, and not for an ellipse. With more
    /// than 32 points and many outliers, set [`FitConfig::ransac`].
    Tukey {
        /// Rejection radius, in the unit of the points, above 0.
        c: f32,
    },
}

impl RobustLoss {
    /// Whether the constant is one that the fitters accept.
    fn validate(self) -> Result<(), Error> {
        match self {
            Self::Huber { k } if k.is_nan() || k < 0.0 => Err(Error::InvalidConfig(
                "fit: the Huber constant must not be negative or NaN",
            )),
            Self::Tukey { c } if c.is_nan() || c <= 0.0 => Err(Error::InvalidConfig(
                "fit: the Tukey constant must be positive",
            )),
            _ => Ok(()),
        }
    }

    /// The loss to use on IRLS iteration `iter`, given the largest residual
    /// seen at the start.
    ///
    /// Tukey is non-convex, so it only converges from a starting guess that is
    /// already close. But the algebraic initialisation is computed from *all*
    /// the points, outliers included — so a small rejection radius applied
    /// immediately throws away the inliers and keeps whatever the corrupted fit
    /// happened to pass through. (Measured: one outlier 70 px off a 40-point
    /// circle left a Tukey fit standing on 2 points.)
    ///
    /// Graduated non-convexity fixes it: start with a radius that admits every
    /// point, shrink geometrically, and stop at the configured value. Huber is
    /// convex and needs none of this, so it is returned unchanged.
    #[inline]
    pub(crate) fn annealed(self, iter: usize, max_residual: f32) -> Self {
        match self {
            Self::Tukey { c } => {
                let start = max_residual.max(c);
                Self::Tukey {
                    c: (start * 0.6f32.powi(iter as i32)).max(c),
                }
            }
            other => other,
        }
    }

    /// IRLS weight for a residual of `r` pixels.
    #[inline]
    pub(crate) fn weight(self, r: f32) -> f64 {
        let r = r.abs() as f64;
        match self {
            Self::None => 1.0,
            Self::Huber { k } => {
                let k = k.max(1e-6) as f64;
                if r <= k { 1.0 } else { k / r }
            }
            Self::Tukey { c } => {
                let c = c.max(1e-6) as f64;
                if r >= c {
                    0.0
                } else {
                    let u = 1.0 - (r / c) * (r / c);
                    u * u
                }
            }
        }
    }

    /// The slope `ψ′` of the influence `ψ(r) = r·weight(r)`, at a residual of this weight.
    #[inline]
    pub(crate) fn slope(self, weight: f64) -> f64 {
        match self {
            Self::None => 1.0,
            Self::Huber { .. } => f64::from(weight >= 1.0),
            // `(1 − u)(1 − 5u)` with `u = (r/c)²`, and the weight is `(1 − u)²`.
            Self::Tukey { .. } => {
                let s = weight.sqrt();
                s * (5.0 * s - 4.0)
            }
        }
    }

    /// The loss itself: `ρ(r)` with `ρ'(r) = 2·r·weight(r)` and `ρ(0) = 0`.
    pub(crate) fn rho(self, r: f64) -> f64 {
        match self {
            Self::None => r * r,
            Self::Huber { k } => {
                let (r, k) = (r.abs(), k.max(1e-6) as f64);
                if r <= k { r * r } else { k * (2.0 * r - k) }
            }
            Self::Tukey { c } => {
                let c = c.max(1e-6) as f64;
                if r.abs() >= c {
                    c * c / 3.0
                } else {
                    // `c²/3 · (1 − (1 − q)³)` expanded: that form cancels when `c` is far
                    // above the residuals, and is NaN for an infinite `c`.
                    let q = (r / c) * (r / c);
                    r * r * (1.0 - q + q * q / 3.0)
                }
            }
        }
    }
}

/// Optional RANSAC pre-stage for grossly contaminated point sets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RansacConfig {
    /// Hypotheses to draw, at least 1. A line, a circle or an ellipse through few points tries
    /// every choice of 2, 3 or 5 points instead where there are at most this many, or 250:
    /// up to 22 points for a line, 12 for a circle and 9 for an ellipse.
    pub iters: usize,
    /// Orthogonal distance, in the unit of the points, within which a point is an inlier. Not negative.
    pub inlier_tol: f32,
    /// Reject the fit unless at least this many points agree.
    pub min_inliers: usize,
    /// Seed for the internal LCG. The same seed always gives the same answer —
    /// library code carries no ambient randomness.
    // Invariant 12.
    pub seed: u64,
}

impl Default for RansacConfig {
    fn default() -> Self {
        Self {
            iters: 200,
            inlier_tol: 1.0,
            min_inliers: 5,
            seed: 42,
        }
    }
}

/// How a primitive is fitted.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitConfig {
    /// Down-weighting applied during geometric refinement.
    pub loss: RobustLoss,
    /// RANSAC consensus stage before refinement. `None` fits all points.
    pub ransac: Option<RansacConfig>,
    /// Maximum refinement iterations, 100 by default. `0` returns the algebraic solution. When
    /// they run out, [`Fit::status`] is [`FitStatus::NotConverged`].
    pub max_iters: usize,
    /// Stop when the parameter update falls below this, in the unit of the points, wherever they lie.
    ///
    /// The default, 1e-4, suits points in pixels. For points in another unit, multiply it by the
    /// size of a pixel in that unit: at 0.05 mm per pixel, 5e-6 for points in millimetres and 5e-9 for
    /// points in metres. A fit in metres with the default stops at an update of 0.1 mm and still says
    /// [`FitStatus::Converged`].
    ///
    /// At 0 or a negative value every one of the `max_iters` iterations runs, and the fit has
    /// converged if the last update was within the rounding of `f32`. At infinity one runs. Every
    /// fitter returns [`Error::InvalidConfig`] for NaN.
    pub tol: f32,
}

impl FitConfig {
    /// Whether the settings are ones that the fitters accept; they ask before they look at
    /// the points.
    pub(crate) fn validate(&self) -> Result<(), Error> {
        if self.tol.is_nan() {
            return Err(Error::InvalidConfig("fit: the tolerance must not be NaN"));
        }
        if let Some(rc) = &self.ransac {
            if rc.iters == 0 {
                return Err(Error::InvalidConfig("fit: RANSAC iters must be at least 1"));
            }
            // Also false for NaN.
            if !matches!(rc.inlier_tol.partial_cmp(&0.0), Some(o) if o.is_ge()) {
                return Err(Error::InvalidConfig(
                    "fit: the RANSAC inlier_tol must not be negative or NaN",
                ));
            }
        }
        self.loss.validate()
    }
}

impl Default for FitConfig {
    fn default() -> Self {
        Self {
            loss: RobustLoss::None,
            ransac: None,
            max_iters: 100,
            tol: 1e-4,
        }
    }
}

// ---------------------------------------------------------------------------
// Result
// ---------------------------------------------------------------------------

/// How the refinement behind a [`Fit`] ended.
///
/// It says whether the model is the best fit to the points under the configured loss. It does
/// not say whether the fit is good, which [`Fit::rms`] and [`Fit::max_dev`] do, nor whether the
/// points determine the model: on a short arc a converged radius can still be far off.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum FitStatus {
    /// The last update was below [`FitConfig::tol`], or the solution is a closed form: a line
    /// or a transform without a robust loss. Go on to the residuals.
    Converged,
    /// [`FitConfig::max_iters`] ran out before that, or the refinement found nothing better
    /// than the algebraic start. The model is usable where its residuals pass, but another
    /// budget gives another model. Raise `max_iters`: robust losses and ellipse arcs under
    /// about 60° can need several hundred. If that does not help, the arc is too short for the
    /// noise: with a Huber loss and 0.3 px of noise, some circle arcs of 12° or less do not
    /// converge in 5000 iterations. Use a known radius, or measure more of the circle.
    NotConverged,
    /// The major axis of an ellipse stopped at its limit of 100 times the RMS spread of the
    /// points. An open curve fits them at least as well, so neither the axes nor the centre
    /// are measured. Do not use them, whatever the residuals: measure a longer arc, or fit a
    /// circle if the part is round.
    AxisLimit,
    /// A rectangle or slot of which a side or an end was not found, so that no shape was
    /// fitted: [`RectFit`] and [`SlotFit`] hold the parts that were, and the error of the
    /// others.
    Incomplete,
}

impl FitStatus {
    /// Stable diagnostic name, also used by Python.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Converged => "converged",
            Self::NotConverged => "not_converged",
            Self::AxisLimit => "axis_limit",
            Self::Incomplete => "incomplete",
        }
    }

    /// The status after a last update by `moved` under the configured loss, in the unit of the
    /// points, of a shape of about `size` in that unit.
    ///
    /// The tolerance decides. A caller who gave none, by 0 or a negative one, has every iteration
    /// run, and then a model that holds still to a few steps of `f32` has settled.
    pub(crate) fn after(moved: f64, tol: f32, size: f64) -> Self {
        let tol = f64::from(tol);
        if moved < tol || (tol <= 0.0 && moved <= 8.0 * HALF_STEP * size) {
            Self::Converged
        } else {
            Self::NotConverged
        }
    }
}

/// A fitted model together with the residual statistics that qualify it.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Fit<M> {
    /// The fitted primitive.
    pub model: M,
    /// Whether the refinement ended at the best fit. Check it before the residuals.
    pub status: FitStatus,
    /// Root-mean-square orthogonal distance over the points used, in their unit.
    pub rms: f32,
    /// Largest orthogonal distance over the points used, in their unit.
    ///
    /// A form-tolerance check reads this, not `rms`: roundness is a worst-case
    /// property.
    pub max_dev: f32,
    /// How many points the final fit used.
    pub n_used: usize,
    /// Indices into the input slice of the points the final fit used, in
    /// ascending order: `inliers.len() == n_used`, and every index is listed
    /// even when no point was discarded.
    pub inliers: Vec<u32>,
    /// What the covariance and a line's extent are read from.
    pub(crate) evidence: Evidence,
}

impl<M> Fit<M> {
    /// Build the residual summary for `model` over `pts`, given the distance of a point from it.
    /// Distances come from the solution before it is rounded to `f32`, so that they do not
    /// depend on where the points lie.
    ///
    /// `inliers` lists the points used; empty here means all of them, which
    /// the result spells out. `normal` holds the normal equations of the fit over
    /// `params` parameters, for its covariance.
    ///
    /// Residuals that are not finite (coordinates so large that they overflow) are an error:
    /// a gate cannot be trusted to reject them.
    pub(crate) fn summarize(
        model: M,
        status: FitStatus,
        pts: &[Point2f],
        inliers: Vec<u32>,
        (normal, params): ([f64; PACKED], usize),
        dist: impl Fn(Point2f) -> f64,
    ) -> Result<Self, Error> {
        let (mean_sq, max_dev, inliers) = if inliers.is_empty() {
            let (mean_sq, max_dev) = residual_stats(pts.iter().map(|&p| dist(p)));
            (mean_sq, max_dev, (0..pts.len() as u32).collect())
        } else {
            let used = inliers.iter().map(|&i| pts[i as usize]);
            let (mean_sq, max_dev) = residual_stats(used.map(dist));
            (mean_sq, max_dev, inliers)
        };
        let evidence = Evidence::new(status, normal, (inliers.len(), params), mean_sq);
        Self::with_residuals(model, status, (mean_sq, max_dev), inliers, evidence)
    }

    /// As [`summarize`](Self::summarize), from the residuals that a robust fit has collected.
    /// `weight` is the sum of its weights.
    fn robust(
        model: M,
        status: FitStatus,
        used: Used,
        (normal, params): ([f64; PACKED], usize),
        weight: f64,
    ) -> Result<Self, Error> {
        let n = used.inliers.len();
        let mean_sq = used.mean_sq(weight, params);
        let evidence = Evidence::new(status, normal, (n, params), mean_sq);
        let residuals = (used.sum_sq / n.max(1) as f64, used.max_dev);
        Self::with_residuals(model, status, residuals, used.inliers, evidence)
    }

    #[inline]
    fn with_residuals(
        model: M,
        status: FitStatus,
        (mean_sq, max_dev): (f64, f32),
        inliers: Vec<u32>,
        evidence: Evidence,
    ) -> Result<Self, Error> {
        let rms = mean_sq.sqrt() as f32;
        if !(rms.is_finite() && max_dev.is_finite()) {
            return Err(Error::Degenerate("fit: the residuals are not finite"));
        }
        Ok(Self {
            model,
            status,
            rms,
            max_dev,
            n_used: inliers.len(),
            inliers,
            evidence,
        })
    }
}

/// `(mean square, largest magnitude)` of `residuals`; zeros when there are none, and both NaN
/// when any residual is.
fn residual_stats(residuals: impl ExactSizeIterator<Item = f64>) -> (f64, f32) {
    let n = residuals.len().max(1);
    let mut sum_sq = 0.0f64;
    let mut max_dev = 0.0f64;
    for r in residuals {
        let d = r.abs();
        sum_sq += d * d;
        max_dev = if d > max_dev { d } else { max_dev };
    }
    // The comparison drops a NaN; the sum keeps it.
    if sum_sq.is_nan() {
        max_dev = f64::NAN;
    }
    (sum_sq / n as f64, max_dev as f32)
}

const NOT_FINITE: Error = Error::Degenerate("fit: input points must be finite");

/// Reject NaN and infinite coordinates.
///
/// Past this point one of them spreads to every sum, or a consensus test drops it because a
/// comparison with NaN is false.
pub(crate) fn ensure_finite(pts: &[Point2f]) -> Result<(), Error> {
    // The largest magnitude as an integer, where infinity and NaN are above every number: it
    // vectorises to two operations per coordinate.
    let magnitude = |v: f32| v.to_bits() & (u32::MAX >> 1);
    let largest = (pts.iter()).fold(0, |m, p| m.max(magnitude(p.x)).max(magnitude(p.y)));
    let finite = largest < f32::INFINITY.to_bits();
    if finite { Ok(()) } else { Err(NOT_FINITE) }
}

/// Relative rounding of an `f32` coordinate: half a step.
pub(crate) const HALF_STEP: f64 = 0.5 * f32::EPSILON as f64;

/// Whether points with these mean central second moments are a straight line, as far as `f32`
/// coordinates of magnitude up to `max_x` and `max_y` can tell.
///
/// Rounding moves a coordinate `v` by at most `|v| · HALF_STEP`, so it moves a point of a line
/// with unit normal `n` off it by at most `h = HALF_STEP · (|nx| · max_x + |ny| · max_y)`. The
/// RMS distance to the best line, the root of the smaller eigenvalue, is then at most `h`. An
/// arc of sagitta `s` has an RMS distance of `0.3 · s`, so it counts as a line below
/// `s = 3.4 · h`, which is also about the largest sagitta that rounding can fake.
///
/// The magnitudes are those of the coordinates as passed in: centring does not undo rounding.
pub(crate) fn is_line_to_rounding(xx: f64, xy: f64, yy: f64, max_x: f64, max_y: f64) -> bool {
    let gap = ((xx - yy) * (xx - yy) + 4.0 * xy * xy).sqrt();
    let major = 0.5 * (xx + yy + gap);
    if major <= 0.0 {
        return true;
    }
    let minor = (xx * yy - xy * xy) / major;
    // The normal is the eigenvector of `minor`: xx = major·(1 − nx²) + minor·nx².
    let nx = ((major - xx) / gap).max(0.0).sqrt();
    let ny = ((major - yy) / gap).max(0.0).sqrt();
    let h = HALF_STEP * (nx * max_x + ny * max_y);
    minor <= h * h
}

#[cfg(test)]
mod tests {
    use vm_primitives::{Error, Point2f};

    use super::{
        FitConfig, RobustLoss, fit_circle, fit_ellipse, fit_line, fit_rigid, fit_similarity,
        residual_stats,
    };

    /// Every fitter that takes a loss refuses a constant that means nothing, and says so
    /// before it looks at the points.
    #[test]
    fn a_loss_constant_is_checked_by_every_fit() {
        let pts: Vec<Point2f> = (0..24)
            .map(|i| {
                let (sin, cos) = (i as f32 * 0.26).sin_cos();
                Point2f::new(30.0 + 20.0 * cos, 40.0 + 12.0 * sin)
            })
            .collect();
        let fits = |loss| {
            let cfg = FitConfig {
                loss,
                ..FitConfig::default()
            };
            [
                fit_line(&pts, &cfg).err(),
                fit_circle(&pts, &cfg).err(),
                fit_ellipse(&pts, &cfg).err(),
                fit_rigid(&pts, &pts, None, &cfg).err(),
                fit_similarity(&pts, &pts, None, &cfg).err(),
            ]
        };
        for v in [f32::NAN, -1.0, -1e-9, f32::NEG_INFINITY] {
            for loss in [RobustLoss::Huber { k: v }, RobustLoss::Tukey { c: v }] {
                for (i, e) in fits(loss).iter().enumerate() {
                    assert!(
                        matches!(e, Some(Error::InvalidConfig(_))),
                        "fit {i}, {loss:?}: {e:?}"
                    );
                }
            }
        }
        let with = |tol| FitConfig {
            tol,
            ..FitConfig::default()
        };
        assert!(matches!(
            fit_line(&pts, &with(f32::NAN)),
            Err(Error::InvalidConfig(_))
        ));
        assert!(matches!(
            fit_rigid(&pts, &pts, None, &with(f32::NAN)),
            Err(Error::InvalidConfig(_))
        ));
        // Below zero every iteration runs, as at 0.
        for tol in [-1.0, f32::NEG_INFINITY] {
            assert_eq!(
                fit_circle(&pts, &with(tol)).expect("a fit"),
                fit_circle(&pts, &with(0.0)).expect("a fit")
            );
        }
        for e in fits(RobustLoss::Tukey { c: 0.0 }) {
            assert!(matches!(e, Some(Error::InvalidConfig(_))), "{e:?}");
        }
        for loss in [
            RobustLoss::Huber { k: 0.0 },
            RobustLoss::Huber { k: f32::INFINITY },
            RobustLoss::Tukey { c: f32::INFINITY },
        ] {
            assert_eq!(fits(loss), [None, None, None, None, None], "{loss:?}");
        }
    }

    /// `f32::max` returns the other operand for a NaN, wherever the NaN stands.
    #[test]
    fn residual_stats_cannot_hide_a_nan() {
        for at in 0..3 {
            let mut r = [1.0, -3.0, 2.0];
            r[at] = f64::NAN;
            let (mean_sq, max_dev) = residual_stats(r.into_iter());
            assert!(
                mean_sq.is_nan() && max_dev.is_nan(),
                "NaN at {at}: {mean_sq}, {max_dev}"
            );
        }
        assert_eq!(residual_stats([1.0, -3.0].into_iter()).1, 3.0);
    }

    /// The weight is the derivative of the loss over `2r`, and the loss is continuous.
    #[test]
    fn weights_belong_to_their_loss() {
        for loss in [
            RobustLoss::None,
            RobustLoss::Huber { k: 1.5 },
            RobustLoss::Tukey { c: 4.0 },
        ] {
            for r in [0.2f64, 1.0, 1.4, 1.6, 3.0, 3.9, 4.1, 9.0] {
                let h = 1e-5;
                let slope = (loss.rho(r + h) - loss.rho(r - h)) / (2.0 * h);
                let want = 2.0 * r * loss.weight(r as f32);
                assert!(
                    (slope - want).abs() < 1e-4,
                    "{loss:?} at {r}: {slope} vs {want}"
                );
            }
        }
    }

    /// A Tukey radius far above the residuals is least squares, to the last bits: the
    /// ellipse fit compares two such sums that differ by a small part of either.
    #[test]
    fn a_wide_tukey_loss_is_the_square() {
        for r in [1e-7f64, 1e-3, 0.3, 40.0] {
            for wide in [1e5f64, 1e8] {
                let got = RobustLoss::Tukey {
                    c: (r * wide) as f32,
                }
                .rho(r)
                    / (r * r);
                let want = 1.0 - wide.powi(-2);
                assert!(
                    (got - want).abs() < 1e-14,
                    "r={r} c={wide}r: {got} vs {want}"
                );
            }
            let inf = RobustLoss::Tukey { c: f32::INFINITY };
            assert_eq!(inf.rho(r), r * r);
        }
    }

    #[test]
    fn plain_least_squares_weights_everything_equally() {
        for r in [0.0f32, 1.0, 100.0] {
            assert_eq!(RobustLoss::None.weight(r), 1.0);
        }
    }

    #[test]
    fn huber_is_flat_inside_and_decays_outside() {
        let h = RobustLoss::Huber { k: 2.0 };
        assert_eq!(h.weight(0.5), 1.0);
        assert_eq!(h.weight(2.0), 1.0);
        // Beyond k the weight is k/r, so the *influence* r*w stays constant.
        assert!((h.weight(4.0) - 0.5).abs() < 1e-12);
        assert!((h.weight(8.0) - 0.25).abs() < 1e-12);
    }

    #[test]
    fn tukey_rejects_beyond_its_radius() {
        let t = RobustLoss::Tukey { c: 3.0 };
        assert_eq!(t.weight(0.0), 1.0);
        assert_eq!(t.weight(3.0), 0.0);
        assert_eq!(t.weight(10.0), 0.0);
        // Strictly decreasing in between.
        assert!(t.weight(1.0) > t.weight(2.0));
        assert!(t.weight(2.0) > 0.0);
    }

    /// Annealing must start permissive and finish at the configured radius.
    #[test]
    fn tukey_annealing_starts_wide_and_lands_on_the_target() {
        let t = RobustLoss::Tukey { c: 2.0 };
        // Iteration 0 admits the worst point seen.
        let RobustLoss::Tukey { c: c0 } = t.annealed(0, 70.0) else {
            panic!("stays Tukey")
        };
        assert!(
            c0 >= 70.0,
            "first radius {c0} should admit a 70 px residual"
        );
        // It shrinks monotonically...
        let radii: Vec<f32> = (0..12)
            .map(|i| match t.annealed(i, 70.0) {
                RobustLoss::Tukey { c } => c,
                _ => unreachable!(),
            })
            .collect();
        for w in radii.windows(2) {
            assert!(w[1] <= w[0], "radii must not grow: {radii:?}");
        }
        // ...and lands exactly on the configured radius, never below it.
        assert_eq!(*radii.last().unwrap(), 2.0);
        assert!(radii.iter().all(|&c| c >= 2.0));
    }

    /// Huber is convex; annealing it would be pointless and is not done.
    #[test]
    fn huber_and_none_are_not_annealed() {
        let h = RobustLoss::Huber { k: 1.5 };
        assert_eq!(h.annealed(0, 99.0), h);
        assert_eq!(RobustLoss::None.annealed(3, 99.0), RobustLoss::None);
    }

    /// Sign must not matter — residuals are two-sided.
    #[test]
    fn weights_are_symmetric_in_the_residual() {
        for loss in [
            RobustLoss::Huber { k: 1.5 },
            RobustLoss::Tukey { c: 4.0 },
            RobustLoss::None,
        ] {
            for r in [0.3f32, 1.0, 2.5, 9.0] {
                assert_eq!(loss.weight(r), loss.weight(-r));
            }
        }
    }

    /// Invariant 10: `inliers` names the points used, also when that is all
    /// of them, so it never needs `n_used` to be read correctly.
    #[test]
    fn inliers_always_list_the_points_used() {
        use super::{FitConfig, fit_circle};
        use vm_primitives::Point2f;

        let mut pts: Vec<Point2f> = (0..24)
            .map(|i| {
                let a = i as f32 / 24.0 * core::f32::consts::TAU;
                Point2f::new(50.0 + 20.0 * a.cos(), 40.0 + 20.0 * a.sin())
            })
            .collect();
        let plain = fit_circle(&pts, &FitConfig::default()).expect("fits");
        assert_eq!(plain.inliers, (0..24).collect::<Vec<u32>>());
        assert_eq!(plain.inliers.len(), plain.n_used);

        pts.push(Point2f::new(50.0, 90.0));
        let robust = FitConfig {
            loss: RobustLoss::Tukey { c: 2.0 },
            ..FitConfig::default()
        };
        let fit = fit_circle(&pts, &robust).expect("fits");
        assert_eq!(
            fit.inliers,
            (0..24).collect::<Vec<u32>>(),
            "the outlier is dropped"
        );
        assert_eq!(fit.inliers.len(), fit.n_used);
    }

    /// With a consensus stage the weights run parallel to the consensus, so the reported
    /// indices must still be those of the input slice.
    #[test]
    fn robust_inliers_after_ransac_index_the_input() {
        use super::{FitConfig, RansacConfig, fit_line};
        use vm_primitives::Point2f;

        // Points 0..5 are gross outliers; point 10 is within the RANSAC tolerance but
        // beyond Tukey's radius.
        let mut pts: Vec<Point2f> = (0..5)
            .map(|i| Point2f::new(i as f32, 200.0 + 40.0 * i as f32))
            .collect();
        pts.extend((0..40).map(|i| Point2f::new(i as f32, 10.0)));
        pts[10].y += 0.9;
        let cfg = FitConfig {
            loss: RobustLoss::Tukey { c: 0.5 },
            ransac: Some(RansacConfig::default()),
            ..FitConfig::default()
        };
        let fit = fit_line(&pts, &cfg).expect("fits");
        let expected: Vec<u32> = (5..45).filter(|&i| i != 10).collect();
        assert_eq!(fit.inliers, expected);
    }
}
