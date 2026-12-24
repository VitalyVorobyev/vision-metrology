//! One step's rigid increment from the lifted views.
//!
//! The model is `D_v = (R(θ) − I)(a_v − c) + u` for each used view `v`, with `a_v` the
//! view's lift point, `c` the mean lift point (the lever centre) and `u` the translation
//! of the lever centre. Solved by Gauss–Newton from `θ = 0`, whose first iteration is the
//! small-angle weighted least squares, with Huber weights on each view's Mahalanobis
//! residual. The weights start from the cross-view median displacement.
//!
//! Where the views measure the rotation poorly, a prior on it is one more observation, with
//! its own Huber weight. Its information falls to zero as the views get better than it, so
//! that nothing changes suddenly with the views' distance and good views are left alone.

use nalgebra::{Matrix2, Matrix3, Vector2, Vector3};

use super::lift::Lift;

// Invariant 20: every quantity here is f64.

/// A lifted view as the solve sees it.
#[derive(Debug, Clone, Copy)]
pub(super) struct Obs {
    pub lift: Lift,
    /// Huber weight, relative to the view's own information.
    pub weight: f64,
    /// Still in the solve.
    pub active: bool,
    /// Given zero weight by the biweight.
    pub rejected: bool,
}

/// What a step needs from its configuration.
#[derive(Debug, Clone, Copy)]
pub(super) struct SolveParams {
    pub huber_k: f64,
    pub tukey_c: Option<f64>,
    pub iterations: usize,
    pub tolerance_mm: f64,
    /// The rotation expected beforehand, rad.
    pub prior_theta: f64,
    /// Its stated variance, rad²: it weights the expectation against the views.
    pub prior_var: f64,
    /// The variance of its error, rad². The previous step's rotation adds its own.
    pub prior_error_var: f64,
    /// The constant-velocity prediction of this step, about the plane origin, with its
    /// covariance. It chooses between the biweight's local minima and never moves one.
    pub predicted: Option<Increment>,
}

/// A plane-frame increment `p' = R(θ) p + t`, with its covariance over `(tx, ty, θ)`.
#[derive(Debug, Clone, Copy)]
pub(super) struct Increment {
    pub t: Vector2<f64>,
    pub theta: f64,
    pub cov: Matrix3<f64>,
}

/// The solved step.
#[derive(Debug, Clone, Copy)]
pub(super) struct Solved {
    pub inc: Increment,
    /// The lever centre, mm.
    pub pivot: Vector2<f64>,
    /// The residual scale the covariance was inflated by (1 without redundancy).
    pub scale: f64,
    /// The rotation is the prior's more than the views'.
    pub held: bool,
    /// How `(tx, ty, θ)` follow an error of the prior rotation; zero where it was not used.
    pub prior_gain: Vector3<f64>,
}

/// Views that measure the rotation with less than this share of the prior's variance are
/// left alone: they know it over three times as well.
const GOOD_VAR_RATIO: f64 = 0.1;

/// Lift points closer than this to their centre carry no rotation, mm.
const MIN_SPREAD_MM: f64 = 1e-6;

/// `dR(θ)/dθ · b`.
#[inline]
pub(super) fn d_rot(theta: f64, b: Vector2<f64>) -> Vector2<f64> {
    let (s, c) = theta.sin_cos();
    Vector2::new(-s * b.x - c * b.y, c * b.x - s * b.y)
}

/// `(R(θ) − I) · b`.
#[inline]
pub(super) fn rot_minus_identity(theta: f64, b: Vector2<f64>) -> Vector2<f64> {
    let (s, c) = theta.sin_cos();
    Vector2::new((c - 1.0) * b.x - s * b.y, s * b.x + (c - 1.0) * b.y)
}

/// The Jacobian of `t = c − R(θ)c + u` with respect to `(u, θ)` (and of the inverse
/// map with `c → −c`): identity, plus `∂t/∂θ = −R'(θ)c`.
pub(super) fn pivot_jacobian(theta: f64, c: Vector2<f64>) -> Matrix3<f64> {
    let dt = -d_rot(theta, c);
    Matrix3::new(1.0, 0.0, dt.x, 0.0, 1.0, dt.y, 0.0, 0.0, 1.0)
}

#[inline]
fn mahalanobis(r: Vector2<f64>, info: &Matrix2<f64>) -> f64 {
    (r.dot(&(info * r))).max(0.0).sqrt()
}

#[inline]
fn huber(m: f64, k: f64) -> f64 {
    if m <= k { 1.0 } else { k / m }
}

/// The median of `v`, which it sorts.
fn median(v: &mut [f64]) -> f64 {
    v.sort_unstable_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Solve the step over the active observations, or `None` when none is active.
/// `scratch` holds at least `obs.len()` values.
pub(super) fn solve(obs: &mut [Obs], p: &SolveParams, scratch: &mut [f64]) -> Option<Solved> {
    let n = obs.iter().filter(|o| o.active).count();
    if n == 0 {
        return None;
    }
    let pivot = obs
        .iter()
        .filter(|o| o.active)
        .fold(Vector2::zeros(), |s, o| s + o.lift.lever)
        / n as f64;
    let spread = obs
        .iter()
        .filter(|o| o.active)
        .map(|o| (o.lift.lever - pivot).norm())
        .fold(0.0, f64::max);
    // What the views say of the rotation by themselves.
    let measured = (n > 1 && spread >= MIN_SPREAD_MM)
        .then(|| robust(obs, pivot, spread, None, p, scratch))
        .flatten();
    let ratio = measured.map_or(f64::INFINITY, |m| m.cov[(2, 2)] / p.prior_var);
    let stage = match measured {
        Some(alone) if ratio <= GOOD_VAR_RATIO => alone,
        // Worse than the prior, they are averaged with it. As they get better its
        // information falls off linearly, to nothing where they are good.
        _ => {
            let share = ((ratio - GOOD_VAR_RATIO) / (1.0 - GOOD_VAR_RATIO)).min(1.0);
            let prior = Prior {
                theta: p.prior_theta,
                info: share / p.prior_var,
            };
            robust(obs, pivot, spread, Some(prior), p, scratch)?
        }
    };
    let Stage { u, theta, cov, .. } = stage;
    // From the lever centre to the plane origin: t = c − R c + u.
    let t = u - rot_minus_identity(theta, pivot);
    let j = pivot_jacobian(theta, pivot);
    Some(Solved {
        inc: Increment {
            t,
            theta,
            cov: j * cov * j.transpose(),
        },
        pivot,
        scale: stage.scale,
        held: stage.prior_gain.z >= 0.5,
        prior_gain: j * stage.prior_gain,
    })
}

/// The expected rotation as an observation.
#[derive(Debug, Clone, Copy)]
struct Prior {
    theta: f64,
    /// Inverse variance, rad⁻².
    info: f64,
}

impl Prior {
    /// The information left at the rotation `theta` by a Huber weight of radius `k`, so that
    /// a rotation that the views agree on is not held back by more than `k` σ.
    fn weighted(&self, theta: f64, k: f64) -> f64 {
        self.info * huber((theta - self.theta).abs() * self.info.sqrt(), k)
    }

    /// Add the observation to the normal equations at the rotation `theta`.
    fn add(&self, normal: &mut Matrix3<f64>, g: &mut Vector3<f64>, theta: f64, k: f64) {
        let info = self.weighted(theta, k);
        normal[(2, 2)] += info;
        g.z += info * (self.theta - theta);
    }
}

/// The estimate of the views' weighted `normal` matrix and the prior at `(u, θ)`, with its
/// covariance at residual scale `scale`.
fn finish(
    mut normal: Matrix3<f64>,
    (u, theta): (Vector2<f64>, f64),
    scale: f64,
    prior: Option<Prior>,
    p: &SolveParams,
) -> Option<Stage> {
    let views = normal;
    let info = prior.map_or(0.0, |q| q.weighted(theta, p.huber_k));
    normal[(2, 2)] += info;
    let inverse = normal.cholesky()?.inverse();
    let (cov, prior_gain) = if prior.is_none() {
        (inverse * scale * scale, Vector3::zeros())
    } else {
        // The errors of the views and of the prior reach the estimate independently.
        let gain = inverse.column(2) * info;
        let cov =
            inverse * views * inverse * scale * scale + gain * gain.transpose() * p.prior_error_var;
        (cov, gain)
    };
    Some(Stage {
        u,
        theta,
        cov,
        scale,
        prior_gain,
    })
}

/// A robust stage's estimate: `(u, θ)`, the covariance over them, the residual scale, and
/// how they follow the prior.
#[derive(Debug, Clone, Copy)]
struct Stage {
    u: Vector2<f64>,
    theta: f64,
    cov: Matrix3<f64>,
    scale: f64,
    prior_gain: Vector3<f64>,
}

/// The robust solve: Huber from the median start, then, when configured, the Tukey
/// biweight from the Huber solution. `None` when the normal equations are singular, as they
/// are without a prior and two spread views.
fn robust(
    obs: &mut [Obs],
    pivot: Vector2<f64>,
    spread: f64,
    prior: Option<Prior>,
    p: &SolveParams,
    scratch: &mut [f64],
) -> Option<Stage> {
    for o in obs.iter_mut() {
        o.rejected = false;
    }
    let huber_stage = irls(obs, pivot, spread, prior, p, scratch)?;
    let Some(c) = p.tukey_c else {
        return Some(huber_stage);
    };
    // The biweight from the Huber solution and from the prediction. With three views a
    // gross one can be traded for a rotation that makes a good view look gross, at the
    // same cost; only the motion tells the two apart.
    let Stage { u, theta, .. } = huber_stage;
    let starts = [
        Some((u, theta)),
        p.predicted
            .map(|q| (q.t + rot_minus_identity(q.theta, pivot), q.theta)),
    ];
    let mut best: Option<(usize, f64)> = None;
    for (i, start) in starts.iter().enumerate() {
        let Some((u0, t0)) = *start else { continue };
        let Some(found) = tukey(obs, pivot, (u0, t0), c, prior, p, scratch) else {
            continue;
        };
        let score = tukey_cost(obs, pivot, &found, c) + prior_cost(&found, pivot, p);
        if best.is_none_or(|(_, b)| score < b) {
            best = Some((i, score));
        }
    }
    if let Some((i, _)) = best {
        // Re-run the winner so the weights are its own (deterministic).
        let (u0, t0) = starts[i].expect("a scored start exists");
        let found = tukey(obs, pivot, (u0, t0), c, prior, p, scratch).expect("it succeeded before");
        for o in obs.iter_mut().filter(|o| o.active) {
            o.rejected = o.weight == 0.0;
        }
        return Some(found);
    }
    // Too little support survived the biweight: keep the Huber solution and its weights.
    for o in obs.iter_mut().filter(|o| o.active) {
        let r = residual(&o.lift, pivot, u, theta);
        o.weight = huber(mahalanobis(r, &o.lift.info), p.huber_k);
    }
    Some(huber_stage)
}

/// The biweight's cost at a solution, in σ²: `c²/6 · (1 − (1 − (m/c)²)³)` per view.
fn tukey_cost(obs: &[Obs], pivot: Vector2<f64>, at: &Stage, c: f64) -> f64 {
    let Stage { u, theta, .. } = *at;
    obs.iter()
        .filter(|o| o.active)
        .map(|o| {
            let m = mahalanobis(residual(&o.lift, pivot, u, theta), &o.lift.info);
            let q = (1.0 - (m / c).powi(2)).max(0.0);
            c * c / 6.0 * (1.0 - q * q * q)
        })
        .sum()
}

/// Half the squared Mahalanobis distance of a solution from the prediction; 0 without
/// one.
fn prior_cost(at: &Stage, pivot: Vector2<f64>, p: &SolveParams) -> f64 {
    let Some(q) = p.predicted else { return 0.0 };
    let Stage { u, theta, .. } = *at;
    let t = u - rot_minus_identity(theta, pivot);
    let d = Vector3::new(t.x - q.t.x, t.y - q.t.y, theta - q.theta);
    q.cov
        .try_inverse()
        .map_or(0.0, |inv| 0.5 * d.dot(&(inv * d)))
}

/// Tukey's biweight on a Mahalanobis residual `m` at radius `c`.
#[inline]
fn biweight(m: f64, c: f64) -> f64 {
    if m >= c {
        0.0
    } else {
        let q = 1.0 - (m / c) * (m / c);
        q * q
    }
}

/// The residual scale: the median Mahalanobis residual of the views `keep` selects, and
/// never below 1. Views whose covariance is honest give about 1; optimistic covariances
/// give their real spread. It inflates the reported covariance only: with a handful of
/// views and one of them gross, a scale estimated alongside the weights is pulled up by
/// the gross view and the weights lose it.
fn scale(
    obs: &[Obs],
    pivot: Vector2<f64>,
    u: Vector2<f64>,
    theta: f64,
    keep: impl Fn(&Obs) -> bool,
    scratch: &mut [f64],
) -> f64 {
    let mut n = 0;
    for o in obs.iter().filter(|o| o.active && keep(o)) {
        scratch[n] = mahalanobis(residual(&o.lift, pivot, u, theta), &o.lift.info);
        n += 1;
    }
    if n == 0 {
        return 1.0;
    }
    median(&mut scratch[..n]).max(1.0)
}

/// Graduated Tukey reweighting from `(u, θ)`: the radius starts at the largest residual and
/// shrinks geometrically to `c`. The worst view starts without weight and the others keep
/// theirs, so the non-convex loss only bites fully once the estimate is close. `None` when
/// fewer than two views keep weight, or two spread ones without a prior, or the normal
/// equations are singular.
fn tukey(
    obs: &mut [Obs],
    pivot: Vector2<f64>,
    (mut u, mut theta): (Vector2<f64>, f64),
    c: f64,
    prior: Option<Prior>,
    p: &SolveParams,
    scratch: &mut [f64],
) -> Option<Stage> {
    let largest = obs
        .iter()
        .filter(|o| o.active)
        .map(|o| mahalanobis(residual(&o.lift, pivot, u, theta), &o.lift.info))
        .fold(0.0, f64::max);
    let mut radius = largest.max(c);
    let mut settled = 0;
    // The annealing steps, then up to `iterations` at the final radius.
    while settled < p.iterations {
        let mut normal = weighted_normal(obs, pivot, u, theta, radius, prior.is_none())?;
        let mut g = Vector3::zeros();
        for o in obs.iter().filter(|o| o.active && o.weight > 0.0) {
            g += o.weight * normal_terms(&o.lift, pivot, u, theta).1;
        }
        if let Some(q) = prior {
            q.add(&mut normal, &mut g, theta, p.huber_k);
        }
        let step = normal.cholesky()?.solve(&g);
        u += Vector2::new(step.x, step.y);
        theta += step.z;
        if radius > c {
            radius = (radius * 0.6).max(c);
            continue;
        }
        settled += 1;
        let spread = obs
            .iter()
            .filter(|o| o.active)
            .map(|o| (o.lift.lever - pivot).norm())
            .fold(0.0, f64::max);
        if step.x.hypot(step.y) + step.z.abs() * spread < p.tolerance_mm {
            break;
        }
    }
    let normal = weighted_normal(obs, pivot, u, theta, c, prior.is_none())?;
    let kept = scale(obs, pivot, u, theta, |o| o.weight > 0.0, scratch);
    finish(normal, (u, theta), kept, prior, p)
}

/// Set the biweights at `radius` and return the weighted normal matrix, or `None` when
/// fewer than two views keep weight, or no two of them are `spread` where they must be.
fn weighted_normal(
    obs: &mut [Obs],
    pivot: Vector2<f64>,
    u: Vector2<f64>,
    theta: f64,
    radius: f64,
    must_spread: bool,
) -> Option<Matrix3<f64>> {
    let mut normal = Matrix3::zeros();
    let (mut kept, mut centre) = (0usize, Vector2::zeros());
    for o in obs.iter_mut().filter(|o| o.active) {
        let r = residual(&o.lift, pivot, u, theta);
        o.weight = biweight(mahalanobis(r, &o.lift.info), radius);
        if o.weight > 0.0 {
            normal += o.weight * normal_terms(&o.lift, pivot, u, theta).0;
            kept += 1;
            centre += o.lift.lever;
        }
    }
    if kept < 2 {
        return None;
    }
    let centre = centre / kept as f64;
    let spread = obs
        .iter()
        .filter(|o| o.active && o.weight > 0.0)
        .map(|o| (o.lift.lever - centre).norm())
        .fold(0.0, f64::max);
    (!must_spread || spread >= MIN_SPREAD_MM).then_some(normal)
}

/// `D − (R − I)(a − c) − u`.
#[inline]
fn residual(l: &Lift, pivot: Vector2<f64>, u: Vector2<f64>, theta: f64) -> Vector2<f64> {
    l.d - rot_minus_identity(theta, l.lever - pivot) - u
}

/// Iteratively reweighted Gauss–Newton from the median start, with Huber weights.
fn irls(
    obs: &mut [Obs],
    pivot: Vector2<f64>,
    spread: f64,
    prior: Option<Prior>,
    p: &SolveParams,
    scratch: &mut [f64],
) -> Option<Stage> {
    let mut u = Vector2::zeros();
    let mut theta = prior.map_or(0.0, |q| q.theta);
    // Robust start: weights from each view's distance to the cross-view median.
    let mut med = Vector2::zeros();
    for axis in 0..2 {
        let mut n = 0;
        for o in obs.iter().filter(|o| o.active) {
            scratch[n] = residual(&o.lift, pivot, u, theta)[axis];
            n += 1;
        }
        med[axis] = median(&mut scratch[..n]);
    }
    for o in obs.iter_mut().filter(|o| o.active) {
        let r = residual(&o.lift, pivot, med, theta);
        o.weight = huber(mahalanobis(r, &o.lift.info), p.huber_k);
    }

    for _ in 0..p.iterations {
        let mut normal = Matrix3::zeros();
        let mut g = Vector3::zeros();
        for o in obs.iter().filter(|o| o.active) {
            let (n_v, g_v) = normal_terms(&o.lift, pivot, u, theta);
            normal += o.weight * n_v;
            g += o.weight * g_v;
        }
        if let Some(q) = prior {
            q.add(&mut normal, &mut g, theta, p.huber_k);
        }
        let step = normal.cholesky()?.solve(&g);
        u += Vector2::new(step.x, step.y);
        theta += step.z;
        for o in obs.iter_mut().filter(|o| o.active) {
            let r = residual(&o.lift, pivot, u, theta);
            o.weight = huber(mahalanobis(r, &o.lift.info), p.huber_k);
        }
        if step.x.hypot(step.y) + step.z.abs() * spread < p.tolerance_mm {
            break;
        }
    }
    // The covariance at the final weights and estimate, inflated by the scale.
    let mut normal = Matrix3::zeros();
    for o in obs.iter().filter(|o| o.active) {
        normal += o.weight * normal_terms(&o.lift, pivot, u, theta).0;
    }
    let s = scale(obs, pivot, u, theta, |_| true, scratch);
    finish(normal, (u, theta), s, prior, p)
}

/// `Jᵀ Λ J` and `Jᵀ Λ r` of one view at `(u, θ)`, with `J = [I | R'(θ)(a − c)]`.
fn normal_terms(
    l: &Lift,
    pivot: Vector2<f64>,
    u: Vector2<f64>,
    theta: f64,
) -> (Matrix3<f64>, Vector3<f64>) {
    let b = l.lever - pivot;
    let j = d_rot(theta, b);
    let r = residual(l, pivot, u, theta);
    let lj = l.info * j;
    let lr = l.info * r;
    let mut n = Matrix3::zeros();
    n.fixed_view_mut::<2, 2>(0, 0).copy_from(&l.info);
    n[(0, 2)] = lj.x;
    n[(1, 2)] = lj.y;
    n[(2, 0)] = lj.x;
    n[(2, 1)] = lj.y;
    n[(2, 2)] = j.dot(&lj);
    (n, Vector3::new(lr.x, lr.y, j.dot(&lr)))
}

/// The residual of a lifted view against a solved increment about the plane origin:
/// `D − ((R − I) a + t)`, mm.
pub(super) fn increment_residual(l: &Lift, inc: &Increment) -> f64 {
    (l.d - rot_minus_identity(inc.theta, l.lever) - inc.t).norm()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obs(lever: (f64, f64), d: Vector2<f64>, sigma: f64) -> Obs {
        Obs {
            lift: Lift {
                lever: Vector2::new(lever.0, lever.1),
                d,
                info: Matrix2::identity() / (sigma * sigma),
            },
            weight: 1.0,
            active: true,
            rejected: false,
        }
    }

    fn params() -> SolveParams {
        SolveParams {
            huber_k: 2.0,
            tukey_c: None,
            iterations: 20,
            tolerance_mm: 1e-12,
            prior_theta: 0.0,
            prior_var: 1e-6,
            prior_error_var: 1e-6,
            predicted: None,
        }
    }

    /// The weighted residuals pull at the views like forces: their sum, and their moment about the
    /// plane origin.
    fn pulls(obs: &[Obs], inc: &Increment) -> (Vector2<f64>, f64) {
        let (mut force, mut moment) = (Vector2::zeros(), 0.0);
        for o in obs {
            let moved = o.lift.lever + rot_minus_identity(inc.theta, o.lift.lever);
            let r = o.lift.lever + o.lift.d - moved - inc.t;
            let f = o.weight * o.lift.info * r;
            force += f;
            moment += moved.perp(&f);
        }
        (force, moment)
    }

    /// Five views, one of them far off and the others by a few σ, each with its own covariance.
    fn five() -> Vec<Obs> {
        let truth = |a| rot_minus_identity(0.05, a) + Vector2::new(0.7, -0.3);
        [
            ((30.0, 5.0), (0.02, -0.01)),
            ((-15.0, 26.0), (-0.03, 0.01)),
            ((-15.0, -26.0), (0.01, 0.04)),
            ((8.0, 31.0), (0.5, 0.3)),
            ((22.0, -19.0), (-0.01, -0.02)),
        ]
        .map(|(a, e)| {
            let d = truth(Vector2::new(a.0, a.1)) + Vector2::new(e.0, e.1);
            let mut o = obs(a, d, 0.01);
            o.lift.info = Matrix2::new(1e4, 3e3, 3e3, 5e3);
            o
        })
        .to_vec()
    }

    /// The pulls of the views cancel at the solution, with the weights that belong to it.
    #[test]
    fn the_weighted_residuals_balance() {
        for tukey_c in [None, Some(6.0)] {
            let mut o = five();
            let p = SolveParams {
                tukey_c,
                iterations: 200,
                // The views are left alone.
                prior_var: 1.0,
                ..params()
            };
            let s = solve(&mut o, &p, &mut [0.0; 5]).unwrap();
            let (force, moment) = pulls(&o, &s.inc);
            assert!(force.norm() < 1e-5, "{tukey_c:?}: {force}");
            assert!(moment.abs() < 1e-4, "{tukey_c:?}: {moment}");
            for o in &o {
                let m = mahalanobis(
                    residual(&o.lift, Vector2::zeros(), s.inc.t, s.inc.theta),
                    &o.lift.info,
                );
                let want = match tukey_c {
                    None => (2.0 / m).min(1.0),
                    Some(c) => (1.0 - (m / c).powi(2)).max(0.0).powi(2),
                };
                assert!((o.weight - want).abs() < 1e-6, "{}, not {want}", o.weight);
            }
            let used = o.iter().filter(|o| o.weight > 0.0).count();
            assert_eq!(used, if tukey_c.is_some() { 4 } else { 5 });
        }
    }

    /// A prior that is far from what the views see, and as good as they are, pulls with its Huber
    /// limit of 2 σ and no more.
    #[test]
    fn a_wrong_prior_pulls_with_its_limit() {
        let d = |x: f64| rot_minus_identity(0.3, Vector2::new(x, 0.0));
        let mut o = [35.0, -35.0].map(|x| obs((x, 0.0), d(x), 0.05));
        let p = SolveParams {
            iterations: 500,
            ..params()
        };
        let s = solve(&mut o, &p, &mut [0.0; 2]).unwrap();
        let (_, moment) = pulls(&o, &s.inc);
        assert!((moment * 1e-3 - 2.0).abs() < 1e-6, "{moment}");
        assert!((s.inc.theta - 0.298).abs() < 1e-4, "{}", s.inc.theta);
    }

    /// One view is turned aside so that it fits either of the others with a rotation. Rejecting
    /// it or its rival costs the same, and the predicted motion tells which.
    #[test]
    fn the_predicted_motion_chooses_between_two_minima() {
        let levers = [(30.0, 0.0), (-15.0, 26.0), (-15.0, -26.0)];
        let aside = 0.5 * Vector2::new(26.0, 45.0).normalize();
        for (rejected, theta) in [(1, 0.0), (2, 0.5 / 45f64.hypot(26.0))] {
            let mut o = levers.map(|a| obs(a, Vector2::zeros(), 0.01));
            o[1].lift.d = aside;
            // The rotation about the first view that takes the second one aside.
            let a = Vector2::new(30.0, 0.0);
            let p = SolveParams {
                tukey_c: Some(6.0),
                predicted: Some(Increment {
                    t: rot_minus_identity(-theta, -a),
                    theta: -theta,
                    cov: Matrix3::from_diagonal(&Vector3::new(0.01, 0.01, 1e-6)),
                }),
                ..params()
            };
            let s = solve(&mut o, &p, &mut [0.0; 3]).unwrap();
            let gone: Vec<_> = (0..3).filter(|&i| o[i].rejected).collect();
            assert_eq!(gone, [rejected], "{}", s.inc.theta);
            assert!((s.inc.theta + theta).abs() < 1e-3, "{}", s.inc.theta);
        }
    }

    /// The cost of a view is the integral of its weighted residual, and that of the prediction
    /// half its squared distance.
    #[test]
    fn costs_are_those_of_the_weights_and_the_prediction() {
        let pivot = Vector2::new(10.0, -5.0);
        let at = |u: Vector2<f64>, theta| Stage {
            u,
            theta,
            cov: Matrix3::zeros(),
            scale: 1.0,
            prior_gain: Vector3::zeros(),
        };
        let cost = |m: f64| {
            let o = obs((10.0, -5.0), Vector2::new(0.6 * m, 0.8 * m), 1.0);
            tukey_cost(&[o], pivot, &at(Vector2::zeros(), 0.0), 6.0)
        };
        assert_eq!(cost(0.0), 0.0);
        for m in [0.5, 2.0, 4.0, 5.9, 7.0] {
            let slope = (cost(m + 1e-4) - cost(m - 1e-4)) / 2e-4;
            assert!((slope - m * biweight(m, 6.0)).abs() < 1e-5, "{m}: {slope}");
        }
        let (t, theta) = (Vector2::new(0.5, 0.2), 0.3);
        let p = SolveParams {
            predicted: Some(Increment {
                t,
                theta,
                cov: Matrix3::from_diagonal(&Vector3::new(1.0, 4.0, 0.01)),
            }),
            ..params()
        };
        // Two σ, one σ and one σ away.
        let theta = theta + 0.1;
        let u = t + Vector2::new(2.0, -2.0) + rot_minus_identity(theta, pivot);
        assert!((prior_cost(&at(u, theta), pivot, &p) - 3.0).abs() < 1e-9);
    }

    /// The prior shares the rotation with views as good as it, and has no say beside views
    /// that measure it well.
    #[test]
    fn the_prior_counts_as_much_as_it_is_better_than_the_views() {
        let turned = |half_mm: f64| {
            let d = |x| Vector2::new(0.0, x * 1e-3);
            let mut o = [half_mm, -half_mm].map(|x| obs((x, 0.0), d(x), 0.05));
            solve(&mut o, &params(), &mut [0.0; 2]).expect("solved")
        };
        // σ of the views' rotation is 0.05 √2 over their distance: 1 mrad at 70.7 mm.
        let even = turned(35.355);
        assert!((even.inc.theta - 5e-4).abs() < 1e-6, "{}", even.inc.theta);
        assert!((even.prior_gain.z - 0.5).abs() < 1e-3);
        // Half the error of each.
        assert!((even.inc.cov[(2, 2)] - 0.5e-6).abs() < 2e-9);
        assert!(turned(1.0).inc.theta < 1e-6 && turned(1.0).held);
        let good = turned(120.0);
        assert!((good.inc.theta - 1e-3).abs() < 1e-9 && !good.held);
        assert_eq!(good.prior_gain, Vector3::zeros());
    }

    #[test]
    fn one_view_holds_the_prior_rotation() {
        let p = SolveParams {
            prior_theta: 0.01,
            ..params()
        };
        let a = Vector2::new(30.0, 0.0);
        let d = rot_minus_identity(0.01, a) + Vector2::new(0.4, 0.1);
        let mut o = vec![obs((30.0, 0.0), d, 0.01)];
        let s = solve(&mut o, &p, &mut [0.0; 1]).unwrap();
        assert!(s.held);
        assert_eq!(s.inc.theta, 0.01);
        assert!((s.inc.t - Vector2::new(0.4, 0.1)).norm() < 1e-12);
        assert!((s.inc.cov[(2, 2)] - 1e-6).abs() < 1e-18);
        assert!(solve(&mut [], &p, &mut []).is_none());
    }
}
