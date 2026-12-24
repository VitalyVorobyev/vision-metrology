//! Fixed-interval (Rauch–Tung–Striebel) smoothing of the increments.
//!
//! The state is one step's increment at the lever centre `c`, `x = (u, θ)` with
//! `t = c − R(θ)c + u`, following a random walk with the configured motion noise. Each
//! measured or single-view step observes it with the step's own covariance; a bridged
//! step observes nothing, so the smoother interpolates it from both sides.
//!
//! A step whose innovation exceeds the gate is rejected: treated as unobserved and flagged.
//! The prediction can be the wrong one, though, after a sudden change of motion or a wrong
//! first step. The next measured step decides: when it agrees with the rejected one, and
//! better than with the prediction, the filter starts again at the rejected step. In a
//! steady acceleration or a turn no two steps agree, so the gate also gives way at the
//! [`MAX_REJECTED`]th rejection in a row. In a stop-and-go motion the steps between the moves
//! are accepted, so a rejected step is also taken back when it agrees with one rejected in
//! the last [`HISTORY`] steps.

use nalgebra::{Matrix3, Vector2, Vector3};
use vm_primitives::Error;

use super::RigPoseEstimator;
use super::estimator::{compose, noise_cov, to_f32_pose, validate_noise};
use super::solve::{Increment, pivot_jacobian, rot_minus_identity};
use super::types::{
    RigSmoothed, RigSmootherConfig, RigStep, RigTrajectory, SmoothedFrame, ViewOutcome,
};

// Invariant 20: the filter runs in f64.

/// The filter's record of one step.
#[derive(Debug, Clone, Copy)]
pub(super) struct FilterStep {
    /// What the step measured, and its covariance; `None` for a bridged step.
    seen: Option<(Vector3<f64>, Matrix3<f64>)>,
    /// Filtered state and covariance.
    x: Vector3<f64>,
    p: Matrix3<f64>,
    /// Predicted covariance (the predicted state is the previous filtered one).
    p_pred: Matrix3<f64>,
    gated: bool,
    /// The gate rejected this step, even if that was taken back since.
    outlying: bool,
}

/// The rejection in a row at which the whole run is taken back: wrong steps come alone or in
/// pairs, so three in a row mean that the substrate moves unlike the random walk.
const MAX_REJECTED: usize = 3;

/// How many steps back a rejected step is compared with others: a move that repeats belongs
/// to the motion, while single errors rarely agree within so few steps.
const HISTORY: usize = 10;

/// A diffuse start: far wider than any plausible increment.
fn diffuse() -> Matrix3<f64> {
    Matrix3::from_diagonal(&Vector3::new(1e6, 1e6, 1e2))
}

/// The increment `(t, θ)` about the plane origin as `(u, θ)` about `c`, with covariance.
fn to_pivot(t: Vector2<f64>, theta: f64, cov: &Matrix3<f64>, c: Vector2<f64>) -> Increment {
    let j = pivot_jacobian(theta, -c);
    Increment {
        t: t + rot_minus_identity(theta, c),
        theta,
        cov: j * cov * j.transpose(),
    }
}

/// The squared Mahalanobis length of `y`, and the inverse of its covariance `s`.
fn mahalanobis2(y: &Vector3<f64>, s: &Matrix3<f64>) -> Option<(f64, Matrix3<f64>)> {
    s.try_inverse().map(|inv| (y.dot(&(inv * y)), inv))
}

/// Filter step `k` from the one before it, or from the diffuse start when `fresh`. A step
/// already marked `gated` is not used, and one outside `gate2` (σ²) becomes so. Returns how
/// far the measurement is from the prediction, σ².
fn filter_step(
    filt: &mut [FilterStep],
    k: usize,
    fresh: bool,
    q: &Matrix3<f64>,
    gate2: f64,
) -> Option<f64> {
    let (mut x, p_pred) = if fresh {
        (Vector3::zeros(), diffuse())
    } else {
        (filt[k - 1].x, filt[k - 1].p + q)
    };
    let mut p = p_pred;
    let mut distance = None;
    let step = &mut filt[k];
    if let Some((z, r)) = step.seen.filter(|_| !step.gated) {
        let y = z - x;
        if let Some((d2, s_inv)) = mahalanobis2(&y, &(p_pred + r)) {
            distance = Some(d2);
            step.gated = d2 > gate2;
            if !step.gated {
                let gain = p_pred * s_inv;
                let ik = Matrix3::identity() - gain;
                x += gain * y;
                p = ik * p_pred * ik.transpose() + gain * r * gain.transpose();
            }
        }
    }
    (step.x, step.p, step.p_pred) = (x, p, p_pred);
    distance
}

/// How far apart the measurements of steps `j` and `k` are, σ², given the motion noise of
/// `steps` steps.
fn disagreement(
    filt: &[FilterStep],
    j: usize,
    k: usize,
    q: &Matrix3<f64>,
    steps: usize,
) -> Option<f64> {
    let ((a, ra), (b, rb)) = (filt[j].seen?, filt[k].seen?);
    mahalanobis2(&(b - a), &(ra + rb + q * steps as f64)).map(|(d2, _)| d2)
}

/// The latest step within [`HISTORY`] before `k` that the gate rejected and that agrees with
/// step `k`. The two are compared like neighbours: the random walk between them says nothing
/// about a move that repeats.
fn repeats(filt: &[FilterStep], k: usize, q: &Matrix3<f64>, gate2: f64) -> Option<usize> {
    (k.saturating_sub(HISTORY)..k)
        .rev()
        .find(|&j| filt[j].outlying && disagreement(filt, j, k, q, 1).is_some_and(|d2| d2 <= gate2))
}

/// Measured steps rejected in a row, with none accepted between them.
struct Rejected {
    first: usize,
    last: usize,
    count: usize,
}

/// The forward pass over `filt`, whose `seen` is set. `gate2` is infinite without a gate.
fn filter(filt: &mut [FilterStep], q: &Matrix3<f64>, gate2: f64) {
    let mut rejected: Option<Rejected> = None;
    // The first accepted step, while no other has confirmed it.
    let mut lone: Option<usize> = None;
    let mut started = false;
    for k in 0..filt.len() {
        let from_prediction = filter_step(filt, k, k == 0, q, gate2);
        if filt[k].seen.is_none() {
            continue;
        }
        filt[k].outlying = filt[k].gated;
        let before = rejected.take();
        let confirmed = before.as_ref().map(|run| run.last).filter(|&j| {
            disagreement(filt, j, k, q, k - j)
                .zip(from_prediction)
                .is_some_and(|(apart, predicted)| apart <= gate2 && apart < predicted)
        });
        let restart = if let Some(j) = confirmed {
            // The filter starts again at `j`, which cuts the smoother there. A prediction
            // that rests on one step alone was that step's error: reject it, and nothing
            // is cut.
            (filt[j].gated, filt[k].gated) = (false, false);
            match lone.take() {
                Some(first) => {
                    (filt[first].gated, filt[first].outlying) = (true, true);
                    0
                }
                None => j,
            }
        } else if !filt[k].gated {
            lone = (!started).then_some(k);
            started = true;
            continue;
        } else if let Some(j) = repeats(filt, k, q, gate2) {
            lone = None;
            filt[k].gated = false;
            if std::mem::take(&mut filt[j].gated) {
                j
            } else {
                k
            }
        } else {
            let run = Rejected {
                first: before.as_ref().map_or(k, |run| run.first),
                last: k,
                count: before.map_or(1, |run| run.count + 1),
            };
            if run.count < MAX_REJECTED {
                rejected = Some(run);
                continue;
            }
            lone = None;
            filt[run.first..=k].iter_mut().for_each(|s| s.gated = false);
            run.first
        };
        for i in restart..=k {
            filter_step(filt, i, i == restart, q, f64::INFINITY);
        }
    }
}

impl RigPoseEstimator {
    /// Smooth a trajectory's increments over the whole sequence and recompose its poses
    /// from the anchor.
    ///
    /// The lever centre is the mean lift point of every used view in the sequence. Each
    /// smoothed increment carries its own covariance; the smoothed poses carry none,
    /// because smoothed increments are correlated across steps and a pose covariance
    /// composed as if they were not would be optimistic.
    ///
    /// **The gate.** A measured step further from the prediction than
    /// [`RigSmootherConfig::gate_sigma`] counts as unmeasured and is marked
    /// [`gated`](SmoothedFrame::gated). The steps after it can overrule that, because the
    /// motion itself may have changed:
    /// - the next measured step agrees with the rejected one within the same gate, and
    ///   better than with the prediction. A first step that the next two contradict in this
    ///   way is rejected in their place;
    /// - three measured steps in a row are rejected, as in a steady acceleration or a turn;
    /// - the rejected step agrees with one rejected at most ten steps before, as in a
    ///   stop-and-go motion.
    ///
    /// These steps are then used after all, their `gated` marks are cleared, and nothing is
    /// smoothed across the first of them. So a single wrong step is rejected wherever it
    /// falls, and so are two that disagree with each other, as long as the motion itself
    /// stays within the gate. Wrong steps that agree within ten steps, or three or more in a
    /// row, count as motion and pass, as they would without a gate. A change at the last
    /// step, or one over the last two that does not settle, counts as an error.
    ///
    /// **A move that comes back less often than every ten steps**, like that of a slow
    /// indexing table, looks like an error each time and is lost: with 3 mm every 20 steps,
    /// 80 steps ended 12 mm off. Raise [`motion_noise`](RigSmootherConfig::motion_noise) for
    /// such a motion; 1 mm gave 0.3 mm here, but then errors of a few millimetres pass.
    ///
    /// Under a steady acceleration above the gate, a run that ends before its third step
    /// still loses one or two good steps. With the default settings and 80 simulated steps,
    /// the final position was off by 1.1 mm for a ramp of 0.6 mm per step (0.8 mm
    /// unsmoothed), and 2.5 mm for one of 1.5 mm per step (1.8 mm). A `motion_noise` that
    /// matches the motion avoids it.
    pub fn smooth(
        &mut self,
        trajectory: &RigTrajectory,
        cfg: &RigSmootherConfig,
    ) -> Result<RigSmoothed, Error> {
        validate_noise(&cfg.motion_noise)?;
        if cfg.gate_sigma.is_some_and(|g| !(g.is_finite() && g > 0.0)) {
            return Err(Error::InvalidConfig("rig gate_sigma must be positive"));
        }
        let frames = &trajectory.frames;
        let Some(anchor) = frames.first() else {
            return Ok(RigSmoothed {
                frames: Vec::new(),
                gated: 0,
            });
        };

        let (mut sum, mut count) = (Vector2::zeros(), 0usize);
        for u in trajectory
            .uses
            .iter()
            .filter(|u| u.outcome == ViewOutcome::Used)
        {
            if let Some(l) = u.lever_mm {
                sum += Vector2::new(l.x as f64, l.y as f64);
                count += 1;
            }
        }
        let c = if count > 0 {
            sum / count as f64
        } else {
            Vector2::zeros()
        };
        let q = noise_cov(&cfg.motion_noise);
        let gate2 = cfg.gate_sigma.map_or(f64::INFINITY, |g| (g as f64).powi(2));

        // Forward filter.
        let steps = frames.len() - 1;
        let mut filt: Vec<FilterStep> = std::mem::take(&mut self.filter);
        filt.clear();
        filt.reserve(steps);
        filt.extend(frames[1..].iter().map(|f| {
            let seen = matches!(f.step, RigStep::Measured | RigStep::SingleView).then(|| {
                let t = Vector2::new(f.increment.translation.x, f.increment.translation.y);
                let z = to_pivot(
                    t.cast::<f64>(),
                    f.increment.rotation.angle() as f64,
                    &f.increment_covariance.cast::<f64>(),
                    c,
                );
                (Vector3::new(z.t.x, z.t.y, z.theta), z.cov)
            });
            FilterStep {
                seen,
                x: Vector3::zeros(),
                p: Matrix3::zeros(),
                p_pred: Matrix3::zeros(),
                gated: false,
                outlying: false,
            }
        }));
        filter(&mut filt, &q, gate2);

        // Backward pass, in place: `filt[k].x/p` become the smoothed state.
        for k in (0..steps.saturating_sub(1)).rev() {
            let next = filt[k + 1];
            let cur = filt[k];
            let Some(pred_inv) = next.p_pred.try_inverse() else {
                continue;
            };
            let gain = cur.p * pred_inv;
            filt[k].x = cur.x + gain * (next.x - cur.x);
            filt[k].p = cur.p + gain * (next.p - next.p_pred) * gain.transpose();
        }

        // Back to the plane origin, and recompose.
        let mut out = Vec::with_capacity(frames.len());
        out.push(SmoothedFrame {
            frame: 0,
            pose: anchor.pose,
            increment: anchor.increment,
            increment_covariance: Matrix3::zeros(),
            gated: false,
        });
        let mut pos = Vector2::new(
            anchor.pose.translation.x as f64,
            anchor.pose.translation.y as f64,
        );
        let mut phi = anchor.pose.rotation.angle() as f64;
        let zero = Matrix3::zeros();
        let mut gated = 0;
        for (k, s) in filt.iter().enumerate() {
            let theta = s.x.z;
            let j = pivot_jacobian(theta, c);
            let inc = Increment {
                t: Vector2::new(s.x.x, s.x.y) - rot_minus_identity(theta, c),
                theta,
                cov: j * s.p * j.transpose(),
            };
            (pos, phi, ..) = compose(pos, phi, &zero, &inc, &zero);
            gated += s.gated as usize;
            out.push(SmoothedFrame {
                frame: k + 1,
                pose: to_f32_pose(pos, phi),
                increment: to_f32_pose(inc.t, inc.theta),
                increment_covariance: inc.cov.cast::<f32>(),
                gated: s.gated,
            });
        }
        self.filter = filt;
        Ok(RigSmoothed { frames: out, gated })
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::{DMatrix, DVector, Isometry2};
    use vm_primitives::{Point2f, Vec2f};

    use super::super::types::{MotionNoise, RigFrame, RigStats, ViewUse};
    use super::*;

    const STEPS: usize = 7;

    /// Seven steps with covariances of their own, the fifth of them bridged, all seen from one
    /// lift point.
    fn trajectory(lever: Vector2<f64>) -> RigTrajectory {
        let frame = |k: usize| {
            let x = k as f32;
            RigFrame {
                frame: k,
                step: match k {
                    0 => RigStep::Anchor,
                    5 => RigStep::Bridged,
                    _ => RigStep::Measured,
                },
                pose: Isometry2::new(Vec2f::new(3.0, -2.0), 0.4),
                covariance: Matrix3::zeros(),
                increment: Isometry2::new(
                    Vec2f::new(0.4 + 0.05 * (2.0 * x).sin(), 0.1 * (3.0 * x).cos()),
                    0.02 + 0.01 * (5.0 * x).sin(),
                ),
                increment_covariance: Matrix3::new(
                    4e-4, 1e-4, 2e-6, 1e-4, 9e-4, -3e-6, 2e-6, -3e-6, 1e-6,
                ) * (1.0 + 0.3 * x),
                views_used: 1,
                residual_rms_mm: None,
                residual_max_mm: None,
                residual_scale: 1.0,
            }
        };
        let seen = ViewUse {
            outcome: ViewOutcome::Used,
            lever_mm: Some(Point2f::new(lever.x as f32, lever.y as f32)),
            ..ViewUse::MISSING
        };
        RigTrajectory {
            frames: (0..=STEPS).map(frame).collect(),
            stats: RigStats {
                frames: STEPS + 1,
                measured: STEPS - 1,
                single_view: 0,
                bridged: 1,
                longest_bridge: 1,
                residual_median_mm: None,
                residual_max_mm: None,
            },
            views: 1,
            uses: vec![seen; STEPS],
        }
    }

    /// Without a gate the smoother is the least squares over all steps at once: every measured step
    /// against its covariance, and every change between steps against the motion noise.
    #[test]
    fn smoothing_is_the_least_squares_over_the_whole_sequence() {
        let c = Vector2::new(30.0, -12.0);
        let t = trajectory(c);
        let cfg = RigSmootherConfig {
            motion_noise: MotionNoise {
                translation_mm: 0.02,
                rotation_rad: 1e-3,
            },
            gate_sigma: None,
        };
        let got = RigPoseEstimator::new().smooth(&t, &cfg).unwrap();

        // The state is the motion of the lift point and the rotation.
        let moved = |theta: f64| nalgebra::Rotation2::new(theta) * c - c;
        let to_state = |theta: f64| {
            let slope = (moved(theta + 1e-5) - moved(theta - 1e-5)) / 2e-5;
            Matrix3::new(1.0, 0.0, slope.x, 0.0, 1.0, slope.y, 0.0, 0.0, 1.0)
        };
        let (mut h, mut g) = (
            DMatrix::zeros(3 * STEPS, 3 * STEPS),
            DVector::zeros(3 * STEPS),
        );
        for (k, f) in t.frames[1..].iter().enumerate() {
            if f.step == RigStep::Measured {
                let theta = f64::from(f.increment.rotation.angle());
                let at = f.increment.translation.vector.cast::<f64>() + moved(theta);
                let j = to_state(theta);
                let cov = j * f.increment_covariance.cast::<f64>() * j.transpose();
                let info = cov.try_inverse().unwrap();
                let mut here = h.fixed_view_mut::<3, 3>(3 * k, 3 * k);
                here += info;
                let mut here = g.fixed_rows_mut::<3>(3 * k);
                here += info * Vector3::new(at.x, at.y, theta);
            }
            if k > 0 {
                for (i, sigma) in [0.02f64, 0.02, 1e-3].into_iter().enumerate() {
                    let (a, b, w) = (3 * k - 3 + i, 3 * k + i, f64::from(sigma as f32).powi(-2));
                    h[(a, a)] += w;
                    h[(b, b)] += w;
                    h[(a, b)] -= w;
                    h[(b, a)] -= w;
                }
            }
        }
        let cov = h.try_inverse().unwrap();
        let x = &cov * g;
        let mut pose = t.frames[0].pose.cast::<f64>();
        for (k, f) in got.frames[1..].iter().enumerate() {
            let s = x.fixed_rows::<3>(3 * k);
            let at = Vector2::new(s[0], s[1]) - moved(s[2]);
            let off = f.increment.translation.vector.cast::<f64>() - at;
            assert!(off.norm() < 1e-6, "step {k}: {off}");
            assert!((f64::from(f.increment.rotation.angle()) - s[2]).abs() < 1e-7);
            let back = to_state(s[2]).try_inverse().unwrap();
            let want = back * cov.fixed_view::<3, 3>(3 * k, 3 * k) * back.transpose();
            let off = (f.increment_covariance.cast::<f64>() - want).abs();
            let sd = want.diagonal().map(f64::sqrt);
            assert!(
                off.component_div(&(sd * sd.transpose())).max() < 1e-5,
                "step {k}: {off}"
            );
            pose = Isometry2::new(at, s[2]) * pose;
            assert!(
                (f.pose.translation.vector.cast::<f64>() - pose.translation.vector).norm() < 1e-5
            );
        }
    }

    /// Two steps differ by their own errors and by the motion noise of the steps between them.
    #[test]
    fn two_steps_agree_within_their_errors_and_the_motion() {
        let step = |x: f64, var: f64| FilterStep {
            seen: Some((Vector3::new(x, 0.0, 0.0), Matrix3::identity() * var)),
            x: Vector3::zeros(),
            p: Matrix3::zeros(),
            p_pred: Matrix3::zeros(),
            gated: false,
            outlying: false,
        };
        let apart = disagreement(
            &[step(1.0, 1.0), step(7.0, 2.0)],
            0,
            1,
            &Matrix3::identity(),
            3,
        );
        assert!((apart.unwrap() - 6.0).abs() < 1e-12);
    }
}
