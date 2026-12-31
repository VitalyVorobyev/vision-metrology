//! The scale of a trajectory against a length known from outside the rig.

use nalgebra::{Matrix2, SMatrix, Vector2};
use vm_primitives::{Error, Point2f};

use super::types::{RigStep, RigTrajectory};
use crate::relate::Measured;

/// A chord joins the path once it is this many times as long as its standard deviation. The
/// noise lengthens a chord by at most `1 / (2 · GATE²)` of itself, and that much is subtracted.
const GATE: f64 = 20.0;

/// The path is measured only when the chords hold at least this share of what the steps add up to.
const RESOLVED: f64 = 0.5;

/// There is no ratio when more than this share of the steps was not measured in full.
const UNMEASURED: f64 = 0.1;

/// Nor after more bridged steps in a row than this. The steps around a short gap say how fast the
/// part was in it. In a longer one it can have been faster than anywhere else, and a share of the
/// steps does not catch that: the error and `sigma` grow with it alike.
const LONGEST_GAP: usize = 3;

/// Covariance of the errors of the point, of the open chord and of the length.
type Cov = SMatrix<f64, 5, 5>;

impl RigTrajectory {
    /// The length of the path of the substrate point `point` (substrate coordinates, mm) over
    /// the length `external` of the same path from an encoder, a robot or a gauge, mm. It is 1
    /// where the scale is right, and dividing a measured length by it corrects the scale.
    ///
    /// The [module docs](super#scale-is-not-checked-by-agreement) say what moves the ratio.
    /// **Compare it with 1 at 3 `sigma`**: the ratio can read too small by up to 1.7 `sigma`
    /// where the path is not straight, and the noise comes on top.
    ///
    /// **Only motion that stands out of the noise is measured.** Noise lengthens a path, by about
    /// `σ² / 2d` for a step of length `d`, and a point at rest adds length at every frame. The
    /// steps are therefore joined into chords, each closed once it is 20 times as long as its own
    /// standard deviation: one step where the steps are that long, and otherwise about `800 / k²`
    /// steps of `k` standard deviations of one axis. The path is the sum of the chords, so a turn,
    /// a jitter or a way back within a chord is missing from it.
    ///
    /// **`sigma`** combines
    /// - the random error of the steps, from their
    ///   [`increment_covariance`](super::RigFrame::increment_covariance);
    /// - the length that may be missing, taken as evenly distributed, which is `1 / √3` of it: what
    ///   the single steps add up to beyond the chords, and what a turn between two frames can
    ///   hide from a part that keeps its pace;
    /// - the `sigma` of `external`. Without one the ratio has none either, and nothing says then
    ///   how much of the path is missing.
    ///
    /// Slow motion cannot be told from noise, so `sigma` is large there on a straight path too: 9%
    /// at steps of 2 standard deviations, 1.8% at 5 and 0.7% at 10, over 400 steps. **An error of
    /// 1% shows on a straight stretch with steps of 30 standard deviations or more**, without
    /// stops and sharp turns.
    ///
    /// **Steps that were not measured widen `sigma` too.** A [`Bridged`](super::RigStep::Bridged)
    /// step carries on the motion before it, and a [`SingleView`](super::RigStep::SingleView) step
    /// the rotation. Each may be wrong by as much as the longest measured step. One in a hundred
    /// adds 0.6% to `sigma`, which hides an error of 1%: repeat the scan. This assumes that the
    /// part was not much faster in a lost step than in its longest measured one. A burst of one to
    /// three steps that is lost in full makes the path too short, and nothing shows it.
    ///
    /// Nothing shows either that a part goes and comes back between two frames everywhere, or
    /// stops and turns only there.
    ///
    /// `Ok(None)`
    /// - when the chords hold less than half of what the steps add up to, as at rest;
    /// - when more than three steps in a row are bridged;
    /// - when more than one step in ten is bridged or has a held rotation, as with a single view;
    /// - when `external` is 0.
    ///
    /// **No ratio, or one with a large `sigma`, means that the scale was not checked.** It does not
    /// mean that it is right.
    ///
    /// # Errors
    /// [`Error::Degenerate`] for a point that is not finite, for an `external` with a value or a
    /// `sigma` that is negative or not finite, and for one so small that the ratio is not finite.
    pub fn scale_ratio(
        &self,
        point: Point2f,
        external: Measured,
    ) -> Result<Option<Measured>, Error> {
        if !(point.x.is_finite() && point.y.is_finite()) {
            return Err(Error::Degenerate("rig: the point is not finite"));
        }
        let valid = |v: f64| v.is_finite() && v >= 0.0;
        if !(valid(external.value) && external.sigma.is_none_or(valid)) {
            return Err(Error::Degenerate(
                "rig: the external length and its sigma must be finite and not negative",
            ));
        }
        let Some((length, variance)) = self.path_length(point) else {
            return Ok(None);
        };
        if external.value == 0.0 {
            return Ok(None);
        }
        let value = length / external.value;
        let sigma = external
            .sigma
            .map(|s| variance.sqrt().hypot(value * s) / external.value);
        if !(value.is_finite() && sigma.is_none_or(f64::is_finite)) {
            return Err(Error::Degenerate(
                "rig: the external length is too small for the ratio to be finite",
            ));
        }
        Ok(Some(Measured {
            value,
            sigma,
            status: external.status,
        }))
    }

    /// The length of the chords along the path of `point` without the bias of the noise, and its
    /// variance with that of the length that they may miss. `None` when too little stands out of
    /// the noise.
    fn path_length(&self, point: Point2f) -> Option<(f64, f64)> {
        let mut cov = Cov::zeros();
        let mut chord = Vector2::<f64>::zeros();
        let mut length = 0.0;
        // The steps one by one. Noise only makes a step longer on average, so this is not below
        // the path, whatever the covariances claim.
        let mut walked = 0.0;
        // Steps that carry the motion or the rotation of the one before, and the longest other.
        let mut unmeasured = 0.0;
        let mut longest = 0.0_f64;
        let mut open = Chord::default();
        let mut chords = Vec::new();
        for w in self.frames.windows(2) {
            let p = (w[0].pose * point).coords.cast::<f64>();
            let inc = w[1].increment;
            // `R − 1` from the angle: `cos θ − 1` has no digits left in f32.
            let theta = f64::from(inc.rotation.angle());
            let (s, half) = (theta.sin(), (0.5 * theta).sin());
            let turn = Matrix2::new(-2.0 * half * half, -s, s, -2.0 * half * half);
            let step = turn * p + inc.translation.vector.cast::<f64>();
            chord += step;
            walked += step.norm();
            open.walked += step.norm();
            open.longest = open.longest.max(step.norm());
            open.steps += 1.0;
            match w[1].step {
                RigStep::Bridged | RigStep::SingleView => unmeasured += 1.0,
                RigStep::Anchor | RigStep::Measured => longest = longest.max(step.norm()),
            }

            // Errors: p' = R p + t, chord' = chord + (R − 1) p + t.
            let mut a = Cov::identity();
            a.fixed_view_mut::<2, 2>(0, 0)
                .copy_from(&(Matrix2::identity() + turn));
            a.fixed_view_mut::<2, 2>(2, 0).copy_from(&turn);
            let dp = Vector2::new(-s * p.x - p.y * theta.cos(), theta.cos() * p.x - s * p.y);
            let mut b = SMatrix::<f64, 5, 3>::zeros();
            for row in [0, 2] {
                b[(row, 0)] = 1.0;
                b[(row + 1, 1)] = 1.0;
                b[(row, 2)] = dp.x;
                b[(row + 1, 2)] = dp.y;
            }
            let noise = w[1].increment_covariance.cast::<f64>();
            cov = a * cov * a.transpose() + b * noise * b.transpose();

            let var = cov.fixed_view::<2, 2>(2, 2).into_owned();
            let d = chord.norm();
            if d > GATE * var.trace().max(0.0).sqrt() {
                let u = chord / d;
                let across = var.trace() - (u.transpose() * var * u)[(0, 0)];
                length += d - across / (2.0 * d);
                chords.push(Chord {
                    u,
                    length: d,
                    ..std::mem::take(&mut open)
                });
                cov = close(&cov, u);
                chord = Vector2::zeros();
            }
        }
        if unmeasured > UNMEASURED * (self.frames.len() - 1) as f64
            || self.stats.longest_bridge > LONGEST_GAP
        {
            return None;
        }
        let u = chords.last()?.u;
        // What is left is too short to have a direction of its own. It counts along the last, and
        // never takes length away.
        let rest = u.dot(&chord);
        if rest > 0.0 {
            length += rest;
            cov = close(&cov, u);
        }
        if length < RESOLVED * walked {
            return None;
        }
        // Uniform from 0 to the length that may be missing. A step that was not measured may miss
        // as much as the longest that was, or have it too much: its error is that of the step
        // before, repeated, and no covariance holds it.
        let hidden: f64 = (0..chords.len())
            .map(|k| chords[k].hidden(k.checked_sub(1).map(|b| &chords[b]), chords.get(k + 1)))
            .sum();
        let missing = (walked - length).max(0.0) + hidden + unmeasured * longest;
        Some((length, cov[(4, 4)].max(0.0) + missing * missing / 3.0))
    }
}

/// A chord of the path.
#[derive(Default)]
struct Chord {
    u: Vector2<f64>,
    length: f64,
    /// How many steps it joins, what they add up to, and the longest of them.
    steps: f64,
    walked: f64,
    longest: f64,
}

impl Chord {
    /// How much longer the path can be than the steps, because it turns between two frames.
    ///
    /// - A smooth **arc** is longer than its steps by `φ² / 24`, for a turn of `φ` per step.
    /// - A **corner** between two frames lies in the triangle that the directions before and after
    ///   span over the chord. After a turn of more than 90° nothing bounds it.
    /// - The **pace** bounds both: the part was not faster than its longest step next to it, and
    ///   it turned back in at most one step.
    fn hidden(&self, before: Option<&Self>, after: Option<&Self>) -> f64 {
        let turn = |o: &Self| {
            let angle = self.u.perp(&o.u).atan2(self.u.dot(&o.u)).abs();
            (angle, angle / (0.5 * (self.steps + o.steps)), o.longest)
        };
        // At the ends of the path the other side is taken to be alike.
        let Some((a, b)) = before.or(after).map(turn).zip(after.or(before).map(turn)) else {
            return 0.0;
        };
        let right = std::f64::consts::FRAC_PI_2;
        let (arc, corner) = if a.0.max(b.0) > right {
            (0.0, f64::INFINITY)
        } else if a.0 + b.0 > 0.0 {
            (
                self.length * (a.1 * a.1 + b.1 * b.1) / 48.0,
                self.length * ((a.0.sin() + b.0.sin()) / (a.0 + b.0).sin().max(1e-9) - 1.0),
            )
        } else {
            return 0.0;
        };
        let longest = self.longest.max(a.2).max(b.2);
        let pace = (self.steps * longest - self.walked).clamp(0.0, longest);
        arc.max(corner.min(pace))
    }
}

/// The covariance after a chord along `u` went into the length.
fn close(cov: &Cov, u: Vector2<f64>) -> Cov {
    let mut a = Cov::identity();
    a[(2, 2)] = 0.0;
    a[(3, 3)] = 0.0;
    a[(4, 2)] = u.x;
    a[(4, 3)] = u.y;
    a * cov * a.transpose()
}
