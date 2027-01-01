//! The rigid motion that brings measured points closest to a nominal contour.

use nalgebra::{Matrix3, Rotation2, SymmetricEigen, Vector2, Vector3};
use vm_primitives::{Isometry2f, Vec2f};

use super::contour::{ContourMotion, Pair};
use crate::curve::Curve;
use crate::fit::FitStatus;

/// The most steps of a fit.
pub(super) const MAX_STEPS: usize = 100;
/// A step is the last one below this share of the spread of the points: the rounding of `f32`.
const LAST_STEP: f64 = 1e-7;
/// The contour does not determine a direction when the mean square of the distances grows by less
/// than this share of the square of a motion along it: about 3 % of the motion.
const DETERMINED: f64 = 1e-3;

/// A rotation about the centre of the points, then a shift.
#[derive(Clone, Copy)]
struct Motion {
    angle: f64,
    shift: Vector2<f64>,
}

/// Move `pairs` by the rotation and shift that make the sum of their squared distances from
/// `nominal` smallest. Gauss-Newton on the distances, with the feet found anew in every step, and at
/// most `steps` of them.
pub(super) fn align(
    nominal: &Curve,
    pairs: &mut [Pair],
    steps: usize,
) -> (ContourMotion, FitStatus) {
    let n = pairs.len() as f64;
    let start: Vec<Vector2<f64>> = pairs.iter().map(|q| Vector2::from(q.p)).collect();
    let centre = start.iter().sum::<Vector2<f64>>() / n;
    // Lengths for the angle: the motion of a point at the spread of the points.
    let spread = (start
        .iter()
        .map(|p| (p - centre).norm_squared())
        .sum::<f64>()
        / n)
        .sqrt();
    let spread = if spread > 0.0 { spread } else { 1.0 };

    // Places the points, and returns the normal equations there.
    let mut place = |m: Motion| {
        let turn = Rotation2::new(m.angle);
        let (mut normal, mut slope, mut cost) = (Matrix3::zeros(), Vector3::zeros(), 0.0);
        for (pair, p) in pairs.iter_mut().zip(&start) {
            let lever = turn * (p - centre);
            pair.p = (centre + lever + m.shift).into();
            let foot = pair.foot(nominal);
            let g = Vector2::from(foot.normal);
            let row = Vector3::new(lever.perp(&g) / spread, g.x, g.y);
            normal += row * row.transpose();
            slope += row * foot.signed;
            cost += foot.signed * foot.signed;
        }
        (normal, slope, cost)
    };

    let mut motion = Motion {
        angle: 0.0,
        shift: Vector2::zeros(),
    };
    let (mut normal, mut slope, mut cost) = place(motion);
    let mut status = FitStatus::NotConverged;
    for _ in 0..steps {
        let eigen = SymmetricEigen::new(normal);
        let mut step = Vector3::zeros();
        for (k, &strength) in eigen.eigenvalues.iter().enumerate() {
            if strength > DETERMINED * n {
                let along = eigen.eigenvectors.column(k);
                step -= along * (along.dot(&slope) / strength);
            }
        }
        if step.norm() <= LAST_STEP * spread {
            status = FitStatus::Converged;
            break;
        }
        // Where feet change their side of a corner, the full step can go too far, and the fit would
        // end beside the best place.
        let better = (0..20).find_map(|halvings| {
            let step = step * 0.5f64.powi(halvings);
            let next = Motion {
                angle: motion.angle + step.x / spread,
                shift: motion.shift + Vector2::new(step.y, step.z),
            };
            let at = place(next);
            (at.2 < cost).then_some((next, at))
        });
        let Some((next, at)) = better else {
            // No shorter step is better: this is the best that the rounding allows.
            status = FitStatus::Converged;
            break;
        };
        motion = next;
        (normal, slope, cost) = at;
    }
    place(motion);

    let shift = motion.shift;
    let origin = centre + shift - Rotation2::new(motion.angle) * centre;
    let moved = pairs.iter().zip(&start);
    let largest = moved.fold(0.0f64, |m, (q, p)| m.max((Vector2::from(q.p) - p).norm()));
    let found = ContourMotion {
        transform: Isometry2f::new(
            Vec2f::new(origin.x as f32, origin.y as f32),
            motion.angle as f32,
        ),
        shift: Vec2f::new(shift.x as f32, shift.y as f32),
        largest,
    };
    (found, status)
}
