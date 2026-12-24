//! How well a set of edge points fixes a pose.

use nalgebra::{Matrix2, Matrix4, Vector4};
use vm_primitives::Vec2f;

/// Shift, turn and scaling that may hide each other are told apart up to this ratio, 1 to 20.
const HIDDEN_MOTION: f64 = 0.05;

/// How well edge points fix a pose, from [`ShapeModel::constraint`](super::ShapeModel::constraint)
/// for a model and [`ShapeMatch::constraint`](super::ShapeMatch::constraint) for a match.
///
/// An edge shows a motion across it and none along it. Each figure counts **points**: that many,
/// each with its edge square to the motion, would fix it as well. What another of the three
/// motions can hide does not count. With edges that scatter independently by `σ` pixels the
/// position is known to about `σ / √position` in its weakest direction.
///
/// The score does not tell. A model whose edges leave the pose loose matches in many wrong
/// places, and scores close to 1 there.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct PoseConstraint {
    /// Points that hold the position of the part in its weakest direction. The position is that
    /// of the centre of the points, wherever the reference point of the model lies.
    ///
    /// On photographs, half of the matches of models below 0.5 were in a wrong place, 11% from
    /// there to 1, 3% up to 4, and under 1% above.
    pub position: f32,
    /// The direction in which `position` holds, in radians in `(-π/2, π/2]`, clockwise from +x
    /// on the screen. In the frame of the model for a model, in that of the scene for a match.
    pub weakest_direction: f32,
    /// Points, at the farthest distance from the centre, that hold the rotation. Close to 0 for a
    /// disc or a ring, whose angle means nothing.
    pub angle: f32,
    /// Points, at the farthest distance from the centre, that hold the scale.
    pub scale: f32,
}

impl PoseConstraint {
    /// From offsets, in any one unit and frame, and the unit normals of the edges there.
    pub(crate) fn of(points: impl Iterator<Item = (Vec2f, Vec2f)> + Clone) -> Self {
        let n = points.clone().count().max(1) as f64;
        let centre = points.clone().fold([0.0f64; 2], |c, (d, _)| {
            [c[0] + f64::from(d.x) / n, c[1] + f64::from(d.y) / n]
        });
        let from_centre = |d: Vec2f| (f64::from(d.x) - centre[0], f64::from(d.y) - centre[1]);
        let rim = points.clone().fold(0.0f64, |r, (d, _)| {
            let (x, y) = from_centre(d);
            r.max(x.hypot(y))
        });
        let rim = if rim > 0.0 { rim } else { 1.0 };

        let mut information = Matrix4::<f64>::zeros();
        for (d, t) in points {
            let (x, y) = from_centre(d);
            let (x, y, tx, ty) = (x / rim, y / rim, f64::from(t.x), f64::from(t.y));
            let row = Vector4::new(tx, ty, x * ty - y * tx, x * tx + y * ty);
            information += row * row.transpose();
        }
        // What is left of a motion once the others have hidden what they can is the inverse of
        // its block of the covariance. The bound on their size adds to each block, and is taken
        // off again.
        let bound = n * HIDDEN_MOTION * HIDDEN_MOTION;
        information += Matrix4::identity() * bound;
        let covariance = information.try_inverse().unwrap_or_else(Matrix4::zeros);
        let points_for = |variance: f64| (1.0 / variance - bound).clamp(0.0, n) as f32;
        let position: Matrix2<f64> = covariance.fixed_view::<2, 2>(0, 0).into_owned();
        let (xx, xy, yy) = (position[(0, 0)], position[(0, 1)], position[(1, 1)]);
        let largest = 0.5 * (xx + yy + (xx - yy).hypot(2.0 * xy));
        Self {
            position: points_for(largest),
            weakest_direction: (0.5 * (2.0 * xy).atan2(xx - yy)) as f32,
            angle: points_for(covariance[(2, 2)]),
            scale: points_for(covariance[(3, 3)]),
        }
    }
}

/// Whether the edges run in one direction only, to within about 2° (0.04 rms).
///
/// The position along them is then free, whatever the ends of the model are taught to be.
pub(crate) fn is_one_direction(normals: impl Iterator<Item = Vec2f>) -> bool {
    const ACROSS: f64 = 0.04;
    let (mut n, mut xx, mut xy, mut yy) = (0.0f64, 0.0, 0.0, 0.0);
    for t in normals {
        let (x, y) = (f64::from(t.x), f64::from(t.y));
        (n, xx, xy, yy) = (n + 1.0, xx + x * x, xy + x * y, yy + y * y);
    }
    0.5 * (xx + yy - (xx - yy).hypot(2.0 * xy)) < n * ACROSS * ACROSS
}

#[cfg(test)]
mod tests {
    use std::f32::consts::{FRAC_PI_2, TAU};

    use super::{PoseConstraint, is_one_direction};
    use vm_primitives::Vec2f;

    /// Points along a side from `a` to `b`, with the normal `t`.
    fn side(a: (f32, f32), b: (f32, f32), t: (f32, f32), n: usize) -> Vec<(Vec2f, Vec2f)> {
        (0..n)
            .map(|i| {
                let u = (i as f32 + 0.5) / n as f32;
                let at = Vec2f::new(a.0 + u * (b.0 - a.0), a.1 + u * (b.1 - a.1));
                (at, Vec2f::new(t.0, t.1))
            })
            .collect()
    }

    /// Two long sides and two short ones, turned by `angle` and moved.
    fn rectangle(long: usize, short: usize, angle: f32, at: (f32, f32)) -> Vec<(Vec2f, Vec2f)> {
        let (a, b) = (0.5 * long as f32, 0.5 * short as f32);
        let (sn, cs) = angle.sin_cos();
        let turn = |v: Vec2f| Vec2f::new(cs * v.x - sn * v.y, sn * v.x + cs * v.y);
        [
            side((-a, -b), (a, -b), (0.0, 1.0), long),
            side((-a, b), (a, b), (0.0, -1.0), long),
            side((-a, -b), (-a, b), (1.0, 0.0), short),
            side((a, -b), (a, b), (-1.0, 0.0), short),
        ]
        .concat()
        .into_iter()
        .map(|(d, t)| (turn(d) + Vec2f::new(at.0, at.1), turn(t)))
        .collect()
    }

    fn of(points: &[(Vec2f, Vec2f)]) -> PoseConstraint {
        PoseConstraint::of(points.iter().copied())
    }

    #[test]
    fn a_disc_holds_its_position_and_scale_but_no_angle() {
        let disc: Vec<_> = (0..200)
            .map(|i| {
                let (sn, cs) = (i as f32 * TAU / 200.0).sin_cos();
                (Vec2f::new(30.0 * cs, 30.0 * sn), Vec2f::new(cs, sn))
            })
            .collect();
        let c = of(&disc);
        assert!((c.position - 100.0).abs() < 0.1, "{c:?}");
        assert!((c.scale - 200.0).abs() < 0.1, "{c:?}");
        assert!(c.angle < 1e-3, "{c:?}");
    }

    /// The two ends hold the position along a bar: as many points as they have.
    #[test]
    fn the_ends_of_a_bar_hold_its_position() {
        for angle in [0.0, 0.4, -1.2, 1.5] {
            for at in [(0.0, 0.0), (4000.0, -9000.0)] {
                let c = of(&rectangle(100, 6, angle, at));
                assert!((c.position - 12.0).abs() < 0.1, "{angle} {at:?}: {c:?}");
                assert!((c.weakest_direction - angle).abs() < 1e-3, "{angle}: {c:?}");
            }
        }
    }

    /// With one end hidden, a shift along the bar passes for a scaling.
    #[test]
    fn a_bar_with_a_hidden_end_is_held_far_less() {
        let mut bar = rectangle(100, 6, 0.0, (0.0, 0.0));
        let whole = of(&bar);
        bar.retain(|(d, _)| d.x < 49.0);
        let cut = of(&bar);
        assert!(cut.position < 0.2 * whole.position, "{whole:?} {cut:?}");
        assert!(cut.weakest_direction.abs() < 0.05, "{cut:?}");
    }

    #[test]
    fn a_line_holds_nothing_along_itself() {
        let line = side((0.0, 0.0), (60.0, 0.0), (0.0, 1.0), 60);
        let c = of(&line);
        assert!(c.position < 1e-3 && c.scale < 1e-3, "{c:?}");
        assert!(c.weakest_direction.abs() < 1e-3, "{c:?}");
        assert!(is_one_direction(line.iter().map(|p| p.1)));
        let upright = side((0.0, 0.0), (0.0, 60.0), (1.0, 0.0), 60);
        assert!((of(&upright).weakest_direction.abs() - FRAC_PI_2).abs() < 1e-3);
        // Six points in 206 are enough to be told from none.
        let bar = rectangle(100, 3, 0.7, (5.0, 5.0));
        assert!(!is_one_direction(bar.iter().map(|p| p.1)));
    }

    #[test]
    fn nothing_and_a_single_point_hold_nothing() {
        for points in [vec![], side((3.0, 3.0), (3.0, 3.0), (0.6, 0.8), 1)] {
            let c = of(&points);
            assert!(
                c.position < 1e-3 && c.angle < 1e-3 && c.scale < 1e-3,
                "{c:?}"
            );
            assert!(c.weakest_direction.is_finite());
        }
    }
}
