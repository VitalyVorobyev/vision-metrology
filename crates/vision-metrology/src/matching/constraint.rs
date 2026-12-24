//! How well a set of edge points fixes a pose.

use vm_primitives::Vec2f;

/// How well edge points fix a pose, from [`ShapeModel::constraint`](super::ShapeModel::constraint)
/// for a model and [`ShapeMatch::constraint`](super::ShapeMatch::constraint) for a match.
///
/// An edge shows a motion across it and none along it. Each figure counts **points**: that many,
/// each with its edge square to the motion, would fix it as well, while the other motions are free
/// to hide it. The rotation and the scale are free within the range that is searched, and fixed
/// when it is a single value. So a corner holds its position, unless the scale is searched too:
/// larger and shifted, it lies on the same two edges.
///
/// The score does not tell. A model whose edges leave the pose loose matches in many wrong
/// places, and scores close to 1 there.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct PoseConstraint {
    /// Points that hold the position of the part in its weakest direction. The position is that
    /// of the centre of the points, wherever the reference point of the model lies.
    ///
    /// On photographs, matches of models below 0.5 were in a wrong place in 59% of the searches,
    /// from 1 to 4 in 6%, and above 4 in under 1%. A low figure is a warning and a high one no
    /// proof: a repeated pattern matches elsewhere too.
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

/// Half the range that is searched for the rotation, in radians, and for the scale.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Searched {
    angle: f64,
    scale: f64,
}

impl Searched {
    pub(crate) fn new(angles: (f32, f32), scales: (f32, f32)) -> Self {
        // A range may be open at an end. No motion hides more than a turn or a doubling does.
        let half = |(a, b): (f32, f32), most: f64| (0.5 * f64::from(b - a)).clamp(0.0, most);
        Self {
            angle: half(angles, core::f64::consts::PI),
            scale: half(scales, 1.0),
        }
    }
}

impl PoseConstraint {
    /// From offsets, in pixels and any frame, and the unit normals of the edges there.
    pub(crate) fn of(
        points: impl Iterator<Item = (Vec2f, Vec2f)> + Clone,
        searched: Searched,
    ) -> Self {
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

        // The motions: two shifts, and the turn and the scaling as shifts of the rim.
        let mut seen = [[0.0f64; 4]; 4];
        for (d, t) in points {
            let (x, y) = from_centre(d);
            let (x, y, tx, ty) = (x / rim, y / rim, f64::from(t.x), f64::from(t.y));
            let row = [tx, ty, x * ty - y * tx, x * tx + y * ty];
            for (sums, a) in seen.iter_mut().zip(row) {
                for (sum, b) in sums.iter_mut().zip(row) {
                    *sum += a * b;
                }
            }
        }
        // The range bounds a motion as one point would whose edge is as far off as the range
        // moves the rim. A shift has no bound, and a motion that is not searched hides nothing.
        let hides = [
            Some(0.0),
            Some(0.0),
            (searched.angle > 0.0).then(|| (rim * searched.angle).powi(-2)),
            (searched.scale > 0.0).then(|| (rim * searched.scale).powi(-2)),
        ];
        let left = |of: &[usize]| {
            let mut m = seen;
            for k in (0..4).filter(|k| !of.contains(k)) {
                let Some(bound) = hides[k] else { continue };
                let row = m[k];
                let pivot = row[k] + bound;
                if pivot > n * 1e-12 {
                    for (sums, a) in m.iter_mut().zip(row) {
                        for (sum, b) in sums.iter_mut().zip(row) {
                            *sum -= a * b / pivot;
                        }
                    }
                }
            }
            m
        };
        let shift = left(&[0, 1]);
        let (xx, xy, yy) = (shift[0][0], shift[0][1], shift[1][1]);
        let least = 0.5 * (xx + yy - (xx - yy).hypot(2.0 * xy));
        let points_for = |v: f64| v.clamp(0.0, n) as f32;
        Self {
            position: points_for(least),
            // Square to the direction that holds best.
            weakest_direction: (0.5 * (-2.0 * xy).atan2(yy - xx)) as f32,
            angle: points_for(left(&[2])[2][2]),
            scale: points_for(left(&[3])[3][3]),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::{FRAC_PI_2, TAU};

    use super::{PoseConstraint, Searched};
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

    /// Searched over a full turn, and over the scales `1 ± scale`.
    fn of(points: &[(Vec2f, Vec2f)], scale: f32) -> PoseConstraint {
        let searched = Searched::new((-3.2, 3.2), (1.0 - scale, 1.0 + scale));
        PoseConstraint::of(points.iter().copied(), searched)
    }

    #[test]
    fn a_disc_holds_its_position_and_scale_but_no_angle() {
        let disc: Vec<_> = (0..200)
            .map(|i| {
                let (sn, cs) = (i as f32 * TAU / 200.0).sin_cos();
                (Vec2f::new(30.0 * cs, 30.0 * sn), Vec2f::new(cs, sn))
            })
            .collect();
        let c = of(&disc, 0.1);
        assert!((c.position - 100.0).abs() < 0.1, "{c:?}");
        assert!((c.scale - 200.0).abs() < 0.1, "{c:?}");
        assert!(c.angle < 1e-3, "{c:?}");
    }

    /// The two ends hold the position along a bar: as many points as they have.
    #[test]
    fn the_ends_of_a_bar_hold_its_position() {
        for angle in [0.0, 0.4, -1.2, 1.5] {
            for at in [(0.0, 0.0), (4000.0, -9000.0)] {
                let c = of(&rectangle(100, 6, angle, at), 0.1);
                assert!((c.position - 12.0).abs() < 0.1, "{angle} {at:?}: {c:?}");
                assert!((c.weakest_direction - angle).abs() < 1e-3, "{angle}: {c:?}");
            }
        }
    }

    /// With one end hidden the other holds the position, unless a scaling can hide the shift.
    #[test]
    fn a_bar_with_a_hidden_end_is_held_by_the_other_one() {
        let mut bar = rectangle(100, 6, 0.0, (0.0, 0.0));
        bar.retain(|(d, _)| d.x < 49.0);
        let one_size = of(&bar, 0.0);
        assert!((one_size.position - 6.0).abs() < 0.2, "{one_size:?}");
        let any_size = of(&bar, 0.1);
        assert!(any_size.position < 1.0, "{any_size:?}");
        assert!(any_size.weakest_direction.abs() < 0.05, "{any_size:?}");
    }

    /// Its two arms fix a corner of one size. Of a free size it slides along its bisector,
    /// however long the arms are.
    #[test]
    fn a_corner_of_a_free_size_is_loose_at_any_length() {
        for arm in [50, 200, 2000] {
            let a = arm as f32;
            let corner = [
                side((0.0, 0.0), (-a, 0.0), (0.0, 1.0), arm),
                side((0.0, 0.0), (0.0, -a), (1.0, 0.0), arm),
            ]
            .concat();
            let one_size = of(&corner, 0.0);
            assert!(one_size.position > 0.2 * a, "{arm}: {one_size:?}");
            let any_size = of(&corner, 0.1);
            // A tenth of the arm is what a scaling moves its end by, and this many points hold it.
            assert!(
                any_size.position < 0.5 * (50.0 / a).powi(2),
                "{arm}: {any_size:?}"
            );
            let bisector = core::f32::consts::FRAC_PI_4;
            assert!(
                (any_size.weakest_direction - bisector).abs() < 0.01,
                "{any_size:?}"
            );
        }
    }

    /// An arc slides along its circle as it turns.
    #[test]
    fn an_arc_is_loose_along_its_circle() {
        let arc: Vec<_> = (0..200)
            .map(|i| {
                let (sn, cs) = (0.5 + i as f32 * 0.01).sin_cos();
                (Vec2f::new(150.0 * cs, 150.0 * sn), Vec2f::new(cs, sn))
            })
            .collect();
        let c = of(&arc, 0.0);
        assert!(c.position < 0.1, "{c:?}");
    }

    #[test]
    fn an_open_range_is_a_wide_one() {
        const INF: f32 = f32::INFINITY;
        let bar = rectangle(100, 6, 0.0, (0.0, 0.0));
        let open = Searched::new((-INF, INF), (0.5, INF));
        let c = PoseConstraint::of(bar.iter().copied(), open);
        assert!((c.position - 12.0).abs() < 0.1, "{c:?}");
    }

    #[test]
    fn a_line_holds_nothing_along_itself() {
        let line = side((0.0, 0.0), (60.0, 0.0), (0.0, 1.0), 60);
        let c = of(&line, 0.1);
        assert!(c.position < 1e-3 && c.scale < 1e-3, "{c:?}");
        assert!(c.weakest_direction.abs() < 1e-3, "{c:?}");
        let upright = side((0.0, 0.0), (0.0, 60.0), (1.0, 0.0), 60);
        assert!((of(&upright, 0.0).weakest_direction.abs() - FRAC_PI_2).abs() < 1e-3);
    }

    #[test]
    fn nothing_and_a_single_point_hold_nothing() {
        for points in [vec![], side((3.0, 3.0), (3.0, 3.0), (0.6, 0.8), 1)] {
            let c = of(&points, 0.1);
            assert!(
                c.position < 1e-3 && c.angle < 1e-3 && c.scale < 1e-3,
                "{c:?}"
            );
            assert!(c.weakest_direction.is_finite());
        }
    }
}
