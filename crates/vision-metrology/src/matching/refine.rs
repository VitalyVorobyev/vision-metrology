//! Subpixel pose refinement.

use nalgebra::{Matrix2, Matrix4, Vector2, Vector4};
use vm_primitives::{DirectionField, TiledField, Vec2f, parabolic_peak_offset};

use super::config::Polarity;
use super::matcher::ensure_tiles_at;
use super::model::ModelPoint;
use super::score::{Bound, RotPoint, rotate_into, score_at};

/// A pose in one pyramid level's coordinate frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Pose {
    pub x: f32,
    pub y: f32,
    pub angle: f32,
    pub scale: f32,
}

impl Pose {
    /// Upper bound on how far apart the two poses put any point of a model of this radius.
    pub(crate) fn rim_distance(&self, other: &Self, radius: f32) -> f32 {
        let r = radius.max(1.0);
        (self.x - other.x).hypot(self.y - other.y)
            + r * (self.angle - other.angle).hypot(self.scale - other.scale)
    }
}

/// Fit a quadratic to the score surface around the grid maximum.
///
/// The 2-D fit uses all nine samples of the 3×3 neighbourhood rather than two
/// independent 1-D parabolas, which matters whenever the score ridge is
/// elongated — a long straight edge gives exactly that. Angle and scale are
/// refined by 1-D parabolas through the neighbouring steps.
#[allow(clippy::too_many_arguments)]
pub(crate) fn interpolate(
    field: &DirectionField,
    points: &[ModelPoint],
    start: Pose,
    angle_step: f32,
    scale_step: f32,
    polarity: Polarity,
    rot: &mut Vec<RotPoint>,
) -> Pose {
    let (qx, qy) = (start.x.round() as i32, start.y.round() as i32);
    rotate_into(points, start.angle, start.scale, rot);

    let mut v = [[0.0f32; 3]; 3];
    for (j, row) in v.iter_mut().enumerate() {
        for (i, cell) in row.iter_mut().enumerate() {
            *cell = score_at(
                field,
                rot,
                qx + i as i32 - 1,
                qy + j as i32 - 1,
                polarity,
                Bound::never(),
            )
            .unwrap_or(f32::NEG_INFINITY);
        }
    }
    let (dx, dy) = quadratic_vertex(&v);

    // Angle and scale each get their own 1-D parabola at the grid position,
    // which keeps them independent of the translation fit above.
    let centre = v[1][1];
    let angle = start.angle
        + angle_step
            * axis_offset(field, points, start, polarity, rot, centre, |p, t| Pose {
                angle: p.angle + t * angle_step,
                ..p
            });
    let scale_rel = axis_offset(field, points, start, polarity, rot, centre, |p, t| Pose {
        scale: p.scale * (1.0 + t * scale_step),
        ..p
    });

    Pose {
        x: start.x + dx,
        y: start.y + dy,
        angle,
        scale: start.scale * (1.0 + scale_rel * scale_step),
    }
}

/// Parabolic vertex along one pose axis, sampled at ±1 step.
fn axis_offset(
    field: &DirectionField,
    points: &[ModelPoint],
    start: Pose,
    polarity: Polarity,
    rot: &mut Vec<RotPoint>,
    centre: f32,
    at: impl Fn(Pose, f32) -> Pose,
) -> f32 {
    let (qx, qy) = (start.x.round() as i32, start.y.round() as i32);
    let mut sample = |t: f32| {
        let p = at(start, t);
        rotate_into(points, p.angle, p.scale, rot);
        score_at(field, rot, qx, qy, polarity, Bound::never()).unwrap_or(f32::NEG_INFINITY)
    };
    let minus = sample(-1.0);
    let plus = sample(1.0);
    if !minus.is_finite() || !plus.is_finite() {
        return 0.0;
    }
    parabolic_peak_offset(minus, centre, plus)
        .filter(|t| t.abs() <= 1.0)
        .unwrap_or(0.0)
}

/// Least-squares vertex of a 3×3 score patch, falling back to two 1-D
/// parabolas when the fitted surface is not a well-formed maximum.
fn quadratic_vertex(v: &[[f32; 3]; 3]) -> (f32, f32) {
    if v.iter().flatten().any(|s| !s.is_finite()) {
        return (0.0, 0.0);
    }
    let col = |i: usize| v[0][i] + v[1][i] + v[2][i];
    let row = |j: usize| v[j][0] + v[j][1] + v[j][2];

    let c1 = (col(2) - col(0)) / 6.0;
    let c2 = (row(2) - row(0)) / 6.0;
    let c3 = (col(2) + col(0) - 2.0 * col(1)) / 6.0;
    let c4 = (row(2) + row(0) - 2.0 * row(1)) / 6.0;
    let c5 = (v[2][2] - v[2][0] - v[0][2] + v[0][0]) / 4.0;

    let hess = Matrix2::new(2.0 * c3, c5, c5, 2.0 * c4);
    let det = hess.determinant();
    // Negative-definite Hessian == the fit really is a maximum.
    if c3 < 0.0 && c4 < 0.0 && det > 1e-12 {
        let sol = hess
            .try_inverse()
            .map(|inv| inv * Vector2::new(-c1, -c2))
            .unwrap_or_else(Vector2::zeros);
        if sol.x.abs() <= 1.0 && sol.y.abs() <= 1.0 && sol.x.is_finite() && sol.y.is_finite() {
            return (sol.x, sol.y);
        }
    }

    let dx = parabolic_peak_offset(v[1][0], v[1][1], v[1][2])
        .filter(|t| t.abs() <= 1.0)
        .unwrap_or(0.0);
    let dy = parabolic_peak_offset(v[0][1], v[1][1], v[2][1])
        .filter(|t| t.abs() <= 1.0)
        .unwrap_or(0.0);
    (dx, dy)
}

/// Cosine of the maximum angle between a model normal and the scene gradient
/// for the sample to be trusted (30°).
const MIN_DIR_COS: f32 = 0.866;
/// Huber transition, in pixels.
const HUBER_K: f32 = 0.5;
/// Largest per-iteration correction accepted before the step is treated as a
/// divergence and discarded.
const MAX_STEP_PX: f64 = 3.0;
const MAX_STEP_ANG: f64 = 0.3;
/// Farthest a model point climbs along its normal to reach its edge, in pixels.
pub(crate) const CAPTURE_PX: f32 = 8.0;
/// Farthest [`capture`] moves a model point in all, in pixels.
const MAX_CAPTURE_PX: f32 = 12.0;
/// Most steps [`capture`] takes. A start on the edges needs one or two.
const CAPTURE_STEPS: usize = 6;
/// Farthest, as a fraction, that [`capture`] takes the scale outside the search range. The two
/// sides of a thin bar with a covered end show its position along the bar and its scale almost
/// alike, and without a limit the scale took up 25% there. A limit of 5% loses real parts whose
/// scale differs a little from the range.
const MAX_SCALE_EXCESS: f32 = 0.1;
/// Farthest, in pixels, that a fixed scale may leave the outline off its edges.
const MAX_SCALE_DRIFT_PX: f32 = 0.5;
/// Model points [`capture`] reads. A model orders its points so that any prefix is
/// spread over the whole contour.
const CAPTURE_POINTS: usize = 256;
/// Smallest eigenvalue of the normal matrix, per unit weight, that counts as
/// observed: a unit of motion must displace the edges by 0.01 rms along their
/// normals.
const MIN_OBSERVED: f64 = 1e-4;

/// A correction `(Δtₓ, Δt_y, ω·r₀, λ·r₀)`: all four in pixels, the last two at
/// the model's rim.
#[derive(Debug, Clone, Copy)]
struct Step(Vector4<f64>);

impl Step {
    /// Upper bound on how far the step moves any model point.
    fn rim_motion(&self) -> f32 {
        let x = &self.0;
        (x[0].hypot(x[1]) + x[2].hypot(x[3])) as f32
    }

    /// Whether the correction is too large to be one.
    fn diverges(&self, max_px: f64, r0: f32) -> bool {
        let x = &self.0;
        let max_turn = MAX_STEP_ANG * f64::from(r0);
        x[0].abs().max(x[1].abs()) > max_px || x[2].abs().max(x[3].abs()) > max_turn
    }

    fn apply(&self, pose: &mut Pose, r0: f32) {
        let x = &self.0;
        pose.x += x[0] as f32;
        pose.y += x[1] as f32;
        pose.angle += (x[2] / f64::from(r0)) as f32;
        pose.scale *= 1.0 + (x[3] / f64::from(r0)) as f32;
    }
}

/// The direction field of the pyramid level a refinement runs on.
pub(crate) enum LevelField<'a> {
    Full(&'a DirectionField),
    Tiled(TiledField<'a>),
}

impl LevelField<'_> {
    /// The field, built wherever a model of radius `radius` at `pose` can read it.
    pub(crate) fn around(&mut self, radius: f32, pose: Pose) -> &DirectionField {
        match self {
            Self::Full(field) => field,
            Self::Tiled(tiled) => {
                let (x, y) = (pose.x.round() as i32, pose.y.round() as i32);
                ensure_tiles_at(tiled, radius, x, y, pose.scale);
                tiled
            }
        }
    }
}

/// The scene edges a refinement measures against.
pub(crate) struct SceneEdges<'a> {
    pub field: LevelField<'a>,
    pub min_contrast: f32,
    pub polarity: Polarity,
}

impl SceneEdges<'_> {
    /// Signed distance along the unit normal `n` from `p` to its scene edge, and how well
    /// the gradient there agrees with `n`.
    ///
    /// The edge is the crest of the gradient magnitude that `p` lies on the flank of. It is
    /// reached by climbing in 1 px steps, so a stronger edge beyond the next valley is not
    /// taken for it. `None` when `p` has too little contrast, the crest is `reach` pixels
    /// away or more, or its direction is over 30° off.
    #[inline]
    fn offset_to(
        field: &DirectionField,
        min_contrast: f32,
        polarity: Polarity,
        (p, n): (Vec2f, Vec2f),
        reach: f32,
    ) -> Option<(f32, f32)> {
        let mag = |t: f32| field.sample_mag(p.x + t * n.x, p.y + t * n.y);
        let mut mid = mag(0.0);
        if !(mid >= min_contrast && mid > 0.0) {
            return None;
        }
        let (mut before, mut after) = (mag(-1.0), mag(1.0));
        let mut at = 0.0f32;
        while at.abs() + 1.0 < reach && before.max(after) > mid {
            if after >= before {
                at += 1.0;
                (before, mid, after) = (mid, after, mag(at + 1.0));
            } else {
                at -= 1.0;
                (before, mid, after) = (mag(at - 1.0), before, mid);
            }
        }
        if before - 2.0 * mid + after >= 0.0 {
            return None; // not a ridge along the normal
        }
        let delta = parabolic_peak_offset(before, mid, after).filter(|d| d.abs() < 1.0)?;
        // Within two pixels of the frame the gradient reads the border extension, not the scene.
        let (w, h) = (field.width() as f32, field.height() as f32);
        let inside = |t: f32| {
            let (x, y) = (p.x + t * n.x, p.y + t * n.y);
            x >= 2.0 && y >= 2.0 && x <= w - 3.0 && y <= h - 3.0
        };
        if !(inside(at - 1.0) && inside(at + 1.0)) {
            return None;
        }
        let delta = at + delta;

        let e = p + n * delta;
        let (gx, gy) = field.dir_at(e.x.round().max(0.0) as usize, e.y.round().max(0.0) as usize);
        let dot = gx * n.x + gy * n.y;
        let agree = if polarity == Polarity::Match {
            dot
        } else {
            dot.abs()
        };
        (agree >= MIN_DIR_COS).then_some((delta, agree))
    }

    /// One re-weighted least-squares step from `pose`.
    ///
    /// Only the normal component of the displacement is observable (moving along an
    /// edge changes nothing), so each point gives one equation:
    /// `aᵢᵀ x = δᵢ` with `aᵢ = (nₓ, n_y, cross(vᵢ, nᵢ), dot(vᵢ, nᵢ))` and
    /// `x = (Δtₓ, Δt_y, ω, λ)`. `hold_scale` keeps `λ` at zero. `None` when fewer than six
    /// points see an edge.
    fn step(
        &mut self,
        points: &[ModelPoint],
        pose: Pose,
        radius: f32,
        reach: f32,
        huber_k: f32,
        hold_scale: bool,
    ) -> Option<Step> {
        let (min_contrast, polarity) = (self.min_contrast, self.polarity);
        let field = self.field.around(radius, pose);
        let r0 = radius.max(1.0);
        let (sn, cs) = pose.angle.sin_cos();
        let mut ata = Matrix4::<f64>::zeros();
        let mut atb = Vector4::<f64>::zeros();
        let mut weight = 0.0f64;
        let mut used = 0usize;

        for p in points {
            let wx = pose.scale * (cs * p.d.x - sn * p.d.y);
            let wy = pose.scale * (sn * p.d.x + cs * p.d.y);
            let n = Vec2f::new(cs * p.t.x - sn * p.t.y, sn * p.t.x + cs * p.t.y);
            let at = Vec2f::new(pose.x + wx, pose.y + wy);
            let Some((delta, agree)) =
                Self::offset_to(field, min_contrast, polarity, (at, n), reach)
            else {
                continue;
            };

            let (vx, vy) = (wx / r0, wy / r0);
            let a = [
                f64::from(n.x),
                f64::from(n.y),
                f64::from(vx * n.y - vy * n.x),
                if hold_scale {
                    0.0
                } else {
                    f64::from(vx * n.x + vy * n.y)
                },
            ];
            let huber = if delta.abs() <= huber_k {
                1.0
            } else {
                huber_k / delta.abs()
            };
            let w = f64::from(agree * huber);
            for (i, &ai) in a.iter().enumerate() {
                atb[i] += w * ai * f64::from(delta);
                for (j, &aj) in a.iter().enumerate() {
                    ata[(i, j)] += w * ai * aj;
                }
            }
            weight += w;
            used += 1;
        }
        if used < 6 {
            return None;
        }
        solve_observed(&ata, &atb, weight).map(Step)
    }
}

/// Bring a pose that slid off its edges back onto them.
///
/// The score only reads gradient directions, which stay the same over the whole flank of an
/// edge, so its maximum is flat over several pixels. A covered part of the model tilts that
/// plateau, and the grid maximum then lies pixels away from the edges. Here every point
/// climbs its flank, up to [`CAPTURE_PX`]. Returns the pose that puts the points on their
/// edges to a fraction of a pixel, or `None` when they do not lead to one. A scale more than
/// [`MAX_SCALE_EXCESS`] outside the search range `scales` is not believed: the pose is then
/// captured with the scale of `start`.
pub(crate) fn capture(
    edges: &mut SceneEdges<'_>,
    points: &[ModelPoint],
    start: Pose,
    radius: f32,
    scales: (f32, f32),
) -> Option<Pose> {
    let pose = climb(edges, points, start, radius, false)?;
    let believed = scales.0 * (1.0 - MAX_SCALE_EXCESS)..=scales.1 * (1.0 + MAX_SCALE_EXCESS);
    if believed.contains(&pose.scale) {
        Some(pose)
    } else {
        climb(edges, points, start, radius, true)
    }
}

/// [`capture`] that keeps a scale the search fixes, unless the edges move the outline by more
/// than [`MAX_SCALE_DRIFT_PX`] through it.
pub(crate) fn capture_in_range(
    edges: &mut SceneEdges<'_>,
    points: &[ModelPoint],
    start: Pose,
    radius: f32,
    scales: (f32, f32),
) -> Option<Pose> {
    let pose = capture(edges, points, start, radius, scales)?;
    let drift = (pose.scale - start.scale).abs() * radius;
    if scales.1 > scales.0 || drift > MAX_SCALE_DRIFT_PX {
        return Some(pose);
    }
    let start = Pose {
        scale: start.scale,
        ..pose
    };
    climb(edges, points, start, radius, true)
}

/// The steps of [`capture`].
fn climb(
    edges: &mut SceneEdges<'_>,
    points: &[ModelPoint],
    start: Pose,
    radius: f32,
    hold_scale: bool,
) -> Option<Pose> {
    let r0 = radius.max(1.0);
    let points = &points[..points.len().min(CAPTURE_POINTS)];
    let mut pose = start;
    let mut moved = Vector4::zeros();
    let mut reach = CAPTURE_PX;
    for _ in 0..CAPTURE_STEPS {
        let step = edges.step(points, pose, radius, reach, HUBER_K, hold_scale)?;
        moved += step.0;
        if Step(moved).diverges(f64::from(MAX_CAPTURE_PX), r0) {
            return None;
        }
        step.apply(&mut pose, r0);
        let motion = step.rim_motion();
        if motion < 0.5 {
            break;
        }
        // Points still far away once the pose settles are on covered edges.
        reach = (2.0 * motion).clamp(2.0, reach);
    }
    Some(pose)
}

/// Correspondence-free similarity refinement.
///
/// For each model point the gradient magnitude is sampled at `p − n`, `p` and
/// `p + n` and a parabola gives the signed distance to the true edge along the
/// normal. That validity gate — contrast, a well-formed peak, an offset inside
/// the bracket, and a direction within 30° — replaces nearest-neighbour search
/// entirely, so the cost is `O(|model|)` with no scene edgel list and no
/// per-iteration allocation. Points on a covered edge fail the gate, so they do
/// not pull.
pub(crate) fn least_squares(
    edges: &mut SceneEdges<'_>,
    points: &[ModelPoint],
    start: Pose,
    radius: f32,
) -> Pose {
    let mut pose = start;
    let r0 = radius.max(1.0);

    // Two outer iterations are enough from a sub-pixel start; each runs three
    // IRLS re-weightings.
    for _ in 0..2 {
        let mut scale_w = 1.0f32;
        for _ in 0..3 {
            let Some(step) = edges.step(points, pose, radius, 1.0, HUBER_K * scale_w, false) else {
                return pose;
            };
            if step.diverges(MAX_STEP_PX, r0) {
                return pose;
            }
            step.apply(&mut pose, r0);
            scale_w *= 0.7;
        }
    }
    pose
}

/// Solve the normal equations for the motions the points can see.
///
/// Rank deficiency here is normal, not exceptional: a circular part has
/// `cross(vᵢ, nᵢ) = 0` at every point because its normals are radial, so its
/// rotation is genuinely unobservable — a circle has no orientation. Its measured
/// normals are not exactly radial, so the matrix is never exactly singular, and an
/// unobserved motion shows as an eigenvalue that is tiny against the total `weight`.
/// Such a motion stays zero and the others are solved as usual.
fn solve_observed(ata: &Matrix4<f64>, atb: &Vector4<f64>, weight: f64) -> Option<Vector4<f64>> {
    let eig = ata.try_symmetric_eigen(f64::EPSILON, 100)?;
    let mut x = Vector4::zeros();
    for (v, &l) in eig.eigenvectors.column_iter().zip(eig.eigenvalues.iter()) {
        if l > MIN_OBSERVED * weight {
            x += v * (v.dot(atb) / l);
        }
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

#[cfg(test)]
mod tests {
    use super::{
        LevelField, Matrix4, Polarity, Pose, SceneEdges, Vector4, capture, quadratic_vertex,
        solve_observed,
    };
    use crate::matching::model::ModelPoint;
    use vm_primitives::{DirectionField, Image, SmoothKind, Vec2f};

    #[test]
    fn quadratic_vertex_recovers_a_known_offset() {
        // f(x, y) = -( (x - 0.3)^2 + (y + 0.2)^2 ) sampled on the 3x3 grid.
        let f = |x: f32, y: f32| -((x - 0.3) * (x - 0.3) + (y + 0.2) * (y + 0.2));
        let mut v = [[0.0f32; 3]; 3];
        for (j, row) in v.iter_mut().enumerate() {
            for (i, cell) in row.iter_mut().enumerate() {
                *cell = f(i as f32 - 1.0, j as f32 - 1.0);
            }
        }
        let (dx, dy) = quadratic_vertex(&v);
        assert!((dx - 0.3).abs() < 1e-4, "dx = {dx}");
        assert!((dy + 0.2).abs() < 1e-4, "dy = {dy}");
    }

    #[test]
    fn quadratic_vertex_refuses_a_saddle() {
        // A saddle is not a maximum; the fallback 1-D parabolas also find no
        // interior vertex here, so the offset stays at the grid position.
        let f = |x: f32, y: f32| x * x - y * y;
        let mut v = [[0.0f32; 3]; 3];
        for (j, row) in v.iter_mut().enumerate() {
            for (i, cell) in row.iter_mut().enumerate() {
                *cell = f(i as f32 - 1.0, j as f32 - 1.0);
            }
        }
        let (dx, dy) = quadratic_vertex(&v);
        assert!(dx.abs() < 1e-6 && dy.abs() < 1e-6, "({dx}, {dy})");
    }

    #[test]
    fn solve_observed_drops_unobservable_degrees_of_freedom() {
        // Only the first two parameters are constrained, as for a shape whose
        // rotation and scale leave the score unchanged.
        let mut ata = Matrix4::<f64>::zeros();
        ata[(0, 0)] = 4.0;
        ata[(1, 1)] = 9.0;
        let atb = Vector4::new(8.0, 27.0, 5.0, -3.0);

        let x = solve_observed(&ata, &atb, ata.trace()).expect("two observed motions");
        assert!((x[0] - 2.0).abs() < 1e-9);
        assert!((x[1] - 3.0).abs() < 1e-9);
        assert_eq!(x[2], 0.0, "rotation must be reported as unmoved, not NaN");
        assert_eq!(x[3], 0.0);
    }

    #[test]
    fn solve_observed_uses_the_full_system_when_it_is_well_posed() {
        let ata = Matrix4::<f64>::from_diagonal(&Vector4::new(1.0, 2.0, 4.0, 8.0));
        let atb = Vector4::new(1.0, 2.0, 4.0, 8.0);
        let x = solve_observed(&ata, &atb, ata.trace()).expect("full rank");
        for v in x.iter() {
            assert!((v - 1.0).abs() < 1e-9);
        }
    }

    /// A disc's points: nothing observes the rotation but the noise of the normals.
    #[test]
    fn solve_observed_keeps_the_scale_of_a_disc() {
        let ata = Matrix4::<f64>::from_diagonal(&Vector4::new(50.0, 50.0, 8e-5, 100.0));
        let atb = Vector4::new(5.0, -10.0, 8e-4, -80.0);
        let x = solve_observed(&ata, &atb, 100.0).expect("three observed motions");
        assert_eq!(x[2], 0.0);
        assert!(
            (x - Vector4::new(0.1, -0.2, 0.0, -0.8)).norm() < 1e-12,
            "{x}"
        );
    }

    /// Four sides of a square whose edges are ramps `2 * half` px wide, seen from `start`.
    fn captured(half: f32, start: (f32, f32), line: Option<f32>) -> Option<Pose> {
        let points: Vec<ModelPoint> = (-15..=15)
            .flat_map(|i| {
                let i = i as f32;
                [(20.0, i, -1.0, 0.0), (-20.0, i, 1.0, 0.0)]
                    .into_iter()
                    .chain([(i, 20.0, 0.0, -1.0), (i, -20.0, 0.0, 1.0)])
            })
            .map(|(x, y, tx, ty)| ModelPoint {
                d: Vec2f::new(x, y),
                t: Vec2f::new(tx, ty),
            })
            .collect();
        let img = Image::from_fn(120, 120, |x, y| {
            let (u, v) = (x as f32 - 60.0, y as f32 - 60.0);
            let d = u.abs().max(v.abs()) - 20.0;
            let t = ((half - d) / (2.0 * half)).clamp(0.0, 1.0);
            let square = 100.0 * t * t * (3.0 - 2.0 * t);
            match line {
                Some(at) if (u - at).abs() < 2.0 => 255.0,
                _ => square,
            }
        });
        let mut field = DirectionField::new();
        field.build(&img, SmoothKind::Binomial3, 1.0);
        let mut edges = SceneEdges {
            field: LevelField::Full(&field),
            min_contrast: 1.0,
            polarity: Polarity::Match,
        };
        let start = Pose {
            x: start.0,
            y: start.1,
            angle: 0.0,
            scale: 1.0,
        };
        capture(&mut edges, &points, start, 25.0, (1.0, 1.0))
    }

    #[test]
    fn capture_climbs_the_flank_back_to_the_edges() {
        for (half, start) in [
            (3.0, (62.0, 59.0)),
            (6.0, (55.5, 63.0)),
            (6.0, (60.0, 60.0)),
        ] {
            let p = captured(half, start, None).expect("edges in reach");
            let off = (p.x - 60.0).hypot(p.y - 60.0);
            assert!(off < 0.1, "from {start:?}, ramp ±{half}: {p:?}");
            assert!(
                p.angle.abs() < 0.005 && (p.scale - 1.0).abs() < 0.005,
                "{p:?}"
            );
        }
    }

    /// The line is stronger than the square's own edge and within the reach.
    #[test]
    fn capture_stops_at_the_nearest_edge() {
        let p = captured(2.0, (61.0, 60.0), Some(29.0)).expect("edges in reach");
        assert!((p.x - 60.0).hypot(p.y - 60.0) < 0.2, "{p:?}");
    }

    #[test]
    fn capture_reports_a_scene_without_edges() {
        assert!(captured(2.0, (20.0, 100.0), None).is_none());
    }
}
