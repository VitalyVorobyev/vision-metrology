//! Polyline simplification (Ramer–Douglas–Peucker) and primitive segmentation into lines and
//! circular arcs (`fit_line` / `fit_circle`), modeled after HALCON's `segment_contours_xld`.

use vm_primitives::{Circle2f, Error, Line2f, Point2f};

use super::breaks::{Limits, Path};
use super::graph::GraphEdge;
use super::joints::primitives;

/// Configuration for [`segment_polyline`] and [`segment_contour_edge`].
///
/// No number may be NaN or negative. An infinite one sets no limit, or one that nothing
/// reaches.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ContourSegmentConfig {
    /// Maximum allowed orthogonal point deviation for a straight line segment (pixels).
    pub max_line_dev: f32,
    /// Maximum allowed radial point deviation for a circular arc segment (pixels).
    pub max_arc_dev: f32,
    /// Fewest points of a piece; an arc needs five in any case. An arc with fewer points than this
    /// goes to the two pieces beside it or takes points from them, within the limits, and is
    /// otherwise [unexplained](ContourSegments::unexplained). An edge detector rounds a
    /// sharp corner over about 5 points. Set 5 to find arcs with a radius of about 3 px, and
    /// accept that some sharp corners are arcs too.
    pub min_segment_points: usize,
    /// Largest circle radius accepted as a circular arc; flatter segments stay lines.
    pub max_arc_radius: f32,
    /// Minimum absolute angular sweep (radians) required to classify a segment as an arc.
    pub min_arc_sweep_rad: f32,
}

impl Default for ContourSegmentConfig {
    fn default() -> Self {
        Self {
            max_line_dev: 1.0,
            max_arc_dev: 1.0,
            min_segment_points: 8,
            max_arc_radius: 1e4,
            min_arc_sweep_rad: 10.0_f32.to_radians(),
        }
    }
}

impl ContourSegmentConfig {
    /// Check that every number means something.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] when one is NaN or negative.
    pub fn validate(&self) -> Result<(), Error> {
        let numbers = [
            self.max_line_dev,
            self.max_arc_dev,
            self.max_arc_radius,
            self.min_arc_sweep_rad,
        ];
        // Written so that a NaN fails.
        if numbers.iter().all(|&v| v >= 0.0) {
            Ok(())
        } else {
            Err(Error::InvalidConfig(
                "contour segmentation limits must not be NaN or negative",
            ))
        }
    }
}

/// Fitted straight-line segment extracted from a contour polyline.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct LineSegmentPrimitive {
    /// Where the piece begins. Neighbours share the point: where the two shapes meet or come
    /// closest, if that is near the data, and else the middle of the break projected onto both.
    /// When that is farther than the limits from one of the shapes, as it can be across a gap,
    /// neither shares it. The ends that no neighbour shares are projected onto `line`.
    pub start: Point2f,
    /// Where the piece ends, as for `start`.
    pub end: Point2f,
    /// Total-least-squares line model fitted to the segment's raw points.
    pub line: Line2f,
    /// Root-mean-square orthogonal distance over the segment points (pixels).
    pub rms: f32,
    /// Maximum orthogonal distance over the segment points (pixels).
    pub max_dev: f32,
    /// Inclusive index range `(first, last)` in the input point slice; `first > last` on a closed
    /// contour indicates wrap-around past the end index back to `0..=last`.
    pub range: (usize, usize),
}

/// Fitted circular-arc segment extracted from a contour polyline.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct ArcPrimitive {
    /// Geometric circle fitted to the arc's raw points.
    pub circle: Circle2f,
    /// Angle of `start` on `circle` in radians (`(-π, π]`).
    pub start_angle: f32,
    /// Signed angular sweep along the contour in radians (`+` CCW, `-` CW).
    pub sweep_angle: f32,
    /// Where the piece begins, as for [`LineSegmentPrimitive::start`].
    pub start: Point2f,
    /// Where the piece ends.
    pub end: Point2f,
    /// Root-mean-square radial distance over the segment points (pixels).
    pub rms: f32,
    /// Maximum radial distance over the segment points (pixels).
    pub max_dev: f32,
    /// Inclusive index range `(first, last)` in the input point slice; `first > last` on a closed
    /// contour indicates wrap-around past the end index back to `0..=last`.
    pub range: (usize, usize),
}

/// Geometric primitive produced by segmenting a contour polyline.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ContourPrimitive {
    /// A straight line segment.
    Line(LineSegmentPrimitive),
    /// A circular arc (or full closed circle).
    Arc(ArcPrimitive),
}

impl ContourPrimitive {
    fn range(&self) -> (usize, usize) {
        match self {
            Self::Line(l) => l.range,
            Self::Arc(a) => a.range,
        }
    }
}

/// Iterative Ramer–Douglas–Peucker polyline simplification returning the sorted indices of kept
/// vertices in `points`.
///
/// `epsilon` is the largest distance, in the unit of the points, from a dropped vertex to the
/// segment between its kept neighbours.
///
/// A vertex that is not finite is kept, and the runs before and after it are simplified each
/// on its own. So the ends of every run are kept too.
///
/// # Errors
/// [`Error::InvalidConfig`] when `epsilon` is not finite and positive.
pub fn simplify_polyline_rdp(points: &[Point2f], epsilon: f32) -> Result<Vec<usize>, Error> {
    if !(epsilon.is_finite() && epsilon > 0.0) {
        return Err(Error::InvalidConfig(
            "simplify_polyline_rdp: epsilon must be finite and positive",
        ));
    }
    let n = points.len();
    if n < 3 {
        return Ok((0..n).collect());
    }

    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;
    let mut stack = Vec::new();
    // The runs of finite vertices.
    let mut start = 0;
    for (i, p) in points.iter().enumerate() {
        if !(p.x.is_finite() && p.y.is_finite()) {
            keep[i.saturating_sub(1)] = true;
            keep[i] = true;
            keep[(i + 1).min(n - 1)] = true;
            if i > start {
                stack.push((start, i - 1));
            }
            start = i + 1;
        }
    }
    if start < n {
        stack.push((start, n - 1));
    }

    while let Some((i0, i1)) = stack.pop() {
        if i1 <= i0 + 1 {
            continue;
        }
        let a = points[i0];
        let b = points[i1];
        let mut max_d = -1.0f32;
        let mut far_idx = i0;
        for (idx, &p) in points.iter().enumerate().take(i1).skip(i0 + 1) {
            let d = point_to_segment_dist(p, a, b);
            if d > max_d {
                max_d = d;
                far_idx = idx;
            }
        }
        if max_d > epsilon && far_idx > i0 && far_idx < i1 {
            keep[far_idx] = true;
            stack.push((i0, far_idx));
            stack.push((far_idx, i1));
        }
    }

    Ok(keep
        .iter()
        .enumerate()
        .filter_map(|(i, &k)| k.then_some(i))
        .collect())
}

/// Why a stretch of a contour has no line and no arc.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum UnexplainedReason {
    /// The points are not finite.
    NotFinite,
    /// Fewer points than [`ContourSegmentConfig::min_segment_points`], and neither neighbour
    /// takes them.
    TooFewPoints,
    /// Neither a line nor an arc stays within the limits.
    NoFit,
}

/// A stretch of a contour that no piece describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct UnexplainedStretch {
    /// Inclusive index range `(first, last)` as in [`LineSegmentPrimitive::range`].
    pub range: (usize, usize),
    /// Why.
    pub reason: UnexplainedReason,
}

/// A contour as lines, arcs and what is left.
#[derive(Debug, Clone, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct ContourSegments {
    /// The pieces in the order of the contour.
    pub primitives: Vec<ContourPrimitive>,
    /// The stretches without a piece, in the order of the contour.
    pub unexplained: Vec<UnexplainedStretch>,
}

/// Segment an edge of a [`ContourGraph`](super::ContourGraph). For a
/// [`ContourChain`](super::ContourChain), which follows a boundary across junctions and gaps, give
/// its points and `closed` to [`segment_polyline`].
///
/// # Errors
/// As [`segment_polyline`].
pub fn segment_contour_edge(
    edge: &GraphEdge,
    cfg: &ContourSegmentConfig,
) -> Result<ContourSegments, Error> {
    segment_polyline(&edge.points, edge.is_loop, cfg)
}

/// Segment a contour into straight lines and circular arcs within the limits in `cfg`.
///
/// The result has the fewest pieces that each stay within the limits, and of equally many the ones
/// with the least squares. So the limits decide how finely a contour is cut: a part that is not
/// quite round or straight stays one piece within them. Where a line and an arc both do, the piece
/// is a line unless its points show a curve.
///
/// - **The limits allow for noise.** A limit `L` holds as `√(L² + (3σ)²)`, with the noise `σ` of a
///   point measured on the contour, and as `√2 L` at most. `max_dev` of a piece can be that large.
/// - **Every point is in exactly one place,** in the range of a piece or in one of the
///   [`unexplained`](ContourSegments::unexplained) stretches, with the reason. A point that is
///   not finite is one of these, and it opens a closed contour. A repeated closing point is the
///   first point again.
/// - **Neighbours share their end,** where the line and the arc or the two lines meet, or in the
///   middle of their closest approach. When that is far from the points, the end is at the
///   points. Across a gap where no such place is within the limits of both, each piece keeps its own
///   end. A smooth join is found but not enforced.
/// - **A closed contour has no first point:** beginning elsewhere on it gives the same pieces.
///   Its place and its unit do not matter either, when the limits change with it. Reversing, turning
///   or mirroring the points gives the same pieces too without noise. In noise it can turn a small
///   rounding, near what the limits hide, from an arc into two lines or back.
/// - **A corner is an arc when its rounding shows,** from about 0.75 px off the sharp corner on. One
///   that is less rounded comes back as two lines that meet.
/// - **What fits one piece is one piece:** a gentle arc and its tangent, or two sides at a few
///   degrees. Lower the limits to tell them apart. At 1 px, a square with sides under 12 px or a
///   hexagon with sides under 20 px can come back as arcs or as one circle.
/// - **A break that the points do not show is not found.** The search looks where two shapes describe
///   the points beside a place better than one does.
///
/// The time grows with the number of points, and with the square of the number of breaks that
/// one line or arc could span. Long noisy contours can take seconds at 30,000 points.
///
/// # Errors
/// [`Error::InvalidConfig`] when `cfg` fails [`ContourSegmentConfig::validate`].
pub fn segment_polyline(
    points: &[Point2f],
    is_closed: bool,
    cfg: &ContourSegmentConfig,
) -> Result<ContourSegments, Error> {
    cfg.validate()?;
    let mut n = points.len();
    if is_closed && n > 2 && (points[n - 1] - points[0]).norm() < 1e-4 {
        n -= 1;
    }
    let pts = &points[..n];
    let limits = Limits {
        line_dev: f64::from(cfg.max_line_dev),
        arc_dev: f64::from(cfg.max_arc_dev),
        min_points: cfg.min_segment_points,
        max_radius: f64::from(cfg.max_arc_radius),
        min_sweep: f64::from(cfg.min_arc_sweep_rad),
    };
    let finite = |p: &Point2f| p.x.is_finite() && p.y.is_finite();
    let mut out = ContourSegments::default();
    let Some(bad) = pts.iter().position(|p| !finite(p)) else {
        // A closed contour begins at a point that its shape chooses, and not the caller.
        let first = if is_closed { leftmost(pts) } else { 0 };
        let work = [&pts[first..], &pts[..first]].concat();
        segment_run(&work, is_closed, limits, |i| (first + i) % n, &mut out);
        out.primitives.sort_by_key(|p| p.range().0);
        out.unexplained.sort_by_key(|u| u.range.0);
        return Ok(out);
    };
    // A bad point opens the contour. A closed one begins after a bad point, so that no run is cut.
    let first = if is_closed { bad } else { 0 };
    let work: Vec<Point2f> = (0..n).map(|i| pts[(first + i) % n]).collect();
    let index = |i: usize| (first + i) % n;
    let mut start = 0;
    for run in work.chunk_by(|a, b| finite(a) == finite(b)) {
        if finite(&run[0]) {
            segment_run(run, false, limits, |i| index(start + i), &mut out);
        } else {
            out.unexplained.push(UnexplainedStretch {
                range: (index(start), index(start + run.len() - 1)),
                reason: UnexplainedReason::NotFinite,
            });
        }
        start += run.len();
    }
    Ok(out)
}

/// The point with the smallest x, and of several the one with the smallest y.
fn leftmost(pts: &[Point2f]) -> usize {
    let key = |i: &usize| pts[*i];
    (0..pts.len())
        .min_by(|i, k| {
            let (a, b) = (key(i), key(k));
            a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y))
        })
        .unwrap_or(0)
}

/// Segment a contour of finite points, whose point `i` is point `index(i)` of the caller's.
fn segment_run(
    pts: &[Point2f],
    closed: bool,
    limits: Limits,
    index: impl Fn(usize) -> usize,
    out: &mut ContourSegments,
) {
    if pts.is_empty() {
        return;
    }
    let (path, mut stretches) = Path::cut(pts, closed, limits);
    if let [whole] = &mut stretches[..]
        && closed
    {
        // What goes all the way round begins at the caller's first point.
        whole.start = (0..pts.len()).find(|&i| index(i) == 0).unwrap_or(0);
        whole.end = whole.start + pts.len();
    }
    let pieces = primitives(&path, &stretches, &index);
    for (s, piece) in stretches.iter().zip(pieces) {
        match piece {
            Some(piece) => out.primitives.push(piece),
            None => out.unexplained.push(UnexplainedStretch {
                range: (index(s.start), index(s.end - 1)),
                reason: if s.end - s.start < limits.min_points.max(2) {
                    UnexplainedReason::TooFewPoints
                } else {
                    UnexplainedReason::NoFit
                },
            }),
        }
    }
}

fn point_to_segment_dist(p: Point2f, a: Point2f, b: Point2f) -> f32 {
    let ab = b - a;
    let l2 = ab.norm_squared();
    if l2 <= 1e-12 {
        return (p - a).norm();
    }
    let t = ((p - a).dot(&ab) / l2).clamp(0.0, 1.0);
    (p - (a + ab * t)).norm()
}

#[cfg(test)]
mod tests {
    use std::f32::consts::{PI, TAU};

    use super::*;

    use vm_primitives::Vec2f;

    fn lcg_noise(seed: &mut u64, amp: f32) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u = ((*seed >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
        u * 2.0 * amp
    }

    /// A run that is one line, arc or circle says where it starts and ends, which points it
    /// holds, and which way it turns.
    #[test]
    fn a_whole_primitive_has_its_ends_its_range_and_its_sweep() {
        let cfg = ContourSegmentConfig::default();
        let near = |a: Point2f, b: Point2f| (a - b).norm() < 0.01;
        let line: Vec<_> = (0..20).map(|i| Point2f::new(3.0 * i as f32, 7.0)).collect();
        let found = segment_polyline(&line, false, &cfg).unwrap().primitives;
        let [ContourPrimitive::Line(l)] = &found[..] else {
            panic!("{found:?}");
        };
        assert!(l.range == (0, 19) && near(l.start, line[0]) && near(l.end, line[19]));

        for (sweep, closed) in [(2.0f32, false), (-2.0, false), (TAU, true), (-TAU, true)] {
            let n = 60;
            let steps = if closed { n } else { n - 1 };
            let on = |i: usize| 0.3 + sweep * i as f32 / steps as f32;
            let at = |a: f32| Point2f::new(50.0 + 25.0 * a.cos(), 40.0 + 25.0 * a.sin());
            let pts: Vec<_> = (0..n).map(|i| at(on(i))).collect();
            let found = segment_polyline(&pts, closed, &cfg).unwrap().primitives;
            let [ContourPrimitive::Arc(a)] = &found[..] else {
                panic!("{sweep}: {found:?}");
            };
            assert_eq!(a.range, (0, n - 1), "{sweep}");
            assert!((a.sweep_angle - sweep).abs() < 1e-3, "{sweep}: {a:?}");
            assert!((a.start_angle - 0.3).abs() < 1e-3, "{sweep}: {a:?}");
            assert!(
                near(a.start, pts[0]) && near(a.end, at(0.3 + sweep)),
                "{a:?}"
            );
        }
    }

    /// The distance is that to the segment: a point past its end is not on it.
    #[test]
    fn rdp_keeps_what_is_farther_from_the_segment_than_epsilon() {
        for (middle, distance) in [((5.0, 2.0), 2.0), ((14.0, 0.0), 4.0), ((-3.0, 4.0), 5.0)] {
            let pts = [(0.0, 0.0), middle, (10.0, 0.0)].map(|(x, y)| Point2f::new(x, y));
            let kept = |epsilon| simplify_polyline_rdp(&pts, epsilon).unwrap().len();
            assert_eq!(
                (kept(0.99 * distance), kept(1.01 * distance)),
                (3, 2),
                "{middle:?}"
            );
        }
    }

    /// What is left out has its place and its reason.
    #[test]
    fn what_no_piece_describes_says_why() {
        let cfg = ContourSegmentConfig {
            min_segment_points: 4,
            max_line_dev: 0.01,
            ..Default::default()
        };
        let row = |y: [f32; 4]| [0, 1, 2, 3].map(|i| Point2f::new(i as f32, y[i]));
        let left = |pts: &[Point2f]| {
            let found = segment_polyline(pts, false, &cfg).unwrap();
            let stretches = found.unexplained.iter().map(|u| (u.range, u.reason));
            (found.primitives.len(), stretches.collect::<Vec<_>>())
        };
        use UnexplainedReason::{NoFit, NotFinite, TooFewPoints};
        let straight = row([0.0; 4]);
        assert_eq!(left(&[]), (0, vec![]));
        assert_eq!(left(&straight), (1, vec![]));
        assert_eq!(left(&straight[..3]), (0, vec![((0, 2), TooFewPoints)]));
        assert_eq!(left(&row([0.0, 0.1, 0.0, 0.0])), (0, vec![((0, 3), NoFit)]));
        assert_eq!(left(&[straight[0]; 4]), (0, vec![((0, 3), NoFit)]));
        let mut gap: Vec<_> = (0..12).map(|i| Point2f::new(i as f32, 0.0)).collect();
        gap[9].y = f32::NAN;
        let parts = vec![((9, 9), NotFinite), ((10, 11), TooFewPoints)];
        assert_eq!(left(&gap), (1, parts));
    }

    #[test]
    fn closed_support_is_independent_of_seam_and_direction() {
        let corners = [
            Point2f::new(0., 0.),
            Point2f::new(12., 0.),
            Point2f::new(12., 12.),
            Point2f::new(0., 12.),
        ];
        let mut pts: Vec<_> = (0..48)
            .map(|i| {
                let a = corners[i / 12];
                let b = corners[(i / 12 + 1) % 4];
                a + (b - a) * ((i % 12) as f32 / 12.)
            })
            .collect();
        for _ in 0..2 {
            pts.reverse();
            for _ in 0..12 {
                pts.rotate_left(1);
                let mut closed = pts.clone();
                closed.push(pts[0]);
                for min in [11, 14] {
                    let cfg = ContourSegmentConfig {
                        min_segment_points: min,
                        // No piece reaches round a corner.
                        max_line_dev: 0.3,
                        max_arc_dev: 0.3,
                        ..Default::default()
                    };
                    let fits = segment_polyline(&closed, true, &cfg).unwrap().primitives;
                    assert_eq!(
                        fits.len(),
                        if min == 11 { 4 } else { 0 },
                        "{fits:?} {pts:?}"
                    );
                    for fit in fits {
                        let ContourPrimitive::Line(line) = fit else {
                            panic!("expected a side")
                        };
                        // A corner belongs to one of its two sides.
                        let (a, b) = line.range;
                        let count = (b + pts.len() - a) % pts.len() + 1;
                        assert!((11..=13).contains(&count), "{count}");
                    }
                }
            }
        }
    }

    /// Points 1 px apart: `lead` px straight on, a corner of `corner` radians, then an arc of
    /// radius `r` over `sweep` radians. Without a corner the arc is tangent to the lead.
    fn lead_and_arc(lead: usize, corner: f32, r: f32, sweep: f32) -> Vec<Point2f> {
        let mut pts: Vec<_> = (0..lead)
            .map(|i| Point2f::new(200.0 + i as f32 - lead as f32, 300.0))
            .collect();
        let n = (r * sweep).round() as usize;
        pts.extend((0..=n).map(|i| {
            let half = 0.5 * sweep * i as f32 / n as f32;
            let (sin, cos) = (corner + half).sin_cos();
            Point2f::new(200.0, 300.0) + Vec2f::new(cos, sin) * (2.0 * r * half.sin())
        }));
        pts
    }

    /// A stretch is an arc or a line for its own points, whatever comes before it.
    #[test]
    fn an_arc_is_an_arc_alone_after_a_line_and_after_a_corner() {
        let cfg = ContourSegmentConfig::default();
        for (r, sweep) in [(92.0f32, 20.0f32), (40.0, 15.0), (60.0, 12.0)] {
            // A gentle arc and its tangent are one shape within a pixel; these are not.
            let leads: &[(usize, f32)] = match r {
                92.0 => &[(0, 0.0), (60, 0.0), (40, 1.0), (40, -1.0)],
                _ => &[(0, 0.0), (40, 1.0), (40, -1.0)],
            };
            for &(lead, corner) in leads {
                let mut pts = lead_and_arc(lead, corner, r, sweep.to_radians());
                for reversed in [false, true] {
                    let prims = segment_polyline(&pts, false, &cfg).unwrap().primitives;
                    assert_eq!(prims.len(), 1 + usize::from(lead > 0), "{prims:?}");
                    let of_arc = if reversed { 0 } else { prims.len() - 1 };
                    let ContourPrimitive::Arc(a) = &prims[of_arc] else {
                        panic!("r {r} after {lead} px, corner {corner}: {prims:?}");
                    };
                    let off = (a.circle.radius - r).abs();
                    assert!(off < 0.02 * r, "r {r} after {lead}: {}", a.circle.radius);
                    pts.reverse();
                }
            }
        }
    }

    /// The share of straight stretches of `n` points, `rms` off the line, that are arcs.
    fn false_arcs(n: usize, rms: f32, seed: &mut u64) -> f32 {
        let cfg = ContourSegmentConfig {
            min_segment_points: 5,
            ..Default::default()
        };
        let trials = 1000;
        let arcs = (0..trials)
            .filter(|_| {
                let mut noise = || lcg_noise(seed, rms * 3.0f32.sqrt());
                let at = |i| Point2f::new(50.0 + i as f32 + noise(), 80.0 + noise());
                let pts: Vec<_> = (0..n).map(at).collect();
                let prims = segment_polyline(&pts, false, &cfg).unwrap().primitives;
                assert_eq!(prims.len(), 1);
                matches!(prims[0], ContourPrimitive::Arc(_))
            })
            .count();
        arcs as f32 / trials as f32
    }

    /// Noise bends a short stretch of a line into an arc, and never a longer one.
    #[test]
    fn noise_bends_only_short_lines_into_arcs() {
        let mut seed = 5;
        for rms in [0.05, 0.1] {
            for n in [12, 14, 20, 40] {
                let share = false_arcs(n, rms, &mut seed);
                assert!(share <= 0.01, "{n} points, {rms} px: {share}");
            }
        }
        // Five points: 0 % at 0.05 px, 8 % at 0.1 px.
        for (rms, n, documented) in [(0.05, 5, 0.0..0.01), (0.1, 5, 0.05..0.12)] {
            let share = false_arcs(n, rms, &mut seed);
            assert!(documented.contains(&share), "{n} points, {rms} px: {share}");
        }
    }

    /// One circle fits a gentle arc and its tangent within the default tolerance.
    #[test]
    fn a_gentle_arc_merges_with_its_tangent_until_the_tolerance_is_lowered() {
        let pts = lead_and_arc(60, 0.0, 367.0, 10.5_f32.to_radians());
        let mut cfg = ContourSegmentConfig::default();
        let prims = segment_polyline(&pts, false, &cfg).unwrap().primitives;
        let [ContourPrimitive::Arc(a)] = &prims[..] else {
            panic!("{prims:?}");
        };
        assert!((a.circle.radius - 666.0).abs() < 5.0, "{}", a.circle.radius);
        (cfg.max_line_dev, cfg.max_arc_dev) = (0.5, 0.5);
        cfg.min_arc_sweep_rad = 5.0_f32.to_radians();
        let prims = segment_polyline(&pts, false, &cfg).unwrap().primitives;
        let [ContourPrimitive::Line(_), ContourPrimitive::Arc(a)] = &prims[..] else {
            panic!("{prims:?}");
        };
        assert!((a.circle.radius - 367.0).abs() < 4.0, "{}", a.circle.radius);
    }

    /// Straight sides and arcs that are tangent to each other, about 1.5 px between points.
    #[test]
    fn tangent_lines_and_arcs_are_separated() {
        let r = 20.0f32;
        let stadium = [(60.0, PI), (60.0, PI)];
        let rounded_rectangle = [
            (60.0, 0.5 * PI),
            (30.0, 0.5 * PI),
            (60.0, 0.5 * PI),
            (30.0, 0.5 * PI),
        ];
        for sides in [&stadium[..], &rounded_rectangle] {
            let (mut pts, mut at, mut turn) = (Vec::new(), Point2f::new(70.0, 80.0), 0.0f32);
            for &(side, sweep) in sides {
                let along = Vec2f::new(turn.cos(), turn.sin());
                pts.extend((0..30).map(|k| at + along * (side * k as f32 / 30.0)));
                at += along * side;
                let centre = at + Vec2f::new(-along.y, along.x) * r;
                let on_arc = |a: f32| centre + Vec2f::new((turn + a).sin(), -(turn + a).cos()) * r;
                let n = (sweep * r / 1.5) as usize;
                pts.extend((0..n).map(|k| on_arc(sweep * k as f32 / n as f32)));
                at = on_arc(sweep);
                turn += sweep;
            }
            let prims = segment_polyline(&pts, true, &ContourSegmentConfig::default())
                .unwrap()
                .primitives;
            let radii: Vec<f32> = prims
                .iter()
                .filter_map(|p| match p {
                    ContourPrimitive::Arc(a) => Some(a.circle.radius),
                    ContourPrimitive::Line(_) => None,
                })
                .collect();
            assert_eq!((prims.len(), radii.len()), (2 * sides.len(), sides.len()));
            assert!(radii.iter().all(|v| (v - r).abs() < 0.5), "{prims:?}");
        }
    }
}
