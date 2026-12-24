//! Polyline simplification (Ramer–Douglas–Peucker) and primitive segmentation into lines and
//! circular arcs (`fit_line` / `fit_circle`), modeled after HALCON's `segment_contours_xld`.

use std::borrow::Cow;
use std::f32::consts::{PI, TAU};

use vm_primitives::{Circle2f, Error, Line2f, Point2f, wrap_angle};

use crate::fit::{FitConfig, fit_circle, fit_line};

use super::graph::GraphEdge;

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
    /// Corner scale in points, rounded to select the stride of the turning-angle estimate.
    /// The stride grows with it up to a sixth of a closed contour's points; an infinite value
    /// gives that widest stride. Primitive fitting itself always uses the raw unsmoothed
    /// points.
    pub smooth_sigma: f32,
    /// Minimum local turning angle (radians) treated as a hard breakpoint corner.
    pub corner_angle_rad: f32,
    /// Minimum support for each emitted primitive. Lines require at least two points and arcs five.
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
            smooth_sigma: 1.0,
            corner_angle_rad: 35.0_f32.to_radians(),
            min_segment_points: 5,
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
            self.smooth_sigma,
            self.corner_angle_rad,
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
    /// First endpoint orthogonally projected onto `line`.
    pub start: Point2f,
    /// Last endpoint orthogonally projected onto `line`.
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
    /// First endpoint projected radially onto `circle`.
    pub start: Point2f,
    /// Last endpoint projected radially onto `circle`.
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

/// Segment an edge polyline from a [`ContourGraph`](super::ContourGraph) into lines and arcs.
///
/// # Errors
/// As [`segment_polyline`].
pub fn segment_contour_edge(
    edge: &GraphEdge,
    cfg: &ContourSegmentConfig,
) -> Result<Vec<ContourPrimitive>, Error> {
    segment_polyline(&edge.points, edge.is_loop, cfg)
}

/// Segment a contour polyline into straight lines and circular arcs within tolerances in `cfg`.
///
/// A stretch that both a line and an arc fit within tolerance is an arc when the line's RMS
/// is more than 1.35 times the arc's. The choice depends on the points of the stretch only,
/// not on what is next to it.
///
/// - **A short stretch of a straight edge can come back as a shallow arc,** because noise
///   alone bends it. Of five-point stretches, 15 % do when the points are 0.08 px off the
///   edge (RMS) and 37 % at 0.16 px; from about 12 points on it is rare. Where only lines
///   make sense, raise [`min_segment_points`](ContourSegmentConfig::min_segment_points) or
///   refit the stretch with [`fit_line`].
/// - **A gentle arc and its tangent line can come back as one arc,** when one circle fits
///   both within `max_arc_dev`. With the default of 1 px, a 60 px line and an arc of radius
///   367 px over 10.5° give one arc of radius 666 px. With 0.5 px for both deviations and 5° for
///   `min_arc_sweep_rad` they come back as a line and an arc of 367 px.
///
/// The points must be in pixels, not only in the unit of `cfg`. The contour is first split at
/// 0.35 of `max_line_dev`, but never finer than 0.15 px or coarser than 0.75 px, so points in
/// another unit, such as millimetres, can come back with other primitives or none.
///
/// Unsupported spans are omitted, and so is a span with a point that is not finite. Inspect
/// the inclusive index ranges to locate gaps.
/// A repeated closing point counts once.
///
/// # Errors
/// [`Error::InvalidConfig`] when `cfg` fails [`ContourSegmentConfig::validate`]. A contour
/// without a line or an arc gives an empty list.
pub fn segment_polyline(
    points: &[Point2f],
    is_closed: bool,
    cfg: &ContourSegmentConfig,
) -> Result<Vec<ContourPrimitive>, Error> {
    cfg.validate()?;
    let mut n = points.len();
    if is_closed && n > 2 && (points[n - 1] - points[0]).norm() < 1e-4 {
        n -= 1;
    }
    if n < cfg.min_segment_points.max(2) {
        return Ok(Vec::new());
    }
    let pts = &points[..n];

    if let Some(whole) = try_whole_contour(pts, is_closed, cfg) {
        return Ok(vec![whole]);
    }

    let anchor = if is_closed {
        pick_closed_anchor(pts, cfg)
    } else {
        0
    };
    let work: Vec<Point2f> = (0..n).map(|k| pts[(anchor + k) % n]).collect();
    let orig_idx = |pos: usize| (anchor + pos) % n;

    let mut rdp_input = work.clone();
    if is_closed {
        rdp_input.push(work[0]);
    }
    let eps = (0.35 * cfg.max_line_dev).clamp(0.15, 0.75);
    let mut rdp = simplify_polyline_rdp(&rdp_input, eps)?;
    if is_closed && rdp.len() >= 2 && *rdp.last().unwrap_or(&0) == n {
        rdp.pop();
    }

    let runs = split_at_hard_corners(&work, &rdp, is_closed, cfg);
    let mut spans: Vec<Span> = Vec::new();
    for (run_spans, _hard_after) in runs {
        let mut merged = merge_smooth_run(&work, run_spans, cfg);
        spans.append(&mut merged);
    }

    if is_closed && spans.len() >= 2 {
        try_wrap_merge(&work, &mut spans, cfg);
    }

    Ok(spans
        .into_iter()
        .filter_map(|s| finalize_span(&work, n, orig_idx, &s, cfg))
        .collect())
}

fn try_whole_contour(
    pts: &[Point2f],
    is_closed: bool,
    cfg: &ContourSegmentConfig,
) -> Option<ContourPrimitive> {
    let n = pts.len();
    let line_fit = (!is_closed)
        .then(|| fit_line(pts, &FitConfig::default()).ok())
        .flatten();
    let arc = eval_arc(pts, is_closed, cfg);
    let line_ok = line_fit
        .as_ref()
        .is_some_and(|lf| lf.max_dev <= cfg.max_line_dev);
    if let Some(lf) = &line_fit
        && line_ok
        && !arc
            .as_ref()
            .is_some_and(|(cf, _, _)| clearly_curved(lf.rms, cf.rms))
    {
        return Some(ContourPrimitive::Line(build_line_prim(pts, lf, (0, n - 1))));
    }
    if let Some((cf, start_angle, sweep_angle)) = arc {
        let arc_better = match &line_fit {
            Some(lf) => line_ok || cf.rms < lf.rms * 0.85,
            None => is_closed && cf.rms <= 0.45 * cfg.max_arc_dev,
        };
        if arc_better {
            return Some(ContourPrimitive::Arc(build_arc_prim(
                &cf,
                start_angle,
                sweep_angle,
                (0, n - 1),
            )));
        }
    }
    None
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

fn pick_closed_anchor(pts: &[Point2f], cfg: &ContourSegmentConfig) -> usize {
    let n = pts.len();
    let stride = if cfg.smooth_sigma > 0.0 {
        ((cfg.smooth_sigma.round() as usize).saturating_add(1)).clamp(2, (n / 6).max(2))
    } else {
        2
    }
    .min((n / 3).max(1));

    let mut best_idx = 0usize;
    let mut best_angle = -1.0f32;
    for i in 0..n {
        let prev = pts[(i + n - stride) % n];
        let curr = pts[i];
        let next = pts[(i + stride) % n];
        let ang = turning_angle(prev, curr, next);
        if ang > best_angle {
            best_angle = ang;
            best_idx = i;
        }
    }
    best_idx
}

fn turning_angle(prev: Point2f, curr: Point2f, next: Point2f) -> f32 {
    let v1 = curr - prev;
    let v2 = next - curr;
    let n1 = v1.norm();
    let n2 = v2.norm();
    if n1 <= 1e-6 || n2 <= 1e-6 {
        return 0.0;
    }
    let cross = v1.x * v2.y - v1.y * v2.x;
    let dot = v1.x * v2.x + v1.y * v2.y;
    cross.abs().atan2(dot)
}

#[derive(Debug, Clone, PartialEq)]
struct Span {
    /// Local indices into `work` (if `end >= n`, wraps modulo `n`).
    start: usize,
    end: usize,
    /// What the fit over exactly these points chose; `None` before one was made.
    is_arc: Option<bool>,
}

fn gather_span_points(work: &[Point2f], start: usize, end: usize) -> Cow<'_, [Point2f]> {
    if end < work.len() {
        return Cow::Borrowed(&work[start..=end]);
    }
    // Only closed contours can cross the seam.
    Cow::Owned([&work[start..], &work[..=end - work.len()]].concat())
}

fn split_at_hard_corners(
    work: &[Point2f],
    rdp: &[usize],
    is_closed: bool,
    cfg: &ContourSegmentConfig,
) -> Vec<(Vec<Span>, bool)> {
    let n = work.len();
    let mut initial_spans = Vec::new();
    for pair in rdp.windows(2) {
        if pair[1] > pair[0] {
            initial_spans.push(Span {
                start: pair[0],
                end: pair[1],
                is_arc: None,
            });
        }
    }
    if is_closed {
        let last_v = *rdp.last().unwrap_or(&0);
        if last_v < n {
            initial_spans.push(Span {
                start: last_v,
                end: n,
                is_arc: None,
            });
        }
    }
    if initial_spans.len() <= 1 {
        return vec![(initial_spans, false)];
    }

    let stride = if cfg.smooth_sigma > 0.0 {
        ((cfg.smooth_sigma.round() as usize).saturating_add(1)).clamp(1, 3)
    } else {
        1
    };

    let mut runs = Vec::new();
    let mut cur = vec![initial_spans[0].clone()];
    for s in initial_spans.into_iter().skip(1) {
        let idx = s.start;
        let is_hard = if idx >= stride && idx + stride < n {
            let turn_local = turning_angle(work[idx - stride], work[idx], work[idx + stride]);
            let prev_start = cur.last().map_or(0, |p| p.start);
            let turn_chord = turning_angle(work[prev_start], work[idx], work[s.end.min(n - 1)]);
            turn_local.min(turn_chord) >= cfg.corner_angle_rad
        } else {
            false
        };
        if is_hard {
            runs.push((cur, true));
            cur = vec![s];
        } else {
            cur.push(s);
        }
    }
    runs.push((cur, false));
    runs
}

#[derive(Clone, Copy)]
enum FitKind {
    Line { rms: f32 },
    Arc { rms: f32 },
}

impl FitKind {
    fn rms(self) -> f32 {
        match self {
            Self::Line { rms } | Self::Arc { rms } => rms,
        }
    }

    fn is_arc(self) -> bool {
        matches!(self, Self::Arc { .. })
    }
}

/// Whether an arc replaces a line that is within tolerance over the same points.
fn clearly_curved(line_rms: f32, arc_rms: f32) -> bool {
    line_rms > arc_rms * 1.35
}

/// The one choice between a line and an arc for a run of points, whatever is around it.
fn evaluate_candidate(pts: &[Point2f], cfg: &ContourSegmentConfig) -> Option<FitKind> {
    if pts.len() < 2 {
        return None;
    }
    let line_fit = fit_line(pts, &FitConfig::default()).ok();
    let arc_fit = eval_arc(pts, false, cfg);

    match (line_fit, arc_fit) {
        (Some(lf), Some((cf, _, _))) => {
            let line_ok = lf.max_dev <= cfg.max_line_dev;
            if line_ok && !clearly_curved(lf.rms, cf.rms) {
                Some(FitKind::Line { rms: lf.rms })
            } else {
                Some(FitKind::Arc { rms: cf.rms })
            }
        }
        (Some(lf), None) if lf.max_dev <= cfg.max_line_dev => Some(FitKind::Line { rms: lf.rms }),
        (None, Some((cf, _, _))) => Some(FitKind::Arc { rms: cf.rms }),
        _ => None,
    }
}

fn eval_arc(
    pts: &[Point2f],
    is_closed: bool,
    cfg: &ContourSegmentConfig,
) -> Option<(crate::fit::Fit<Circle2f>, f32, f32)> {
    if pts.len() < cfg.min_segment_points.max(5) {
        return None;
    }
    let fit = fit_circle(pts, &FitConfig::default()).ok()?;
    let c = fit.model;
    if !c.radius.is_finite() || c.radius > cfg.max_arc_radius || fit.max_dev > cfg.max_arc_dev {
        return None;
    }
    let (start_angle, raw_sweep, total_abs) = angular_sweep(pts, c.center);
    // Reject S-curves or folding trajectories where total angle far exceeds net sweep.
    if total_abs > raw_sweep.abs() + 0.5 || raw_sweep.abs() > TAU + 0.25 {
        return None;
    }
    let sweep = if is_closed && raw_sweep.abs() > PI {
        if raw_sweep >= 0.0 { TAU } else { -TAU }
    } else {
        raw_sweep
    };
    if sweep.abs() < cfg.min_arc_sweep_rad {
        return None;
    }
    Some((fit, start_angle, sweep))
}

fn angular_sweep(pts: &[Point2f], center: Point2f) -> (f32, f32, f32) {
    let a0 = (pts[0].y - center.y).atan2(pts[0].x - center.x);
    let mut prev = a0;
    let mut net = 0.0f32;
    let mut total_abs = 0.0f32;
    for p in pts.iter().skip(1) {
        let a = (p.y - center.y).atan2(p.x - center.x);
        let d = wrap_angle(a - prev);
        net += d;
        total_abs += d.abs();
        prev = a;
    }
    (a0, net, total_abs)
}

fn merge_smooth_run(
    work: &[Point2f],
    mut spans: Vec<Span>,
    cfg: &ContourSegmentConfig,
) -> Vec<Span> {
    if spans.len() < 2 {
        return spans;
    }
    let first = spans[0].start;
    let last = spans.last().unwrap().end;
    if let Some(kind) = evaluate_candidate(&gather_span_points(work, first, last), cfg) {
        return vec![Span {
            start: first,
            end: last,
            is_arc: Some(kind.is_arc()),
        }];
    }
    if spans.len() == 2 {
        return spans;
    }

    // Entry i describes the union of spans i and i+1, including rejected fits.
    // Only the two neighbours of a merge change. Scan in input order so the
    // earliest pair still wins exact RMS ties.
    let fit_pair = |pair: &[Span]| {
        let pts = gather_span_points(work, pair[0].start, pair[1].end);
        evaluate_candidate(&pts, cfg)
    };
    let mut fits: Vec<_> = spans.windows(2).map(fit_pair).collect();
    while let Some((i, kind)) = fits
        .iter()
        .enumerate()
        .filter_map(|(i, fit)| fit.map(|kind| (i, kind)))
        .min_by(|(_, a), (_, b)| a.rms().total_cmp(&b.rms()))
    {
        spans[i].end = spans[i + 1].end;
        spans[i].is_arc = Some(kind.is_arc());
        spans.remove(i + 1);
        fits.remove(i);
        if i > 0 {
            fits[i - 1] = fit_pair(&spans[i - 1..=i]);
        }
        if i < fits.len() {
            fits[i] = fit_pair(&spans[i..=i + 1]);
        }
    }
    spans
}

fn try_wrap_merge(work: &[Point2f], spans: &mut Vec<Span>, cfg: &ContourSegmentConfig) {
    let n = work.len();
    let Some(first) = spans.first().cloned() else {
        return;
    };
    let Some(last) = spans.last().cloned() else {
        return;
    };
    // `last.end` equals `n` in index space modulo `n`.
    let pts = gather_span_points(work, last.start, n + first.end);
    if let Some(kind) = evaluate_candidate(&pts, cfg) {
        spans[0] = Span {
            start: last.start,
            end: n + first.end,
            is_arc: Some(kind.is_arc()),
        };
        spans.pop();
    }
}

fn finalize_span(
    work: &[Point2f],
    n: usize,
    orig_idx: impl Fn(usize) -> usize,
    span: &Span,
    cfg: &ContourSegmentConfig,
) -> Option<ContourPrimitive> {
    // A merged loop includes the anchor twice in span coordinates.
    let closes_loop = span.end - span.start == n;
    let end = span.end - usize::from(closes_loop);
    if end - span.start + 1 < cfg.min_segment_points.max(2) {
        return None;
    }
    let pts = gather_span_points(work, span.start, end);
    let range = (orig_idx(span.start), orig_idx(end));
    let is_arc = span
        .is_arc
        .unwrap_or_else(|| evaluate_candidate(&pts, cfg).is_some_and(FitKind::is_arc));
    if is_arc && let Some((cf, sa, sw)) = eval_arc(&pts, closes_loop, cfg) {
        return Some(ContourPrimitive::Arc(build_arc_prim(&cf, sa, sw, range)));
    }
    let line = fit_line(&pts, &FitConfig::default()).ok()?;
    (line.max_dev <= cfg.max_line_dev)
        .then(|| ContourPrimitive::Line(build_line_prim(&pts, &line, range)))
}

fn project_onto_line(line: &Line2f, p: Point2f) -> Point2f {
    let t = (p.x - line.p.x) * line.dir.x + (p.y - line.p.y) * line.dir.y;
    line.p + line.dir * t
}

fn build_line_prim(
    pts: &[Point2f],
    fit: &crate::fit::Fit<Line2f>,
    range: (usize, usize),
) -> LineSegmentPrimitive {
    let start = project_onto_line(&fit.model, pts[0]);
    let end = project_onto_line(&fit.model, *pts.last().expect("non-empty"));
    LineSegmentPrimitive {
        start,
        end,
        line: fit.model,
        rms: fit.rms,
        max_dev: fit.max_dev,
        range,
    }
}

fn build_arc_prim(
    fit: &crate::fit::Fit<Circle2f>,
    start_angle: f32,
    sweep_angle: f32,
    range: (usize, usize),
) -> ArcPrimitive {
    let start = fit.model.point_at(start_angle);
    let end = if (sweep_angle.abs() - TAU).abs() < 1e-4 {
        start
    } else {
        fit.model.point_at(start_angle + sweep_angle)
    };
    ArcPrimitive {
        circle: fit.model,
        start_angle,
        sweep_angle,
        start,
        end,
        rms: fit.rms,
        max_dev: fit.max_dev,
        range,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contour::{ContourBuildConfig, build_graph_from_detector_output};
    use vm_primitives::Connectivity;
    use vm_primitives::edge::{Edge2DConfig, Edge2DDetector};
    use vm_primitives::{Image, Vec2f};

    fn lcg_noise(seed: &mut u64, amp: f32) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u = ((*seed >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
        u * 2.0 * amp
    }

    #[test]
    fn cached_merges_agree_with_refitting_every_pair() {
        let cfg = ContourSegmentConfig {
            max_line_dev: 0.2,
            max_arc_dev: 0.15,
            ..Default::default()
        };
        let mut seed = 31;
        for noise in [0., 0.08, 0.24] {
            let pts: Vec<_> = (0..60)
                .map(|i| {
                    let x = i as f32;
                    Point2f::new(x, (x / 6.).sin() * 4. + lcg_noise(&mut seed, noise))
                })
                .collect();
            for closed in [false, true] {
                let end = if closed { pts.len() } else { pts.len() - 1 };
                let mut reference: Vec<_> = (0..end)
                    .map(|i| Span {
                        start: i,
                        end: i + 1,
                        is_arc: None,
                    })
                    .collect();
                let cached = merge_smooth_run(&pts, reference.clone(), &cfg);
                while let Some((i, kind)) = reference
                    .windows(2)
                    .enumerate()
                    .filter_map(|(i, pair)| {
                        let raw: Vec<_> = (pair[0].start..=pair[1].end)
                            .map(|j| pts[j % pts.len()])
                            .collect();
                        evaluate_candidate(&raw, &cfg).map(|k| (i, k))
                    })
                    .min_by(|a, b| a.1.rms().total_cmp(&b.1.rms()))
                {
                    reference[i].end = reference.remove(i + 1).end;
                    reference[i].is_arc = Some(kind.is_arc());
                }
                assert_eq!(cached, reference);
            }
        }
    }

    #[test]
    fn short_spans_and_out_of_tolerance_fallbacks_are_omitted() {
        let cfg = ContourSegmentConfig {
            min_segment_points: 4,
            max_line_dev: 0.01,
            ..Default::default()
        };
        let pts = [
            Point2f::new(0., 0.),
            Point2f::new(1., 0.1),
            Point2f::new(2., 0.),
            Point2f::new(3., 0.),
        ];
        assert!(segment_polyline(&pts, false, &cfg).unwrap().is_empty());
        let mut straight = pts;
        straight[1].y = 0.;
        assert_eq!(segment_polyline(&straight, false, &cfg).unwrap().len(), 1);
        assert!(
            segment_polyline(&straight[..3], false, &cfg)
                .unwrap()
                .is_empty()
        );
        assert!(
            segment_polyline(&[pts[0]; 4], false, &cfg)
                .unwrap()
                .is_empty()
        );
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
                for min in [13, 14] {
                    let cfg = ContourSegmentConfig {
                        min_segment_points: min,
                        ..Default::default()
                    };
                    let fits = segment_polyline(&closed, true, &cfg).unwrap();
                    assert_eq!(fits.len(), if min == 13 { 4 } else { 0 });
                    for fit in fits {
                        let ContourPrimitive::Line(line) = fit else {
                            panic!("expected a side")
                        };
                        let (a, b) = line.range;
                        assert_eq!((b + pts.len() - a) % pts.len() + 1, 13);
                    }
                }
            }
        }
    }

    #[test]
    fn noisy_line_fits_single_line() {
        let mut seed = 1u64;
        let pts: Vec<Point2f> = (0..60)
            .map(|i| {
                Point2f::new(
                    10.0 + i as f32,
                    20.0 + 0.3 * i as f32 + lcg_noise(&mut seed, 0.1),
                )
            })
            .collect();
        let prims = segment_polyline(&pts, false, &ContourSegmentConfig::default()).unwrap();
        assert_eq!(prims.len(), 1);
        let ContourPrimitive::Line(l) = &prims[0] else {
            panic!("expected single Line primitive");
        };
        assert!(l.rms < 0.2, "rms={}", l.rms);
    }

    #[test]
    fn closed_circle_and_open_arc_fit_single_arc() {
        let mut seed = 7u64;
        let c = Circle2f {
            center: Point2f::new(80.0, 90.0),
            radius: 40.0,
        };
        let circle_pts: Vec<Point2f> = (0..120)
            .map(|i| {
                let p = c.point_at(i as f32 * TAU / 120.0);
                Point2f::new(
                    p.x + lcg_noise(&mut seed, 0.08),
                    p.y + lcg_noise(&mut seed, 0.08),
                )
            })
            .collect();
        let prims = segment_polyline(&circle_pts, true, &ContourSegmentConfig::default()).unwrap();
        assert_eq!(prims.len(), 1, "got {prims:?}");
        let ContourPrimitive::Arc(a) = &prims[0] else {
            panic!("expected Arc");
        };
        assert!((a.circle.radius - 40.0).abs() < 0.3);
        assert!((a.sweep_angle.abs() - TAU).abs() < 0.05);

        let arc_c = Circle2f {
            center: Point2f::new(50.0, 50.0),
            radius: 35.0,
        };
        let sweep = 120.0_f32.to_radians();
        let open_pts: Vec<Point2f> = (0..45)
            .map(|i| arc_c.point_at(0.2 + i as f32 * sweep / 44.0))
            .collect();
        let prims_open =
            segment_polyline(&open_pts, false, &ContourSegmentConfig::default()).unwrap();
        assert_eq!(prims_open.len(), 1);
        let ContourPrimitive::Arc(oa) = &prims_open[0] else {
            panic!("expected Arc");
        };
        assert!((oa.circle.radius - 35.0).abs() < 0.3);
        assert!((oa.sweep_angle - sweep).abs() < 0.05);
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
                    let prims = segment_polyline(&pts, false, &cfg).unwrap();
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
        let cfg = ContourSegmentConfig::default();
        let trials = 1000;
        let arcs = (0..trials)
            .filter(|_| {
                let mut noise = || lcg_noise(seed, rms * 3.0f32.sqrt());
                let at = |i| Point2f::new(50.0 + i as f32 + noise(), 80.0 + noise());
                let pts: Vec<_> = (0..n).map(at).collect();
                let prims = segment_polyline(&pts, false, &cfg).unwrap();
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
        // The shortest ones: 10, 3 and 0 % at 0.05 px, 29 % of five points at 0.1 px.
        for (rms, n, documented) in [
            (0.05, 5, 0.05..0.15),
            (0.05, 6, 0.0..0.05),
            (0.05, 8, 0.0..0.01),
            (0.1, 5, 0.2..0.4),
        ] {
            let share = false_arcs(n, rms, &mut seed);
            assert!(documented.contains(&share), "{n} points, {rms} px: {share}");
        }
    }

    /// One circle fits a gentle arc and its tangent within the default tolerance.
    #[test]
    fn a_gentle_arc_merges_with_its_tangent_until_the_tolerance_is_lowered() {
        let pts = lead_and_arc(60, 0.0, 367.0, 10.5_f32.to_radians());
        let mut cfg = ContourSegmentConfig::default();
        let prims = segment_polyline(&pts, false, &cfg).unwrap();
        let [ContourPrimitive::Arc(a)] = &prims[..] else {
            panic!("{prims:?}");
        };
        assert!((a.circle.radius - 666.0).abs() < 5.0, "{}", a.circle.radius);
        (cfg.max_line_dev, cfg.max_arc_dev) = (0.5, 0.5);
        cfg.min_arc_sweep_rad = 5.0_f32.to_radians();
        let prims = segment_polyline(&pts, false, &cfg).unwrap();
        let [ContourPrimitive::Line(_), ContourPrimitive::Arc(a)] = &prims[..] else {
            panic!("{prims:?}");
        };
        assert!((a.circle.radius - 367.0).abs() < 4.0, "{}", a.circle.radius);
    }

    #[test]
    fn closed_rotated_square_segments_into_four_lines() {
        let angle = 23.0_f32.to_radians();
        let (s, cs) = angle.sin_cos();
        let side = 50.0f32;
        let corners = [
            Point2f::new(0.0, 0.0),
            Point2f::new(side, 0.0),
            Point2f::new(side, side),
            Point2f::new(0.0, side),
        ]
        .map(|p| Point2f::new(100.0 + p.x * cs - p.y * s, 100.0 + p.x * s + p.y * cs));

        let mut pts = Vec::new();
        for e in 0..4 {
            let a = corners[e];
            let b = corners[(e + 1) % 4];
            for k in 0..35 {
                let t = k as f32 / 35.0;
                pts.push(Point2f::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t));
            }
        }
        let prims = segment_polyline(&pts, true, &ContourSegmentConfig::default()).unwrap();
        assert_eq!(prims.len(), 4, "expected 4 lines, got {}", prims.len());
        for p in &prims {
            let ContourPrimitive::Line(l) = p else {
                panic!("expected Line in square, got {p:?}");
            };
            assert!(l.rms < 0.2);
        }
    }

    #[test]
    fn stadium_and_rounded_rectangle_separate_tangent_lines_and_arcs() {
        // C1-smooth stadium: two 60 px straight sides + two R = 20 semicircles.
        let r = 20.0f32;
        let half_len = 30.0f32;
        let mut stadium = Vec::new();
        for k in 0..40 {
            let t = k as f32 / 40.0;
            stadium.push(Point2f::new(
                100.0 - half_len + 2.0 * half_len * t,
                100.0 - r,
            ));
        }
        for k in 0..40 {
            let ang = -PI * 0.5 + PI * (k as f32 / 40.0);
            stadium.push(Point2f::new(
                100.0 + half_len + r * ang.cos(),
                100.0 + r * ang.sin(),
            ));
        }
        for k in 0..40 {
            let t = k as f32 / 40.0;
            stadium.push(Point2f::new(
                100.0 + half_len - 2.0 * half_len * t,
                100.0 + r,
            ));
        }
        for k in 0..40 {
            let ang = PI * 0.5 + PI * (k as f32 / 40.0);
            stadium.push(Point2f::new(
                100.0 - half_len + r * ang.cos(),
                100.0 + r * ang.sin(),
            ));
        }
        let prims = segment_polyline(&stadium, true, &ContourSegmentConfig::default()).unwrap();
        let n_lines = prims
            .iter()
            .filter(|p| matches!(p, ContourPrimitive::Line(_)))
            .count();
        let n_arcs = prims
            .iter()
            .filter(|p| matches!(p, ContourPrimitive::Arc(_)))
            .count();
        assert_eq!((n_lines, n_arcs), (2, 2), "stadium prims: {prims:?}");
        for p in &prims {
            if let ContourPrimitive::Arc(a) = p {
                assert!(
                    (a.circle.radius - r).abs() < 0.5,
                    "stadium r={}",
                    a.circle.radius
                );
            }
        }

        // C1-smooth rounded rectangle: 4 straight sides + 4 quarter-circle R = 20 fillets.
        let (hx, hy) = (50.0f32, 35.0f32);
        let corners_c = [
            Point2f::new(120.0 + hx - r, 120.0 + hy - r),
            Point2f::new(120.0 - hx + r, 120.0 + hy - r),
            Point2f::new(120.0 - hx + r, 120.0 - hy + r),
            Point2f::new(120.0 + hx - r, 120.0 - hy + r),
        ];
        let mut rrect = Vec::new();
        for c_idx in 0..4 {
            let cc = corners_c[c_idx];
            let a_start = c_idx as f32 * PI * 0.5;
            for k in 0..24 {
                let ang = a_start + (PI * 0.5) * (k as f32 / 24.0);
                rrect.push(Point2f::new(cc.x + r * ang.cos(), cc.y + r * ang.sin()));
            }
            let p_end = Point2f::new(
                cc.x + r * (a_start + PI * 0.5).cos(),
                cc.y + r * (a_start + PI * 0.5).sin(),
            );
            let next_c = corners_c[(c_idx + 1) % 4];
            let p_next = Point2f::new(
                next_c.x + r * (a_start + PI * 0.5).cos(),
                next_c.y + r * (a_start + PI * 0.5).sin(),
            );
            for k in 0..30 {
                let t = k as f32 / 30.0;
                rrect.push(Point2f::new(
                    p_end.x + (p_next.x - p_end.x) * t,
                    p_end.y + (p_next.y - p_end.y) * t,
                ));
            }
        }
        let rprims = segment_polyline(&rrect, true, &ContourSegmentConfig::default()).unwrap();
        let rl = rprims
            .iter()
            .filter(|p| matches!(p, ContourPrimitive::Line(_)))
            .count();
        let ra = rprims
            .iter()
            .filter(|p| matches!(p, ContourPrimitive::Arc(_)))
            .count();
        assert_eq!((rl, ra), (4, 4), "rounded rect prims: {rprims:?}");
        for p in &rprims {
            if let ContourPrimitive::Arc(a) = p {
                assert!(
                    (a.circle.radius - r).abs() < 0.6,
                    "fillet r={}",
                    a.circle.radius
                );
            }
        }
    }

    #[test]
    fn end_to_end_synthetic_image_circle_segments_to_arc() {
        let (w, h) = (128usize, 128usize);
        let mut data = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                if (x as f32 - 64.0).hypot(y as f32 - 64.0) <= 34.0 {
                    data[y * w + x] = 220;
                }
            }
        }
        let img = Image::from_vec(w, h, data).unwrap();
        let mut det = Edge2DDetector::new();
        let graph = build_graph_from_detector_output(
            img.as_view(),
            &mut det,
            &Edge2DConfig::default(),
            &ContourBuildConfig {
                connectivity: Connectivity::C8,
                min_component_size: 20,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!graph.edges.is_empty());
        let prims =
            segment_contour_edge(&graph.edges[0], &ContourSegmentConfig::default()).unwrap();
        assert_eq!(prims.len(), 1);
        let ContourPrimitive::Arc(a) = &prims[0] else {
            panic!("expected circle edge to segment as single Arc");
        };
        assert!((a.circle.radius - 34.0).abs() < 1.0);
    }
}
