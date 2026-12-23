//! A slot fitted to the points of its two sides and two round ends at once.

use nalgebra::Vector2;
use vm_primitives::{Circle2f, Error, Line2f, Point2f, Slot2f};

use super::joint::{Params, Parts, Row, axes, first_error};
use super::{Fit, FitConfig, fit_circle, fit_line};

/// What [`fit_slot`] found: the slot, and each side and end alone.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SlotFit {
    /// The slot through all points. An error when a side or an end could not be fitted, or when
    /// the points do not run around a slot.
    ///
    /// `inliers` counts through the points of both sides and then of both ends.
    pub slot: Result<Fit<Slot2f>, Error>,
    /// Each side fitted alone, or why not.
    pub sides: [Result<Fit<Line2f>, Error>; 2],
    /// Each round end fitted alone, or why not. An end that is not a half circle of the slot's
    /// width shows here.
    pub ends: [Result<Fit<Circle2f>, Error>; 2],
}

/// Fit a slot to points whose side or end is known: two parallel sides, closed by two half
/// circles of one radius that touch them.
///
/// `ends[0]` holds the points of the end in the direction of the slot and `ends[1]` those of the
/// opposite one. `sides[0]` is the side at +90° from that direction, at +y for a slot along +x,
/// and `sides[1]` faces it. All points share the five numbers of [`Slot2f`] in one least-squares
/// problem over their distances from the side or the circle.
///
/// Each side and end is also fitted alone, with the same settings. With one of them missing there
/// is no slot, and the others are still there.
///
/// With [`FitConfig::ransac`], each part finds its own consensus and needs
/// [`RansacConfig::min_inliers`](super::RansacConfig::min_inliers) points.
///
/// # Errors
/// [`Error::InvalidConfig`] for a setting that no fit accepts. Points that give no slot are an
/// error in [`SlotFit::slot`].
pub fn fit_slot(
    sides: [&[Point2f]; 2],
    ends: [&[Point2f]; 2],
    cfg: &FitConfig,
) -> Result<SlotFit, Error> {
    cfg.validate()?;
    let lines = sides.map(|s| fit_line(s, cfg));
    let circles = ends.map(|e| fit_circle(e, cfg));
    let slot = joint(sides, ends, &lines, &circles, cfg);
    Ok(SlotFit {
        slot,
        sides: lines,
        ends: circles,
    })
}

const NOT_AROUND: Error =
    Error::Degenerate("slot fit: the sides and ends do not lie around a slot");

fn joint(
    sides: [&[Point2f]; 2],
    ends: [&[Point2f]; 2],
    lines: &[Result<Fit<Line2f>, Error>; 2],
    circles: &[Result<Fit<Circle2f>, Error>; 2],
    cfg: &FitConfig,
) -> Result<Fit<Slot2f>, Error> {
    first_error(lines, circles)?;
    let ([Ok(a), Ok(b)], [Ok(c), Ok(d)]) = (lines, circles) else {
        return Err(Error::Degenerate("slot fit: a side or an end is missing"));
    };
    let ransac = cfg.ransac.is_some();
    let keep = [&a.inliers, &b.inliers, &c.inliers, &d.inliers];
    let keep = keep.map(|i| ransac.then_some(i.as_slice()));
    let parts = Parts::new([sides[0], sides[1], ends[0], ends[1]], keep);
    let start = start([a, b], ends, &parts)?;
    parts.refine(start, cfg, row, |x| {
        let (half_length, radius) = (x[2] as f32, x[3] as f32);
        if !(half_length > 0.0 && radius > 0.0) {
            return Err(NOT_AROUND);
        }
        Ok(Slot2f {
            center: parts.center(x),
            half_length,
            radius,
            angle: vm_primitives::wrap_angle(x[4] as f32),
        })
    })
}

fn start(sides: [&Fit<Line2f>; 2], ends: [&[Point2f]; 2], parts: &Parts) -> Result<Params, Error> {
    let mean = |pts: &[Point2f]| {
        let sum: Vector2<f64> = pts.iter().map(|&p| parts.local(p)).sum();
        sum / pts.len() as f64
    };
    let run = mean(ends[0]) - mean(ends[1]);
    let p = sides.map(|s| parts.local(s.model.p));
    let mut u = Vector2::zeros();
    for side in sides {
        let dir = Vector2::new(f64::from(side.model.dir.x), f64::from(side.model.dir.y));
        let (lo, hi) = side.extent();
        let precision = (hi - lo).powi(2) * side.n_used as f64;
        u += dir
            * if dir.dot(&run) < 0.0 {
                -precision
            } else {
                precision
            };
    }
    let angle = u.y.atan2(u.x);
    let (u, v) = axes(angle);
    let (left, right) = (v.dot(&p[0]), v.dot(&p[1]));
    let (radius, middle) = (0.5 * (left - right), 0.5 * (left + right));
    if radius.is_nan() || radius <= 0.0 {
        return Err(NOT_AROUND);
    }
    // Each point of an end tells where its half circle begins: well at the tip, and hardly near
    // the sides, where the outline runs along the slot. The weighted median ignores outliers.
    let reach = |sign: f64, pts: &[Point2f]| {
        let mut at: Vec<(f64, f64)> = pts
            .iter()
            .map(|&q| parts.local(q))
            .map(|q| {
                let off = v.dot(&q) - middle;
                let depth = (radius * radius - off * off).max(0.0).sqrt();
                (sign * u.dot(&q) - depth, depth)
            })
            .collect();
        at.sort_by(|a, b| a.0.total_cmp(&b.0));
        let half = 0.5 * at.iter().map(|a| a.1).sum::<f64>();
        let mut sum = 0.0;
        let median = at.iter().find(|a| {
            sum += a.1;
            sum >= half
        });
        median.map_or(0.0, |a| a.0)
    };
    let (front, back) = (reach(1.0, ends[0]), reach(-1.0, ends[1]));
    let center = u * (0.5 * (front - back)) + v * middle;
    Ok(Params::from([
        center.x,
        center.y,
        0.5 * (front + back),
        radius,
        angle,
    ]))
}

fn row(x: &Params, part: usize, p: Vector2<f64>) -> Row {
    let (u, v) = axes(x[4]);
    let d = p - Vector2::new(x[0], x[1]);
    let sign = if part.is_multiple_of(2) { 1.0 } else { -1.0 };
    if part < 2 {
        let n = v * sign;
        let turn = -sign * u.dot(&d);
        return (
            n.dot(&d) - x[3],
            Params::from([-n.x, -n.y, 0.0, -1.0, turn]),
        );
    }
    let q = d - u * (sign * x[2]);
    let length = q.norm();
    // A point at the centre of an end has no direction, and no say in the shape.
    let e = if length > 0.0 { q / length } else { q };
    (
        length - x[3],
        Params::from([
            -e.x,
            -e.y,
            -sign * e.dot(&u),
            -1.0,
            -sign * x[2] * e.dot(&v),
        ]),
    )
}
