//! Where the calipers of a metrology object sit.

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use vm_primitives::{Error, Point2f, Similarity2f, Vec2fExt};

use super::model::{CaliperShape, MetrologyObject, MetrologyShape};
use super::placement::Placement;
use super::{MeasureRadial, MeasureRect};

/// Most parts that a shape is fitted from.
pub(super) const PARTS: usize = 4;

const NO_LENGTH: Error = Error::InvalidConfig(
    "a metrology object must be finite, its lengths, radius and arc not 0, and its \
     caliper_half_width not negative",
);
const NO_ROOM: Error = Error::InvalidConfig(
    "a side or an end of a metrology object leaves no room between its corners: lower \
     caliper_half_width or corner_margin",
);

/// How many calipers each part of `obj` gets, in the order of the placements.
pub(super) fn part_shares(obj: &MetrologyObject) -> [usize; PARTS] {
    let n = obj.n_calipers;
    match obj.shape {
        MetrologyShape::Rectangle { .. } | MetrologyShape::Slot { .. } => {
            std::array::from_fn(|k| n / PARTS + usize::from(k < n % PARTS))
        }
        _ => [n, 0, 0, 0],
    }
}

/// Compute every caliper placement for `obj` at `fixture`, without measuring.
///
/// The one place this geometry is written — [`MetrologyModel::apply`](super::MetrologyModel::apply)
/// and [`diagnostics::layout`](super::diagnostics::layout) both call this
/// rather than each re-deriving it, so an overlay can never show a caliper
/// somewhere the actual measurement did not look.
pub(super) fn caliper_placements(
    obj: &MetrologyObject,
    fixture: &Similarity2f,
) -> Result<Vec<CaliperShape>, Error> {
    let shares = part_shares(obj);
    match obj.shape {
        MetrologyShape::Rectangle { .. } if shares[3] < 2 => {
            return Err(Error::InvalidConfig(
                "a rectangle needs at least 8 calipers, 2 per side",
            ));
        }
        MetrologyShape::Slot { .. } if shares[3] < 3 => {
            return Err(Error::InvalidConfig(
                "a slot needs at least 12 calipers, 3 per side and end",
            ));
        }
        MetrologyShape::Circle { .. } if obj.n_calipers < 3 => {
            return Err(Error::InvalidConfig("a circle needs at least 3 calipers"));
        }
        MetrologyShape::Ellipse { .. } if obj.n_calipers < 5 => {
            return Err(Error::InvalidConfig("an ellipse needs at least 5 calipers"));
        }
        _ if obj.n_calipers < 2 => {
            return Err(Error::InvalidConfig("a line needs at least 2 calipers"));
        }
        _ => {}
    }
    if !(0.0..=1.0).contains(&obj.min_share) {
        return Err(Error::InvalidConfig(
            "a metrology object's min_share must be in [0, 1]",
        ));
    }
    // The fixture may scale, and a caliper's reach must scale with the part
    // or it will fall short of the edge it is looking for.
    let scale = fixture.scaling();
    let mut out = Vec::with_capacity(obj.n_calipers);

    match obj.shape {
        MetrologyShape::Line { a, b } => {
            let (a, b) = (fixture * a, fixture * b);
            let along = (b - a).normalized_or_zero();
            if along.norm() < 0.5 {
                return Err(NO_LENGTH);
            }
            let normal = along.perp();
            for i in 0..obj.n_calipers {
                let f = i as f32 / (obj.n_calipers - 1) as f32;
                let center = a + (b - a) * f;
                out.push(CaliperShape::Rect(MeasureRect {
                    center,
                    angle: normal.y.atan2(normal.x),
                    half_len: obj.caliper_half_len * scale,
                    half_width: obj.caliper_half_width * scale,
                }));
            }
        }
        MetrologyShape::Circle {
            center,
            radius,
            arc,
        } => {
            let center = fixture * center;
            let radius = radius * scale;
            let (start, extent) = arc.unwrap_or((0.0, core::f32::consts::TAU));
            if extent == 0.0 {
                return Err(NO_LENGTH);
            }
            // A rotating fixture rotates the arc with the part.
            let start = start + fixture.isometry.rotation.angle();
            // A full circle wraps, so the last caliper would repeat the
            // first; an arc has two distinct ends worth measuring.
            let closed = (extent.abs() - core::f32::consts::TAU).abs() < 1e-3;
            let denom = if closed {
                obj.n_calipers as f32
            } else {
                (obj.n_calipers - 1) as f32
            };
            for i in 0..obj.n_calipers {
                let phi = start + extent * i as f32 / denom;
                // Radial, not rect: a rect averages along a chord, which on
                // a curved edge samples the wrong side of the transition
                // and biases the radius inward (−0.12 px at width 5,
                // radius 40). `MeasureRadial` averages along the arc, so
                // every averaged sample sits at the same radius.
                out.push(CaliperShape::Radial(MeasureRadial {
                    center,
                    radius,
                    angle: phi,
                    half_len: obj.caliper_half_len * scale,
                    half_width: obj.caliper_half_width * scale,
                }));
            }
        }
        MetrologyShape::Ellipse {
            center,
            semi_axes,
            angle,
        } => {
            if !(semi_axes.x > 0.0 && semi_axes.y > 0.0) {
                return Err(NO_LENGTH);
            }
            let frame = Frame::new(fixture, center, angle);
            let (a, b) = (
                f64::from(semi_axes.x * scale),
                f64::from(semi_axes.y * scale),
            );
            for (normal, foot, radius) in around_ellipse(a, b, obj.n_calipers) {
                let normal = normal + frame.angle;
                let (s, c) = normal.sin_cos();
                let foot = frame.at(foot.0, foot.1);
                out.push(CaliperShape::Radial(MeasureRadial {
                    center: Point2f::new(
                        (foot.0 - radius * c) as f32,
                        (foot.1 - radius * s) as f32,
                    ),
                    radius: radius as f32,
                    angle: normal as f32,
                    half_len: obj.caliper_half_len * scale,
                    half_width: (obj.caliper_half_width * scale).min(radius as f32 / 3.0),
                }));
            }
        }
        MetrologyShape::Rectangle {
            center,
            half_size,
            angle,
        } => {
            let frame = Frame::new(fixture, center, angle);
            let (hx, hy) = (
                f64::from(half_size.x * scale),
                f64::from(half_size.y * scale),
            );
            let clear = clearance(obj, scale)?;
            for (k, n) in shares.into_iter().enumerate() {
                let (out_by, half) = if k % 2 == 0 { (hx, hy) } else { (hy, hx) };
                let turn = k as f64 * FRAC_PI_2;
                straight(obj, scale, &frame, turn, out_by, half - clear, n, &mut out)?;
            }
        }
        MetrologyShape::Slot {
            center,
            half_length,
            radius,
            angle,
        } => {
            let frame = Frame::new(fixture, center, angle);
            let (half, r) = (f64::from(half_length * scale), f64::from(radius * scale));
            if r.is_nan() || r <= 0.0 {
                return Err(NO_LENGTH);
            }
            let clear = clearance(obj, scale)?;
            for (k, turn) in [(0, FRAC_PI_2), (1, -FRAC_PI_2)] {
                straight(
                    obj,
                    scale,
                    &frame,
                    turn,
                    r,
                    half - clear,
                    shares[k],
                    &mut out,
                )?;
            }
            let reach = FRAC_PI_2 - clear / r;
            if reach.is_nan() || reach <= 0.0 {
                return Err(NO_ROOM);
            }
            for (k, sign) in [(2, 1.0), (3, -1.0)] {
                let center = frame.at(sign * half, 0.0);
                let middle = frame.angle + if sign > 0.0 { 0.0 } else { PI };
                for f in spread(shares[k]) {
                    out.push(CaliperShape::Radial(MeasureRadial {
                        center: Point2f::new(center.0 as f32, center.1 as f32),
                        radius: r as f32,
                        angle: (middle + f * reach) as f32,
                        half_len: obj.caliper_half_len * scale,
                        half_width: obj.caliper_half_width * scale,
                    }));
                }
            }
        }
    }
    if out.iter().all(|&shape| Placement::from(shape).is_valid()) {
        Ok(out)
    } else {
        Err(NO_LENGTH)
    }
}

/// Where a shape sits in the image: its centre, and the direction of its first axis.
struct Frame {
    center: (f64, f64),
    angle: f64,
}

impl Frame {
    fn new(fixture: &Similarity2f, center: Point2f, angle: f32) -> Self {
        let center = fixture * center;
        // A rotating fixture rotates the shape with the part.
        let turn = fixture.isometry.rotation.angle();
        Self {
            center: (f64::from(center.x), f64::from(center.y)),
            angle: f64::from(angle) + f64::from(turn),
        }
    }

    /// `x` along the first axis and `y` across it.
    fn at(&self, x: f64, y: f64) -> (f64, f64) {
        let (s, c) = self.angle.sin_cos();
        (self.center.0 + x * c - y * s, self.center.1 + x * s + y * c)
    }
}

/// Distance along the outline from a corner to the middle of the nearest caliper.
fn clearance(obj: &MetrologyObject, scale: f32) -> Result<f64, Error> {
    if obj.corner_margin.is_nan() || obj.corner_margin < 0.0 {
        return Err(Error::InvalidConfig(
            "a metrology object's corner_margin must not be negative or NaN",
        ));
    }
    Ok(f64::from(
        (obj.corner_margin + obj.caliper_half_width) * scale,
    ))
}

/// `n` places from -1 to 1, both ends included.
fn spread(n: usize) -> impl Iterator<Item = f64> {
    (0..n).map(move |i| 2.0 * i as f64 / (n - 1) as f64 - 1.0)
}

/// `n` calipers on the side that faces `turn` in the frame, `out_by` from its centre, over
/// `reach` either way.
#[allow(clippy::too_many_arguments)]
fn straight(
    obj: &MetrologyObject,
    scale: f32,
    frame: &Frame,
    turn: f64,
    out_by: f64,
    reach: f64,
    n: usize,
    out: &mut Vec<CaliperShape>,
) -> Result<(), Error> {
    if out_by.is_nan() || out_by <= 0.0 {
        return Err(NO_LENGTH);
    }
    if reach.is_nan() || reach <= 0.0 {
        return Err(NO_ROOM);
    }
    let (s, c) = turn.sin_cos();
    for f in spread(n) {
        let along = f * reach;
        let center = frame.at(out_by * c - along * s, out_by * s + along * c);
        out.push(CaliperShape::Rect(MeasureRect {
            center: Point2f::new(center.0 as f32, center.1 as f32),
            angle: (frame.angle + turn) as f32,
            half_len: obj.caliper_half_len * scale,
            half_width: obj.caliper_half_width * scale,
        }));
    }
    Ok(())
}

/// `n` places on an ellipse with semi-axes `a` along x and `b` along y, at equal arc length from
/// the end of `a`: the direction of the outward normal, the point, and the radius of curvature.
fn around_ellipse(a: f64, b: f64, n: usize) -> impl Iterator<Item = (f64, (f64, f64), f64)> {
    const STEPS: usize = 720;
    let speed = move |t: f64| (a * t.sin()).hypot(b * t.cos());
    let step = TAU / STEPS as f64;
    let mut length = [0.0; STEPS + 1];
    for i in 0..STEPS {
        // Simpson's rule.
        let t = i as f64 * step;
        let mean = (speed(t) + 4.0 * speed(t + 0.5 * step) + speed(t + step)) / 6.0;
        length[i + 1] = length[i] + mean * step;
    }
    (0..n).map(move |i| {
        let want = length[STEPS] * i as f64 / n as f64;
        let k = length.partition_point(|&l| l <= want).clamp(1, STEPS);
        let part = (want - length[k - 1]) / (length[k] - length[k - 1]);
        let (s, c) = ((k as f64 - 1.0 + part) * step).sin_cos();
        let radius = (a * s).hypot(b * c).powi(3) / (a * b);
        ((a * s).atan2(b * c), (a * c, b * s), radius)
    })
}
