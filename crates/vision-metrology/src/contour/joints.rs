//! From stretches of a contour to fitted lines and arcs that share their ends.

use std::f32::consts::TAU;

use vm_primitives::{Circle2f, Line2f, Point2f, Vec2f, wrap_angle};

use super::breaks::{Kind, Limits, Path, Stretch};
use super::primitive::{ArcPrimitive, ContourPrimitive, LineSegmentPrimitive};
use crate::fit::{Fit, FitConfig, fit_circle, fit_line};

/// A line or a circle, about the first point of its stretch. A fit there has the same digits
/// wherever the contour lies.
#[derive(Debug, Clone, Copy)]
enum Shape {
    Line(Line2f),
    Circle(Circle2f),
}

struct Fitted {
    shape: Shape,
    origin: Point2f,
    rms: f32,
    max_dev: f32,
}

/// The shape in `f64` about another origin.
#[derive(Debug, Clone, Copy)]
enum Placed {
    Line([f64; 2], [f64; 2]),
    Circle([f64; 2], f64),
}

fn sub(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn along(p: [f64; 2], d: [f64; 2], t: f64) -> [f64; 2] {
    [p[0] + t * d[0], p[1] + t * d[1]]
}

fn dot(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn norm(a: [f64; 2]) -> f64 {
    a[0].hypot(a[1])
}

fn middle(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    along(a, sub(b, a), 0.5)
}

fn wide(v: Vec2f) -> [f64; 2] {
    [f64::from(v.x), f64::from(v.y)]
}

impl Placed {
    /// The nearest point of the shape.
    fn foot(&self, p: [f64; 2]) -> [f64; 2] {
        match *self {
            Self::Line(on, dir) => along(on, dir, dot(sub(p, on), dir)),
            Self::Circle(c, r) => {
                let d = sub(p, c);
                along(c, d, r / norm(d).max(1e-12))
            }
        }
    }

    /// Where two shapes meet, or the middle of their closest approach when they do not.
    fn meet(&self, other: &Self) -> [Option<[f64; 2]>; 2] {
        match (*self, *other) {
            (Self::Line(p, u), Self::Line(q, v)) => {
                let cross = u[0] * v[1] - u[1] * v[0];
                let d = sub(q, p);
                let t = (d[0] * v[1] - d[1] * v[0]) / cross;
                [(cross.abs() > 1e-9).then(|| along(p, u, t)), None]
            }
            (Self::Line(..), Self::Circle(c, r)) | (Self::Circle(c, r), Self::Line(..)) => {
                let line = if matches!(self, Self::Line(..)) {
                    self
                } else {
                    other
                };
                let Self::Line(_, u) = *line else {
                    return [None; 2];
                };
                let foot = line.foot(c);
                let away = norm(sub(foot, c));
                if away < r {
                    let half = (r * r - away * away).sqrt();
                    [Some(along(foot, u, half)), Some(along(foot, u, -half))]
                } else {
                    [Some(middle(foot, Self::Circle(c, r).foot(foot))), None]
                }
            }
            (Self::Circle(a, r), Self::Circle(b, s)) => {
                let d = sub(b, a);
                let apart = norm(d);
                if apart < 1e-9 {
                    return [None; 2];
                }
                let u = [d[0] / apart, d[1] / apart];
                if apart < r + s && apart > (r - s).abs() {
                    let t = 0.5 * (apart + (r - s) * (r + s) / apart);
                    let half = (r * r - t * t).max(0.0).sqrt();
                    let on = along(a, u, t);
                    let side = [-u[1], u[0]];
                    return [Some(along(on, side, half)), Some(along(on, side, -half))];
                }
                // Outside each other they come closest between the centres, else on the side of
                // the smaller one.
                let (from_a, from_b) = if apart >= r + s {
                    (r, -s)
                } else if r > s {
                    (r, s)
                } else {
                    (-r, -s)
                };
                [Some(middle(along(a, u, from_a), along(b, u, from_b))), None]
            }
        }
    }
}

impl Fitted {
    fn about(&self, origin: Point2f) -> Placed {
        let shift = super::moments::between(origin, self.origin);
        let moved = |p: Point2f| along(wide(p.coords), shift, 1.0);
        match self.shape {
            Shape::Line(l) => Placed::Line(moved(l.p), wide(l.dir)),
            Shape::Circle(c) => Placed::Circle(moved(c.center), f64::from(c.radius)),
        }
    }
}

/// The line or arc of each stretch of a contour, `None` for [`Kind::Nothing`] and for points that
/// all coincide. `index` gives the place of a point in the caller's contour.
pub(super) fn primitives(
    path: &Path<'_>,
    stretches: &[Stretch],
    index: impl Fn(usize) -> usize,
) -> Vec<Option<ContourPrimitive>> {
    let count = stretches.len();
    let points: Vec<Vec<Point2f>> = stretches
        .iter()
        .map(|s| (s.start..s.end).map(|i| path.at(i)).collect())
        .collect();
    let fits: Vec<Option<Fitted>> = stretches
        .iter()
        .zip(&points)
        .map(|(s, pts)| fitted(s.kind, pts, &path.limits))
        .collect();
    // The end of stretch k and the start of the next.
    let ends: Vec<Option<Point2f>> = (0..count)
        .map(|k| {
            let next = if k + 1 < count {
                k + 1
            } else if path.closed && count > 1 {
                0
            } else {
                return None;
            };
            joint(
                (fits[k].as_ref()?, &points[k]),
                (fits[next].as_ref()?, &points[next]),
                path.reach,
            )
        })
        .collect();
    let whole = path.closed && count == 1;
    let mut out = Vec::with_capacity(count);
    for (k, fit) in fits.iter().enumerate() {
        let Some(fit) = fit else {
            out.push(None);
            continue;
        };
        let pts = &points[k];
        let own = |p: Point2f| {
            let [x, y] = fit.about(p).foot([0.0; 2]);
            p + Vec2f::new(x as f32, y as f32)
        };
        let before = if k > 0 { ends[k - 1] } else { ends[count - 1] };
        let start = before.unwrap_or_else(|| own(pts[0]));
        let end = ends[k].unwrap_or_else(|| own(pts[pts.len() - 1]));
        let range = (index(stretches[k].start), index(stretches[k].end - 1));
        out.push(Some(primitive(fit, pts, (start, end), range, whole)));
    }
    out
}

fn fitted(kind: Kind, pts: &[Point2f], limits: &Limits) -> Option<Fitted> {
    let origin = *pts.first()?;
    let local: Vec<Point2f> = pts.iter().map(|p| Point2f::from(p - origin)).collect();
    let (shape, rms, max_dev) = match kind {
        Kind::Nothing => return None,
        Kind::Line => {
            let Fit {
                model,
                rms,
                max_dev,
                ..
            } = fit_line(&local, &FitConfig::default()).ok()?;
            (Shape::Line(model), rms, max_dev)
        }
        Kind::Arc => {
            let fit = fit_circle(&local, &FitConfig::default());
            match fit {
                Ok(f) if f64::from(f.max_dev) <= limits.arc_dev => {
                    (Shape::Circle(f.model), f.rms, f.max_dev)
                }
                // The least-squares circle can miss a point by a little more than the one that
                // was found within the limit.
                _ => {
                    let circle = limits.circle(&local)?;
                    let off = |p: &Point2f| ((p - circle.center).norm() - circle.radius).abs();
                    let squares: f64 = local.iter().map(|p| f64::from(off(p)).powi(2)).sum();
                    let rms = (squares / local.len() as f64).sqrt() as f32;
                    (
                        Shape::Circle(circle),
                        rms,
                        local.iter().map(off).fold(0.0, f32::max),
                    )
                }
            }
        }
    };
    Some(Fitted {
        shape,
        origin,
        rms,
        max_dev,
    })
}

/// The common end of two neighbours: where their shapes meet when that is near the points,
/// otherwise at the points. `None` when that is off a shape by more than `reach`: they have a gap
/// between them.
fn joint(
    (a, before): (&Fitted, &[Point2f]),
    (b, after): (&Fitted, &[Point2f]),
    reach: f64,
) -> Option<Point2f> {
    let origin = after[0];
    let gap = super::moments::between(origin, before[before.len() - 1]);
    let at = middle(gap, [0.0; 2]);
    let (p, q) = (a.about(origin), b.about(origin));
    // The points nearer to this break than to the next one.
    let near = |m: [f64; 2]| {
        let close = |x: &Point2f| norm(sub(super::moments::between(origin, *x), m)) <= 2.0 * reach;
        before[before.len() / 2..].iter().any(close)
            || after[..after.len().div_ceil(2)].iter().any(close)
            || norm(sub(m, at)) <= 2.0 * reach
    };
    let off = |m: [f64; 2]| norm(sub(m, p.foot(m))).max(norm(sub(m, q.foot(m))));
    let best = p
        .meet(&q)
        .into_iter()
        .flatten()
        .filter(|&m| off(m) <= reach && near(m))
        .min_by(|&m, &k| norm(sub(m, at)).total_cmp(&norm(sub(k, at))))
        .or_else(|| Some(middle(p.foot(at), q.foot(at))).filter(|&m| off(m) <= reach))?;
    Some(origin + Vec2f::new(best[0] as f32, best[1] as f32))
}

fn primitive(
    fit: &Fitted,
    pts: &[Point2f],
    (start, end): (Point2f, Point2f),
    range: (usize, usize),
    whole: bool,
) -> ContourPrimitive {
    let (rms, max_dev) = (fit.rms, fit.max_dev);
    match fit.shape {
        Shape::Line(l) => ContourPrimitive::Line(LineSegmentPrimitive {
            start,
            end,
            line: Line2f {
                p: fit.origin + l.p.coords,
                dir: l.dir,
            },
            rms,
            max_dev,
            range,
        }),
        Shape::Circle(c) => {
            let angle = |p: Point2f| {
                let d = (p - fit.origin) - c.center.coords;
                d.y.atan2(d.x)
            };
            let start_angle = angle(start);
            let mut last = start_angle;
            let mut sweep_angle = 0.0;
            for &p in pts.iter().chain((!whole).then_some(&end)) {
                let next = angle(p);
                sweep_angle += wrap_angle(next - last);
                last = next;
            }
            let end = if whole {
                sweep_angle = TAU.copysign(sweep_angle);
                start
            } else {
                end
            };
            ContourPrimitive::Arc(ArcPrimitive {
                circle: Circle2f {
                    center: fit.origin + c.center.coords,
                    radius: c.radius,
                },
                start_angle,
                sweep_angle,
                start,
                end,
                rms,
                max_dev,
                range,
            })
        }
    }
}
