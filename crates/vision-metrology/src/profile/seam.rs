//! Gap and flush of two sheets, and the ends of a face.

use nalgebra::{Matrix2, RowVector3, Vector2};
use vm_primitives::{Circle2f, Error, Line2f, Point2f};

use super::Profile;
use super::step::{Step, check_angle, rightward, step};
use crate::fit::{Fit, FitStatus};
use crate::relate::edge::Edge;
use crate::relate::{Measured, MeasuredPoint};

/// The edge of a sheet at a gap.
#[derive(Debug, Clone, PartialEq)]
pub enum SheetEdge {
    /// A rounded edge. The gap begins at the outermost point of the circle along the datum face, as
    /// on a drawing.
    Round(Fit<Circle2f>),
    /// A point, such as the end of a sharp edge from [`Profile::end_of_face`] or a
    /// [`corner`](super::corner).
    Point(MeasuredPoint),
}

/// One side of a [`seam`].
#[derive(Debug, Clone, PartialEq)]
pub struct Sheet {
    /// The flat face beside the edge.
    pub face: Fit<Line2f>,
    /// The edge towards the other sheet.
    pub edge: SheetEdge,
}

/// Why a [`Seam`] has no gap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SeamReject {
    /// The angle between the faces is above the limit of the caller.
    TooOblique,
    /// The edges touch or lie over each other.
    Closed,
}

impl SeamReject {
    /// A short name for logs, the same as in Python.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TooOblique => "too_oblique",
            Self::Closed => "closed",
        }
    }
}

/// Gap and flush of two sheets, from [`seam`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Seam {
    /// Distance of the two edges along the face of the datum sheet, or why there is none.
    pub gap: Result<Measured, SeamReject>,
    /// The step from the face of the datum sheet to that of the other one, positive when the other
    /// one stands higher.
    pub flush: Step,
}

/// Gap and flush between two sheets that lie side by side.
///
/// - The **gap** is measured along the face of `datum`, between the outermost points of the two
///   edges. For a rounded edge that is where the tangent is square to the face. The laser hardly
///   lights that point, so it is taken from the circle.
/// - The **flush** is the [`step`] between the two faces.
///
/// The shortest distance of two rounded edges is
/// [`circle_circle_distance`](crate::relate::circle_circle_distance).
///
/// # Errors
/// [`Error::InvalidConfig`] when `max_angle`, in radians, is not in the range from 0 to below π/2.
/// Faces at a larger angle and edges without a gap are a result: see [`SeamReject`].
pub fn seam(datum: &Sheet, other: &Sheet, max_angle: f64) -> Result<Seam, Error> {
    check_angle(max_angle)?;
    let flush = step(&datum.face, &other.face, max_angle)?;
    let face = rightward(&datum.face);
    let side = {
        let e = Edge::from(&other.face);
        let middle = e.p + e.dir * (0.5 * (e.lo + e.hi));
        let own = 0.5 * (face.lo + face.hi);
        if face.coordinates(middle).0 >= own {
            1.0
        } else {
            -1.0
        }
    };
    let gap = if flush.angle.value.abs() > max_angle {
        Err(SeamReject::TooOblique)
    } else {
        let (a, b) = (
            outermost(&datum.edge, &face, side),
            outermost(&other.edge, &face, -side),
        );
        let gap = side * (b.station - a.station);
        // A turn of the face moves an edge that is higher by more.
        let turn = face.variance(b.height - a.height, 0.0);
        let variance = a.variance.zip(b.variance).zip(turn);
        if gap > 0.0 {
            Ok(Measured::new(
                gap,
                variance.map(|((a, b), t)| a + b + t),
                face.status.and(a.status).and(b.status),
            ))
        } else {
            Err(SeamReject::Closed)
        }
    };
    Ok(Seam { gap, flush })
}

struct Outermost {
    station: f64,
    height: f64,
    /// Variance of the station.
    variance: Option<f64>,
    status: FitStatus,
}

/// The point of `edge` that reaches furthest along `face` in the direction `side`.
fn outermost(edge: &SheetEdge, face: &Edge, side: f64) -> Outermost {
    let u = face.dir;
    match edge {
        SheetEdge::Point(p) => {
            let (station, height) = face.coordinates(Vector2::new(p.x, p.y));
            Outermost {
                station,
                height,
                variance: p.covariance.map(|c| u.dot(&(c * u))),
                status: p.status,
            }
        }
        SheetEdge::Round(circle) => {
            let centre = MeasuredPoint::from(circle);
            let (station, height) = face.coordinates(Vector2::new(centre.x, centre.y));
            let g = RowVector3::new(u.x, u.y, side);
            Outermost {
                station: station + side * f64::from(circle.model.radius),
                height,
                variance: circle.covariance().map(|c| (g * c * g.transpose())[(0, 0)]),
                status: circle.status,
            }
        }
    }
}

/// Which end of a face, by the first coordinate of the profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FaceEnd {
    /// The end with the smaller first coordinate.
    Left,
    /// The end with the larger first coordinate.
    Right,
}

/// Samples that have to be missing, [`DARK`] or off the face before it ends there, without one of
/// half its brightness between them.
const CONFIRM: usize = 2;
/// Brightness over that of the face below which there is no surface. A grain of speckle at half of
/// it is common, and one this dark is not.
const DARK: f64 = 0.25;
/// Smallest drop, as a multiple of the scatter of the points of the face.
const NOISE: f64 = 5.0;
/// Samples at the end of the face that say how bright it is.
const LIT: usize = 40;

/// Samples after the last one on the face within which the profile has to come to the floor of a
/// gap. Between two stripes that the blur joins, one or two samples lie at a height that no surface
/// has.
const FALL: isize = 3;
/// The profile has come to a floor when its last step is less than this share of the mean one since
/// the face. Down a slope they are the same.
const LEVEL: f64 = 1.0 / 3.0;

/// Where the profile crosses the middle between the face and a floor right beside it, from sample
/// `from` on the face outwards by `step`. `None` when it leaves the face down a slope, or when no
/// lit sample is there. `at` gives the station, the height and the brightness of a sample.
///
/// A sample less than half as bright as the last two on the face, or as the floor behind it, lies on
/// the edge. Its light comes from both levels, and which height it has is chance, so it does not
/// count. A face that fades has no such step. Nor does one sample missing there matter.
fn halfway(
    at: impl Fn(usize) -> Option<(f64, f64, f64)>,
    from: usize,
    step: isize,
    drop: f64,
) -> Option<f64> {
    // How many samples further out, the station, the height and the brightness.
    let sample = |k: isize| {
        let (s, height, light) = at(from.checked_add_signed(k * step)?)?;
        Some((k, s, height, light))
    };
    let first = sample(0)?;
    // The brightness of the last two on the face.
    let mut face = (sample(-1).map_or(0.0, |r| r.3), first.3);
    let further: Vec<_> = (1..FALL + 3).filter_map(sample).collect();
    let mut run = vec![(first.1, first.2)];
    let mut left = None;
    for (n, &(k, s, height, light)) in further.iter().enumerate() {
        let is_off = height.abs() > drop;
        let level = if is_off {
            let behind = further[n + 1..].iter().take(2);
            behind.fold(0.0, |m: f64, r| m.max(r.3))
        } else {
            face.0.max(face.1).min(1.0)
        };
        if light < DARK || light < 0.5 * level {
            continue;
        }
        if !is_off {
            face = (face.1, light);
        } else if left.is_none() {
            if k > FALL {
                return None;
            }
            left = Some(run.len());
        }
        run.push((s, height));
    }
    let left = left?;
    // Two samples further on it is level.
    let last = (left + 2).min(run.len() - 1);
    let fall = run[last].1 - run[0].1;
    let slope = (run[last].1 - run[last - 1].1).abs();
    if last > left && slope > LEVEL * fall.abs() / last as f64 {
        return None;
    }
    let middle = run[0].1 + 0.5 * fall;
    run.windows(2).find_map(|w| {
        let ((s0, h0), (s1, h1)) = (w[0], w[1]);
        ((h1 - middle) * fall >= 0.0).then_some(s0 + (s1 - s0) * (middle - h0) / (h1 - h0))
    })
}

impl Profile {
    /// Where a face ends at a sharp edge, on its line.
    ///
    /// - In a profile [from a laser](Self::from_laser) it is where the stripe falls to **half of
    ///   its brightness** on the face. The image of a stripe reaches past the edge by the blur of
    ///   the lens, so its last sample lies 1 to 2 px too far out.
    /// - **Beside a floor**, or a sheet on another level, both stripes are seen up to the edge. It is
    ///   where the profile crosses the middle between the face and that level.
    /// - Down a slope that leaves the line by more than `drop`, in its units and at least 5 times the
    ///   `rms` of the face, it is where the profile crosses `drop`.
    /// - When the brightness is not known, it is half a sample past the last one before a hole.
    ///
    /// The search goes outwards from `face`. It passes a grain of speckle or a stain that is dimmer
    /// than half, and ends at two samples that are missing, off the line or below a quarter of the
    /// brightness. So a gap has to be 3 samples wide or more, and a stain as dark as that ends the
    /// face. A face that fades to below half within two samples ends half a sample short beside a
    /// floor. At a rounded edge the end is not the one that a drawing means: use
    /// [`SheetEdge::Round`]. A stripe that is overexposed there puts the end too far out.
    ///
    /// The standard deviation along the face holds the uneven brightness of the stripe, or without
    /// it the distance of two samples, `1/√12` of it.
    ///
    /// `None` when the profile stops with the last scan line, where the edge of the image and not
    /// that of the sheet may be, and when fewer than 5 points lie on the face.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] when `drop` is not positive and finite.
    pub fn end_of_face(
        &self,
        face: &Fit<Line2f>,
        end: FaceEnd,
        drop: f32,
    ) -> Result<Option<MeasuredPoint>, Error> {
        if !(drop.is_finite() && drop > 0.0) {
            return Err(Error::InvalidConfig(
                "profile: the drop at the end of a face must be positive",
            ));
        }
        // A drop within the noise would end the face at the first two samples that are off
        // together.
        let drop = f64::from(drop).max(NOISE * f64::from(face.rms));
        let edge = rightward(face);
        let side = match end {
            FaceEnd::Left => -1.0,
            FaceEnd::Right => 1.0,
        };
        Ok(self.walk(&edge, side, drop).map(|(s, along)| {
            let station = side * s;
            let p = edge.p + edge.dir * station;
            let (u, n) = (edge.dir, edge.normal());
            MeasuredPoint {
                x: p.x,
                y: p.y,
                status: edge.status,
                covariance: edge
                    .variance(station, 1.0)
                    .map(|v| -> Matrix2<f64> { u * u.transpose() * along + n * n.transpose() * v }),
            }
        }))
    }

    /// The station of the end of `edge` towards `side`, positive outwards, and its variance.
    fn walk(&self, edge: &Edge, side: f64, drop: f64) -> Option<(f64, f64)> {
        let place = |p: Point2f| {
            let (s, h) = edge.coordinates(Vector2::new(f64::from(p.x), f64::from(p.y)));
            (side * s, h)
        };
        // The samples on the face and between its ends, by their station.
        let ends = (edge.lo * side, edge.hi * side);
        let (lo, hi) = (ends.0.min(ends.1), ends.0.max(ends.1));
        let slack = 1e-4 * (hi - lo);
        let mut on: Vec<(usize, f64)> = (self.points.iter().enumerate())
            .filter_map(|(i, p)| Some((i, place((*p)?))))
            .filter(|(_, (s, h))| h.abs() <= drop && (lo - slack..=hi + slack).contains(s))
            .map(|(i, (s, _))| (i, s))
            .collect();
        if on.len() < 5 {
            return None;
        }
        on.sort_by(|a, b| b.1.total_cmp(&a.1));
        let (outer, inner) = (on[0], on[on.len() - 1]);
        let pitch = (outer.1 - inner.1) / outer.0.abs_diff(inner.0).max(1) as f64;
        let step = if outer.0 > inner.0 { 1 } else { -1 };
        let lit = self.scores.as_ref().map(|scores| {
            let mut lit: Vec<f64> = (on.iter().take(LIT))
                .map(|&(i, _)| f64::from(scores[i]))
                .collect();
            lit.sort_by(f64::total_cmp);
            let median = lit[lit.len() / 2];
            // Two thirds of the values, which is two standard deviations.
            let spread = 0.5 * (lit[lit.len() * 5 / 6] - lit[lit.len() / 6]);
            (scores, median, spread / median)
        });
        // Brightness over that of the face. A missing sample is dark.
        let light = |i: usize| match &lit {
            Some((scores, median, _)) => f64::from(scores[i]) / median,
            None => f64::from(u8::from(self.points[i].is_some())),
        };
        let mut at = outer;
        let mut beyond = None;
        let mut index = outer.0;
        let mut off = 0;
        while off < CONFIRM {
            index = index.checked_add_signed(step)?;
            let next = self.points.get(index)?.map(place);
            let on_face = next.filter(|(_, h)| h.abs() <= drop);
            match on_face {
                Some((s, _)) if light(index) >= 0.5 => {
                    (at, beyond, off) = ((index, s), None, 0);
                }
                _ => {
                    beyond = beyond.or(Some((index, next)));
                    off += usize::from(on_face.is_none() || light(index) < DARK);
                }
            }
        }
        let (outside, next) = beyond?;
        let sample = |i: usize| {
            let (s, h) = place((*self.points.get(i)?)?);
            Some((s, h, light(i)))
        };
        if let Some(end) = halfway(sample, at.0, step, drop) {
            return Some((end, pitch * pitch / 12.0));
        }
        let inside = self.points[at.0].map_or(0.0, |p| place(p).1);
        let mut along = pitch * pitch / 12.0;
        let past = match next {
            Some((_, h)) if h.abs() > drop => {
                pitch * ((drop.copysign(h) - inside) / (h - inside)).clamp(0.0, 1.0)
            }
            _ if lit.is_some() => {
                let (a, b) = (light(at.0), light(outside));
                // Grain moves the crossing by its share of the brightness over the slope there.
                let grain = lit.map_or(0.0, |(_, _, grain)| grain);
                along = (0.5 * grain * pitch / (a - b)).powi(2) + (0.1 * pitch).powi(2);
                pitch * ((a - 0.5) / (a - b)).clamp(0.0, 1.0)
            }
            _ => 0.5 * pitch,
        };
        Some((at.1 + past, along))
    }
}

#[cfg(test)]
mod tests {
    /// A dim sample beside a brighter one lies on the edge and has no say in where the face ends, no
    /// more than a missing one. A face that fades to a quarter of its brightness keeps its last samples.
    #[test]
    fn a_dim_sample_counts_only_where_the_face_fades() {
        for (light, floor, want) in [
            ([1.0, 1.0, 1.0, 1.0, 1.0], 3, 2.5),
            ([1.0, 1.0, 1.0, 0.4, 1.0], 3, 3.0),
            // Below 0: no sample.
            ([1.0, 1.0, 1.0, -1.0, 1.0], 3, 3.0),
            ([1.0, 1.0, 0.4, 1.0, 1.0], 3, 2.0),
            ([0.9, 0.6, 0.35, 1.0, 1.0], 3, 2.0),
            ([0.6, 0.5, 0.35, 1.0, 1.0], 3, 2.5),
            ([0.6, 0.5, 0.35, 0.3, 0.3], 3, 2.5),
        ] {
            let height = |i: usize| if i < floor { 0.0 } else { -1.0 };
            let at = |i: usize| {
                let light = light.get(i).filter(|&&light| light > 0.0)?;
                Some((i as f64, height(i), *light))
            };
            let end = super::halfway(at, 1, 1, 0.1).expect("a floor beside the face");
            assert!((end - want).abs() < 1e-9, "{light:?}: {end} for {want}");
        }
    }
}
