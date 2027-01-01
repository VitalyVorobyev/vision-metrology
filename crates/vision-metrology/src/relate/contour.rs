//! The deviation of an outline from a nominal one.

use vm_primitives::{Error, Isometry2f, Point2f, Vec2f};

use super::contour_fit::{MAX_STEPS, align};
use super::{Measured, Tolerance, Verdict};
use crate::curve::Curve;
use crate::fit::FitStatus;

/// Where the measured points are compared with the nominal contour.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ContourAlignment {
    /// Where they lie. A part that is shifted or turned deviates.
    #[default]
    AsPlaced,
    /// After the rotation and shift that make the sum of their squared distances from the nominal
    /// contour smallest. **It hides that the part is shifted or turned:** read
    /// [`ContourDeviation::motion`], which says by how much.
    ///
    /// A direction that the contour hardly determines is left as it is: along a straight line,
    /// or round a circle. At least 4 measured points are needed.
    BestFit,
}

/// How [`contour_deviation`] compares. Lengths are in the unit of the points.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContourDeviationConfig {
    /// The longest stretch of the nominal contour that may lie between two measured stations.
    /// With a longer one the result never passes.
    ///
    /// It has no default, because **a narrow defect can hide, however high it is**: beside a flank a
    /// strip still sees the nominal edge. Take 2.5 station spacings: one station without an edge is
    /// then accepted, and two in a row are not.
    ///
    /// With an [`EdgeTracker`](crate::measure::EdgeTracker), a defect of at least
    /// `max_unseen + 2 · half_width + 4 · √(sigma² + blur²)` pixels does not pass **if** it is that
    /// wide everywhere from the nominal contour to the limit, and at least twice as high as the
    /// limit, and the caliper's `threshold` is at least twice the noise of the image and a fortieth
    /// of the edge's `strength`, and `sigma` is at least 1 px, and this is 2.5 spacings. `half_width` and `sigma` are the
    /// caliper's, `blur` is the σ of the image's own blur. The guide "Compare an outline with a
    /// drawing" explains each condition, how to get the blur, and the settings for narrower defects.
    pub max_unseen: f64,
    /// The standard deviation of one measured point across the contour, with what you allow for
    /// the light, the focus and the calibration. `None`, the default, when it is not known.
    pub point_sigma: Option<f64>,
    /// Whether the points are moved onto the nominal contour first. They are not by default.
    pub alignment: ContourAlignment,
}

impl ContourDeviationConfig {
    /// As placed, without a `point_sigma`.
    pub fn new(max_unseen: f64) -> Self {
        Self {
            max_unseen,
            point_sigma: None,
            alignment: ContourAlignment::AsPlaced,
        }
    }
}

/// One station of a [`ContourDeviation`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ContourStation {
    /// Its arc length on the nominal contour. `None` when the station was given as NaN.
    pub s: Option<f64>,
    /// The signed deviation. `None` when nothing was measured there.
    pub deviation: Option<f64>,
}

/// The motion that [`ContourAlignment::BestFit`] took out.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ContourMotion {
    /// The transform from the measured points to where they fit the nominal contour best. The
    /// part itself is displaced the other way. Its translation is that of the origin, which may
    /// lie far from the part: read `shift`.
    pub transform: Isometry2f,
    /// How far the centre of the measured points was moved.
    pub shift: Vec2f,
    /// The longest way that a measured point was moved.
    pub largest: f64,
}

/// A stretch of the contour outside its limits, from [`ContourDeviation::outside`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ContourRange {
    /// Arc length on the nominal contour of its first station. Across the first vertex of a
    /// closed contour it is above `s_end`.
    pub s_start: f64,
    /// Arc length of its last station, the same for a stretch of one station. The stretch itself
    /// reaches up to one spacing further on either side.
    pub s_end: f64,
    /// The signed deviation furthest from zero.
    pub peak: f64,
}

/// The deviation of an outline from a nominal contour, from [`contour_deviation`], in the unit of
/// the points.
///
/// **The sign is that of [`Curve`]:** positive on the side of the normal `n = (−t_y, t_x)`, which is
/// the inside of a closed contour of positive [`Curve::signed_area`].
/// - For an outer contour, `-d * signed_area.signum()` is positive where there is too much material.
/// - For a hole, `d * signed_area.signum()` is.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ContourDeviation {
    /// One entry per station, in the order given.
    pub stations: Vec<ContourStation>,
    /// The smallest signed deviation. Its `sigma`, like that of `largest`, is that of one point:
    /// see [the noise of many points](contour_deviation#noise).
    pub smallest: Measured,
    /// The largest signed deviation.
    pub largest: Measured,
    /// Twice the largest distance from the nominal contour, on either side: the width of the
    /// smallest zone with the nominal contour in its middle that holds all measured points.
    /// A drawing that tolerances the profile of a line limits this one.
    pub zone: Measured,
    /// Root-mean-square deviation.
    pub rms: f64,
    /// The share of the nominal contour that was seen, 0 to 1. A station stands for the contour
    /// half-way to its neighbours, and an unseen one is missing with that stretch. Nothing counts as
    /// seen where stations are further apart than `max_unseen`.
    ///
    /// It says how much of the outline the result rests on. It does not say how the unseen stations
    /// lie: with every second one missing it is 0.5. Whether a defect can hide is the question of
    /// `longest_unseen`, which alone decides on the status.
    pub seen: f64,
    /// The longest stretch of the nominal contour between two measured stations, or between one
    /// and an end of an open contour. Never 0: nothing is seen between two stations.
    pub longest_unseen: f64,
    /// The motion that was taken out, with [`ContourAlignment::BestFit`].
    pub motion: Option<ContourMotion>,
    /// Length of the nominal contour, when it is closed.
    round: Option<f64>,
    max_unseen: f64,
}

/// The signed deviation of measured edge points from a nominal contour.
///
/// - `nominal` is the contour from a drawing or a good part, placed where the part should be.
/// - `stations` are the places on it where an edge was looked for, in any order.
/// - `measured` has the edge point found at each station. `None`, or a NaN coordinate in it or in its
///   station, means that **nothing was seen there**, which is never taken for good.
///
/// All three are in one unit: pixels, or millimetres after each point was mapped onto the
/// measuring plane. An [`EdgeTracker`](crate::measure::EdgeTracker) with the placed contour as its prior
/// gives the stations and the edges.
///
/// **The deviation is the distance to the nominal contour**, not the offset along the scan, which is
/// longer at a corner. The nearest point is looked for no further from the station along the
/// contour than twice the distance from the station to the edge, so that the other wall of a slot is not
/// taken. The zone this describes is that of a profile of a line. **It is not a statement of
/// conformity to ISO 1101.**
///
/// # What it does not show
/// - A defect narrower than the width that [`max_unseen`](ContourDeviationConfig::max_unseen) states.
/// - The corner that the blur of the image rounds, which reads as a deviation.
/// - Where a part that was moved by [`ContourAlignment::BestFit`] really lies.
///
/// # Noise
/// `sigma` holds for one point, and the extremes are taken over all. On a perfect contour the
/// largest `|d|` of independent points is about 2.7 `point_sigma` for 100 stations and 3.4 for 1000. So on
/// average the noise only makes the extremes larger, and a good part close to a limit can fail. With `k` at 4
/// a [`Verdict::Fail`] is rarely the work of noise alone.
///
/// # Errors
/// - [`Error::InvalidConfig`] for a `max_unseen` that is not positive and finite, or a `point_sigma`
///   that is negative or not finite.
/// - [`Error::Degenerate`] when `stations` and `measured` differ in length, or one holds an infinite
///   coordinate. The text names it.
/// - [`Error::Degenerate`] too when no station saw an edge. Most often the polarity of the tracker is the
///   wrong one: a hole and a reversed contour need the other.
/// - [`Error::InsufficientData`] for a best fit with fewer than 4 measured points.
///
/// # Example
/// ```
/// use vision_metrology::curve::Curve;
/// use vision_metrology::relate::{ContourDeviationConfig, Tolerance, Verdict, contour_deviation};
/// use vision_metrology::Point2f;
///
/// // A plate of 40 × 20 mm, clockwise on screen: the normal points into it.
/// let corners = [(0.0, 0.0), (40.0, 0.0), (40.0, 20.0), (0.0, 20.0)];
/// let nominal = Curve::closed(corners.map(|(x, y)| Point2f::new(x, y)).to_vec())?;
/// // Every millimetre an edge, and on the first side a bump of 0.3 mm.
/// let stations = nominal.resample(1.0)?.into_points();
/// let bump = |p: &Point2f| p.y == 0.0 && (10.0..=13.0).contains(&p.x);
/// let mut edges: Vec<Option<Point2f>> = stations
///     .iter()
///     .map(|p| Some(Point2f::new(p.x, if bump(p) { -0.3 } else { p.y })))
///     .collect();
///
/// let mut cfg = ContourDeviationConfig::new(3.0);
/// cfg.point_sigma = Some(0.01);
/// let found = contour_deviation(&nominal, &stations, &edges, &cfg)?;
/// let limits = Tolerance { lower: Some(-0.1), upper: Some(0.1) };
/// let bad = found.outside(&limits)?;
/// assert_eq!((bad.len(), bad[0].s_start, bad[0].s_end), (1, 10.0, 13.0));
/// assert!((bad[0].peak + 0.3).abs() < 1e-6);
/// assert_eq!(found.check(&limits, 2.0)?, Verdict::Fail);
///
/// // With the bump hidden, the rest is good and the part is still not.
/// edges.iter_mut().zip(&stations).filter(|(_, p)| bump(p)).for_each(|(e, _)| *e = None);
/// let hidden = contour_deviation(&nominal, &stations, &edges, &cfg)?;
/// assert_eq!(hidden.longest_unseen, 5.0);
/// assert_eq!(hidden.check(&limits, 2.0)?, Verdict::Uncertain);
/// # Ok::<(), vision_metrology::Error>(())
/// ```
pub fn contour_deviation(
    nominal: &Curve,
    stations: &[Point2f],
    measured: &[Option<Point2f>],
    cfg: &ContourDeviationConfig,
) -> Result<ContourDeviation, Error> {
    compare(nominal, stations, measured, cfg, MAX_STEPS)
}

/// [`contour_deviation`] with at most `steps` steps of a best fit.
fn compare(
    nominal: &Curve,
    stations: &[Point2f],
    measured: &[Option<Point2f>],
    cfg: &ContourDeviationConfig,
    steps: usize,
) -> Result<ContourDeviation, Error> {
    if !(cfg.max_unseen.is_finite() && cfg.max_unseen > 0.0) {
        return Err(Error::InvalidConfig(
            "contour_deviation: max_unseen must be finite and positive",
        ));
    }
    if (cfg.point_sigma).is_some_and(|s| !(s.is_finite() && s >= 0.0)) {
        return Err(Error::InvalidConfig(
            "contour_deviation: point_sigma must be finite and not negative",
        ));
    }
    if stations.len() != measured.len() {
        return Err(Error::Degenerate(
            "contour_deviation: measured must have one entry per station of stations",
        ));
    }
    let infinite = |p: &Point2f| p.x.is_infinite() || p.y.is_infinite();
    if stations.iter().any(infinite) {
        return Err(Error::Degenerate(
            "contour_deviation: stations has an infinite coordinate",
        ));
    }
    if measured.iter().flatten().any(infinite) {
        return Err(Error::Degenerate(
            "contour_deviation: measured has an infinite coordinate",
        ));
    }

    let known = |p: &Point2f| !(p.x.is_nan() || p.y.is_nan());
    let mut out: Vec<ContourStation> = Vec::with_capacity(stations.len());
    let mut pairs = Vec::with_capacity(stations.len());
    for (i, (station, edge)) in stations.iter().zip(measured).enumerate() {
        let s = if known(station) {
            Some(f64::from(nominal.nearest(*station, 0.0)?.s))
        } else {
            None
        };
        if let (Some(s), Some(p)) = (s, edge.filter(known)) {
            pairs.push(Pair {
                index: i,
                s,
                p: [f64::from(p.x), f64::from(p.y)],
            });
        }
        out.push(ContourStation { s, deviation: None });
    }
    if pairs.is_empty() {
        return Err(Error::Degenerate(
            "contour_deviation: no station saw an edge. Check the polarity, which is the other one \
             for a hole and for a reversed contour, then the threshold and the search range",
        ));
    }
    if cfg.alignment == ContourAlignment::BestFit && pairs.len() < 4 {
        return Err(Error::InsufficientData {
            need: 4,
            got: pairs.len(),
        });
    }

    let (longest_unseen, seen) = coverage(nominal, &out, &pairs, cfg.max_unseen);
    let mut status = if longest_unseen <= cfg.max_unseen {
        FitStatus::Converged
    } else {
        FitStatus::LowCoverage
    };
    let mut motion = None;
    if cfg.alignment == ContourAlignment::BestFit {
        let (moved, fitted) = align(nominal, &mut pairs, steps);
        motion = Some(moved);
        status = status.and(fitted);
    }

    let (mut low, mut high, mut sum) = (f64::INFINITY, f64::NEG_INFINITY, 0.0);
    for pair in &pairs {
        let d = pair.foot(nominal).signed;
        out[pair.index].deviation = Some(d);
        (low, high) = (low.min(d), high.max(d));
        sum += d * d;
    }
    let value = |value: f64, points: f64| Measured {
        value,
        sigma: cfg.point_sigma.map(|s| points * s),
        status,
    };
    Ok(ContourDeviation {
        stations: out,
        smallest: value(low, 1.0),
        largest: value(high, 1.0),
        zone: value(2.0 * high.max(-low), 2.0),
        rms: (sum / pairs.len() as f64).sqrt(),
        seen,
        longest_unseen,
        motion,
        round: nominal.is_closed().then(|| nominal.total()),
        max_unseen: cfg.max_unseen,
    })
}

/// A measured point and the arc length of its station.
pub(super) struct Pair {
    index: usize,
    pub(super) s: f64,
    pub(super) p: [f64; 2],
}

impl Pair {
    /// The nominal point that this one is compared with.
    pub(super) fn foot(&self, nominal: &Curve) -> crate::curve::Foot {
        nominal.foot_near(self.p, self.s)
    }
}

/// The longest stretch of `nominal` without a measured station, and the share of it that the
/// measured ones saw: see [`ContourDeviation::seen`].
fn coverage(
    nominal: &Curve,
    stations: &[ContourStation],
    pairs: &[Pair],
    limit: f64,
) -> (f64, f64) {
    let length = nominal.total();
    let mut measured: Vec<f64> = pairs.iter().map(|p| p.s).collect();
    measured.sort_by(f64::total_cmp);
    let longest = stretches(nominal, &measured).fold(0.0, |m: f64, (_, _, d)| m.max(d));

    let all = stations
        .iter()
        .zip(0..)
        .filter_map(|(st, i)| Some((st.s?, i)));
    let mut all: Vec<(f64, usize)> = all.collect();
    all.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut hit = vec![false; stations.len()];
    for pair in pairs {
        hit[pair.index] = true;
    }
    let at: Vec<f64> = all.iter().map(|a| a.0).collect();
    let short = stretches(nominal, &at).filter(|&(_, _, d)| d <= limit);
    let seen = short.map(|(i, j, d)| {
        let ends = [all[i].1, all[j].1].map(|k| if hit[k] { 0.5 } else { 0.0 });
        d * (ends[0] + ends[1])
    });
    (longest, (seen.sum::<f64>() / length).clamp(0.0, 1.0))
}

/// Every stretch of `nominal` between neighbours of the sorted arc lengths `at`, as the indices of
/// its two ends and its length. At an end of an open contour both are the last station before it.
fn stretches(nominal: &Curve, at: &[f64]) -> impl Iterator<Item = (usize, usize, f64)> {
    let (last, length) = (at.len() - 1, nominal.total());
    let ends = if nominal.is_closed() {
        [(last, 0, at[0] + length - at[last]), (0, 0, 0.0)]
    } else {
        [(0, 0, at[0]), (last, last, length - at[last])]
    };
    let inner = at.windows(2).enumerate();
    (inner.map(|(i, w)| (i, i + 1, w[1] - w[0]))).chain(ends)
}

impl ContourDeviation {
    /// The stretches of the contour outside `limits`, in the order of their arc length.
    ///
    /// The limits are those of the signed deviation, so they may differ on the two sides:
    /// `lower: Some(-0.1), upper: Some(0.3)`. They are compared with the values alone, without `sigma`.
    /// A stretch is a run of neighbouring stations beyond the same limit. A station without an
    /// edge ends it, and so does a gap longer than `max_unseen`.
    ///
    /// **While there is one, [`check`](Self::check) with the same limits does not pass.** None does not mean that it
    /// passes: see [`longest_unseen`](Self::longest_unseen).
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] for limits that [`Tolerance::check`] refuses.
    pub fn outside(&self, limits: &Tolerance) -> Result<Vec<ContourRange>, Error> {
        let (lower, upper) = limits.limits()?;
        // The side that a station is beyond, and how far.
        let beyond = |d: f64| match d {
            d if d > upper => 1,
            d if d < lower => -1,
            _ => 0,
        };
        let mut order: Vec<(f64, Option<f64>)> = (self.stations.iter())
            .filter_map(|st| Some((st.s?, st.deviation)))
            .collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut found: Vec<(i32, ContourRange)> = Vec::new();
        let mut before: Option<(f64, i32)> = None;
        for &(s, deviation) in &order {
            let side = deviation.map_or(0, beyond);
            if let (true, Some(d)) = (side != 0, deviation) {
                let goes_on = before.is_some_and(|(at, b)| b == side && s - at <= self.max_unseen);
                match found.last_mut() {
                    Some((_, range)) if goes_on => {
                        range.s_end = s;
                        if d.abs() > range.peak.abs() {
                            range.peak = d;
                        }
                    }
                    _ => found.push((
                        side,
                        ContourRange {
                            s_start: s,
                            s_end: s,
                            peak: d,
                        },
                    )),
                }
            }
            before = Some((s, side));
        }
        self.join_at_seam(&order, &mut found);
        Ok(found.into_iter().map(|(_, range)| range).collect())
    }

    /// On a closed contour, the last range and the first are one when nothing lies between them.
    fn join_at_seam(&self, order: &[(f64, Option<f64>)], found: &mut Vec<(i32, ContourRange)>) {
        let ([first, .., last], Some(round)) = (found.as_slice(), self.round) else {
            return;
        };
        let (start, end) = (order[0].0, order[order.len() - 1].0);
        let joined = first.0 == last.0 && first.1.s_start == start && last.1.s_end == end;
        if joined && start + round - end <= self.max_unseen {
            let (_, last) = found.pop().expect("there are two");
            let range = &mut found[0].1;
            range.s_start = last.s_start;
            if last.peak.abs() > range.peak.abs() {
                range.peak = last.peak;
            }
        }
    }

    /// Compare every station with `limits`, which may differ on the two sides, by
    /// [`Tolerance::check`]: of [`smallest`](Self::smallest) and [`largest`](Self::largest), the worse verdict.
    ///
    /// - It is never [`Verdict::Pass`] while [`outside`](Self::outside) finds a stretch, or while
    ///   [`longest_unseen`](Self::longest_unseen) is above `max_unseen`, whatever `k` is.
    /// - **After a best fit a `Fail` is not proof** that no other position of the part lies within the
    ///   limits: least squares spreads the error evenly, and a local defect of 3 is within ±1.5 elsewhere.
    ///
    /// # Errors
    /// Those of [`Tolerance::check`], such as `k` above 0 without a `point_sigma`.
    pub fn check(&self, limits: &Tolerance, k: f64) -> Result<Verdict, Error> {
        let sides = [
            limits.check(self.smallest, k)?,
            limits.check(self.largest, k)?,
        ];
        Ok(if sides.contains(&Verdict::Fail) {
            Verdict::Fail
        } else if sides.contains(&Verdict::Uncertain) {
            Verdict::Uncertain
        } else {
            Verdict::Pass
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A best fit that ran out of steps says so, and its part does not pass.
    #[test]
    fn a_fit_without_enough_steps_never_passes() {
        let corners = [(0.0, 0.0), (60.0, 0.0), (60.0, 40.0), (0.0, 40.0)];
        let nominal = Curve::closed(corners.map(|(x, y)| Point2f::new(x, y)).to_vec()).unwrap();
        let stations = nominal.resample(2.0).unwrap().into_points();
        let turned = |p: &Point2f| Some(Isometry2f::new(Vec2f::new(1.0, -2.0), 0.05) * p);
        let edges: Vec<_> = stations.iter().map(turned).collect();
        let cfg = ContourDeviationConfig {
            alignment: ContourAlignment::BestFit,
            ..ContourDeviationConfig::new(5.0)
        };
        let limits = Tolerance {
            lower: Some(-9.0),
            upper: Some(9.0),
        };
        for (steps, status, verdict) in [
            (1, FitStatus::NotConverged, Verdict::Uncertain),
            (MAX_STEPS, FitStatus::Converged, Verdict::Pass),
        ] {
            let got = compare(&nominal, &stations, &edges, &cfg, steps).unwrap();
            assert_eq!(got.zone.status, status, "{steps} steps");
            assert_eq!(got.check(&limits, 0.0), Ok(verdict), "{steps} steps");
        }
    }
}
