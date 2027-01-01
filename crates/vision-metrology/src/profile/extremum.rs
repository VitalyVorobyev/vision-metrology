//! The highest and the lowest point of a profile.

use std::ops::Range;

use nalgebra::{Matrix3, Vector2, Vector3};
use vm_primitives::{Error, Line2f, Point2f};

use super::Profile;
use super::correlation::{assumed, correlation};
use super::piece::check_range;
use super::step::rightward;
use crate::fit::{Fit, FitStatus};
use crate::relate::Measured;

/// Which extreme [`Profile::extremum`] looks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Extreme {
    /// The crown of a ribbon or of another round top.
    Highest,
    /// The bottom of a round groove or a dent.
    Lowest,
}

/// Why there is no [`Extremum`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExtremumReject {
    /// No window of the range has at least 5 points on each side of its middle.
    TooFewPoints,
    /// The profile does not fall clearly towards an end of the range, so the extreme point may lie
    /// past it. A ramp and a level piece have none.
    AtEnd,
    /// The profile does not fall clearly towards a stretch without points, so the extreme point may
    /// lie in it.
    Hole,
    /// The profile does not fall clearly towards an edge or a ridge, where it is no parabola. Take
    /// a flat top as a [`line`](Profile::line), and a ridge as a [`corner`](super::corner).
    OtherShape,
}

/// Points on each side of the middle of a window.
const SIDE: usize = 5;
/// Longest stretch without a point in a window, as a share of its width.
const HOLE: f64 = 0.25;
/// Largest scatter around the parabola, squared, over that of the usual window.
const MISFIT: f64 = 4.0;
/// Smallest scatter that counts as a misfit, as a share of the width: a round top is no parabola.
const ROUND: f64 = 0.002;
/// Standard deviations by which the profile has to fall on both sides of the extreme point.
const CLEAR: f64 = 4.0;

impl ExtremumReject {
    /// A short name for logs, the same as in Python.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TooFewPoints => "too_few_points",
            Self::AtEnd => "at_end",
            Self::Hole => "hole",
            Self::OtherShape => "other_shape",
        }
    }
}

/// An extreme point of a profile, from [`Profile::extremum`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Extremum {
    /// Its place in the frame of the profile. On a flat top it is badly determined along the
    /// profile.
    pub point: Point2f,
    /// Its height over the datum, or its second coordinate without one.
    pub height: Measured,
}

impl Profile {
    /// The highest or lowest point of a round shape with `x` in `range`, over the line `datum` or,
    /// without one, over the first axis.
    ///
    /// It is that of the profile smoothed by a parabola over `width`, in the units of the profile:
    /// the highest single sample would be the one with the largest error. Choose `width` below the
    /// size of the crown and so that it holds 11 points or more, and a `range` that reaches down on
    /// both sides. The noise is the larger of that around the parabola and that of the points of
    /// `datum`.
    ///
    /// **A place where the parabola cannot be trusted is not measured**: where a window has a
    /// stretch without points longer than a quarter of `width`, or points that scatter around the
    /// parabola twice as much as in the usual window or, if that is less, 2.8 times as much as those
    /// of `datum`. The result is refused when the profile does not fall by 4 standard deviations on
    /// both sides before it comes to such a place or to the end of the range. See
    /// [`ExtremumReject`].
    ///
    /// **An edge or a ridge within a few times the noise can pass.** On rendered scans with a scatter
    /// of 0.01 mm and a `width` of 1 mm, a rib of 0.1 mm with a flat top passed in one of 8 cases and
    /// read 0.02 mm too high, and a ridge with flanks of 17° in 4 of 10, 0.03 mm too low. A larger
    /// `width` lets more of them pass. A hole elsewhere in the range may hide a higher point.
    ///
    /// The time grows with the number of points in `range` times that in `width`.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] for a range that is empty or not finite, and a `width` that is not
    /// positive.
    pub fn extremum(
        &self,
        range: Range<f32>,
        extreme: Extreme,
        datum: Option<&Fit<Line2f>>,
        width: f32,
    ) -> Result<Result<Extremum, ExtremumReject>, Error> {
        check_range(&range)?;
        if !(width.is_finite() && width > 0.0) {
            return Err(Error::InvalidConfig(
                "profile: the width of the smoothing must be positive",
            ));
        }
        // The points of a fitted datum say more about the correlation than the residuals of a
        // window.
        let fitted = datum.filter(|d| d.n_used > 0);
        let level = fitted.and_then(|d| d.point_sigma()).map(|s| s * s);
        let scatter = fitted.map(|d| f64::from(d.rms).powi(2));
        let datum = datum.map(rightward);
        let (index, points) = self.within(&range);
        let sign = match extreme {
            Extreme::Highest => 1.0,
            Extreme::Lowest => -1.0,
        };
        // Station and height, upwards for either extreme.
        let mut at: Vec<(f64, f64, u32)> = (points.iter().zip(&index))
            .map(|(p, &i)| {
                let q = Vector2::new(f64::from(p.x), f64::from(p.y));
                let (s, h) = datum.map_or((q.x, q.y), |d| d.coordinates(q));
                (s, sign * h, i)
            })
            .collect();
        at.sort_by(|a, b| a.0.total_cmp(&b.0));
        let half = 0.5 * f64::from(width);
        let mut seen: Vec<Result<Local, ExtremumReject>> =
            (0..at.len()).map(|i| window(&at, i, half)).collect();
        let mut misfits: Vec<f64> = seen.iter().flatten().map(|l| l.misfit).collect();
        if misfits.is_empty() {
            let hole = seen.iter().any(|s| matches!(s, Err(ExtremumReject::Hole)));
            return Ok(Err(if hole {
                ExtremumReject::Hole
            } else {
                ExtremumReject::TooFewPoints
            }));
        }
        misfits.sort_by(f64::total_cmp);
        let usual = misfits[misfits.len() / 2].min(scatter.map_or(f64::INFINITY, |s| 2.0 * s));
        let limit = MISFIT * usual.max((ROUND * f64::from(width)).powi(2));
        for s in &mut seen {
            if s.as_ref().is_ok_and(|l| l.misfit > limit) {
                *s = Err(ExtremumReject::OtherShape);
            }
        }

        let mut best: Option<(usize, &Local)> = None;
        let (mut square, mut free, mut n) = (0.0, 0.0, 0usize);
        let low = index.iter().min().copied().unwrap_or(0);
        let high = index.iter().max().copied().unwrap_or(0);
        let mut row = vec![None; (high - low) as usize + 1];
        for (i, local) in seen.iter().enumerate() {
            let Ok(local) = local else { continue };
            let r = at[i].1 - local.height;
            row[(at[i].2 - low) as usize] = Some(r);
            square += r * r;
            free += 1.0 - local.leverage;
            n += 1;
            if best.is_none_or(|(_, b)| local.height > b.height) {
                best = Some((i, local));
            }
        }
        let Some((i, local)) = best else {
            return Ok(Err(ExtremumReject::OtherShape));
        };
        // Every window takes its three parameters out of the residuals.
        let taken = 1.0 - free / n as f64;
        let own = correlation(&[row], taken);
        let own = square / free
            * if level.is_some() {
                own
            } else {
                own.max(assumed(n))
            };
        let noise = own.max(level.unwrap_or(0.0));
        // Outwards to the last window that can be trusted, and what is beyond it.
        let falls = |outwards: &mut dyn Iterator<Item = usize>| {
            let mut last = local;
            for j in outwards {
                match &seen[j] {
                    Ok(l) => last = l,
                    Err(why) => return (last, *why),
                }
            }
            (last, ExtremumReject::AtEnd)
        };
        for (last, beyond) in [falls(&mut (0..i).rev()), falls(&mut (i + 1..seen.len()))] {
            let error = (noise * (local.leverage + last.leverage)).sqrt();
            // Exact points have no error, and a level piece does not fall.
            if local.height - last.height <= CLEAR * error {
                return Ok(Err(beyond));
            }
        }
        // The top of the parabola, no further off than the next samples. There is one on each side.
        let reach = (at[i].0 - at[i - 1].0).max(at[i + 1].0 - at[i].0);
        let shift = if local.bend < 0.0 {
            (-0.5 * local.slope / local.bend).clamp(-reach, reach)
        } else {
            0.0
        };
        let height = sign * (local.height + shift * (local.slope + shift * local.bend));
        let s = at[i].0 + shift;
        let place = datum.map_or(Vector2::new(s, height), |d| {
            d.p + d.dir * s + d.normal() * height
        });
        let of_datum = datum.map_or(Some(0.0), |d| d.variance(s, 1.0));
        Ok(Ok(Extremum {
            point: Point2f::new(place.x as f32, place.y as f32),
            height: Measured::new(
                height,
                of_datum.map(|v| v + noise * local.leverage),
                datum.map_or(FitStatus::Converged, |d| d.status),
            ),
        }))
    }
}

/// A parabola through the points around one of them.
struct Local {
    height: f64,
    slope: f64,
    bend: f64,
    /// Variance of the height for a point variance of 1.
    leverage: f64,
    /// Mean squared distance of the points from the parabola, for as many as are free.
    misfit: f64,
}

/// The parabola over the points within `half` of point `i`, or why it cannot be trusted there.
fn window(at: &[(f64, f64, u32)], i: usize, half: f64) -> Result<Local, ExtremumReject> {
    let (s, h) = (at[i].0, at[i].1);
    if s - half < at[0].0 || s + half > at[at.len() - 1].0 {
        return Err(ExtremumReject::AtEnd);
    }
    // A sample right at an end of the window counts, whatever the rounding of its place.
    let reach = half * (1.0 + 1e-4);
    let begin = at[..i].partition_point(|p| p.0 < s - reach);
    let end = i + at[i..].partition_point(|p| p.0 <= s + reach);
    // Sums of the powers of the place, alone and times the height over the middle one.
    let (mut m, mut v, mut square) = ([0.0; 5], [0.0; 3], 0.0);
    let (mut before, mut hole) = (-1.0, 0.0f64);
    for p in &at[begin..end] {
        let (t, d) = ((p.0 - s) / half, p.1 - h);
        hole = hole.max(t - before);
        before = t;
        let t2 = t * t;
        m[0] += 1.0;
        m[1] += t;
        m[2] += t2;
        m[3] += t2 * t;
        m[4] += t2 * t2;
        v[0] += d;
        v[1] += t * d;
        v[2] += t2 * d;
        square += d * d;
    }
    // In halves of the window.
    if hole.max(1.0 - before) > 2.0 * HOLE {
        return Err(ExtremumReject::Hole);
    }
    if i - begin < SIDE || end - 1 - i < SIDE {
        return Err(ExtremumReject::TooFewPoints);
    }
    let v = Vector3::from(v);
    let inverse = Matrix3::from_fn(|r, c| m[r + c]).try_inverse();
    let inverse = inverse.ok_or(ExtremumReject::TooFewPoints)?;
    let c = inverse * v;
    let local = Local {
        height: h + c.x,
        slope: c.y / half,
        bend: c.z / (half * half),
        leverage: inverse[(0, 0)],
        misfit: (square - c.dot(&v)).max(0.0) / (m[0] - 3.0),
    };
    if local.height.is_finite() && local.leverage > 0.0 && local.leverage < 1.0 {
        Ok(local)
    } else {
        Err(ExtremumReject::TooFewPoints)
    }
}
