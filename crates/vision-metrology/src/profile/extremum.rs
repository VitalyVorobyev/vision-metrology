//! The highest and the lowest point of a profile.

use std::ops::Range;

use nalgebra::{Matrix3, Vector2, Vector3};
use vm_primitives::{Error, Line2f, Point2f};

use super::Profile;
use super::correlation::correlation;
use super::piece::check_range;
use super::step::rightward;
use crate::fit::Fit;
use crate::relate::Measured;

/// Which extreme [`Profile::extremum`] looks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Extreme {
    /// The crown of a bead, the top of a rib.
    Highest,
    /// The bottom of a groove or a dent.
    Lowest,
}

/// Why there is no [`Extremum`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExtremumReject {
    /// No window of the range has at least 5 points on both sides of its middle.
    TooFewPoints,
    /// The profile still rises or falls at the end of the range, so the extreme point is not in it.
    AtEnd,
}

impl ExtremumReject {
    /// A short name for logs, the same as in Python.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TooFewPoints => "too_few_points",
            Self::AtEnd => "at_end",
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
    /// The highest or lowest point with `x` in `range`, over the line `datum` or, without one, over
    /// the first axis.
    ///
    /// It is that of the profile smoothed by a parabola over `width`, in the units of the profile:
    /// the highest single sample would be the one with the largest error. Choose `width` below the
    /// size of the crown and so that it holds 10 points or more. The noise is the larger of that
    /// around the parabola and that of the points of `datum`.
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
        let level = datum.filter(|d| d.n_used > 0).and_then(|d| d.point_sigma());
        let level = level.map(|s| s * s);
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
        let smooth = |i: usize| window(&at, i, half);
        let mut best: Option<(usize, Local)> = None;
        let (mut first, mut last) = (None, None);
        let (mut square, mut free, mut n) = (0.0, 0.0, 0);
        let low = index.iter().min().copied().unwrap_or(0);
        let high = index.iter().max().copied().unwrap_or(0);
        let mut row = vec![None; (high - low) as usize + 1];
        for (i, sample) in at.iter().enumerate() {
            let Some(local) = smooth(i) else { continue };
            first = first.or(Some(i));
            last = Some(i);
            let r = sample.1 - local.height;
            row[(sample.2 - low) as usize] = Some(r);
            square += r * r;
            free += 1.0 - local.leverage;
            n += 1;
            if best.as_ref().is_none_or(|(_, b)| local.height > b.height) {
                best = Some((i, local));
            }
        }
        let Some((i, local)) = best else {
            return Ok(Err(ExtremumReject::TooFewPoints));
        };
        if Some(i) == first || Some(i) == last {
            return Ok(Err(ExtremumReject::AtEnd));
        }
        // Every window takes its three parameters out of the residuals.
        let taken = 1.0 - free / n as f64;
        let own = square / free * correlation(&[row], taken);
        let noise = own.max(level.unwrap_or(0.0));
        // The top of the parabola, no further off than the next samples.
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
            height: Measured::new(height, of_datum.map(|v| v + noise * local.leverage)),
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
}

/// The parabola over the points within `half` of point `i`. `None` when these do not reach as far
/// on both sides, or are too few.
fn window(at: &[(f64, f64, u32)], i: usize, half: f64) -> Option<Local> {
    let s = at[i].0;
    if s - half < at[0].0 || s + half > at[at.len() - 1].0 {
        return None;
    }
    let begin = at[..i].partition_point(|p| p.0 < s - half);
    let end = i + at[i..].partition_point(|p| p.0 <= s + half);
    if end - begin < 5 || i == begin || i + 1 == end {
        return None;
    }
    // Sums of the powers of the place, alone and times the height.
    let (mut m, mut v) = ([0.0; 5], [0.0; 3]);
    for p in &at[begin..end] {
        let t = (p.0 - s) / half;
        let t2 = t * t;
        m[0] += 1.0;
        m[1] += t;
        m[2] += t2;
        m[3] += t2 * t;
        m[4] += t2 * t2;
        v[0] += p.1;
        v[1] += t * p.1;
        v[2] += t2 * p.1;
    }
    let inverse = Matrix3::from_fn(|r, c| m[r + c]).try_inverse()?;
    let c = inverse * Vector3::from(v);
    Some(Local {
        height: c.x,
        slope: c.y / half,
        bend: c.z / (half * half),
        leverage: inverse[(0, 0)],
    })
    .filter(|l| l.height.is_finite() && l.leverage > 0.0 && l.leverage < 1.0)
}
