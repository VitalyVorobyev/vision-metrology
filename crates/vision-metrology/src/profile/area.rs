//! The area between a profile and a line.

use std::ops::Range;

use nalgebra::Vector2;
use vm_primitives::{Error, Line2f, Point2f};

use super::Profile;
use super::piece::check_range;
use super::step::rightward;
use crate::fit::Fit;
use crate::relate::Measured;
use crate::relate::edge::Edge;

/// The area between a profile and a line, from [`Profile::area`], in squared units of the profile.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Area {
    /// Between the line and the profile where that is above it, never negative. Noise around the
    /// line adds to it, and to [`below`](Self::below), about 0.4 of the scatter of a point times
    /// the length; not to [`net`](Self::net).
    pub above: Measured,
    /// Between the line and the profile where that is below it, never negative.
    pub below: Measured,
    /// `above` less `below`.
    pub net: Measured,
    /// Length of the range that the area covers, along the first coordinate.
    pub length: f64,
    /// Length of the range without samples. **Its area is not in the result.**
    pub missing: f64,
}

/// Sums over one side of the line.
#[derive(Default, Clone, Copy)]
struct Part {
    area: f64,
    /// `∫ ds`, `∫ s ds` and `Σ ds²`.
    length: f64,
    moment: f64,
    squares: f64,
}

impl Part {
    /// A strip between the stations `a` and `b` with the mean height `h`.
    fn add(&mut self, a: f64, b: f64, h: f64) {
        let ds = b - a;
        self.area += h * ds;
        self.length += ds;
        self.moment += 0.5 * (a + b) * ds;
        self.squares += ds * ds;
    }

    fn plus(self, o: Self) -> Self {
        Self {
            area: self.area + o.area,
            length: self.length + o.length,
            moment: self.moment + o.moment,
            squares: self.squares + o.squares,
        }
    }

    /// `noise` is the variance of a point.
    fn measured(self, value: f64, datum: &Edge, noise: Option<f64>) -> Measured {
        let of_datum = datum.variance(self.moment, self.length);
        let of_points = noise.map(|v| v * self.squares);
        let variance = of_datum.zip(of_points).map(|(a, b)| a + b);
        Measured::new(value, variance, datum.status)
    }
}

impl Profile {
    /// The area between the profile and `datum` over the part of the profile with `x` in `range`:
    /// the section of a weld, of a ribbon of sealant, or of a groove.
    ///
    /// Neighbouring points are joined by straight lines, and the first and the last of these are
    /// cut at the ends of the range, from there square to `datum`. Let the range begin and end
    /// where the profile lies on it. Two points further apart than `max_gap` along `x`, a length in
    /// the unit of the profile, are not joined: the stretch counts as [`missing`](Area::missing),
    /// and so does what lies past the first or last point.
    ///
    /// The standard deviation holds the error of the line and the noise of the points, for which it
    /// takes that of the points of `datum`. A line that was not fitted ([`Fit::known`]) has none,
    /// and neither has the area then.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] for a range that is empty or not finite, and a `max_gap` that is
    /// not positive.
    pub fn area(
        &self,
        range: Range<f32>,
        datum: &Fit<Line2f>,
        max_gap: f32,
    ) -> Result<Area, Error> {
        check_range(&range)?;
        if max_gap.is_nan() || max_gap <= 0.0 {
            return Err(Error::InvalidConfig(
                "profile area: max_gap must be positive",
            ));
        }
        let line = rightward(datum);
        let (lo, hi) = (f64::from(range.start), f64::from(range.end));
        let mut parts = [Part::default(); 2];
        let mut covered = 0.0;
        let mut present = self.points.iter().flatten().copied();
        let mut last = present.next();
        for next in present {
            let Some(before) = last.replace(next) else {
                continue;
            };
            covered += join(
                before,
                next,
                (lo, hi),
                f64::from(max_gap),
                &line,
                &mut parts,
            );
        }
        // A profile scanned from right to left runs backwards.
        if covered < 0.0 {
            covered = -covered;
            for p in &mut parts {
                (p.area, p.length, p.moment) = (-p.area, -p.length, -p.moment);
            }
        }
        let [above, below] = parts;
        let noise = (datum.n_used > 0)
            .then(|| datum.point_sigma())
            .flatten()
            .map(|s| s * s);
        Ok(Area {
            above: above.measured(above.area, &line, noise),
            below: below.measured(-below.area, &line, noise),
            net: above
                .plus(below)
                .measured(above.area + below.area, &line, noise),
            length: covered,
            missing: (hi - lo - covered).max(0.0),
        })
    }
}

/// Add the area under the piece from `a` to `b`, cut to `lo..hi`, and return its length along `x`.
fn join(
    a: Point2f,
    b: Point2f,
    (lo, hi): (f64, f64),
    max_gap: f64,
    line: &Edge,
    parts: &mut [Part; 2],
) -> f64 {
    let to = |p: Point2f| Vector2::new(f64::from(p.x), f64::from(p.y));
    let (a, b) = (to(a), to(b));
    let dx = b.x - a.x;
    if dx.abs() > max_gap {
        return 0.0;
    }
    // The share of the piece inside the range.
    let (mut from, mut till) = (0.0, 1.0);
    if dx == 0.0 {
        if !(lo..=hi).contains(&a.x) {
            return 0.0;
        }
    } else {
        let (t0, t1) = ((lo - a.x) / dx, (hi - a.x) / dx);
        from = t0.min(t1).max(0.0);
        till = t0.max(t1).min(1.0);
        if from >= till {
            return 0.0;
        }
    }
    let ((sa, ha), (sb, hb)) = (line.coordinates(a), line.coordinates(b));
    let at = |t: f64| (sa + t * (sb - sa), ha + t * (hb - ha));
    let mut strip = |t0: f64, t1: f64| {
        let ((s0, h0), (s1, h1)) = (at(t0), at(t1));
        let h = 0.5 * (h0 + h1);
        parts[usize::from(h < 0.0)].add(s0, s1, h);
    };
    let zero = ha / (ha - hb);
    if ha * hb < 0.0 && zero > from && zero < till {
        strip(from, zero);
        strip(zero, till);
    } else {
        strip(from, till);
    }
    dx * (till - from)
}
