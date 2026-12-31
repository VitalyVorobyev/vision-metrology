//! The tracker's end stage: each open end of the ribbon measured as a rim from the last
//! station whose walls are the ribbon's own.
//!
//! A station past the ribbon's end can pair noise: its edges pass the caliper's threshold
//! but are far weaker than the ribbon's. A *wall station* is a hit whose weaker edge reaches
//! half the median of the hits' weaker edges. The end starts from the outermost wall
//! station whose neighbour towards the middle is one too, and steps inwards over wall
//! stations by half a half chord, a quarter of the ribbon's width: a rim pinned right at a
//! square end would meet it at a grazing angle. On a short ribbon neither end steps past
//! the midpoint between the two starting stations. The end station's edges are the rim's
//! pinned ends, and its tangent, pointing out of the ribbon, is the heading.

use vm_primitives::{Pixel, Point2f, Vec2f};

use super::cap::{CapCore, RibbonCap, RibbonCapReject};
use super::cap_config::RibbonCapConfig;
use super::config::RibbonPolarity;
use super::result::RibbonSample;
use super::run::{Pose, Probe};
use crate::measure::caliper::Input;

/// One end of a tracked ribbon.
///
/// The ribbon's outline at this end is its walls up to [`station`](Self::station) and the
/// rim from there. Stations beyond the end station stay in
/// [`TrackedRibbon::samples`](super::TrackedRibbon::samples) as they were measured, noise pairs
/// past the end included; their walls lie along the rim's first and last rays, so an
/// outline takes the walls from the far end up to the end station and then the rim, not
/// both.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct RibbonEnd {
    /// The final-stage station whose walls the rim starts from, an index into
    /// [`TrackedRibbon::samples`](super::TrackedRibbon::samples); `None` when no station has
    /// walls the ribbon's own.
    pub station: Option<usize>,
    /// The measured rim, from the station's `−n` wall round the end to its `+n` wall; or
    /// why the end was not measured ([`RibbonCapReject::NoWalls`] without a station).
    pub cap: Result<RibbonCap, RibbonCapReject>,
}

/// Both ends of a tracked ribbon, measured when
/// [`RibbonConfig::ends`](super::RibbonConfig::ends) is set.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct RibbonEnds {
    /// The end before the first station, heading against the curve.
    pub start: RibbonEnd,
    /// The end after the last station, heading along the curve.
    pub end: RibbonEnd,
}

/// A hit's weaker edge must reach this fraction of the median over the hits to be one of
/// the ribbon's own walls.
const WALL_FRACTION: f32 = 0.5;

/// How far, in half chords, the end station lies inside the outermost wall station. A
/// rim pinned to walls right at a square end meets the end at a grazing angle from its
/// centre, where the evidence along a ray is weak and flat; half a half chord back, the
/// rays cross it at a useful angle.
const BACK_OFF: f64 = 0.5;

/// Which end of the curve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Side {
    Start,
    End,
}

/// The weaker edge's amplitude of each hit, `None` elsewhere, into `amps`; returns the
/// median over the hits, or `None` without any.
fn weaker_edges(
    samples: &[RibbonSample],
    amps: &mut Vec<Option<f32>>,
    sorted: &mut Vec<f32>,
) -> Option<f32> {
    amps.clear();
    amps.extend(samples.iter().map(|s| {
        s.hit
            .as_ref()
            .ok()
            .map(|h| h.pair.first.amplitude.min(h.pair.second.amplitude))
    }));
    sorted.clear();
    sorted.extend(amps.iter().flatten().copied());
    sorted.sort_unstable_by(f32::total_cmp);
    (!sorted.is_empty()).then(|| sorted[(sorted.len() - 1) / 2])
}

/// The start's and the end's stations, among the wall stations (`amps` at least
/// `floor`). Each starts from the outermost wall station with a wall station inwards and
/// moves inwards along their run by the whole number of stations nearest [`BACK_OFF`]
/// half chords, until the run ends or it would pass the midpoint between the two
/// starting stations: on a short ribbon the ends never cross. `width(i)` is station `i`'s
/// width, and the stations are `spacing` px apart. Both are `None` without two adjacent
/// wall stations.
fn end_stations(
    amps: &[Option<f32>],
    floor: f32,
    width: impl Fn(usize) -> f64,
    spacing: f64,
) -> [Option<usize>; 2] {
    let wall = |i: usize| amps[i].is_some_and(|a| a >= floor);
    let n = amps.len();
    let first = (0..n.saturating_sub(1)).find(|&i| wall(i) && wall(i + 1));
    let last = (1..n).rev().find(|&i| wall(i) && wall(i - 1));
    let (Some(a), Some(b)) = (first, last) else {
        return [None, None];
    };
    // `a < b`: the lowest adjacent pair starts at `a`, the highest ends at `b`.
    let steps = |i: usize| (BACK_OFF * 0.5 * width(i) / spacing).round() as usize;
    let mut start = a;
    while start < a + steps(a) && 2 * (start + 1) <= a + b && wall(start + 1) {
        start += 1;
    }
    let mut end = b;
    while end + steps(b) > b && 2 * (end - 1) > a + b && wall(end - 1) {
        end -= 1;
    }
    [Some(start), Some(end)]
}

/// The end stage's buffers.
#[derive(Debug, Clone, Default)]
pub(super) struct EndScratch {
    pub core: CapCore,
    amps: Vec<Option<f32>>,
    sorted: Vec<f32>,
}

/// Measure both ends of the final stage's `samples`, whose poses are `poses`, `spacing`
/// px apart.
#[allow(clippy::too_many_arguments)]
pub(super) fn measure_ends<P: Pixel, R: Probe>(
    probe: &mut R,
    img: Input<'_, P>,
    samples: &[RibbonSample],
    poses: &[Pose],
    spacing: f64,
    polarity: RibbonPolarity,
    cfg: &RibbonCapConfig,
    s: &mut EndScratch,
) -> RibbonEnds {
    let median = weaker_edges(samples, &mut s.amps, &mut s.sorted);
    let stations = median.map_or([None, None], |m| {
        end_stations(
            &s.amps,
            WALL_FRACTION * m,
            |i| samples[i].hit.map_or(0.0, |h| f64::from(h.pair.width)),
            spacing,
        )
    });
    let mut one = |side: Side, station: Option<usize>| {
        // A wall station is a hit.
        let Some((i, Ok(hit))) = station.map(|i| (i, samples[i].hit)) else {
            return RibbonEnd {
                station: None,
                cap: Err(RibbonCapReject::NoWalls),
            };
        };
        let t = poses[i].tangent;
        let sign = if side == Side::End { 1.0 } else { -1.0 };
        let heading = Vec2f::new((sign * t[0]) as f32, (sign * t[1]) as f32);
        let walls: [Point2f; 2] = [hit.pair.first.p, hit.pair.second.p];
        let cap = s
            .core
            .measure(img.image, img.mask, walls, heading, polarity, cfg);
        probe.cap(side, i, &s.core, &cap);
        RibbonEnd {
            station: Some(i),
            cap,
        }
    };
    let start = one(Side::Start, stations[0]);
    let end = one(Side::End, stations[1]);
    RibbonEnds { start, end }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The end stations are the outermost ones with both walls and a clear pair, stepped back
    /// by half a half chord over such stations. Stations are 4 px apart.
    #[test]
    fn the_end_stations_skip_noise_and_step_back() {
        let s = Some(20.0);
        let wide = 30.0; // half a half chord is 7.5 px: two steps
        for (amps, width, want) in [
            // Weak noise pairs at both ends, a lone strong hit past a gap at the end.
            (
                &[Some(3.0), None, s, s, s, s, None, s][..],
                4.0,
                [Some(2), Some(5)],
            ),
            (&[s], 4.0, [None, None]),
            (&[], 4.0, [None, None]),
            (&[s; 8], wide, [Some(2), Some(5)]),
            // The run of wall stations ends first.
            (&[s, s, None, s, s], wide, [Some(1), Some(3)]),
            // On a short ribbon the ends stop either side of the middle and never cross.
            (&[s; 4], wide, [Some(1), Some(2)]),
            (&[s; 3], wide, [Some(1), Some(2)]),
            (&[s; 2], wide, [Some(0), Some(1)]),
        ] {
            assert_eq!(end_stations(amps, 10.0, |_| width, 4.0), want, "{amps:?}");
        }
    }
}
