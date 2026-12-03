//! The tracker's end stage: each open end of the bead measured as a rim from the last
//! station whose walls are the bead's own.
//!
//! A station past the bead's end can pair noise: its edges pass the caliper's threshold
//! but are far weaker than the bead's. A *wall station* is a hit whose weaker edge reaches
//! half the median of the hits' weaker edges. The end starts from the outermost wall
//! station whose neighbour towards the middle is one too, and steps inwards over wall
//! stations by half a half chord, a quarter of the bead's width: a rim pinned right at a
//! square end would meet it at a grazing angle. The end station's edges are the rim's
//! pinned ends, and its tangent, pointing out of the bead, is the heading.

use vm_primitives::{ImageView, Pixel, Point2f, Vec2f};

use super::cap::{BeadCap, BeadCapReject, CapCore};
use super::cap_config::BeadCapConfig;
use super::config::BeadPolarity;
use super::result::BeadSample;
use super::run::{Pose, Probe};

/// One end of a tracked bead.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct BeadEnd {
    /// The final-stage station whose walls the rim starts from, an index into
    /// [`TrackedBead::samples`](super::TrackedBead::samples); `None` when no station has
    /// walls the bead's own.
    pub station: Option<usize>,
    /// The measured rim, from the station's `−n` wall round the end to its `+n` wall; or
    /// why the end was not measured ([`BeadCapReject::NoWalls`] without a station).
    pub cap: Result<BeadCap, BeadCapReject>,
}

/// Both ends of a tracked bead, measured when
/// [`BeadConfig::ends`](super::BeadConfig::ends) is set.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct BeadEnds {
    /// The end before the first station, heading against the curve.
    pub start: BeadEnd,
    /// The end after the last station, heading along the curve.
    pub end: BeadEnd,
}

/// A hit's weaker edge must reach this fraction of the median over the hits to be one of
/// the bead's own walls.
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
    samples: &[BeadSample],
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

/// The end station from `side`, among the wall stations (`amps` at least `floor`): from
/// the outermost one with a wall station inwards, inwards along their run by the whole
/// number of stations nearest [`BACK_OFF`] half chords, or until the run ends.
/// `width(i)` is station `i`'s width, and the stations are `spacing` px apart.
fn end_station(
    amps: &[Option<f32>],
    floor: f32,
    side: Side,
    width: impl Fn(usize) -> f64,
    spacing: f64,
) -> Option<usize> {
    let wall = |i: usize| amps[i].is_some_and(|a| a >= floor);
    let n = amps.len();
    // Station indices from the end inwards.
    let inwards = |k: usize| match side {
        Side::Start => k,
        Side::End => n - 1 - k,
    };
    let first = (0..n.saturating_sub(1)).find(|&k| wall(inwards(k)) && wall(inwards(k + 1)))?;
    let steps = (BACK_OFF * 0.5 * width(inwards(first)) / spacing).round() as usize;
    let mut k = first;
    while k < first + steps && k + 1 < n && wall(inwards(k + 1)) {
        k += 1;
    }
    Some(inwards(k))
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
    img: &ImageView<'_, P>,
    samples: &[BeadSample],
    poses: &[Pose],
    spacing: f64,
    polarity: BeadPolarity,
    cfg: &BeadCapConfig,
    s: &mut EndScratch,
) -> BeadEnds {
    let median = weaker_edges(samples, &mut s.amps, &mut s.sorted);
    let mut one = |side: Side| {
        let station = median.and_then(|m| {
            end_station(
                &s.amps,
                WALL_FRACTION * m,
                side,
                |i| samples[i].hit.map_or(0.0, |h| f64::from(h.pair.width)),
                spacing,
            )
        });
        // A wall station is a hit.
        let Some((i, Ok(hit))) = station.map(|i| (i, samples[i].hit)) else {
            return BeadEnd {
                station: None,
                cap: Err(BeadCapReject::NoWalls),
            };
        };
        let t = poses[i].tangent;
        let sign = if side == Side::End { 1.0 } else { -1.0 };
        let heading = Vec2f::new((sign * t[0]) as f32, (sign * t[1]) as f32);
        let walls: [Point2f; 2] = [hit.pair.first.p, hit.pair.second.p];
        let cap = s.core.measure(img, None, walls, heading, polarity, cfg);
        probe.cap(side, i, &s.core, &cap);
        BeadEnd {
            station: Some(i),
            cap,
        }
    };
    let start = one(Side::Start);
    let end = one(Side::End);
    BeadEnds { start, end }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_end_station_skips_weak_pairs_and_lone_hits() {
        let a = |v: f32| Some(v);
        // Weak noise pairs at both ends, a lone strong hit past a gap at the end.
        let amps = [
            a(3.0),
            None,
            a(20.0),
            a(22.0),
            a(18.0),
            a(21.0),
            None,
            a(19.0),
        ];
        // Stations 4 px apart on a bead 4 px wide: no step back.
        let at = |side| end_station(&amps, 10.0, side, |_| 4.0, 4.0);
        assert_eq!(at(Side::Start), Some(2));
        assert_eq!(at(Side::End), Some(5));
        let lone = [a(20.0)];
        assert_eq!(end_station(&lone, 10.0, Side::End, |_| 4.0, 4.0), None);
        assert_eq!(end_station(&[], 10.0, Side::Start, |_| 4.0, 4.0), None);
    }

    #[test]
    fn the_end_station_steps_back_half_a_half_chord_over_wall_stations() {
        let amps = [Some(20.0); 8];
        // 30 px wide, 4 px apart: half a half chord is 7.5 px, two steps back.
        let w = |_| 30.0;
        assert_eq!(end_station(&amps, 10.0, Side::Start, w, 4.0), Some(2));
        assert_eq!(end_station(&amps, 10.0, Side::End, w, 4.0), Some(5));
        // The run of wall stations ends first.
        let short = [Some(20.0), Some(20.0), None, Some(20.0)];
        assert_eq!(end_station(&short, 10.0, Side::Start, w, 4.0), Some(1));
    }
}
