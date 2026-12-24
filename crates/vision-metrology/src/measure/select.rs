//! Edges and pairs found by a caliper, and how the survivors are narrowed down.

use std::cmp::Ordering;

use vm_primitives::{EdgePolarity, Point2f};

use super::config::{EdgeSelect, RejectReason};

/// One edge found by a caliper.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct MeasureEdge {
    /// Subpixel position in **image** coordinates.
    pub p: Point2f,
    /// Position along the scan, in pixels: the distance from `start` for a strip,
    /// the signed distance from the centre for rect and radial placements, the arc
    /// length travelled from `angle_start` for an arc. It increases in the scan's
    /// direction for every placement.
    pub t: f32,
    /// The local contrast: the `|derivative response|` at a gradient peak, or
    /// `|after − before|` between the levels of a level crossing
    /// ([`Locate`](super::Locate)).
    pub amplitude: f32,
    /// Direction of the intensity transition along the scan axis.
    pub polarity: EdgePolarity,
}

impl MeasureEdge {
    /// An edge from its stored values, or one made up for a test. The arguments are the
    /// fields, and nothing is checked.
    pub fn new(p: Point2f, t: f32, amplitude: f32, polarity: EdgePolarity) -> Self {
        Self {
            p,
            t,
            amplitude,
            polarity,
        }
    }
}

/// A pair of opposite-polarity edges, i.e. one bar or gap.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct MeasurePair {
    /// The earlier edge along the scan axis.
    pub first: MeasureEdge,
    /// The later edge.
    pub second: MeasureEdge,
    /// Midpoint in image coordinates.
    pub center: Point2f,
    /// Distance between the two edges along the scan axis, in pixels.
    pub width: f32,
}

/// An edge that passed threshold and polarity, with its subpixel position on the profile.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Candidate {
    /// Subpixel profile index, in samples.
    pub x: f32,
    pub edge: MeasureEdge,
}

/// Append the candidates `select` keeps from `cands` (in profile order) to `out`.
///
/// Only [`EdgeSelect::StrongestInOrder`] can come up empty on a non-empty `cands`; it
/// then leaves `out` as it was and names the entry that failed.
pub(crate) fn select_edges(
    cands: &[Candidate],
    select: EdgeSelect,
    out: &mut Vec<Candidate>,
) -> Result<(), RejectReason> {
    match select {
        EdgeSelect::All => out.extend_from_slice(cands),
        EdgeSelect::First => out.extend(cands.first().copied()),
        EdgeSelect::Last => out.extend(cands.last().copied()),
        EdgeSelect::Strongest => out.extend(strongest(cands.iter()).copied()),
        EdgeSelect::StrongestInOrder(seq) => {
            let start = out.len();
            let mut after: Option<f32> = None;
            for (k, want) in [Some(seq.first), seq.second]
                .into_iter()
                .flatten()
                .enumerate()
            {
                let best = strongest(
                    cands
                        .iter()
                        .filter(|c| want.admits(c.edge.polarity) && after.is_none_or(|a| c.x > a)),
                );
                let Some(best) = best else {
                    out.truncate(start);
                    return Err(match k {
                        0 if cands.is_empty() => RejectReason::NoEdge,
                        0 => RejectReason::WrongPolarity,
                        _ => RejectReason::IncompleteSequence,
                    });
                };
                out.push(*best);
                after = Some(best.x);
            }
        }
    }
    Ok(())
}

/// The candidate with the largest amplitude; of equal ones, the earliest on the profile.
fn strongest<'a>(mut cands: impl Iterator<Item = &'a Candidate>) -> Option<&'a Candidate> {
    let mut best = cands.next()?;
    for c in cands {
        best = match c.edge.amplitude.total_cmp(&best.edge.amplitude) {
            Ordering::Greater => c,
            Ordering::Equal if c.x < best.x => c,
            _ => best,
        };
    }
    Some(best)
}

/// Pair `edges` greedily in scan order: each edge with the next one of the opposite
/// polarity, both then consumed.
pub(crate) fn pair_edges(edges: &[MeasureEdge], out: &mut Vec<MeasurePair>) {
    out.clear();
    let mut i = 0;
    while i + 1 < edges.len() {
        let a = edges[i];
        let Some(off) = edges[i + 1..].iter().position(|e| e.polarity != a.polarity) else {
            break;
        };
        let b = edges[i + 1 + off];
        out.push(MeasurePair {
            first: a,
            second: b,
            center: Point2f::new(0.5 * (a.p.x + b.p.x), 0.5 * (a.p.y + b.p.y)),
            width: b.t - a.t,
        });
        i += off + 2;
    }
}

#[cfg(test)]
mod tests {
    use super::{Candidate, MeasureEdge, MeasurePair, pair_edges, select_edges};
    use crate::measure::{EdgeSelect, EdgeSequence, PolaritySelect, RejectReason};
    use vm_primitives::{EdgePolarity, Point2f};

    const R: EdgePolarity = EdgePolarity::Rising;
    const F: EdgePolarity = EdgePolarity::Falling;

    /// A candidate at profile position `x`; `t` is `x` so the chosen edges can be read back.
    fn cand(x: f32, amplitude: f32, polarity: EdgePolarity) -> Candidate {
        Candidate {
            x,
            edge: MeasureEdge {
                p: Point2f::new(x, 0.0),
                t: x,
                amplitude,
                polarity,
            },
        }
    }

    fn in_order(first: PolaritySelect, second: Option<PolaritySelect>) -> EdgeSelect {
        EdgeSelect::StrongestInOrder(EdgeSequence { first, second })
    }

    fn select(cands: &[Candidate], sel: EdgeSelect) -> Result<Vec<f32>, RejectReason> {
        let mut out = Vec::new();
        select_edges(cands, sel, &mut out).map(|()| out.iter().map(|c| c.edge.t).collect())
    }

    #[test]
    fn a_missing_entry_names_which_one() {
        let (rising, falling) = (PolaritySelect::Rising, PolaritySelect::Falling);
        let cands = [cand(10.0, 3.0, R), cand(20.0, 2.0, R)];
        assert_eq!(
            select(&cands, in_order(rising, Some(falling))),
            Err(RejectReason::IncompleteSequence)
        );
        assert_eq!(
            select(&cands, in_order(falling, None)),
            Err(RejectReason::WrongPolarity)
        );
        assert_eq!(
            select(&[], in_order(rising, None)),
            Err(RejectReason::NoEdge)
        );

        // A failed selection leaves the output untouched.
        let mut out = vec![cands[0]];
        let r = select_edges(&cands, in_order(rising, Some(falling)), &mut out);
        assert_eq!(r, Err(RejectReason::IncompleteSequence));
        assert_eq!(out, vec![cands[0]]);
    }

    /// CaliperBench's greedy selection, line for line: for each requested polarity the
    /// eligible candidates are those of that polarity strictly after the last chosen
    /// position, and the winner is `max(eligible, key=(strength, -position))`. Its
    /// candidate list holds every rising peak, then every falling one.
    fn reference(cands: &[Candidate], sequence: &[PolaritySelect]) -> Option<Vec<f32>> {
        let listed: Vec<&Candidate> = cands
            .iter()
            .filter(|c| c.edge.polarity == R)
            .chain(cands.iter().filter(|c| c.edge.polarity == F))
            .collect();
        let mut edges: Vec<f32> = Vec::new();
        for want in sequence {
            let mut best: Option<&Candidate> = None;
            for c in listed.iter().copied() {
                let eligible =
                    want.admits(c.edge.polarity) && edges.last().is_none_or(|&l| c.x > l);
                // Python's `max` keeps the first of equal keys.
                let key = |c: &Candidate| (c.edge.amplitude, -c.x);
                if eligible && best.is_none_or(|b| key(c) > key(b)) {
                    best = Some(c);
                }
            }
            edges.push(best?.x);
        }
        Some(edges)
    }

    /// The selection reproduces CaliperBench's on seeded candidate lists with many equal
    /// amplitudes, and `Strongest` is a sequence of one. Positions are distinct, as they are
    /// on a profile: two candidates at one subpixel position with one amplitude is the only
    /// tie the two orders break differently.
    #[test]
    fn matches_the_caliperbench_selection() {
        let (any, rising, falling) = (
            PolaritySelect::Any,
            PolaritySelect::Rising,
            PolaritySelect::Falling,
        );
        let mut state = 0x2545_f491_u32;
        let mut next = |m: u32| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) % m
        };
        for _ in 0..2000 {
            let n = next(7) as usize;
            let mut x = 0.0f32;
            let cands: Vec<Candidate> = (0..n)
                .map(|_| {
                    x += 0.25 * (1 + next(8)) as f32;
                    let amplitude = (1 + next(3)) as f32;
                    cand(x, amplitude, if next(2) == 0 { R } else { F })
                })
                .collect();
            for a in [any, rising, falling] {
                for second in [None, Some(any), Some(rising), Some(falling)] {
                    let sequence: Vec<PolaritySelect> = std::iter::once(a).chain(second).collect();
                    let ours = select(&cands, in_order(a, second)).ok();
                    assert_eq!(ours, reference(&cands, &sequence), "{cands:?} {sequence:?}");
                }
            }
            let strongest = select(&cands, EdgeSelect::Strongest).ok();
            let want = if n == 0 {
                Some(Vec::new())
            } else {
                reference(&cands, &[any])
            };
            assert_eq!(strongest, want, "{cands:?}");
        }
    }

    /// Each edge pairs with the next of the other polarity; the ones between are passed over.
    #[test]
    fn edges_pair_in_scan_order() {
        let pairs = |edges: &[(f32, EdgePolarity)]| {
            let edges: Vec<MeasureEdge> =
                edges.iter().map(|&(x, p)| cand(x, 1.0, p).edge).collect();
            let mut out = Vec::new();
            pair_edges(&edges, &mut out);
            let read = |p: &MeasurePair| (p.first.t, p.second.t, p.width, p.center.x);
            out.iter().map(read).collect::<Vec<_>>()
        };
        assert_eq!(
            pairs(&[(1.0, R), (2.0, R), (5.0, F), (7.0, F), (10.0, R), (11.0, R)]),
            [(1.0, 5.0, 4.0, 3.0), (7.0, 10.0, 3.0, 8.5)]
        );
        assert_eq!(pairs(&[(1.0, R), (2.0, R)]), []);
        assert_eq!(pairs(&[(1.0, R)]), []);
    }
}
