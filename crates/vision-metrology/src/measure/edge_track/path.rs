//! Choosing each station's edge among its candidates (ADR-0024): independently, or along
//! the whole curve as one exact min-path with a present and an absent plane.
//!
//! A candidate is a caliper edge with a cost per pixel of curve: `−e(g)`, its saturated
//! evidence, plus any expected-offset loss. The coupled path runs on
//! `measure::numeric::LayeredPath` (ADR-0020) over one dimension, the offset in bins of
//! `b`. Per station, times the spacing `h`:
//! - [`PRESENT`]: a bin that holds a candidate costs that candidate's cost; a bin that
//!   holds none does not exist;
//! - [`ABSENT`]: every bin inside the station's window costs `−e(absent_level)`.
//!
//! The step cost is `κ b²/h` per bin squared, and a change of plane costs the switch cost.
//! A present state is always a caliper edge, so the path chooses among edges and never
//! invents one.
//!
//! On a closed prior the path is the best cycle: the last station steps to the first at
//! the same cost, and the margins compare whole cycles. The periodic solver's
//! max-marginals are exact up to a bound it reports, so the margins are read, and the
//! solver refined, until every margin is under that bound or [`MARGIN_REFINES`]
//! refinements are spent. A rival still above the bound then counts as the bound: the
//! margin is a lower bound on the true one.

// Invariants 6 (scratch reused), 12 (ties to the earlier candidate and the lower state)
// and 20 (costs accumulate in f64, inside the min-path).

use super::config::EdgeCoupling;
use crate::measure::MeasureEdge;
use crate::measure::numeric::minpath::{Grid, LayeredPath, Steps};

/// The edge is one of the station's candidates.
const PRESENT: usize = 0;
/// No edge at the station.
const ABSENT: usize = 1;
const PLANES: usize = 2;

/// The quantile of the observed stations' margins that scores a run.
const MARGIN_QUANTILE: f64 = 0.25;

const NONE: u32 = u32::MAX;

/// The most refinements of a cycle's max-marginals one selection makes for its margins.
/// Each costs a forward and a backward pass round the ring. A clear edge needs none or
/// one; a ring with no edge to follow would otherwise take a start for half its states,
/// and its margins that matter, the small ones, are exact before the first. Measured on
/// 300 stations of blocky texture: 8 keeps a closed call within 1.2 times the open one,
/// where refining to the end takes 1.8 times at the default reach and 2.5 times at 40 px.
pub(super) const MARGIN_REFINES: usize = 8;

/// `e(g) = (g/s)/(1 + g/s)` for a response `g ≥ 0`.
#[inline]
pub(super) fn sat(g: f32, s: f32) -> f32 {
    let x = g / s;
    x / (1.0 + x.abs())
}

/// One candidate edge of one station.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Cand {
    pub edge: MeasureEdge,
    /// Its offset from the station along `+n`, in pixels.
    pub offset: f64,
    /// Its response, in input units per pixel.
    pub strength: f32,
    /// Its cost per pixel of curve: `−e(strength)` plus the expected-offset loss.
    pub cost: f32,
}

/// What a selection needs to know about the stations.
#[derive(Debug, Clone, Copy)]
pub(super) struct Setup {
    /// The search half-width, in pixels.
    pub reach: f64,
    /// The station spacing, in pixels.
    pub h: f64,
    /// Whether the last station is the first one's neighbour.
    pub closed: bool,
    /// A different answer is an edge further than this from the chosen one, in pixels.
    pub margin_tol: f64,
}

/// The selection's solver and buffers.
#[derive(Debug, Clone, Default)]
pub(super) struct EdgePath {
    path: LayeredPath,
    steps: Steps,
    /// `stations × bins`: the candidate a present bin stands for, or [`NONE`].
    slot: Vec<u32>,
    /// Per station, the chosen candidate's index into the candidate list.
    pub chosen: Vec<Option<usize>>,
    /// Per station, the margin of an observed one that has a rival answer. Always finite.
    pub margins: Vec<Option<f32>>,
    sorted: Vec<f32>,
    /// How often the last coupled selection refined a cycle's max-marginals.
    refines: usize,
}

impl EdgePath {
    /// Each station takes its cheapest candidate, the earlier one on a tie. `runs[k]` is
    /// station `k`'s range in `cands`.
    pub(super) fn independent(&mut self, cands: &[Cand], runs: &[(usize, usize)], s: &Setup) {
        self.chosen.clear();
        self.margins.clear();
        for &(a, b) in runs {
            let mut best: Option<usize> = None;
            for i in a..b {
                if best.is_none_or(|j| cands[i].cost < cands[j].cost) {
                    best = Some(i);
                }
            }
            // The best rival: another candidate further than the tolerance. A station
            // without one has no margin.
            let margin = best.and_then(|j| {
                let other = cands[a..b]
                    .iter()
                    .filter(|c| (c.offset - cands[j].offset).abs() > s.margin_tol)
                    .fold(f32::INFINITY, |m, c| m.min(c.cost));
                other
                    .is_finite()
                    .then(|| (s.h * f64::from(other - cands[j].cost)) as f32)
            });
            self.chosen.push(best);
            self.margins.push(margin);
        }
    }

    /// One exact path chooses every station's candidate, or its absence. `windows[k]` is
    /// the offsets `(lo, hi)` station `k` admits; every candidate lies inside its own.
    pub(super) fn coupled(
        &mut self,
        cands: &[Cand],
        runs: &[(usize, usize)],
        windows: &[(f64, f64)],
        s: &Setup,
        cfg: &EdgeCoupling,
        absent_cost: f32,
    ) {
        self.coupled_within(cands, runs, windows, s, cfg, absent_cost, MARGIN_REFINES);
    }

    /// [`coupled`](Self::coupled) with at most `cap` refinements of a cycle's
    /// max-marginals.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn coupled_within(
        &mut self,
        cands: &[Cand],
        runs: &[(usize, usize)],
        windows: &[(f64, f64)],
        s: &Setup,
        cfg: &EdgeCoupling,
        absent_cost: f32,
        cap: usize,
    ) {
        let n = runs.len();
        debug_assert_eq!(windows.len(), n);
        self.chosen.clear();
        self.margins.clear();
        if n == 0 {
            return;
        }
        let (b, h) = (f64::from(cfg.bin_px), s.h);
        let kc = (s.reach / b + 1e-9).floor() as usize;
        let nb = 2 * kc + 1;
        let grid = Grid {
            planes: PLANES,
            dims: [nb, 1],
        };
        self.steps.coef = [(f64::from(cfg.stiffness) * b * b / h) as f32, 0.0];
        let band = ((f64::from(cfg.max_slope) * h / b + 1e-9).floor() as usize).max(1);
        self.steps.band = [band, 0];
        let sw = cfg.switch_cost;
        self.steps.switch.clear();
        self.steps.switch.extend([0.0, sw, sw, 0.0]);
        if s.closed {
            self.path.reset_periodic(n, grid, &self.steps);
        } else {
            self.path.reset(n, grid, &self.steps);
        }

        self.slot.clear();
        self.slot.resize(n * nb, NONE);
        let bin = |o: f64| ((o / b).round() as i64 + kc as i64).clamp(0, nb as i64 - 1) as usize;
        let absent = (h * f64::from(absent_cost)) as f32;
        for (k, (&(a, e), &(lo, hi))) in runs.iter().zip(windows).enumerate() {
            let u = self.path.unary_mut(k);
            let (present, away) = u.split_at_mut(nb);
            present.fill(f32::INFINITY);
            // The window always holds the station itself, so the absent plane is never
            // empty and the path always exists.
            for (m, v) in away.iter_mut().enumerate() {
                let o = (m as f64 - kc as f64) * b;
                let inside = o >= lo - 1e-9 && o <= hi + 1e-9;
                *v = if inside || m == kc {
                    absent
                } else {
                    f32::INFINITY
                };
            }
            let slot = &mut self.slot[k * nb..(k + 1) * nb];
            for (i, c) in cands[a..e].iter().enumerate() {
                let m = bin(c.offset);
                let cost = (h * f64::from(c.cost)) as f32;
                // Two edges in one bin: the cheaper, the earlier on a tie.
                if cost < present[m] {
                    present[m] = cost;
                    slot[m] = (a + i) as u32;
                }
            }
        }
        let Some(best) = self.path.solve() else {
            // Unreachable: see the absent plane above.
            self.chosen.resize(n, None);
            self.margins.resize(n, None);
            return;
        };
        // A different present answer sits more than this many whole bins away.
        let tol = (s.margin_tol / b).floor() as usize;
        for k in 0..n {
            let (plane, m, _) = grid.coords(self.path.path()[k]);
            if plane == ABSENT {
                self.chosen.push(None);
                continue;
            }
            debug_assert_eq!(plane, PRESENT);
            let i = self.slot[k * nb + m];
            debug_assert_ne!(i, NONE, "a present state stands for a candidate");
            self.chosen.push((i != NONE).then_some(i as usize));
        }
        // An open path's max-marginals are exact, so this runs once. A cycle's are exact
        // up to the solver's bound: refine while a rival is above it, at most
        // `MARGIN_REFINES` times. A rival still above the bound then counts as the bound,
        // which no cycle through an unexplored start can undercut: the margin is a lower
        // bound, never an overstatement.
        self.refines = 0;
        loop {
            self.margins.clear();
            let bound = self.path.bound();
            let mut costliest = f64::NEG_INFINITY;
            for k in 0..n {
                let (plane, m, _) = grid.coords(self.path.path()[k]);
                if plane == ABSENT {
                    self.margins.push(None);
                    continue;
                }
                let (off, alpha, beta) = self.path.marginal_parts(k);
                let mut other = f32::INFINITY;
                for (j, (&x, &y)) in alpha.iter().zip(beta).enumerate() {
                    if j >= nb || j.abs_diff(m) > tol {
                        other = other.min(x + y);
                    }
                }
                let rival = off + f64::from(other);
                costliest = costliest.max(rival);
                self.margins.push(Some((rival.min(bound) - best) as f32));
            }
            if costliest <= bound || self.refines == cap || !self.path.refine() {
                break;
            }
            self.refines += 1;
        }
    }

    /// The starts the last coupled selection's solver explored, and how many of them
    /// were refinements for the margins.
    #[cfg(test)]
    pub(super) fn work(&self) -> (usize, usize) {
        (self.path.starts_explored(), self.refines)
    }

    /// The lower quartile of the last selection's margins; `None` when no station has
    /// one.
    pub(super) fn margin(&mut self) -> Option<f32> {
        self.sorted.clear();
        self.sorted.extend(self.margins.iter().flatten());
        if self.sorted.is_empty() {
            return None;
        }
        self.sorted.sort_unstable_by(f32::total_cmp);
        let len = self.sorted.len();
        let at = ((MARGIN_QUANTILE * len as f64).ceil() as usize).clamp(1, len);
        Some(self.sorted[at - 1])
    }
}
