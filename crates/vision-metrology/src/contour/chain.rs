//! Joining the edges of a graph into chains that follow one boundary.

use std::collections::BTreeMap;

use vm_primitives::{Error, Point2f, Vec2f};

use super::graph::{ContourGraph, EdgeId};

/// Length of the stretch at the end of an edge that says where the edge is going, px. Longer
/// ones lag behind a curve, and joined more of the wrong edges on the rendered scenes.
const WINDOW: f32 = 6.0;

/// Shorter edges have no direction and are left alone, px.
const MIN_LENGTH: f32 = 4.0;

/// How far the two halves of a join may differ in their turn, rad. A line that goes on beside
/// itself bends one way and back, and an arc bends the same way twice.
const MAX_WAVE: f32 = 8.0 * std::f32::consts::PI / 180.0;

/// The turn that noise alone may give a join, rad.
const SLACK: f32 = 15.0 * std::f32::consts::PI / 180.0;

/// Least part of the gradient that points across the edge at an end.
const MIN_SIDE: f32 = 0.5;

/// Settings of [`ContourGraph::chains`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChainConfig {
    /// Largest distance between two ends that are joined, px. Default: 6. A stretch of `n`
    /// missing pixels leaves the ends about `n + 1` apart. With 0 only edges that meet in a node
    /// are joined.
    pub max_gap: f32,
    /// Radius of the tightest curve that a join may follow, px. Default: 16. It is what tells a
    /// curve from a corner: a small value also joins edges that meet at an angle.
    pub min_radius: f32,
}

impl Default for ChainConfig {
    fn default() -> Self {
        Self {
            max_gap: 6.0,
            min_radius: 16.0,
        }
    }
}

impl ChainConfig {
    /// Check the settings.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] for a `max_gap` that is negative or not finite, and a
    /// `min_radius` that is not positive and finite.
    pub fn validate(&self) -> Result<(), Error> {
        if !(self.max_gap.is_finite() && self.max_gap >= 0.0) {
            return Err(Error::InvalidConfig(
                "chains: max_gap must be finite and not negative",
            ));
        }
        if !(self.min_radius.is_finite() && self.min_radius > 0.0) {
            return Err(Error::InvalidConfig(
                "chains: min_radius must be positive and finite",
            ));
        }
        Ok(())
    }
}

/// One edge of a [`ContourChain`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ChainEdge {
    /// The edge, an index into [`ContourGraph::edges`].
    pub id: EdgeId,
    /// The chain runs through it from `b` to `a`.
    pub reversed: bool,
    /// Where it begins in [`ContourChain::points`].
    pub start: usize,
    /// Distance to it from the end of the edge before, px: 0 where they meet in a node. For the
    /// first edge of a closed chain that is the gap which closes it, and in an open one 0.
    pub gap: f32,
}

/// Edges of a graph that follow each other along one boundary.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ContourChain {
    /// The edges in order.
    pub edges: Vec<ChainEdge>,
    /// Their points in order, in pixel-centre coordinates. A node where two edges meet is there
    /// once, and nothing is put into a gap. A closed chain does not repeat its first point.
    pub points: Vec<Point2f>,
    /// The last point joins the first.
    pub closed: bool,
}

#[cfg(feature = "curve")]
impl ContourChain {
    /// The chain as a [`Curve`](crate::curve::Curve), which gives its arc length, frames,
    /// offsets and nearest points. Gaps are crossed by straight segments.
    ///
    /// # Errors
    /// As [`Curve::open`](crate::curve::Curve::open) and
    /// [`Curve::closed`](crate::curve::Curve::closed): a chain of too few points.
    pub fn to_curve(&self) -> Result<crate::curve::Curve, Error> {
        to_curve(&self.points, self.closed)
    }
}

#[cfg(feature = "curve")]
impl super::graph::GraphEdge {
    /// The edge as a [`Curve`](crate::curve::Curve) from `a` to `b`, closed when it is a loop.
    ///
    /// # Errors
    /// As [`Curve::open`](crate::curve::Curve::open) and
    /// [`Curve::closed`](crate::curve::Curve::closed): an edge of too few points.
    pub fn to_curve(&self) -> Result<crate::curve::Curve, Error> {
        to_curve(&self.points, self.is_loop)
    }
}

#[cfg(feature = "curve")]
fn to_curve(points: &[Point2f], closed: bool) -> Result<crate::curve::Curve, Error> {
    use crate::curve::Curve;
    if closed {
        Curve::closed(points.to_vec())
    } else {
        Curve::open(points.to_vec())
    }
}

/// Where an edge is going at one of its ends.
#[derive(Debug, Clone, Copy)]
pub(crate) struct EdgeEnd {
    p: Point2f,
    /// Centroid of the points within [`WINDOW`] of the end, and their direction, outwards.
    centre: Point2f,
    out: Vec2f,
    /// Mean of `out × n` over them: which side is bright.
    side: f32,
}

impl EdgeEnd {
    /// Both ends of an open run of points with their normals, dark to bright. `None` for an edge
    /// too short to have a direction.
    pub(crate) fn of_edge(points: &[Point2f], normals: &[Vec2f], length: f32) -> [Option<Self>; 2] {
        if points.len() < 3 || length < MIN_LENGTH {
            return [None; 2];
        }
        let last = points.len() - 1;
        [
            Some(Self::new(last, |i| (points[i], normals[i]))),
            Some(Self::new(last, |i| (points[last - i], normals[last - i]))),
        ]
    }

    /// `at(0)` is the end, `at(last)` the other one.
    fn new(last: usize, at: impl Fn(usize) -> (Point2f, Vec2f)) -> Self {
        let mut to = 0;
        let mut length = 0.0;
        while to < last && length < WINDOW {
            length += (at(to + 1).0 - at(to).0).norm();
            to += 1;
        }
        // The point in the junction itself lies on neither boundary.
        let from = usize::from(to >= 3);
        let n = (to - from + 1) as f32;
        let mean = (from..=to).fold(Vec2f::zeros(), |s, i| s + at(i).0.coords) / n;
        let (mut xx, mut xy, mut yy) = (0.0f32, 0.0f32, 0.0f32);
        for i in from..=to {
            let d = at(i).0.coords - mean;
            xx += d.x * d.x;
            xy += d.x * d.y;
            yy += d.y * d.y;
        }
        let (s, c) = (0.5 * (2.0 * xy).atan2(xx - yy)).sin_cos();
        let mut out = Vec2f::new(c, s);
        if out.dot(&(at(from).0 - at(to).0)) < 0.0 {
            out = -out;
        }
        let side = (from..=to).map(|i| cross(out, at(i).1)).sum::<f32>() / n;
        Self {
            p: at(0).0,
            centre: mean.into(),
            out,
            side,
        }
    }

    /// How badly `next` continues this end: 0 for a straight line without a gap, `None` when it
    /// does not. The same from either side.
    // Written so that a NaN is refused.
    fn cost(&self, next: &Self, cfg: &ChainConfig) -> Option<f32> {
        let gap = (next.p - self.p).norm();
        let sides = self.side.abs().min(next.side.abs()) >= MIN_SIDE
            && (self.side > 0.0) != (next.side > 0.0);
        if !(gap <= cfg.max_gap && sides) {
            return None;
        }
        // Between the middles of the two stretches: that line has a direction without a gap too,
        // and it meets an arc at equal angles.
        let across = next.centre - self.centre;
        let (first, second) = (angle(self.out, across), angle(across, -next.out));
        let turn = (first + second).abs();
        let wave = (first - second).abs();
        let max_turn = SLACK + across.norm() / cfg.min_radius;
        let ahead = self.out.dot(&across) > 0.0 && next.out.dot(&across) < 0.0;
        (ahead && turn <= max_turn && wave <= MAX_WAVE).then(|| {
            let gap = if cfg.max_gap > 0.0 {
                gap / cfg.max_gap
            } else {
                0.0
            };
            (turn / max_turn).powi(2) + (wave / MAX_WAVE).powi(2) + gap
        })
    }
}

fn cross(a: Vec2f, b: Vec2f) -> f32 {
    a.x * b.y - a.y * b.x
}

/// The turn from `a` to `b`, positive from +x towards +y.
fn angle(a: Vec2f, b: Vec2f) -> f32 {
    cross(a, b).atan2(a.dot(&b))
}

/// End `2 e` is the one of edge `e` at its node `a`, and `2 e + 1` the one at `b`.
type EndId = usize;

impl ContourGraph {
    /// Join the edges through junctions and small gaps into chains that follow one boundary.
    ///
    /// Two edges are joined where each continues the other best: their ends lie within
    /// [`max_gap`](ChainConfig::max_gap), one line or one arc no tighter than
    /// [`min_radius`](ChainConfig::min_radius) passes through both, and the same side is bright.
    /// Of three edges at a junction at most two are joined, and the third ends there. Every edge
    /// is in exactly one chain, loops and edges under 4 px alone in theirs. The chains are
    /// ordered by their lowest edge, and each begins so that this edge runs forwards.
    ///
    /// **A chain is a proposal.** It can leave its boundary where another edge leaves at a small
    /// angle, above all where texture touches the boundary, and more often with a larger
    /// `max_gap`. Nothing in the chain marks such a join: its gap is often small and its turn
    /// slight. Check the shape instead, for example the residuals of a line or circle fitted to
    /// the points. A chain ends at a corner, and where the bright side changes.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] when `cfg` fails [`ChainConfig::validate`].
    pub fn chains(&self, cfg: &ChainConfig) -> Result<Vec<ContourChain>, Error> {
        cfg.validate()?;
        let best = self.best_continuations(cfg);
        // Joined only when both agree.
        let next: Vec<Option<EndId>> = best
            .iter()
            .enumerate()
            .map(|(k, b)| b.filter(|&m| best[m] == Some(k)))
            .collect();
        Ok(self.follow(&next))
    }

    fn end(&self, k: EndId) -> Option<&EdgeEnd> {
        self.edges[k / 2].ends[k % 2].as_ref()
    }

    /// For each end the one that continues it at the least cost.
    fn best_continuations(&self, cfg: &ChainConfig) -> Vec<Option<EndId>> {
        let count = 2 * self.edges.len();
        let cell = cfg.max_gap.max(1.0);
        let key = |p: Point2f| ((p.x / cell).floor() as i64, (p.y / cell).floor() as i64);
        let mut grid = BTreeMap::<(i64, i64), Vec<EndId>>::new();
        for k in 0..count {
            if let Some(e) = self.end(k) {
                grid.entry(key(e.p)).or_default().push(k);
            }
        }
        (0..count)
            .map(|k| {
                let end = self.end(k)?;
                let (x, y) = key(end.p);
                let mut best: Option<(f32, EndId)> = None;
                for (dx, dy) in (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (dx, dy))) {
                    let near = grid.get(&(x.saturating_add(dx), y.saturating_add(dy)));
                    for &m in near.into_iter().flatten() {
                        let Some(other) = self.end(m).filter(|_| m != k) else {
                            continue;
                        };
                        // An edge closes on itself only over a gap that is small against it.
                        if m / 2 == k / 2
                            && self.edges[k / 2].length < 3.0 * (other.p - end.p).norm()
                        {
                            continue;
                        }
                        // Ties go to the lower edge.
                        if let Some(c) = end.cost(other, cfg)
                            && best.is_none_or(|b| c.total_cmp(&b.0).then(m.cmp(&b.1)).is_lt())
                        {
                            best = Some((c, m));
                        }
                    }
                }
                best.map(|b| b.1)
            })
            .collect()
    }

    fn follow(&self, next: &[Option<EndId>]) -> Vec<ContourChain> {
        let mut used = vec![false; self.edges.len()];
        let mut chains = Vec::new();
        for e in 0..self.edges.len() {
            if used[e] {
                continue;
            }
            // Back to where the chain begins, or round to `e`. `enter` is the end by which an
            // edge is entered, and `enter ^ 1` the one by which it is left.
            let mut enter = 2 * e;
            let mut closing = false;
            while let Some(before) = next[enter] {
                enter = before ^ 1;
                if enter == 2 * e {
                    closing = true;
                    break;
                }
            }
            let gap = |a: EndId, b: EndId| match (self.end(a), self.end(b)) {
                (Some(a), Some(b)) => (b.p - a.p).norm(),
                _ => 0.0,
            };
            let mut chain = ContourChain {
                edges: Vec::new(),
                points: Vec::new(),
                closed: closing || self.edges[e].is_loop,
            };
            let first = enter;
            loop {
                let id = enter / 2;
                used[id] = true;
                let points = &self.edges[id].points;
                let shared = next[enter].is_some_and(|b| gap(b, enter) == 0.0);
                let (points, n) = (points.iter(), chain.points.len());
                let skip = usize::from(shared && n > 0);
                let reversed = enter % 2 == 1;
                chain.edges.push(ChainEdge {
                    id,
                    reversed,
                    start: n - skip,
                    gap: next[enter].map_or(0.0, |b| gap(b, enter)),
                });
                if reversed {
                    chain.points.extend(points.rev().skip(skip));
                } else {
                    chain.points.extend(points.skip(skip));
                }
                match next[enter ^ 1] {
                    Some(n) if n != first => enter = n,
                    _ => break,
                }
            }
            if chain.closed && chain.points.len() > 1 && chain.points.first() == chain.points.last()
            {
                chain.points.pop();
            }
            chains.push(chain);
        }
        chains
    }
}
