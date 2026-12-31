//! The stripe as the best path over all scan lines.
//!
//! Each line offers a few candidate pairs of edges, or nothing. A path takes at most one from each
//! line, in pieces. A piece earns 1 for each line it is on, or less where other edges as strong lie
//! about it. It pays for every deviation from a smooth course, and `min_lines` once. So it counts only
//! when it goes on smoothly for longer than that, and a line that no piece needs stays empty.
//!
//! The expected place on the next line follows from the slope that each candidate keeps from its own
//! best path. In everything else the search is exact. A path that was worse up to a candidate is not
//! looked at again, though its slope might have suited the lines after it.
//!
//! Ties go to the start of a new piece, then to the nearer line, then to the first candidate on it.

// Invariants 6 (scratch reused), 12 (explicit tie-breaks) and 20 (values add up in f64).

use std::ops::Range;

use vm_primitives::EdgePeak;

use super::pairing::Pair;

/// Distance from the expected centre that costs what a line earns, in pixels.
const JITTER: f32 = 1.5;
/// A pair further than this from the expected centre begins a new piece, in pixels.
const REACH: f32 = 4.0;
/// Change of width that costs what a line earns, in pixels.
const WIDTH_JITTER: f32 = 2.0;
/// The most that a change of strength costs. A stripe changes it at once where the surface does.
const STRENGTH_COST: f32 = 0.25;
/// Deviations that cost less than this together are noise, and cost nothing.
const FREE_COST: f32 = 0.3;
/// What a line without a pair costs within a piece, besides what it does not earn.
const GAP_COST: f64 = 0.5;
/// The slope from which on a piece pays most where it begins, what a line earns, and the steepest
/// possible there, in pixels per line.
const FIRST_SLOPE: f32 = 8.0;
const MAX_SLOPE: f32 = 32.0;
/// The share of what a line earns that decides between a brighter and a fainter stripe.
const BRIGHTER: f32 = 0.002;
/// The number of points that the slope is fitted to, once there are as many.
const SLOPE_POINTS: f32 = 6.0;
/// The number of points that the width and the strength are averaged over.
const SHAPE_POINTS: f32 = 4.0;

/// Noise gives many edges, and where only a part of the line is noisy a chain of 12 pairs that fit is
/// common. So a line earns less where edges about as strong lie about the pair. Edges within this
/// distance of it, in pixels, count as its rivals ...
const RIVAL_REACH: f32 = 100.0;
/// ... when they are this many times as strong as its weaker edge.
const RIVAL_STRENGTH: f32 = 0.7;
/// What a line earns less for each rival after the first two, and what it earns at least.
const RIVAL_COST: f32 = 0.125;
const LEAST_EARNED: f32 = 0.25;

/// A line that a piece passes over takes a pair this close to the course, in pixels, and at least this
/// many times as strong as the piece there.
const FILL_REACH: f32 = 1.5;
const FILL_STRENGTH: f32 = 0.3;

const NONE: u32 = u32::MAX;

/// A candidate and the best path that ends on it.
#[derive(Debug, Clone, Copy)]
struct Node {
    pair: Pair,
    line: u32,
    /// The candidate before it in its piece, or [`NONE`] where one begins.
    before: u32,
    /// The line on which its piece begins.
    begin: u32,
    value: f64,
    course: Course,
}

/// Where a piece goes: a straight line fitted to its last points, and their mean width and strength.
#[derive(Debug, Clone, Copy)]
struct Course {
    at: f32,
    slope: f32,
    width: f32,
    strength: f32,
    points: f32,
}

impl Course {
    fn start(pair: &Pair) -> Self {
        Self {
            at: pair.center,
            slope: 0.0,
            width: pair.width(),
            strength: pair.strength,
            points: 1.0,
        }
    }

    /// The centres within reach `lines` further on, and the expected one.
    fn ahead(&self, lines: f32) -> (f32, f32) {
        let reach = if self.points == 1.0 {
            MAX_SLOPE * lines
        } else {
            REACH
        };
        (self.at + self.slope * lines, reach)
    }

    /// What it costs to go on to `pair`, `d` pixels from the expected centre and `lines` further on.
    fn cost(&self, pair: &Pair, d: f32, lines: f32) -> f32 {
        let position = if self.points == 1.0 {
            (d.abs() / (FIRST_SLOPE * lines)).min(1.0)
        } else {
            (d / JITTER).powi(2)
        };
        let width = ((pair.width() - self.width) / WIDTH_JITTER).powi(2);
        let (a, b) = (pair.strength, self.strength);
        let strength = (a.max(b) / a.min(b) - 1.0).powi(2);
        (position + width + strength.min(STRENGTH_COST) - FREE_COST).max(0.0)
    }

    /// The course after it went on to `pair`, `lines` further on: least squares over all points up to
    /// [`SLOPE_POINTS`], and with fading weights after that.
    fn follow(&self, pair: &Pair, lines: f32) -> Self {
        let n = (self.points + 1.0).min(SLOPE_POINTS);
        let expected = self.at + self.slope * lines;
        let d = pair.center - expected;
        let mean = 1.0 / n.min(SHAPE_POINTS);
        Self {
            at: expected + d * (4.0 * n - 2.0) / (n * (n + 1.0)),
            slope: self.slope + d * 6.0 / (n * (n + 1.0)) / lines,
            width: self.width + mean * (pair.width() - self.width),
            strength: self.strength + mean * (pair.strength - self.strength),
            points: n,
        }
    }
}

/// The candidates of all lines so far, and the best path through them.
#[derive(Debug, Clone, Default)]
pub(super) struct Path {
    nodes: Vec<Node>,
    /// The first node of each line, and the end of the last.
    lines: Vec<u32>,
    /// The value of the best path up to each line, and the last node of its last piece.
    best: Vec<(f64, u32)>,
    /// What a piece costs once.
    enter: f64,
    /// The lines from which on a piece pays that in full, though the scan cuts it off.
    min_lines: usize,
    max_gap: usize,
}

impl Path {
    /// Begin a scan of `lines` lines. A piece needs `min_lines`, or half of a shorter scan, and may
    /// pass over `max_gap` in a row.
    pub(super) fn reset(&mut self, lines: usize, min_lines: usize, max_gap: usize) {
        self.nodes.clear();
        self.lines.clear();
        self.lines.push(0);
        self.best.clear();
        let least = min_lines.min(lines.div_ceil(2)).max(1);
        // So that exactly `least` are worth it.
        self.enter = least as f64 - 0.5;
        // A short scan has asked for less already.
        self.min_lines = if least < min_lines { 0 } else { least };
        // Beyond this a new piece costs less.
        self.max_gap = max_gap.min((self.enter / GAP_COST) as usize);
    }

    fn nodes_of(&self, line: usize) -> Range<usize> {
        self.lines[line] as usize..self.lines[line + 1] as usize
    }

    /// Add a line with its candidates, sorted by centre, and all its edges.
    pub(super) fn push(&mut self, candidates: &[Pair], edges: &[EdgePeak]) {
        let line = self.lines.len() - 1;
        let (idle, idle_end) = self.best.last().copied().unwrap_or((0.0, NONE));
        let first = self.nodes.len();
        self.nodes.extend(candidates.iter().map(|pair| Node {
            pair: *pair,
            line: line as u32,
            before: NONE,
            begin: line as u32,
            value: idle - self.enter,
            course: Course::start(pair),
        }));

        for gap in 0..line.min(self.max_gap + 1) {
            let lines = (gap + 1) as f32;
            for j in self.nodes_of(line - 1 - gap) {
                let prev = self.nodes[j];
                let (expected, reach) = prev.course.ahead(lines);
                let value = prev.value - GAP_COST * gap as f64;
                if value <= idle - self.enter {
                    // A new piece is worth as much.
                    continue;
                }
                let from = candidates.partition_point(|p| p.center < expected - reach);
                for (i, pair) in candidates.iter().enumerate().skip(from) {
                    let d = pair.center - expected;
                    if d > reach {
                        break;
                    }
                    let value = value - f64::from(prev.course.cost(pair, d, lines));
                    let node = &mut self.nodes[first + i];
                    if value > node.value {
                        (node.value, node.before) = (value, j as u32);
                    }
                }
            }
        }

        let strongest = candidates.iter().fold(0.0f32, |m, p| m.max(p.strength));
        let mut best = (idle, idle_end);
        for (i, pair) in (first..).zip(candidates) {
            let before = self.nodes[i].before;
            if before != NONE {
                let prev = &self.nodes[before as usize];
                let lines = line as f32 - prev.line as f32;
                let (begin, course) = (prev.begin, prev.course.follow(pair, lines));
                (self.nodes[i].begin, self.nodes[i].course) = (begin, course);
            }
            let fainter = BRIGHTER * (1.0 - pair.strength / strongest);
            self.nodes[i].value += f64::from(earned(pair, edges) - fainter);
            if self.nodes[i].value > best.0 {
                best = (self.nodes[i].value, i as u32);
            }
        }
        self.best.push(best);
        self.lines.push(self.nodes.len() as u32);
    }

    /// Call `found` with every line that has a stripe, and its pair.
    ///
    /// The first and the last line cut off pieces. Where no other piece is, one of fewer than
    /// `min_lines` lines that touches them is enough when it is worth half of a whole one.
    pub(super) fn trace(&self, mut found: impl FnMut(usize, &Pair)) {
        let mut lines = self.best.len();
        let Some(&(_, end)) = self.best.last() else {
            return;
        };
        // Where the last whole piece ends, and where the first piece of all begins.
        let whole = if end == NONE {
            0
        } else {
            self.nodes[end as usize].line + 1
        };
        let mut first = lines as u32;
        let last_line = self.nodes_of(lines - 1);
        if let Some(cut) = self.best_cut(last_line, |n| n.begin >= whole) {
            first = cut.begin;
            self.trace_piece(cut, &mut found);
        }
        while let Some(&(_, end)) = self.best[..lines].last()
            && end != NONE
        {
            let node = &self.nodes[end as usize];
            first = node.begin;
            lines = first as usize;
            self.trace_piece(node, &mut found);
        }
        let before = 0..self.lines[first as usize] as usize;
        if let Some(cut) = self.best_cut(before, |n| n.begin == 0) {
            self.trace_piece(cut, &mut found);
        }
    }

    /// The best of the `nodes` that `fits` and end a short piece worth half of a whole one.
    fn best_cut(&self, nodes: Range<usize>, fits: impl Fn(&Node) -> bool) -> Option<&Node> {
        let worth = |n: &Node| {
            let before = (n.begin as usize).checked_sub(1);
            n.value - before.map_or(0.0, |line| self.best[line].0) + self.enter
        };
        self.nodes[nodes]
            .iter()
            .filter(|n| ((n.line - n.begin) as usize) + 1 < self.min_lines)
            .filter(|n| fits(n) && worth(n) > 0.5 * self.enter)
            // The first of equals.
            .min_by(|a, b| worth(b).total_cmp(&worth(a)))
    }

    /// Call `found` with every line of the piece that ends on `node`, from the last to the first.
    fn trace_piece<'a>(&'a self, mut node: &'a Node, found: &mut impl FnMut(usize, &Pair)) {
        found(node.line as usize, &node.pair);
        while node.before != NONE {
            let before = &self.nodes[node.before as usize];
            for line in (before.line + 1..node.line).rev() {
                if let Some(pair) = self.between(before, node, line) {
                    found(line as usize, pair);
                }
            }
            node = before;
            found(node.line as usize, &node.pair);
        }
    }

    /// The pair on `line`, which a piece passes over between two of its nodes, that fits its course
    /// best.
    fn between(&self, first: &Node, last: &Node, line: u32) -> Option<&Pair> {
        let t = (line - first.line) as f32 / (last.line - first.line) as f32;
        let mix = |a: f32, b: f32| a + t * (b - a);
        let (a, b) = (&first.pair, &last.pair);
        let (center, width) = (mix(a.center, b.center), mix(a.width(), b.width()));
        let least = FILL_STRENGTH * mix(a.strength, b.strength);
        let misfit = |p: &Pair| (p.center - center).powi(2) + (p.width() - width).powi(2);
        self.nodes[self.nodes_of(line as usize)]
            .iter()
            .map(|n| &n.pair)
            .filter(|p| (p.center - center).abs() <= FILL_REACH && p.strength >= least)
            .min_by(|a, b| misfit(a).total_cmp(&misfit(b)))
    }
}

/// What a line earns with `pair`, given all its `edges`: less where many are as strong.
fn earned(pair: &Pair, edges: &[EdgePeak]) -> f32 {
    // `Pair::strength` is twice that of the weaker edge.
    let least = 0.5 * RIVAL_STRENGTH * pair.strength;
    let enough = 2 + 2 + ((1.0 - LEAST_EARNED) / RIVAL_COST) as usize;
    let from = edges.partition_point(|e| e.x < pair.center - RIVAL_REACH);
    let strong = edges[from..]
        .iter()
        .take_while(|e| e.x <= pair.center + RIVAL_REACH)
        .filter(|e| e.strength >= least)
        .take(enough)
        .count();
    // The two edges of the pair and two rivals cost nothing.
    1.0 - RIVAL_COST * strong.saturating_sub(4) as f32
}
