//! The stripe as the best path over all scan lines.
//!
//! Each line offers a few candidate pairs of edges, or nothing. A path takes at most one from each
//! line, in pieces. A piece earns 1 for each line it is on, or less where other edges as strong lie
//! about it, or where a brighter pair is on the line that was there before. It pays for every
//! deviation from a smooth course, and `min_lines` once. So it counts only when it goes on for longer
//! than that, and a line that no piece needs stays empty.
//!
//! A step or a kink does not end a piece. Its course may begin again at any candidate, for a price
//! that grows with the jump. The price is more than a line earns, so that noise does not make a chain
//! of jumps, and a new piece limits it.
//!
//! The expected place on the next line follows from the slope that each candidate keeps from its own
//! best path. A candidate keeps two of them, one that goes on and one that begins again there. In
//! everything else the search is exact. Another path that was worse up to a candidate is not looked at
//! again, though its slope might have suited the lines after it.
//!
//! Ties go to the start of a new piece, then to the nearer line, then to the first candidate on it.

// Invariants 6 (scratch reused), 12 (explicit tie-breaks) and 20 (values add up in f64).

use std::ops::Range;

use vm_primitives::EdgePeak;

use super::pairing::Pair;

/// The edges of a wide stripe lie on flat flanks, where noise moves them by a share of the width. All
/// tolerances in pixels are for stripes up to this width, in pixels, and grow with it from there.
const NARROW: f32 = 7.5;
/// Distance from the expected centre that costs what a line earns, in pixels.
const JITTER: f32 = 1.5;
/// A pair further than this from the expected centre does not go on with the course, in pixels.
const REACH: f32 = 4.0;
/// Change of width that costs what a line earns, in pixels.
const WIDTH_JITTER: f32 = 2.0;
/// The most that a change of strength costs. A stripe changes it at once where the surface does.
const STRENGTH_COST: f32 = 0.75;
/// Deviations that cost less than this together are noise ...
const FREE_COST: f32 = 0.5;
/// ... and cost only this share, which decides between pairs of the same light.
const NOISE_COST: f32 = 0.3;
/// What it costs to begin the course again, for each pixel of the jump, and for each factor of e in
/// strength.
const AGAIN_COST: f32 = 2.0;
const JUMP_COST: f32 = 0.1;
const CHANGE_COST: f32 = 4.0;
/// What a line without a pair costs within a piece, besides what it does not earn.
const GAP_COST: f64 = 0.5;
/// The slope from which on a piece pays most where it begins, what a line earns, and the steepest
/// possible there, in pixels per line.
const FIRST_SLOPE: f32 = 8.0;
const MAX_SLOPE: f32 = 32.0;
/// What a line earns less when another pair on it is stronger by [`FAINT`] or more, and in proportion
/// below that. On a short scan it is more, so that over all lines it comes to half of what a piece pays.
///
/// Only light that was there first counts, or on the same line. A reflection that comes later may be
/// much brighter than the stripe. Light that comes back after a dark stretch is not new.
const FAINT_COST: f32 = 0.25;
const FAINT: f32 = 0.3;
/// What a line earns less when light on it was there before, for half of what a piece needs or longer. Else on a
/// long scan the noise of the pairs would decide.
const LATER_COST: f32 = 0.05;
/// Pairs on a common course are the same light when the fainter has this share of the strength of the
/// other.
const SAME_LIGHT: f32 = 0.3;
/// What it earns less when a pair that overlaps this one, so another choice of edges on the same
/// light, is much stronger. In proportion again.
const BLUR_COST: f32 = 2.0;
/// The number of points that the slope is fitted to, once there are as many.
const SLOPE_POINTS: f32 = 6.0;
/// The number of points that the width and the strength are averaged over.
const SHAPE_POINTS: f32 = 4.0;

/// Noise gives many edges, and where only a part of the line is noisy a chain of 12 pairs that fit is
/// common. So a line earns less where edges about as strong lie about the pair. Edges within this
/// distance of it, in pixels, count as its rivals ...
const RIVAL_REACH: f32 = 100.0;
/// ... when they are this many times as strong as its weaker edge ...
const RIVAL_STRENGTH: f32 = 0.7;
/// ... and further than this many widths from both its edges. Nearer ones are on its own flanks.
const OWN_FLANK: f32 = 0.5;
/// What a line earns less for each rival after the first two, and what it earns at least.
const RIVAL_COST: f32 = 0.125;
const LEAST_EARNED: f32 = 0.25;

/// A line that a piece passes over takes a pair this close to the course, in pixels, and at least this
/// many times as strong as the piece there. At a jump it also has to have the width of one side, to
/// this many pixels: a pair of both sides lies between them.
const FILL_REACH: f32 = 1.5;
const FILL_STRENGTH: f32 = 0.3;
const FILL_WIDTH: f32 = 1.0;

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
    /// What its line earned of that.
    earned: f64,
    /// The line on which its light was first seen, over all paths that follow it.
    seen: u32,
    /// Whether a later line has the same light, near where its course goes.
    goes_on: bool,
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
    /// Whether it began again at its last point, within a piece.
    again: bool,
}

/// How many times larger than for a narrow stripe the tolerances are.
fn tolerance(width: f32) -> f32 {
    (width / NARROW).max(1.0)
}

impl Course {
    fn start(pair: &Pair, again: bool) -> Self {
        Self {
            at: pair.center,
            slope: 0.0,
            width: pair.width(),
            strength: pair.strength,
            points: 1.0,
            again,
        }
    }

    /// The centres within reach `lines` further on, and the expected one.
    fn ahead(&self, lines: f32) -> (f32, f32) {
        let reach = if self.points == 1.0 {
            MAX_SLOPE * lines
        } else {
            REACH * tolerance(self.width)
        };
        (self.at + self.slope * lines, reach)
    }

    /// What it costs to go on to `pair`, `d` pixels from the expected centre and `lines` further on.
    fn cost(&self, pair: &Pair, d: f32, lines: f32) -> f32 {
        let scale = tolerance(self.width);
        let position = if self.again {
            // Otherwise a jump would be cheaper in two steps.
            JUMP_COST * d.abs() / scale
        } else if self.points == 1.0 {
            (d.abs() / (FIRST_SLOPE * lines)).min(1.0)
        } else {
            (d / (JITTER * scale)).powi(2)
        };
        // Of two flat flanks each moves on its own, so the width needs more room still.
        let room = WIDTH_JITTER * scale * scale.sqrt();
        let width = ((pair.width() - self.width) / room).powi(2);
        let strength = if self.again && !self.is_same_light(pair) {
            // Nor would two steps be a cheaper way to other light.
            self.change_cost(pair)
        } else {
            let (a, b) = (pair.strength, self.strength);
            (a.max(b) / a.min(b) - 1.0).powi(2).min(STRENGTH_COST)
        };
        let shape = position + width;
        (shape + strength - FREE_COST).max(NOISE_COST * shape.min(1.0))
    }

    fn is_same_light(&self, pair: &Pair) -> bool {
        let (a, b) = (pair.strength, self.strength);
        a.min(b) >= SAME_LIGHT * a.max(b)
    }

    /// What the change of strength costs where the course begins again at `pair`.
    fn change_cost(&self, pair: &Pair) -> f32 {
        CHANGE_COST * (pair.strength / self.strength).ln().abs()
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
            again: false,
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
    /// For each candidate of a line, the value of the best path whose course begins again there, and
    /// the node before.
    again: Vec<(f64, u32)>,
    /// The strongest light that ended: the lines on which it was first and last seen, and its course.
    ended: Option<(u32, u32, Course)>,
    /// What a piece costs once.
    enter: f64,
    /// What the faintest candidates of a line earn less.
    faint_cost: f32,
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
        self.ended = None;
        let least = min_lines.min(lines.div_ceil(2)).max(1);
        // So that exactly `least` are worth it.
        self.enter = least as f64 - 0.5;
        self.faint_cost = FAINT_COST.max(0.5 * self.enter as f32 / lines as f32);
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
        // What a new piece is worth before it earns.
        let new = idle - self.enter;
        let first = self.nodes.len();
        self.nodes.extend(candidates.iter().map(|pair| Node {
            pair: *pair,
            line: line as u32,
            before: NONE,
            begin: line as u32,
            value: new,
            earned: 0.0,
            seen: line as u32,
            goes_on: false,
            course: Course::start(pair, false),
        }));
        self.again.clear();
        self.again.resize(candidates.len(), (new, NONE));

        for gap in 0..line.min(self.max_gap + 1) {
            let lines = (gap + 1) as f32;
            for j in self.nodes_of(line - 1 - gap) {
                let prev = &self.nodes[j];
                let value = prev.value - GAP_COST * gap as f64;
                if value <= new {
                    continue;
                }
                let (expected, reach) = prev.course.ahead(lines);
                let (course, at, seen) = (prev.course, prev.pair, prev.seen);
                let mut goes_on = prev.goes_on;
                let close = REACH * tolerance(at.width());
                for (i, pair, d) in near(candidates, expected, reach) {
                    let cost = course.cost(pair, d, lines);
                    let value = value - f64::from(cost);
                    let node = &mut self.nodes[first + i];
                    if d.abs() <= close && cost < 1.0 && course.is_same_light(pair) {
                        goes_on = true;
                        node.seen = node.seen.min(seen);
                    }
                    if value > node.value {
                        (node.value, node.before) = (value, j as u32);
                    }
                }
                self.nodes[j].goes_on = goes_on;
                let value = value - f64::from(AGAIN_COST);
                if value <= new {
                    continue;
                }
                let jump_cost = JUMP_COST / tolerance(at.width());
                let reach = (value - new) as f32 / jump_cost;
                for (i, pair, d) in near(candidates, at.center, reach) {
                    let cost = jump_cost * d.abs() + course.change_cost(pair);
                    let value = value - f64::from(cost);
                    if value > self.again[i].0 {
                        self.again[i] = (value, j as u32);
                    }
                }
            }
        }

        // Light of which no line within reach has more has ended. It may come back anywhere.
        if line > self.max_gap + 1 {
            for node in &self.nodes[self.nodes_of(line - self.max_gap - 2)] {
                let is_piece = f64::from(node.line - node.seen) >= self.enter;
                let counts_more = self.ended.is_none_or(|(seen, _, course)| {
                    if course.is_same_light(&node.pair) {
                        node.seen < seen
                    } else {
                        node.course.strength > course.strength
                    }
                });
                if !node.goes_on && is_piece && counts_more && !self.is_still_there(node) {
                    self.ended = Some((node.seen, node.line, node.course));
                }
            }
        }
        // Light that ends where the course begins again has moved there, unless that was lit before.
        for (node, &(_, before)) in (first..).zip(&self.again) {
            if before != NONE {
                let before = self.nodes[before as usize];
                if !before.goes_on
                    && self.nodes[node].seen > before.line
                    && !self.is_still_there(&before)
                {
                    self.nodes[node].seen = before.seen;
                }
            }
        }
        let mut best = (idle, idle_end);
        for (i, pair) in candidates.iter().enumerate() {
            let node = first + i;
            let seen = self.first_seen(&self.nodes[node]);
            let strongest = self.nodes[first..first + candidates.len()]
                .iter()
                .filter(|n| self.first_seen(n) <= seen)
                .fold(0.0f32, |m, n| m.max(n.pair.strength));
            let faint = ((1.0 - pair.strength / strongest) / FAINT).min(1.0);
            let came_later = self.nodes[first..first + candidates.len()].iter().any(|n| {
                let apart = n.pair.center - pair.center;
                f64::from(self.first_seen(n)) + 0.5 * self.enter <= f64::from(seen)
                    && 2.0 * apart.abs() > n.pair.width() + pair.width()
            });
            let less = self.faint_cost * faint + if came_later { LATER_COST } else { 0.0 };
            let earned = f64::from(earned(pair, candidates, edges) - less);
            let before = self.nodes[node].before;
            if before != NONE {
                let prev = &self.nodes[before as usize];
                let lines = line as f32 - prev.line as f32;
                let (begin, course) = (prev.begin, prev.course.follow(pair, lines));
                (self.nodes[node].begin, self.nodes[node].course) = (begin, course);
            }
            let mut ends = [Some(node), None];
            let (value, before) = self.again[i];
            if before != NONE {
                let again = Node {
                    before,
                    begin: self.nodes[before as usize].begin,
                    value,
                    course: Course::start(pair, true),
                    ..self.nodes[node]
                };
                if self.nodes[node].before == NONE {
                    self.nodes[node] = again;
                } else {
                    ends[1] = Some(self.nodes.len());
                    self.nodes.push(again);
                }
            }
            for end in ends.into_iter().flatten() {
                let node = &mut self.nodes[end];
                node.value += earned;
                node.earned = earned;
                if node.value > best.0 {
                    best = (node.value, end as u32);
                }
            }
        }
        self.best.push(best);
        self.lines.push(self.nodes.len() as u32);
    }

    /// The line on which the light of `node` was first seen, before a dark stretch if it may have come
    /// back. It is not kept in the node: noise would hand it on.
    fn first_seen(&self, node: &Node) -> u32 {
        match self.ended {
            Some((seen, last, course)) if node.seen > last && course.is_same_light(&node.pair) => {
                seen
            }
            _ => node.seen,
        }
    }

    /// Whether a line within reach has the light of `node` near it or where its course goes, or light as old
    /// and as strong anywhere. Then `node` is a stray pair beside light that goes on.
    fn is_still_there(&self, node: &Node) -> bool {
        let next = node.line as usize + 1;
        let end = self.lines.get(next + self.max_gap + 1);
        let end = end.map_or(self.nodes.len(), |&end| end as usize);
        self.nodes[self.lines[next] as usize..end]
            .iter()
            .any(|later| {
                let (expected, _) = node.course.ahead((later.line - node.line) as f32);
                let near = node.pair.width() + REACH * tolerance(node.pair.width());
                let at = later.pair.center;
                let is_near = (at - expected).abs().min((at - node.pair.center).abs()) <= near;
                is_near && node.course.is_same_light(&later.pair)
                    || later.seen <= node.seen && later.course.strength >= node.course.strength
            })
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
        if let Some((cut, begin)) = self.best_cut(last_line, |line| line >= whole) {
            first = begin;
            self.trace_piece(cut, begin, &mut found);
        }
        while let Some(&(_, end)) = self.best[..lines].last()
            && end != NONE
        {
            let node = &self.nodes[end as usize];
            first = node.begin;
            lines = first as usize;
            self.trace_piece(node, first, &mut found);
        }
        let before = 0..self.lines[first as usize] as usize;
        if let Some((cut, begin)) = self.best_cut(before, |line| line == 0) {
            self.trace_piece(cut, begin, &mut found);
        }
    }

    /// The best of the `nodes` that end a short piece worth half of a whole one, and the line on which
    /// that piece begins. `fits` tells whether it may begin there.
    ///
    /// Such a piece also begins where the course of a longer one does so again: noise may lead up to
    /// it from the piece before.
    fn best_cut(&self, nodes: Range<usize>, fits: impl Fn(u32) -> bool) -> Option<(&Node, u32)> {
        let mut best = (0.5 * self.enter, None);
        for node in &self.nodes[nodes] {
            let mut first = node;
            loop {
                let worth = node.value - (first.value - first.earned);
                let is_short = ((node.line - first.line) as usize) + 1 < self.min_lines;
                if !is_short {
                    break;
                }
                if (first.course.again || first.before == NONE)
                    && fits(first.line)
                    && worth > best.0
                {
                    best = (worth, Some((node, first.line)));
                }
                if first.before == NONE {
                    break;
                }
                first = &self.nodes[first.before as usize];
            }
        }
        best.1
    }

    /// Call `found` with every line of the piece that ends on `node`, from the last to `begin`.
    fn trace_piece<'a>(
        &'a self,
        mut node: &'a Node,
        begin: u32,
        found: &mut impl FnMut(usize, &Pair),
    ) {
        found(node.line as usize, &node.pair);
        while node.line > begin {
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

    /// The pair on `line`, which a piece passes over between two of its nodes, that fits the piece
    /// there: on a course the place between the two, and where it jumps one side or the other.
    fn between(&self, first: &Node, last: &Node, line: u32) -> Option<&Pair> {
        let t = (line - first.line) as f32 / (last.line - first.line) as f32;
        let mix = |a: f32, b: f32| a + t * (b - a);
        let (a, b) = (&first.pair, &last.pair);
        let side = |p: &Pair| (p.center, p.width(), p.strength);
        let middle = (
            mix(a.center, b.center),
            mix(a.width(), b.width()),
            mix(a.strength, b.strength),
        );
        let jumps = first.course.again || last.course.again;
        let places = if jumps {
            [side(a), side(b)]
        } else {
            [middle; 2]
        };
        // The square of the distance from the nearer place, in pixels of position and width.
        let misfit = |p: &Pair| {
            let off = places.iter().filter_map(|&(center, width, strength)| {
                let (d, w) = (p.center - center, p.width() - width);
                let fits = d.abs() <= FILL_REACH && p.strength >= FILL_STRENGTH * strength;
                (fits && (!jumps || w.abs() <= FILL_WIDTH)).then_some(d * d + w * w)
            });
            off.min_by(f32::total_cmp)
        };
        self.nodes[self.nodes_of(line as usize)]
            .iter()
            .filter_map(|n| Some((misfit(&n.pair)?, &n.pair)))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, pair)| pair)
    }
}

/// The `candidates` within `reach` of `center`, with their indices and the distances from it.
fn near(candidates: &[Pair], center: f32, reach: f32) -> impl Iterator<Item = (usize, &Pair, f32)> {
    let from = candidates.partition_point(|p| p.center < center - reach);
    candidates[from..]
        .iter()
        .enumerate()
        .map(move |(i, p)| (from + i, p, p.center - center))
        .take_while(move |&(_, _, d)| d <= reach)
}

/// What a line earns with `pair`: less where many `edges` are as strong, or where another of the
/// `candidates` has stronger edges on the same light.
fn earned(pair: &Pair, candidates: &[Pair], edges: &[EdgePeak]) -> f32 {
    let overlaps = |p: &&Pair| p.left < pair.right && pair.left < p.right;
    let same_light = candidates
        .iter()
        .filter(overlaps)
        .fold(0.0f32, |m, p| m.max(p.strength));
    let blur = 1.0 - pair.strength / same_light;

    let least = 0.5 * RIVAL_STRENGTH * pair.strength;
    let own = OWN_FLANK * pair.width();
    let is_own = |x: f32| (x - pair.left).abs() <= own || (x - pair.right).abs() <= own;
    let from = edges.partition_point(|e| e.x < pair.center - RIVAL_REACH);
    // More rivals than this cost no more.
    let enough = 2 + ((1.0 - LEAST_EARNED) / RIVAL_COST) as usize;
    let strong = edges[from..]
        .iter()
        .take_while(|e| e.x <= pair.center + RIVAL_REACH)
        .filter(|e| e.strength >= least && !is_own(e.x))
        .take(enough)
        .count();
    // Two rivals cost nothing.
    1.0 - RIVAL_COST * strong.saturating_sub(2) as f32 - BLUR_COST * blur
}
