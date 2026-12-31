//! Where a contour is cut into pieces: all pieces of a contour are chosen together, at the
//! least total cost.

use std::f64::consts::TAU;

use vm_primitives::{Circle2f, Point2f, Vec2f, wrap_angle};

use super::moments::{Central, Moments, Round, between};
use super::settle::settle;

/// What describes a stretch of the contour.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Line,
    Arc,
    Nothing,
}

/// The points `start..end`. On a closed contour `end` may pass its number of points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Stretch {
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) kind: Kind,
}

/// What [`Path::model`] finds.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Fits {
    /// The kind and its cost.
    As(Kind, f64),
    No,
    /// Nor will the stretch when more points follow: it is off by more than twice the limits.
    Never,
}

impl Fits {
    fn cost(self) -> Option<f64> {
        match self {
            Self::As(_, cost) => Some(cost),
            _ => None,
        }
    }
}

/// The limits of a piece, in the unit of the points.
#[derive(Debug, Clone, Copy)]
pub(super) struct Limits {
    pub(super) line_dev: f64,
    pub(super) arc_dev: f64,
    pub(super) min_points: usize,
    pub(super) max_radius: f64,
    pub(super) min_sweep: f64,
}

impl Limits {
    /// The fewest points of a piece while the breaks are searched. A rounded corner of fewer points
    /// than a piece may have is found as the short arc that it is; [`Path::kind`] refuses it later.
    pub(super) fn fewest(&self, kind: Kind) -> usize {
        match kind {
            Kind::Nothing => 0,
            Kind::Line => self.min_points.max(2),
            Kind::Arc => ARC_POINTS,
        }
    }

    /// The smallest scale of a deviation that matters.
    fn finest(&self) -> f64 {
        let positive = |v: f64| if v > 0.0 { v } else { f64::INFINITY };
        positive(self.line_dev).min(positive(self.arc_dev))
    }

    /// The circle by which the points were found to be an arc.
    pub(super) fn circle(&self, pts: &[Point2f]) -> Option<Circle2f> {
        let mut m = Moments::default();
        for &p in pts {
            m.add(between(pts[0], p));
        }
        let round = m.central().circle()?;
        let [x, y] = round.center.map(|v| v as f32);
        Some(Circle2f {
            center: pts[0] + Vec2f::new(x, y),
            radius: round.radius as f32,
        })
    }

    pub(super) fn largest(&self) -> f64 {
        self.line_dev.max(self.arc_dev)
    }
}

/// Cost of a line and of an arc beside the squares of their points, in units of the points'
/// variance. A piece is worth its price when it lowers the squares by more. An arc has one number
/// more to fit, so noise alone makes it better than a line by 1 on average.
const LINE_PRICE: f64 = 20.0;
const ARC_PRICE: f64 = 23.0;
/// Two models in place of one count as evidence of a break when they lower the squares by this
/// much, and by an rms of this share of the limits over the window. Real edges are never quite
/// straight, and a bend this low is no corner.
const EVIDENCE: f64 = 9.0;
const VISIBLE: f64 = 0.3;
/// The standard deviation of a point is at least this share of the limits.
const STEADY: f64 = 0.1;
/// A window of points bends sharply when their squares about a line are this share of their
/// spread along it: its two halves turn by 70 degrees.
const SHARP: f64 = 0.12;
/// Points at each end of a side that a detector may bend towards a sharp corner, and by how much
/// an arc must lower the squares of the others.
const ROUNDED: usize = 2;
const STRAIGHT: f64 = 0.5;
/// The fewest points of an arc.
const ARC_POINTS: usize = 5;
/// Points of the shortest window that is looked at on either side of a break.
const SHORTEST: usize = 4;

pub(super) struct Path<'a> {
    pub(super) pts: &'a [Point2f],
    /// The points in `f64`, whose differences are exact. A closed contour is here three times
    /// over, so that no stretch or its neighbour runs past the end.
    xy: Vec<[f64; 2]>,
    pub(super) closed: bool,
    pub(super) limits: Limits,
    /// 1 / σ² of a point.
    weight: f64,
    /// Cost of one point that no piece describes.
    left_out: f64,
}

impl<'a> Path<'a> {
    /// The pieces of a contour without a point that is not finite, in order, each point in one.
    pub(super) fn cut(pts: &'a [Point2f], closed: bool, limits: Limits) -> (Self, Vec<Stretch>) {
        let n = pts.len();
        let rounds = if closed { 3 } else { 1 };
        let one = pts.iter().map(|p| [f64::from(p.x), f64::from(p.y)]);
        let mut xy = Vec::with_capacity(rounds * n);
        for _ in 0..rounds {
            xy.extend(one.clone());
        }
        let mut path = Self {
            pts,
            xy,
            closed,
            limits,
            weight: 0.0,
            left_out: 0.0,
        };
        if n < limits.min_points.max(2) {
            return (
                path,
                vec![Stretch {
                    start: 0,
                    end: n,
                    kind: Kind::Nothing,
                }],
            );
        }
        let quarter = path.windows();
        path.scale(&quarter);
        let mut nodes = path.candidates(quarter);
        let round = path.whole_round();
        if closed && (nodes.len() < 2 || round.is_some()) {
            path.spread_nodes(&mut nodes);
        }
        path.split_failures(&mut nodes);
        let (cost, mut cuts) = path.cheapest(&nodes);
        if round.is_some_and(|c| c <= cost) {
            return (
                path,
                vec![Stretch {
                    start: 0,
                    end: n,
                    kind: Kind::Arc,
                }],
            );
        }
        settle(&path, &mut cuts);
        let stretches = path.stretches(&cuts);
        (path, stretches)
    }

    pub(super) fn at(&self, i: usize) -> Point2f {
        self.pts[i % self.pts.len()]
    }

    pub(super) fn between(&self, i: usize, j: usize) -> [f64; 2] {
        let ([x, y], [u, v]) = (self.xy[i], self.xy[j]);
        [u - x, v - y]
    }

    /// Sums over `a..b`, about point `origin`.
    pub(super) fn sum(&self, a: usize, b: usize, origin: usize) -> Moments {
        let mut m = Moments::default();
        if a == b {
            return m;
        }
        let [x0, y0] = self.xy[origin];
        for &[x, y] in &self.xy[a..b] {
            m.add([x - x0, y - y0]);
        }
        m
    }

    /// Sums over the [`SHORTEST`] points from each index on, about the first of them.
    fn windows(&self) -> Vec<Moments> {
        let n = self.pts.len();
        let count = if self.closed {
            n
        } else {
            (n + 1).saturating_sub(SHORTEST)
        };
        if n < SHORTEST {
            return Vec::new();
        }
        (0..count).map(|i| self.sum(i, i + SHORTEST, i)).collect()
    }

    /// Windows of `2 w` points from those of `w`.
    fn doubled(&self, half: &[Moments], w: usize) -> Vec<Moments> {
        let n = self.pts.len();
        if 2 * w > n {
            return Vec::new();
        }
        let count = if self.closed { n } else { n + 1 - 2 * w };
        (0..count)
            .map(|i| {
                let k = if i + w < n { i + w } else { i + w - n };
                half[i].with(&half[k], self.between(i, i + w))
            })
            .collect()
    }

    /// Set the costs from the scatter of the points about the best arc of 8 neighbours. Its
    /// median ignores the corners.
    fn scale(&mut self, quarter: &[Moments]) {
        let mut scatter: Vec<f64> = self
            .doubled(quarter, SHORTEST)
            .iter()
            .map(|m| {
                let c = m.central();
                c.circle().map_or(c.line_ssr(), |r| r.ssr)
            })
            .collect();
        let middle = scatter.len() / 2;
        // Of 8 points and 3 parameters, 5 squares are left, whose median is 4.35.
        let noise = if scatter.is_empty() {
            0.0
        } else {
            *scatter.select_nth_unstable_by(middle, f64::total_cmp).1 / 4.35
        };
        let finest = self.limits.finest();
        let floor = if finest.is_finite() {
            STEADY * finest
        } else {
            0.0
        };
        let rounding = self
            .pts
            .iter()
            .fold(0.0f32, |m, p| m.max(p.x.abs()).max(p.y.abs()));
        let rounding = f64::from(rounding) * f64::from(f32::EPSILON);
        let sigma2 = noise.max(floor * floor).max(rounding * rounding).max(1e-60);
        self.weight = 1.0 / sigma2;
        self.left_out = (self.limits.largest().powi(2) / sigma2).clamp(9.0, 1e9);
    }

    /// The best circle, if it may describe an arc by its radius and its rough sweep.
    fn round(&self, c: &Central) -> Option<Round> {
        let round = c.circle().filter(|r| r.radius <= self.limits.max_radius)?;
        // The points of a short arc spread by chord²/12.
        ((12.0 * c.spread()).sqrt() >= self.limits.min_sweep * round.radius).then_some(round)
    }

    /// Weighted squares about the best model of a window. The line's when they are at most
    /// `enough`.
    fn misfit(&self, m: &Moments, enough: f64) -> f64 {
        let c = m.central();
        let line = self.weight * c.line_ssr();
        if line <= enough {
            return line;
        }
        self.round(&c)
            .map_or(line, |r| line.min(self.weight * r.ssr))
    }

    /// Indices where two models describe the windows on both sides much better than one does, at
    /// any window length: the point there begins a piece. In ascending order; an open contour's
    /// ends are among them.
    fn candidates(&self, mut half: Vec<Moments>) -> Vec<usize> {
        let n = self.pts.len();
        let mut found = Vec::new();
        let mut w = SHORTEST;
        let mut gain = vec![0.0f64; n];
        loop {
            let whole = self.doubled(&half, w);
            if whole.is_empty() {
                break;
            }
            if w == SHORTEST {
                self.sharp(&half, &whole, &mut found);
            }
            gain.fill(0.0);
            let enough = EVIDENCE
                .max(2.0 * w as f64 * self.weight * (VISIBLE * self.limits.finest()).powi(2));
            for (i, m) in whole.iter().enumerate() {
                let one = self.misfit(m, enough);
                if one > enough {
                    let k = if i + w < n { i + w } else { i + w - n };
                    let two = self.misfit(&half[i], 0.5) + self.misfit(&half[k], 0.5);
                    gain[k] = one - two;
                }
            }
            let reach = w / 2;
            for i in 0..n {
                let g = gain[i];
                if g <= enough {
                    continue;
                }
                let higher = |k: usize, tie: bool| gain[k] > g || (tie && gain[k] == g);
                let beaten = (1..=reach).any(|d| {
                    if self.closed {
                        higher((i + d) % n, false) || higher((i + n - d) % n, true)
                    } else {
                        (i + d < n && higher(i + d, false)) || (i >= d && higher(i - d, true))
                    }
                });
                if !beaten {
                    found.push(i);
                }
            }
            half = whole;
            w *= 2;
        }
        if !self.closed {
            found.extend([0, n]);
        }
        found.sort_unstable();
        found.dedup();
        found
    }

    /// The points at which short windows bend most, by [`SHARP`] or more. Beside a sharp corner
    /// other places have more evidence, as a circle fits an uneven bend worse.
    fn sharp(&self, half: &[Moments], whole: &[Moments], found: &mut Vec<usize>) {
        let n = self.pts.len();
        let wrap = |k: usize| if k < n { k } else { k - n };
        let mut bend = vec![0.0f64; n];
        for (i, m) in whole.iter().enumerate() {
            let c = m.central();
            let ssr = c.line_ssr();
            if ssr > SHARP * c.spread() {
                let k = wrap(i + SHORTEST);
                bend[k] = ssr - half[i].central().line_ssr() - half[k].central().line_ssr();
            }
        }
        for i in 0..n {
            let beaten = |d: usize| {
                let after = if self.closed || i + d < n {
                    bend[wrap(i + d)]
                } else {
                    0.0
                };
                let before = if self.closed || i >= d {
                    bend[wrap(i + n - d)]
                } else {
                    0.0
                };
                after > bend[i] || before >= bend[i]
            };
            if bend[i] > 0.0 && !(1..=SHORTEST / 2).any(beaten) {
                found.push(i);
            }
        }
    }

    /// A few more breaks for a closed contour that shows none or that one circle describes: the
    /// corners of a small square are among the points farthest from its middle.
    fn spread_nodes(&self, nodes: &mut Vec<usize>) {
        let n = self.pts.len();
        let mean = self.sum(0, n, 0).central().mean;
        let farthest = |from: [f64; 2]| {
            let far = |i: usize| {
                let [x, y] = self.between(0, i);
                (x - from[0]).hypot(y - from[1])
            };
            (0..n).max_by(|&a, &b| far(a).total_cmp(&far(b)).then(b.cmp(&a)))
        };
        let first = farthest(mean).unwrap_or(0);
        nodes.extend([first, farthest(self.between(0, first)).unwrap_or(0)]);
        nodes.push((first + n / 4) % n);
        nodes.push((first + 3 * n / 4) % n);
        nodes.sort_unstable();
        nodes.dedup();
    }

    /// Add nodes inside the stretches between two neighbouring nodes that neither a line nor an
    /// arc describes. A slow change of curvature shows in no window.
    fn split_failures(&self, nodes: &mut Vec<usize>) {
        let n = self.pts.len();
        let mut open: Vec<(usize, usize)> = nodes.windows(2).map(|w| (w[0], w[1])).collect();
        if self.closed {
            open.push((nodes[nodes.len() - 1], nodes[0] + n));
        }
        let least = self.limits.min_points.max(SHORTEST);
        while let Some((a, b)) = open.pop() {
            // Each part keeps an eighth, so that the work stays near linear.
            let margin = least.max((b - a) / 8);
            if b - a < 2 * margin || self.best(a, b).0 != Kind::Nothing {
                continue;
            }
            let t = self.split(a, b, margin);
            nodes.push(t % n);
            open.extend([(a, t), (t, b)]);
        }
        nodes.sort_unstable();
        nodes.dedup();
    }

    /// The place in `a..b`, `margin` or more from both ends, where two models cost least.
    fn split(&self, a: usize, b: usize, margin: usize) -> usize {
        let mut costs = vec![0.0f64; b - a + 1];
        let mut m = Moments::default();
        for t in a..b - margin {
            m.add(self.between(a, t));
            costs[t + 1 - a] = self.misfit(&m, 0.0);
        }
        let mut m = Moments::default();
        for t in (a + margin..b).rev() {
            m.add(self.between(b - 1, t));
            costs[t - a] += self.misfit(&m, 0.0);
        }
        (a + margin..=b - margin)
            .min_by(|&s, &t| costs[s - a].total_cmp(&costs[t - a]))
            .unwrap_or(a + margin)
    }

    /// The cheaper of a line and an arc for `a..b` within the limits, and its cost. `m` is
    /// about point `a`.
    fn model(&self, m: &Moments, a: usize, b: usize) -> Fits {
        let count = b - a;
        let short = count < self.limits.fewest(Kind::Line);
        if short && count < ARC_POINTS {
            return Fits::No;
        }
        let c = m.central();
        let line = if short {
            f64::INFINITY
        } else {
            LINE_PRICE + self.weight * c.line_ssr()
        };
        let limits = &self.limits;
        let mut line_dev = None;
        let mut arc_dev = f64::INFINITY;
        if line > ARC_PRICE
            && count >= ARC_POINTS
            && let Some(round) = self.round(&c)
        {
            // It is no piece yet: it has to find room in its neighbours, or is left out.
            let extra = if short { EVIDENCE } else { 0.0 };
            let arc = ARC_PRICE + extra + self.weight * round.ssr;
            if arc < line || *line_dev.insert(self.line_dev(&c, a, b)) > limits.line_dev {
                arc_dev = self.round_dev(&round, a, b);
                if arc_dev <= limits.arc_dev && self.goes_round(&round, a, b) {
                    return Fits::As(Kind::Arc, arc);
                }
            }
        }
        if short {
            return Fits::No;
        }
        let line_dev = line_dev.unwrap_or_else(|| self.line_dev(&c, a, b));
        if line_dev <= limits.line_dev {
            Fits::As(Kind::Line, line)
        } else if line_dev > 2.0 * limits.line_dev && arc_dev > 2.0 * limits.arc_dev {
            Fits::Never
        } else {
            Fits::No
        }
    }

    /// What describes `a..b` best, and its cost.
    pub(super) fn best(&self, a: usize, b: usize) -> (Kind, f64) {
        match self.model(&self.sum(a, b, a), a, b) {
            Fits::As(kind, cost) => (kind, cost),
            _ if a == b => (Kind::Nothing, 0.0),
            _ => (Kind::Nothing, ARC_PRICE + self.left_out * (b - a) as f64),
        }
    }

    /// What describes a piece between two breaks. The detector rounds a sharp corner over a few
    /// points, which bend the ends of the sides beside it: a side is an arc only if it is one
    /// without them.
    fn kind(&self, a: usize, b: usize) -> Kind {
        if b - a < self.limits.min_points {
            return Kind::Nothing;
        }
        let kind = self.best(a, b).0;
        if kind != Kind::Arc || b - a < 5 * ROUNDED {
            return kind;
        }
        let (from, to) = (a + ROUNDED, b - ROUNDED);
        let inner = self.sum(from, to, from).central();
        let bend = inner.line_ssr() - inner.circle().map_or(f64::INFINITY, |r| r.ssr);
        let straight = self.weight * bend <= STRAIGHT
            && self.line_dev(&self.sum(a, b, a).central(), a, b) <= self.limits.line_dev;
        if straight { Kind::Line } else { Kind::Arc }
    }

    /// The cost of points as a piece of a given kind, without its price and the limits.
    pub(super) fn squares(&self, kind: Kind, m: &Moments) -> f64 {
        if m.n == 0.0 {
            return 0.0;
        }
        match kind {
            Kind::Nothing => self.left_out * m.n,
            Kind::Line => self.weight * m.central().line_ssr(),
            Kind::Arc => (m.central().circle()).map_or(f64::INFINITY, |r| self.weight * r.ssr),
        }
    }

    fn line_dev(&self, c: &Central, a: usize, b: usize) -> f64 {
        let ([ux, uy], [mx, my], [x0, y0]) = (c.direction(), c.mean, self.xy[a]);
        let (x0, y0) = (x0 + mx, y0 + my);
        (self.xy[a..b].iter()).fold(0.0, |worst: f64, &[x, y]| {
            worst.max((ux * (y - y0) - uy * (x - x0)).abs())
        })
    }

    fn round_dev(&self, round: &Round, a: usize, b: usize) -> f64 {
        let ([cx, cy], [x0, y0]) = (round.center, self.xy[a]);
        let (x0, y0) = (x0 + cx, y0 + cy);
        (self.xy[a..b].iter()).fold(0.0, |worst: f64, &[x, y]| {
            let (dx, dy) = (x - x0, y - y0);
            worst.max(((dx * dx + dy * dy).sqrt() - round.radius).abs())
        })
    }

    /// Whether the points go round the circle one way, far enough and at most once.
    fn goes_round(&self, round: &Round, a: usize, b: usize) -> bool {
        let (net, total) = self.sweep(round, a, b - 1);
        let net = net.abs();
        total <= net + 0.5 && net <= TAU + 0.25 && net >= self.limits.min_sweep
    }

    /// The angle from point `a` to point `b` about the circle's centre, and the sum of the
    /// absolute steps, from up to 32 of them.
    fn sweep(&self, round: &Round, a: usize, b: usize) -> (f64, f64) {
        let angle = |i: usize| {
            let [x, y] = self.between(a, i);
            (y - round.center[1]).atan2(x - round.center[0])
        };
        let steps = (b - a).min(32);
        let mut last = angle(a);
        let (mut net, mut total) = (0.0, 0.0);
        for k in 1..=steps {
            let next = angle(a + k * (b - a) / steps);
            let step = f64::from(wrap_angle((next - last) as f32));
            net += step;
            total += step.abs();
            last = next;
        }
        (net, total)
    }

    /// The angle by which `a..b` turns about its best circle.
    pub(super) fn turn(&self, a: usize, b: usize) -> f64 {
        let round = self.sum(a, b, a).central().circle();
        round.map_or(0.0, |r| self.sweep(&r, a, b - 1).0.abs())
    }

    /// The cost of a closed contour as one circle.
    fn whole_round(&self) -> Option<f64> {
        let n = self.pts.len();
        if !self.closed || n < ARC_POINTS {
            return None;
        }
        let round = self.round(&self.sum(0, n, 0).central())?;
        let (net, _) = self.sweep(&round, 0, n);
        (self.round_dev(&round, 0, n) <= self.limits.arc_dev && (net.abs() - TAU).abs() < 0.25)
            .then_some(ARC_PRICE + self.weight * round.ssr)
    }

    /// The breaks of the cheapest way to cover the contour with pieces between `nodes`.
    fn cheapest(&self, nodes: &[usize]) -> (f64, Vec<usize>) {
        let (n, m) = (self.pts.len(), nodes.len());
        let steps = if self.closed { m } else { m - 1 };
        let place = |k: usize| if k >= m { nodes[k - m] + n } else { nodes[k] };
        let parts: Vec<Moments> = (0..steps)
            .map(|k| self.sum(place(k), place(k + 1), place(k)))
            .collect();
        // Every piece that begins at a node, as the number of nodes it passes and its cost.
        let mut pieces: Vec<Vec<(usize, f64)>> = Vec::with_capacity(steps);
        for i in 0..steps {
            let a = place(i);
            let mut sums = Moments::default();
            let mut list = Vec::new();
            for j in i + 1..=(if self.closed { i + m - 1 } else { steps }) {
                sums = sums.with(&parts[(j - 1) % m], self.between(a, place(j - 1)));
                let b = place(j);
                let fits = self.model(&sums, a, b);
                let mut cost = fits.cost();
                if j == i + 1 {
                    let none = ARC_PRICE + self.left_out * (b - a) as f64;
                    cost = Some(cost.map_or(none, |c| c.min(none)));
                }
                if let Some(cost) = cost {
                    list.push((j - i, cost));
                }
                if fits == Fits::Never {
                    break;
                }
            }
            pieces.push(list);
        }
        if !self.closed {
            return shortest(steps, |i| &pieces[i], place);
        }
        // Every solution has a break within the reach of the pieces over any one gap: begin
        // at each of them, where the choice is smallest.
        let mut reach = vec![0usize; m];
        for (i, list) in pieces.iter().enumerate() {
            let far = list.iter().map(|p| p.0).max().unwrap_or(1);
            for d in 0..far {
                let gap = (i + d) % m;
                reach[gap] = reach[gap].max(far - d);
            }
        }
        let gap = (0..m).min_by_key(|&g| reach[g]).unwrap_or(0);
        (1..=reach[gap])
            .map(|d| {
                let first = (gap + d) % m;
                shortest(m, |i| &pieces[(first + i) % m], |k| place(first + k))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .expect("a gap has a reach")
    }

    fn stretches(&self, cuts: &[usize]) -> Vec<Stretch> {
        let mut out: Vec<Stretch> = Vec::with_capacity(cuts.len());
        for pair in cuts.windows(2) {
            let (start, end) = (pair[0], pair[1]);
            if start == end {
                continue;
            }
            let kind = self.kind(start, end);
            match out.last_mut() {
                Some(last) if last.kind == Kind::Nothing && kind == Kind::Nothing => last.end = end,
                _ => out.push(Stretch { start, end, kind }),
            }
        }
        out
    }
}

/// The cheapest way from node 0 to node `steps`, and the places of the nodes on it.
fn shortest<'p>(
    steps: usize,
    pieces: impl Fn(usize) -> &'p Vec<(usize, f64)>,
    place: impl Fn(usize) -> usize,
) -> (f64, Vec<usize>) {
    let mut best = vec![(f64::INFINITY, 0usize); steps + 1];
    best[0].0 = 0.0;
    for i in 0..steps {
        for &(over, cost) in pieces(i) {
            let (to, cost) = (i + over, best[i].0 + cost);
            if to <= steps && cost < best[to].0 {
                best[to] = (cost, i);
            }
        }
    }
    let mut cuts = vec![place(steps)];
    let mut k = steps;
    while k > 0 {
        k = best[k].1;
        cuts.push(place(k));
    }
    cuts.reverse();
    (best[steps].0, cuts)
}
