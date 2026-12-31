//! Where a contour is cut into pieces: of the breaks that its points show, those between the
//! fewest pieces within the limits.

use std::f64::consts::TAU;

use vm_primitives::{Circle2f, Point2f, Vec2f, wrap_angle};

use super::evidence::SHORTEST;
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
    pub(super) fn finest(&self) -> f64 {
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

/// Cost of a line and of an arc while breaks are searched, beside the squares of their points in
/// units of the points' variance: a break is offered when it lowers the squares by more.
const LINE_PRICE: f64 = 20.0;
const ARC_PRICE: f64 = LINE_PRICE + CURVED;
/// An arc must lower the squares of a line by more than this. It has one number more to fit, so
/// noise alone lowers them by 1 on average.
const CURVED: f64 = 3.0;
/// A deviation within the limits may have this many standard deviations of noise beside it.
const NOISE: f64 = 3.0;
/// Two lines are a sharp corner when they stay within this share of the limit with the points of
/// its rounding: a detector rounds it by up to about 0.7 px, and a radius of 5 px takes 1.1 px off
/// each line.
const CORNER: f64 = 0.85;
/// The most breaks of a closed contour at which a search for the others begins.
const STARTS: usize = 8;
/// While breaks are searched, the standard deviation of a point is at least this share of the
/// limits: real edges are never quite straight.
const STEADY: f64 = 0.1;
/// The fewest points of an arc.
const ARC_POINTS: usize = 5;

/// What a piece costs. The two rules differ only in these numbers.
#[derive(Debug, Clone, Copy, Default)]
struct Rule {
    line: f64,
    arc: f64,
    /// Cost of a point's squared distance from its piece.
    weight: f64,
    /// Cost of one point that no piece describes.
    left_out: f64,
}

/// A possible piece between two nodes.
struct Piece {
    /// What it costs, or at least costs while it is not `known`. Infinite beyond the limits.
    cost: f64,
    known: bool,
}

pub(super) struct Path<'a> {
    pub(super) pts: &'a [Point2f],
    /// The points in `f64`, whose differences are exact. A closed contour is here three times
    /// over, so that no stretch or its neighbour runs past the end.
    xy: Vec<[f64; 2]>,
    pub(super) closed: bool,
    /// The limits in force: `searched` at first, `allowed` from [`Self::fewest`] on.
    pub(super) limits: Limits,
    /// The limits with which breaks are searched, and those of the pieces in the end. More breaks
    /// than needed do no harm in the search.
    searched: Limits,
    allowed: Limits,
    /// The larger limit of the caller.
    pub(super) reach: f64,
    /// 1 / σ² of a point.
    pub(super) weight: f64,
    rule: Rule,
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
            searched: limits,
            allowed: limits,
            reach: limits.largest(),
            weight: 0.0,
            rule: Rule::default(),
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
        let half = path.doubled(&quarter, SHORTEST);
        let circles: Vec<Option<Round>> = half.iter().map(|m| m.central().circle()).collect();
        path.scale(&half, &circles);
        let whole = path.whole();
        if whole != Kind::Nothing {
            return (
                path,
                vec![Stretch {
                    start: 0,
                    end: n,
                    kind: whole,
                }],
            );
        }
        let mut nodes = path.candidates(quarter, half, &circles);
        if closed && nodes.len() < 2 {
            path.spread_nodes(&mut nodes);
        }
        path.split_failures(&mut nodes);
        let mut cuts = path.cheapest(&nodes, 1);
        settle(&mut path, &mut cuts);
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

    /// Set the costs and the limits from the scatter of the points about the best arc of 8
    /// neighbours. Its lower quartile ignores the corners of a shape whose sides have 11 points.
    fn scale(&mut self, windows: &[Moments], circles: &[Option<Round>]) {
        let mut scatter: Vec<f64> = (windows.iter().zip(circles))
            .map(|(m, circle)| circle.map_or_else(|| m.central().line_ssr(), |r| r.ssr))
            .collect();
        let quarter = scatter.len() / 4;
        // Of 8 points and 3 parameters, 5 squares are left, whose lower quartile is 2.67.
        let noise = if scatter.is_empty() {
            0.0
        } else {
            *scatter.select_nth_unstable_by(quarter, f64::total_cmp).1 / 2.67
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
        let (noise, rounding) = (NOISE * noise.sqrt(), NOISE * rounding);
        let Limits {
            line_dev, arc_dev, ..
        } = self.limits;
        self.limits.line_dev = line_dev.max(rounding);
        self.limits.arc_dev = arc_dev.max(rounding);
        self.searched = self.limits;
        // Scatter as large as the limit is no noise about a piece, and does not widen it further.
        let widened = |limit: f64| limit.hypot(noise.min(limit)).max(rounding);
        self.allowed = Limits {
            line_dev: widened(line_dev),
            arc_dev: widened(arc_dev),
            ..self.limits
        };
        self.rule = Rule {
            line: LINE_PRICE,
            arc: ARC_PRICE,
            weight: self.weight,
            left_out: (self.limits.largest().powi(2) / sigma2).clamp(9.0, 1e9),
        };
    }

    /// The best circle, if it may describe an arc by its radius and its rough sweep.
    pub(super) fn round(&self, c: &Central) -> Option<Round> {
        c.circle().filter(|r| self.may_be_arc(c, r))
    }

    pub(super) fn may_be_arc(&self, c: &Central, round: &Round) -> bool {
        // The points of a short arc spread by chord²/12.
        round.radius <= self.limits.max_radius
            && (12.0 * c.spread()).sqrt() >= self.limits.min_sweep * round.radius
    }

    /// A cost that `a..b` has at least, `None` when no piece of these points is within the limits.
    /// The deviation of one point is never below the root mean square, which the moments of a circle
    /// give to within a few percent.
    fn bound(&self, c: &Central) -> Option<f64> {
        let (rule, limits) = (&self.rule, &self.limits);
        let short = c.n < limits.fewest(Kind::Line) as f64;
        let line = c.line_ssr();
        let line = (!short && line <= c.n * limits.line_dev.powi(2))
            .then_some(rule.line + rule.weight * line);
        let arc = (c.n >= ARC_POINTS as f64)
            .then(|| self.round(c))
            .flatten()
            .filter(|r| r.ssr <= 1.1 * c.n * limits.arc_dev.powi(2))
            .map(|r| rule.arc + rule.weight * r.ssr);
        match (line, arc) {
            (Some(l), Some(a)) => Some(l.min(a)),
            (one, other) => one.or(other),
        }
    }

    /// What describes `a..b` best, and its cost: the line when it is within its limit, unless the
    /// points show that they are an arc.
    pub(super) fn best(&self, a: usize, b: usize) -> (Kind, f64) {
        if a == b {
            return (Kind::Nothing, 0.0);
        }
        let c = &self.sum(a, b, a).central();
        let (rule, limits) = (&self.rule, &self.limits);
        let count = b - a;
        let ssr = c.line_ssr();
        let line = count >= limits.fewest(Kind::Line)
            && ssr <= c.n * limits.line_dev.powi(2)
            && self.line_dev(c, a, b) <= limits.line_dev;
        if count >= ARC_POINTS
            && let Some(round) = self.round(c)
            && (!line || self.weight * (ssr - round.ssr) > CURVED)
            && self.round_dev(&round, a, b) <= limits.arc_dev
            && self.goes_round(&round, a, b)
        {
            return (Kind::Arc, rule.arc + rule.weight * round.ssr);
        }
        if line {
            (Kind::Line, rule.line + rule.weight * ssr)
        } else {
            (Kind::Nothing, rule.arc + rule.left_out * count as f64)
        }
    }

    /// What describes a piece between two breaks.
    fn kind(&self, a: usize, b: usize) -> Kind {
        if b - a < self.limits.min_points {
            return Kind::Nothing;
        }
        self.best(a, b).0
    }

    /// The cost of points as a piece of a given kind, without its price and the limits.
    pub(super) fn squares(&self, kind: Kind, m: &Moments) -> f64 {
        if m.n == 0.0 {
            return 0.0;
        }
        match kind {
            Kind::Nothing => self.rule.left_out * m.n,
            Kind::Line => self.weight * m.central().line_ssr(),
            Kind::Arc => (m.central().circle()).map_or(f64::INFINITY, |r| self.weight * r.ssr),
        }
    }

    /// Whether two lines `a..to` and `to..b` are a sharp corner, which a detector rounds a little.
    pub(super) fn is_corner(&self, a: usize, to: usize, b: usize) -> bool {
        let dev = |a, b| self.line_dev(&self.sum(a, b, a).central(), a, b);
        dev(a, to).max(dev(to, b)) <= CORNER * self.searched.line_dev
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

    /// The kind of a contour that is one piece.
    fn whole(&self) -> Kind {
        let n = self.pts.len();
        if !self.closed {
            return self.best(0, n).0;
        }
        let c = self.sum(0, n, 0).central();
        let round = (n >= ARC_POINTS).then(|| self.round(&c)).flatten();
        let is_circle = round.is_some_and(|round| {
            let (net, _) = self.sweep(&round, 0, n);
            (net.abs() - TAU).abs() < 0.25 && self.round_dev(&round, 0, n) <= self.limits.arc_dev
        });
        if is_circle { Kind::Arc } else { Kind::Nothing }
    }

    /// Of the breaks `cuts`, those between the fewest pieces within the limits, and of equally
    /// many the ones with the least squares.
    pub(super) fn fewest(&mut self, cuts: &[usize]) -> Vec<usize> {
        let n = self.pts.len() as f64;
        self.limits = self.allowed;
        // All squares together cost less than a piece, and a piece less than a point.
        let largest = self.limits.largest();
        let weight = if largest.is_finite() {
            0.5 / (n * largest.powi(2))
        } else {
            0.0
        };
        let found = std::mem::replace(
            &mut self.rule,
            Rule {
                line: 1.0,
                arc: 1.0,
                weight,
                left_out: n,
            },
        );
        let mut nodes = cuts[..cuts.len() - usize::from(self.closed)].to_vec();
        if !self.closed {
            // Two breaks about a stretch that nothing describes may have met at an end.
            nodes.dedup();
        }
        let cuts = self.cheapest(&nodes, STARTS);
        self.rule = found;
        cuts
    }

    /// The breaks of the cheapest way to cover the contour with pieces between `nodes`. On a
    /// closed contour the last one is the first again, a round later.
    fn cheapest(&self, nodes: &[usize], starts: usize) -> Vec<usize> {
        let mut pieces = self.pieces(nodes);
        let mut best = self.shortest(nodes, &mut pieces, 0);
        if !self.closed {
            return best.1;
        }
        // The way must have a break somewhere: begin at each break of the best way so far.
        let n = self.pts.len();
        let mut tried = vec![nodes[0]];
        while tried.len() < starts {
            let next = best.1.iter().map(|b| b % n).find(|b| !tried.contains(b));
            let Some(next) = next else {
                break;
            };
            tried.push(next);
            let first = nodes.partition_point(|&k| k < next);
            let way = self.shortest(nodes, &mut pieces, first);
            if way.0 < best.0 {
                best = way;
            }
        }
        best.1
    }

    /// Node `k`, on a closed contour counted on round it.
    fn place(&self, nodes: &[usize], k: usize) -> usize {
        nodes[k % nodes.len()] + self.pts.len() * (k / nodes.len())
    }

    /// What may begin at each node, in the order of the nodes at which it ends.
    fn pieces(&self, nodes: &[usize]) -> Vec<Vec<Piece>> {
        let m = nodes.len();
        let steps = if self.closed { m } else { m - 1 };
        let place = |k: usize| self.place(nodes, k);
        let parts: Vec<Moments> = (0..steps)
            .map(|k| self.sum(place(k), place(k + 1), place(k)))
            .collect();
        let begin = |i: usize| {
            let mut list = Vec::new();
            let mut sums = Moments::default();
            for j in i + 1..=(if self.closed { i + m - 1 } else { steps }) {
                let offset = self.between(place(i), place(j - 1));
                sums = sums.with(&parts[(j - 1) % m], offset);
                let c = sums.central();
                let cost = self.bound(&c);
                if cost.is_none() && self.hopeless(&c) {
                    break;
                }
                list.push(Piece {
                    cost: cost.unwrap_or(f64::INFINITY),
                    known: cost.is_none(),
                });
            }
            list
        };
        (0..steps).map(begin).collect()
    }

    /// The cheapest way from node `first` to the last node, or on a closed contour once round it,
    /// and its cost.
    fn shortest(
        &self,
        nodes: &[usize],
        pieces: &mut [Vec<Piece>],
        first: usize,
    ) -> (f64, Vec<usize>) {
        let steps = pieces.len();
        let place = |k: usize| self.place(nodes, first + k);
        // The pieces that may end at each node: what they cost at least, and where they begin.
        let mut ending: Vec<Vec<(f64, usize)>> = vec![Vec::new(); steps + 1];
        let mut best = vec![(f64::INFINITY, 0usize); steps + 1];
        best[0].0 = 0.0;
        for to in 0..=steps {
            if to > 0 {
                // One gap may stay without a piece.
                let gap = (place(to) - place(to - 1)) as f64;
                let none = self.rule.arc + self.rule.left_out * gap;
                best[to] = (best[to - 1].0 + none, to - 1);
                // The limits take a look at every point, so ask only where a gain is possible.
                let mut open = std::mem::take(&mut ending[to]);
                while let Some(k) = (0..open.len()).min_by(|&i, &k| open[i].0.total_cmp(&open[k].0))
                {
                    let (least, i) = open.swap_remove(k);
                    if least >= best[to].0 {
                        break;
                    }
                    let piece = &mut pieces[(first + i) % steps][to - i - 1];
                    if !piece.known {
                        piece.known = true;
                        let (kind, cost) = self.best(place(i), place(to));
                        piece.cost = if kind == Kind::Nothing {
                            f64::INFINITY
                        } else {
                            cost
                        };
                    }
                    let cost = best[i].0 + piece.cost;
                    if cost < best[to].0 {
                        best[to] = (cost, i);
                    }
                }
            }
            let list = pieces.get((first + to) % steps).into_iter().flatten();
            for (k, piece) in list.enumerate().take(steps - to) {
                if piece.cost.is_finite() {
                    ending[to + k + 1].push((best[to].0 + piece.cost, to));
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

    /// Whether these points are so far off that no more points make a piece of them.
    fn hopeless(&self, c: &Central) -> bool {
        let off = |ssr: f64, limit: f64| ssr > 4.0 * c.n * limit * limit;
        off(c.line_ssr(), self.limits.line_dev)
            && c.circle().is_none_or(|r| off(r.ssr, self.limits.arc_dev))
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
