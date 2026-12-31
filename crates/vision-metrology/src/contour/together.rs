//! All breaks of a contour at their best places together. Moving one break at a time stops where
//! no single move helps, and where that is depends on the order of the points.

use super::breaks::{Kind, Path};
use super::moments::Moments;

/// Points that a break may move in one go, to either side.
const REACH: usize = 24;
/// Rounds, each about the breaks of the one before, when a break has moved as far as it may.
const ROUNDS: usize = 2;
/// Sets of places with a piece beyond its limits that are tried before the breaks stay.
const REFUSED: usize = 32;
/// Between places that fit alike pieces of about the same size decide, not the order of the points:
/// a piece costs this many σ² for each point times its share of the contour.
const EVEN: f64 = 1e-6;
/// Times that the windows are narrowed, each time by what the narrower neighbours cost.
const NARROWED: usize = 8;

/// The places of one break, from the first to the last.
type Window = (usize, usize);

/// A piece with a window about each of its two ends.
struct Piece<'p, 'a> {
    path: &'p Path<'a>,
    kind: Kind,
    /// The fewest points it may have.
    least: usize,
    from: Window,
    to: Window,
    /// Sums from the first place on up to each place in a window, about a point in the middle.
    starts: Vec<Moments>,
    ends: Vec<Moments>,
}

impl<'p, 'a> Piece<'p, 'a> {
    fn new(path: &'p Path<'a>, (kind, least): (Kind, usize), from: Window, to: Window) -> Self {
        let middle = (from.0 + to.1) / 2;
        let mut sum = Moments::default();
        let (mut starts, mut ends) = (Vec::new(), Vec::new());
        for i in from.0..=to.1 {
            if i <= from.1 {
                starts.push(sum);
            }
            if i >= to.0 {
                ends.push(sum);
            }
            if i < to.1 {
                sum.add(path.between(middle, i));
            }
        }
        // Windows of short pieces overlap, and the second may begin before the first.
        let early = from.0.saturating_sub(to.0);
        ends.splice(0..0, vec![Moments::default(); early]);
        Self {
            path,
            kind,
            least,
            from,
            to,
            starts,
            ends,
        }
    }

    fn sums(&self, a: usize, b: usize) -> Moments {
        self.ends[b - self.to.0].without(&self.starts[a - self.from.0])
    }

    /// The cost of the points `a..b`, infinite for too few of them.
    fn cost(&self, a: usize, b: usize) -> f64 {
        if b < a + self.least {
            return f64::INFINITY;
        }
        let count = (b - a) as f64;
        let even = EVEN * count * (count / self.path.pts.len() as f64);
        self.path.squares(self.kind, &self.sums(a, b)) + even
    }

    /// What every piece costs at least that has the points `a..b`: more points never fit better.
    fn at_least(&self, a: usize, b: usize) -> f64 {
        if b < a + self.least.max(1) {
            return 0.0;
        }
        let cost = self.path.squares(self.kind, &self.sums(a, b));
        if cost.is_finite() { cost } else { 0.0 }
    }
}

/// What a piece costs from each place of its first break to each of its second, row by row.
struct Costs {
    width: usize,
    list: Vec<f64>,
}

/// Move the breaks to where the pieces, which keep their kinds, have the least squares. On a
/// closed contour the last cut is the first one again, a round later.
pub(super) fn arrange(path: &Path<'_>, cuts: &mut [usize]) {
    let n = path.pts.len();
    let reach = REACH.min(n / 2);
    let kinds: Vec<Kind> = (cuts.windows(2)).map(|c| path.best(c[0], c[1]).0).collect();
    for _ in 0..ROUNDS {
        if path.closed && cuts[0] < reach {
            cuts.iter_mut().for_each(|c| *c += n);
        }
        let Some(best) = search(path, &kinds, cuts, reach) else {
            return;
        };
        let far = (cuts.iter().zip(&best)).any(|(c, b)| c.abs_diff(*b) == reach);
        cuts.copy_from_slice(&best);
        if path.closed {
            let round = cuts[0] / n * n;
            cuts.iter_mut().for_each(|c| *c -= round);
        }
        if !far {
            return;
        }
    }
}

/// The best places at most `reach` from `cuts` where each piece is within its limits.
fn search(path: &Path<'_>, kinds: &[Kind], cuts: &[usize], reach: usize) -> Option<Vec<usize>> {
    let last = cuts.len() - 1;
    let window = |(k, &c): (usize, &usize)| match path.closed {
        true => (c - reach, c + reach),
        false if k == 0 || k == last => (c, c),
        false => (c.saturating_sub(reach), (c + reach).min(path.pts.len())),
    };
    let mut windows: Vec<Window> = cuts.iter().enumerate().map(window).collect();
    let pieces: Vec<Piece<'_, '_>> = (kinds.iter().zip(windows.windows(2)))
        .zip(cuts.windows(2))
        .map(|((&kind, w), c)| {
            // An arc that has enough points for a piece keeps enough.
            let fewest = path.limits.fewest(kind);
            let enough = path.limits.min_points.max(fewest);
            let least = if kind == Kind::Arc && c[1] - c[0] >= enough {
                enough
            } else {
                fewest
            };
            Piece::new(path, (kind, least), w[0], w[1])
        })
        .collect();
    let now: f64 = (pieces.iter().zip(cuts.windows(2)))
        .map(|(piece, c)| piece.cost(c[0], c[1]))
        .sum();
    // A little more, as the squares about Taubin's circle are not exactly the least.
    let most = 1.01 * now + EVEN;
    narrow(&pieces, cuts, &mut windows, most);
    let mut costs: Vec<Costs> = (pieces.iter().zip(windows.windows(2)))
        .map(|(piece, w)| Costs {
            width: w[1].1 + 1 - w[1].0,
            list: (w[0].0..=w[0].1)
                .flat_map(|a| (w[1].0..=w[1].1).map(move |b| piece.cost(a, b)))
                .collect(),
        })
        .collect();
    for _ in 0..REFUSED {
        let places = cheapest(&costs, path.closed, most)?;
        let cut = |k: usize| windows[k].0 + places[k];
        let mut fits = true;
        for (k, &kind) in kinds.iter().enumerate() {
            if kind != Kind::Nothing && path.best(cut(k), cut(k + 1)).0 != kind {
                let width = costs[k].width;
                costs[k].list[places[k] * width + places[k + 1]] = f64::INFINITY;
                fits = false;
            }
        }
        if fits {
            return Some((0..windows.len()).map(cut).collect());
        }
    }
    None
}

/// Take the places out of the windows from which on one piece alone lifts the sum above `most`.
fn narrow(pieces: &[Piece<'_, '_>], cuts: &[usize], windows: &mut [Window], most: f64) {
    let count = pieces.len();
    let closed = pieces[0].path.closed;
    for _ in 0..NARROWED {
        // What the points between two windows cost in any case.
        let sure: Vec<f64> = (pieces.iter().zip(windows.windows(2)))
            .map(|(piece, w)| piece.at_least(w[0].1, w[1].0))
            .collect();
        let spare = most - sure.iter().sum::<f64>();
        let before = windows.to_vec();
        for k in 0..count {
            // A piece costs the more the farther its ends are out.
            let piece = &pieces[k];
            let fits = |a: usize, b: usize| piece.at_least(a, b) - sure[k] <= spare;
            let (start, cut, end) = (before[k].1, cuts[k + 1], before[k + 1].1);
            windows[k + 1].1 = cut + farthest(end - cut, |d| fits(start, cut + d));
            let (start, cut, end) = (before[k].0, cuts[k], before[k + 1].0);
            windows[k].0 = cut - farthest(cut - start, |d| fits(cut - d, end));
        }
        if closed {
            // The first break is the last one, a round before.
            let round = cuts[count] - cuts[0];
            windows[0].1 = windows[count].1 - round;
            windows[count].0 = windows[0].0 + round;
        }
        if windows == before {
            break;
        }
    }
}

/// The largest of `0..=most` that fits, when all smaller ones do. 0 always does.
fn farthest(most: usize, fits: impl Fn(usize) -> bool) -> usize {
    let (mut yes, mut no) = (0, most + 1);
    while no - yes > 1 {
        let middle = yes + (no - yes) / 2;
        if fits(middle) {
            yes = middle;
        } else {
            no = middle;
        }
    }
    yes
}

/// The place in each window with the least sum of all costs. On a closed contour the last is the
/// first again. There is one that costs `most` or less.
fn cheapest(costs: &[Costs], closed: bool, most: f64) -> Option<Vec<usize>> {
    let first = costs[0].list.len() / costs[0].width;
    let mut starts = vec![(0.0, 0)];
    if closed {
        // At least what the way costs from a place on and up to it, wherever it ends and begins.
        let (up_to, _) = follow(costs, vec![0.0; first], most);
        let mut on = vec![0.0; first];
        for piece in costs.iter().rev() {
            let least = |row: &[f64]| {
                (row.iter().zip(&on))
                    .map(|(c, s)| c + s)
                    .fold(f64::INFINITY, f64::min)
            };
            on = piece.list.chunks(piece.width).map(least).collect();
        }
        starts = (up_to.iter().zip(&on).map(|(a, b)| a.max(*b)))
            .zip(0..)
            .collect();
        starts.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
    let mut best = (most, None);
    for (least, start) in starts {
        if least > best.0 {
            break;
        }
        let mut sums = vec![f64::INFINITY; first];
        sums[start] = 0.0;
        let (sums, back) = follow(costs, sums, best.0);
        let mut at = if closed { start } else { 0 };
        if sums[at] < best.0 {
            best.0 = sums[at];
            let mut places = vec![at];
            for from in back.iter().rev() {
                at = from[at];
                places.push(at);
            }
            places.reverse();
            best.1 = Some(places);
        }
    }
    best.1
}

/// The least cost of each place of the last break after `sums` at the places of the first, and
/// for each piece from where it comes. Ways that cost more than `most` are left out.
fn follow(costs: &[Costs], mut sums: Vec<f64>, most: f64) -> (Vec<f64>, Vec<Vec<usize>>) {
    let mut back = Vec::with_capacity(costs.len());
    for piece in costs {
        let mut next = vec![f64::INFINITY; piece.width];
        let mut from = vec![0; piece.width];
        for (i, (&sum, row)) in sums.iter().zip(piece.list.chunks(piece.width)).enumerate() {
            if sum <= most {
                for ((next, from), cost) in next.iter_mut().zip(&mut from).zip(row) {
                    if sum + cost < *next {
                        (*next, *from) = (sum + cost, i);
                    }
                }
            }
        }
        sums = next;
        back.push(from);
    }
    (sums, back)
}
