//! The breaks between the pieces of a contour, moved from the few places that were tried
//! together to the best ones.

use super::breaks::{Kind, Path};
use super::moments::Moments;

/// Points that a break is moved on without a gain before the search for a better place ends.
const PATIENCE: usize = 6;
/// The longest piece that is tried without, in points: a corner between two places that were
/// tried leaves such a piece across it.
const SHORT: usize = 16;

/// Share of a short arc's sweep that it keeps when it takes points from its neighbours. With less
/// it has left the bend for one of the sides.
const KEPT: f64 = 0.8;

/// The breaks of a contour. An open one has its two ends among them.
struct Breaks<'p, 'a> {
    path: &'p Path<'a>,
    /// On a closed contour ascending from `0..n`, without the first one again.
    list: Vec<usize>,
}

/// Move the breaks and drop short pieces that are not worth their price. On a closed contour the
/// last cut is the first one again, a round later.
pub(super) fn settle(path: &Path<'_>, cuts: &mut Vec<usize>) {
    let mut list = std::mem::take(cuts);
    if path.closed {
        list.pop();
    }
    let mut breaks = Breaks { path, list };
    breaks.normalise();
    breaks.slide();
    for _ in 0..3 {
        if !(breaks.join() | breaks.drop_short()) {
            break;
        }
        breaks.slide();
    }
    breaks.share_out(|kind| kind == Kind::Line);
    breaks.widen();
    breaks.share_out(|kind| kind != Kind::Nothing);
    *cuts = breaks.list;
    if path.closed {
        cuts.push(cuts[0] + path.pts.len());
    }
}

impl Breaks<'_, '_> {
    /// Break `k`, on a closed contour counted on round it.
    fn at(&self, k: usize) -> usize {
        let count = self.list.len();
        if k < count {
            self.list[k]
        } else {
            self.list[k - count] + self.path.pts.len()
        }
    }

    /// Put a closed contour's breaks into `0..n` again, ascending.
    fn normalise(&mut self) {
        if self.path.closed {
            let n = self.path.pts.len();
            self.list.iter_mut().for_each(|b| *b %= n);
            self.list.sort_unstable();
        }
    }

    /// The breaks that have a piece on both sides, as indices for [`Self::at`] of which the
    /// neighbours are valid too.
    fn inner(&self) -> std::ops::Range<usize> {
        1..if self.path.closed {
            self.list.len() + 1
        } else {
            self.list.len() - 1
        }
    }

    /// Move each break to where its two pieces cost least together, up to three times.
    fn slide(&mut self) {
        for _ in 0..3 {
            let mut moved = false;
            for k in self.inner() {
                let (a, b, c) = (self.at(k - 1), self.at(k), self.at(k + 1));
                let to = self.best_break(a, b, c);
                if to != b {
                    moved = true;
                    // One round later than the first break is the first break.
                    let count = self.list.len();
                    if k == count {
                        // Stays in its place in the list until all are sorted again.
                        let n = self.path.pts.len();
                        if to >= n {
                            self.list[0] = to - n;
                        } else {
                            self.list.remove(0);
                            self.list.push(to);
                        }
                    } else {
                        self.list[k] = to;
                    }
                }
            }
            self.normalise();
            if !moved {
                break;
            }
        }
    }

    /// The best break between a piece from `a` and one that ends before `c`, from `b` on
    /// downhill in both directions.
    fn best_break(&self, a: usize, b: usize, c: usize) -> usize {
        let path = self.path;
        let cost = |t: usize| (path.best(a, t), path.best(t, c));
        let (left, right) = cost(b);
        let to = self.downhill((a, b, c), (left.0, right.0), PATIENCE);
        if to == b {
            return b;
        }
        let (l, r) = cost(to);
        if l.1 + r.1 < left.1 + right.1 { to } else { b }
    }

    /// The break near `b` at which two pieces of these kinds have the least squares. The search
    /// goes on for `patience` points after the last gain.
    fn downhill(
        &self,
        (a, b, c): (usize, usize, usize),
        (left, right): (Kind, Kind),
        patience: usize,
    ) -> usize {
        let path = self.path;
        // Points are added and taken away about one origin near all of them.
        let (from_a, to_c) = (path.sum(a, b, b.min(c - 1)), path.sum(b, c, b.min(c - 1)));
        let cost = |l: &Moments, r: &Moments| path.squares(left, l) + path.squares(right, r);
        let mut best = (cost(&from_a, &to_c), b);
        for forward in [true, false] {
            let (mut l, mut r) = (from_a, to_c);
            let mut t = b;
            let mut since = 0;
            while since < patience {
                let room = if forward {
                    c - t > path.limits.fewest(right)
                } else {
                    t - a > path.limits.fewest(left)
                };
                if !room {
                    break;
                }
                let next = if forward { t } else { t - 1 };
                let p = path.between(b.min(c - 1), next);
                if forward {
                    l.add(p);
                    r.remove(p);
                    t += 1;
                } else {
                    l.remove(p);
                    r.add(p);
                    t -= 1;
                }
                let now = cost(&l, &r);
                since += 1;
                if now < best.0 - 1e-6 {
                    best = (now, t);
                    since = 0;
                }
            }
        }
        best.1
    }

    /// Take out each break without which its two pieces are one at no higher cost. Whether there
    /// was one.
    fn join(&mut self) -> bool {
        let fewest = 3;
        let before = self.list.len();
        let mut k = 1;
        while self.list.len() >= fewest && k < self.inner().end {
            let (a, b, c) = (self.at(k - 1), self.at(k), self.at(k + 1));
            let path = self.path;
            if path.best(a, c).1 <= path.best(a, b).1 + path.best(b, c).1 {
                let gone = k % self.list.len();
                self.list.remove(gone);
            } else {
                k += 1;
            }
        }
        self.list.len() < before
    }

    /// Give the points of each arc that is shorter than a piece may be to its two neighbours, if
    /// both are of a kind that `takes` them and stay so within their limits.
    fn share_out(&mut self, takes: impl Fn(Kind) -> bool) {
        let path = self.path;
        let mut k = 1;
        while let Some((a, b, c, d)) = self.piece(k) {
            let (left, right) = (path.best(a, b).0, path.best(c, d).0);
            if c - b < path.limits.min_points && takes(left) && takes(right) {
                let to = self.downhill((a, b + (c - b) / 2, d), (left, right), SHORT);
                if path.best(a, to).0 == left && path.best(to, d).0 == right {
                    self.replace(k, to);
                    continue;
                }
            }
            k += 1;
        }
    }

    /// Let each arc that is shorter than a piece may be take the missing points from its two
    /// neighbours where that costs least, if it stays an arc over the same bend and they stay
    /// pieces.
    fn widen(&mut self) {
        let path = self.path;
        let enough = path.limits.min_points;
        let mut k = 1;
        while let Some((a, b, c, d)) = self.piece(k) {
            k += 1;
            if c - b >= enough || path.best(b, c).0 != Kind::Arc {
                continue;
            }
            let (left, right) = (path.best(a, b).0, path.best(c, d).0);
            if left == Kind::Nothing || right == Kind::Nothing {
                continue;
            }
            let bend = path.turn(b, c);
            let first = c.max(a + 2 * enough) - enough;
            let last = b.min(d.saturating_sub(2 * enough));
            let cost = |from: usize| {
                let sides = [path.best(a, from), path.best(from + enough, d)];
                let arc = path.best(from, from + enough);
                let same = sides[0].0 == left && sides[1].0 == right && arc.0 == Kind::Arc;
                (same && path.turn(from, from + enough) >= KEPT * bend)
                    .then_some(sides[0].1 + arc.1 + sides[1].1)
            };
            let best = (first..=last)
                .filter_map(|from| Some((cost(from)?, from)))
                .min_by(|s, t| s.0.total_cmp(&t.0));
            if let Some((_, from)) = best {
                let count = self.list.len();
                self.list[(k - 1) % count] = from;
                self.list[k % count] = from + enough;
                self.normalise();
            }
        }
    }

    /// The breaks about the piece between break `k` and the next, if two other pieces stay
    /// without it.
    fn piece(&self, k: usize) -> Option<(usize, usize, usize, usize)> {
        let closed = usize::from(self.path.closed);
        let count = self.list.len();
        (count >= 4 - closed && k + 2 < count + 3 * closed)
            .then(|| (self.at(k - 1), self.at(k), self.at(k + 1), self.at(k + 2)))
    }

    /// Put one break at `to` in place of break `k` and the next.
    fn replace(&mut self, k: usize, to: usize) {
        let (first, second) = (k % self.list.len(), (k + 1) % self.list.len());
        self.list[first] = to;
        self.list.remove(second);
        self.normalise();
    }

    /// Take out each short piece whose neighbours describe its points at a lower cost, with one
    /// break in place of two. Whether there was one.
    fn drop_short(&mut self) -> bool {
        let mut dropped = false;
        let mut k = 1;
        while let Some((a, b, c, d)) = self.piece(k) {
            if c - b <= SHORT {
                let path = self.path;
                let (left, right) = (path.best(a, b), path.best(c, d));
                let with = left.1 + path.best(b, c).1 + right.1;
                let middle = b + (c - b) / 2;
                let to = self.downhill((a, middle, d), (left.0, right.0), SHORT);
                if path.best(a, to).1 + path.best(to, d).1 < with {
                    dropped = true;
                    self.replace(k, to);
                    continue;
                }
            }
            k += 1;
        }
        dropped
    }
}
