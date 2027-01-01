//! Where the points of a contour show a break: the places that [`Path::fewest`] may choose from.
//! One too many costs only time, and one that is missing here cannot be found later.

use super::breaks::{Kind, Path};
use super::moments::{Central, Moments, Round};

/// Two models in place of one count as evidence of a break when they lower the squares by this
/// much, and by an rms of this share of the limits over the window. Real edges are never quite
/// straight, and a bend this low is no corner.
const EVIDENCE: f64 = 9.0;
const VISIBLE: f64 = 0.3;
/// A window of points bends sharply when their squares about a line are this share of their
/// spread along it: its two halves turn by 70 degrees.
const SHARP: f64 = 0.12;
/// Points of the shortest window that is looked at on either side of a break.
pub(super) const SHORTEST: usize = 4;

impl Path<'_> {
    /// Sums over the [`SHORTEST`] points from each index on, about the first of them.
    pub(super) fn windows(&self) -> Vec<Moments> {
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
    pub(super) fn doubled(&self, half: &[Moments], w: usize) -> Vec<Moments> {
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

    /// Weighted squares about the best model of a window. The line's when they are at most
    /// `enough`.
    fn misfit(&self, m: &Moments, enough: f64) -> f64 {
        self.misfit_with(m, enough, Central::circle)
    }

    fn misfit_with(
        &self,
        m: &Moments,
        enough: f64,
        circle: impl FnOnce(&Central) -> Option<Round>,
    ) -> f64 {
        let c = m.central();
        let line = self.weight * c.line_ssr();
        if line <= enough {
            return line;
        }
        circle(&c)
            .filter(|r| self.may_be_arc(&c, r))
            .map_or(line, |r| line.min(self.weight * r.ssr))
    }

    /// Indices where two models describe the windows on both sides much better than one does, at
    /// any window length: the point there begins a piece. In ascending order; an open contour's
    /// ends are among them.
    pub(super) fn candidates(
        &self,
        mut half: Vec<Moments>,
        mut whole: Vec<Moments>,
        circles: &[Option<Round>],
    ) -> Vec<usize> {
        let n = self.pts.len();
        let mut found = Vec::new();
        let mut w = SHORTEST;
        let mut gain = vec![0.0f64; n];
        // The misfit of each half window, once it was asked for.
        let mut halves = vec![f64::NAN; half.len()];
        while !whole.is_empty() {
            if w == SHORTEST {
                self.sharp(&half, &whole, &mut found);
            }
            gain.fill(0.0);
            let enough = EVIDENCE
                .max(2.0 * w as f64 * self.weight * (VISIBLE * self.limits.finest()).powi(2));
            let mut next = vec![f64::NAN; whole.len()];
            // A break slides to its place later: a long window need not begin at every point.
            let step = (w / 16).max(1);
            for (i, m) in whole.iter().enumerate().step_by(step) {
                let one = self.misfit_with(m, enough, |c| {
                    if w == SHORTEST {
                        circles[i]
                    } else {
                        c.circle()
                    }
                });
                if one > enough {
                    let k = if i + w < n { i + w } else { i + w - n };
                    let mut part = |i: usize| {
                        if halves[i].is_nan() {
                            halves[i] = self.misfit(&half[i], 0.5);
                        }
                        halves[i]
                    };
                    gain[k] = one - part(i) - part(k);
                    next[i] = one;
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
            (half, halves) = (whole, next);
            w *= 2;
            whole = self.doubled(&half, w);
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
    pub(super) fn spread_nodes(&self, nodes: &mut Vec<usize>) {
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
    pub(super) fn split_failures(&self, nodes: &mut Vec<usize>) {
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
}
