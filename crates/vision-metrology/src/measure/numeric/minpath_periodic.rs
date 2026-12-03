//! The periodic min-path: the best cycle, where the last layer steps back to the first.
//!
//! A cycle costs `Σₖ u_k(s_k) + Σₖ T(s_k, s_(k+1) mod L)`. Cut the ring at one layer `c`:
//! the best cycle through state `a` of that layer is an open path from `a` round to `a`,
//! which one forward pass with layer `c` restricted to `a` gives exactly. Trying every `a`
//! would cost one open solve per state. Instead the starts are tried best first under a
//! lower bound, and only as far as the bound requires:
//!
//! - **The bound.** Halfway round from the cut, at layer `m`, a cycle through `a` is a
//!   path from `a` to some state `j` of `m` and a path from `j` back to `a`. Letting the
//!   two halves choose `j` independently can only cost less, so
//!   `lb(a) = min_j F_a(j) + min_j G_a(j) ≤ cycle(a)`. One backward pass over the first
//!   half gives `min_j F_a(j)` for every `a` at once, and one forward pass over the second
//!   gives `min_j G_a(j)`: together, the work of one forward pass. The bound is tight
//!   whenever both halves want the same `j`.
//! - **The search.** Starts are explored in increasing `lb`, the lower state first on a
//!   tie. The path is exact once the next start's bound reaches the best cycle found. A
//!   later start replaces the best cycle only when it is strictly cheaper.
//! - **Ties.** The best cost is unique; among cycles that tie for it exactly, the one
//!   returned is the first found: by the cut layer's state in the order of the search,
//!   then the open solver's lower-state rule while backtracking from the cut. The cut
//!   moves with the ring's start, so the tied cycle chosen can differ between two
//!   rotations of the same ring. This is weaker than the open path's rule. For a given
//!   input the result is still deterministic.
//! - **The cut** is the layer whose cheapest state beats its runner-up by the most in
//!   unary cost (the first such layer): there the other starts' bounds are highest. The
//!   choice changes the work, never the cost of the result.
//! - **Max-marginals.** The best cycle through state `s` of layer `k` is the minimum over
//!   the starts `a` of the conditioned max-marginal. After any number of explored starts
//!   the table holds the minimum over those, so a value is exact where it does not exceed
//!   [`bound`](LayeredPath::bound), the least any cycle through an unexplored start can
//!   cost. A caller that needs a value above the bound calls
//!   [`refine`](LayeredPath::refine) until the bound passes it.
//!
//! **Cost.** With `P` the work of one open forward pass, `O(L · planes · cells · (planes +
//! B_0 + B_1))`: the bound is `P`, and each explored start is `P`, or `2P` with
//! max-marginals. The worst case explores every state of the cut layer. On an edge that
//! is clear at the cut the path takes one start, and its margins two or three. A ring
//! with nothing to follow is the costly case: on 300 layers of random candidates the
//! path alone took up to 29 starts of 82 states, 76 of 162 and 111 of 402 (medians 1, 3
//! and 14), so its worst time grows with the square of the bin count. Max-marginals up
//! to a high rival need a start for every state whose bound is under it; a caller bounds
//! that by how often it calls [`refine`](LayeredPath::refine).

use super::{LayeredPath, normalise, transfer};

/// The state of a periodic solve.
#[derive(Debug, Clone, Default)]
pub(super) struct Ring {
    /// Whether the problem is periodic.
    pub on: bool,
    /// The cut layer: position `i` round the ring is layer `(cut + i) mod L`.
    cut: usize,
    /// Per state of the cut layer, a lower bound on the best cycle through it; `+∞`
    /// where no cycle goes.
    lb: Vec<f64>,
    explored: Vec<bool>,
    /// `layers × states`: the best explored cycle through each state, less `origin`.
    marg: Vec<f32>,
    /// The smallest lower bound: what `marg` is relative to.
    origin: f64,
    /// One layer of zeros, the second part of [`parts`](Self::parts).
    zero: Vec<f32>,
    best: f64,
    /// Starts explored by the last solve and its refinements.
    starts: usize,
}

impl Ring {
    /// Layer `k`'s max-marginals as `off + (a[s] + b[s])`, the open solver's form.
    pub(super) fn parts(&self, k: usize, states: usize) -> (f64, &[f32], &[f32]) {
        (
            self.origin,
            &self.marg[k * states..(k + 1) * states],
            &self.zero,
        )
    }

    /// The unexplored start with the smallest finite bound, the lower state on a tie.
    fn next(&self) -> Option<usize> {
        let mut arg = None;
        for (a, (&lb, &done)) in self.lb.iter().zip(&self.explored).enumerate() {
            if !done && lb.is_finite() && arg.is_none_or(|b: usize| lb < self.lb[b]) {
                arg = Some(a);
            }
        }
        arg
    }
}

impl LayeredPath {
    /// On a periodic problem, the least any cycle through an unexplored state of the cut
    /// layer can cost: every max-marginal at or below it is exact. `+∞` once every start
    /// is explored, and always on an open problem, whose max-marginals are all exact.
    pub(crate) fn bound(&self) -> f64 {
        if !self.ring.on {
            return f64::INFINITY;
        }
        self.ring.next().map_or(f64::INFINITY, |a| self.ring.lb[a])
    }

    /// Explore one more start of a periodic problem solved with max-marginals, raising
    /// [`bound`](Self::bound). `false` when there is none left, and on an open problem.
    pub(crate) fn refine(&mut self) -> bool {
        debug_assert!(self.solved && self.marginals, "no max-marginals to refine");
        if !self.ring.on {
            return false;
        }
        let Some(a) = self.ring.next() else {
            return false;
        };
        self.explore(a, true);
        true
    }

    /// The starts the last periodic solve and its refinements explored.
    pub(crate) fn starts_explored(&self) -> usize {
        self.ring.starts
    }

    /// The periodic solve behind [`solve_with`](Self::solve_with); `live` is filled.
    pub(super) fn solve_periodic(&mut self, marginals: bool) -> Option<f64> {
        let (s, n) = (self.grid.states(), self.layers);
        // One position more than layers: position `n` is the cut layer again.
        for v in [&mut self.alpha, &mut self.beta] {
            v.resize((n + 1) * s, 0.0);
        }
        for v in [&mut self.alpha_off, &mut self.beta_off] {
            v.resize(n + 1, 0.0);
        }
        let ring = &mut self.ring;
        ring.zero.clear();
        ring.zero.resize(s, 0.0);
        ring.marg.clear();
        ring.marg.resize(n * s, f32::INFINITY);
        ring.explored.clear();
        ring.explored.resize(s, false);
        ring.best = f64::INFINITY;
        ring.starts = 0;
        ring.cut = cut_layer(&self.unary, s);
        self.lower_bounds()?;
        while let Some(a) = self.ring.next() {
            if self.ring.lb[a] >= self.ring.best {
                break;
            }
            self.explore(a, marginals);
        }
        if !self.ring.best.is_finite() {
            return None;
        }
        self.solved = true;
        self.marginals = marginals;
        Some(self.ring.best)
    }

    /// Fill `ring.lb` and `ring.origin` from the two half passes; `None` when no path
    /// crosses one of the halves.
    fn lower_bounds(&mut self) -> Option<()> {
        let (g, s, n) = (self.grid, self.grid.states(), self.layers);
        let (planes, cut) = (g.planes, self.ring.cut);
        let at = |i: usize| (cut + i) % n;
        let live = |k: usize| &self.live[k * planes..(k + 1) * planes];
        let unary = |k: usize| &self.unary[k * s..(k + 1) * s];
        let m = n / 2;

        // Backward from position m to 0: the cheapest way from each state to anywhere in
        // layer m, that layer's unary included.
        self.beta[m * s..(m + 1) * s].fill(0.0);
        let mut first = 0.0;
        for i in (0..m).rev() {
            let k = at(i + 1);
            for ((a, &b), &u) in self
                .acc
                .iter_mut()
                .zip(&self.beta[(i + 1) * s..(i + 2) * s])
                .zip(unary(k))
            {
                *a = b + u;
            }
            let dst = &mut self.beta[i * s..(i + 1) * s];
            transfer(
                &self.acc,
                dst,
                g,
                &self.steps,
                &self.pen,
                &mut self.tmp,
                true,
                (live(k), live(at(i))),
            );
            first += normalise(dst)?;
        }

        // Forward from position m to n: the cheapest way from anywhere in layer m, its
        // unary left out, round to each state of the cut layer.
        for (a, &u) in self.alpha[m * s..(m + 1) * s].iter_mut().zip(unary(at(m))) {
            *a = if u.is_finite() { 0.0 } else { f32::INFINITY };
        }
        let mut second = 0.0;
        for i in m + 1..=n {
            let (done, rest) = self.alpha.split_at_mut(i * s);
            let dst = &mut rest[..s];
            transfer(
                &done[(i - 1) * s..],
                dst,
                g,
                &self.steps,
                &self.pen,
                &mut self.tmp,
                false,
                (live(at(i - 1)), live(at(i))),
            );
            if i < n {
                for (a, &u) in dst.iter_mut().zip(unary(at(i))) {
                    *a += u;
                }
            }
            second += normalise(dst)?;
        }

        let ring = &mut self.ring;
        ring.lb.clear();
        ring.lb.extend(
            unary(cut)
                .iter()
                .zip(&self.beta[..s])
                .zip(&self.alpha[n * s..])
                .map(|((&u, &f), &b)| f64::from(u + f) + first + f64::from(b) + second),
        );
        ring.origin = ring.lb.iter().copied().fold(f64::INFINITY, f64::min);
        ring.origin.is_finite().then_some(())
    }

    /// The best cycle through state `a` of the cut layer: its cost against the best so
    /// far (and its path, when it wins), and with `marginals` its max-marginals into the
    /// table.
    fn explore(&mut self, a: usize, marginals: bool) {
        self.ring.explored[a] = true;
        self.ring.starts += 1;
        let Some(cost) = self.forward_from(a) else {
            return;
        };
        if marginals && self.backward_to(a) {
            let (s, n, cut) = (self.grid.states(), self.layers, self.ring.cut);
            for i in 0..n {
                let k = (cut + i) % n;
                let off = self.alpha_off[i] + self.beta_off[i] - self.ring.origin;
                for ((m, &x), &y) in self.ring.marg[k * s..(k + 1) * s]
                    .iter_mut()
                    .zip(&self.alpha[i * s..(i + 1) * s])
                    .zip(&self.beta[i * s..(i + 1) * s])
                {
                    *m = m.min((off + f64::from(x + y)) as f32);
                }
            }
        }
        if cost < self.ring.best {
            self.ring.best = cost;
            let (n, cut) = (self.layers, self.ring.cut);
            let mut next = a;
            for i in (0..n).rev() {
                next = self.predecessor(i, next);
                self.path[(cut + i) % n] = next;
            }
            debug_assert_eq!(next, a, "a cycle returns to its start");
        }
    }

    /// The forward pass round the ring from state `a` of the cut layer alone. Returns the
    /// best cycle's cost, or `None` when there is none.
    fn forward_from(&mut self, a: usize) -> Option<f64> {
        let (g, s, n) = (self.grid, self.grid.states(), self.layers);
        let (planes, cut) = (g.planes, self.ring.cut);
        let at = |i: usize| (cut + i) % n;
        let live = |k: usize| &self.live[k * planes..(k + 1) * planes];
        self.alpha[..s].fill(f32::INFINITY);
        self.alpha[a] = 0.0;
        let mut off = f64::from(self.unary[cut * s + a]);
        self.alpha_off[0] = off;
        for i in 1..=n {
            let (done, rest) = self.alpha.split_at_mut(i * s);
            let dst = &mut rest[..s];
            transfer(
                &done[(i - 1) * s..],
                dst,
                g,
                &self.steps,
                &self.pen,
                &mut self.tmp,
                false,
                (live(at(i - 1)), live(at(i))),
            );
            if i < n {
                let k = at(i);
                for (x, &u) in dst.iter_mut().zip(&self.unary[k * s..(k + 1) * s]) {
                    *x += u;
                }
                off += normalise(dst)?;
            }
            self.alpha_off[i] = off;
        }
        let end = self.alpha[n * s + a];
        end.is_finite().then(|| off + f64::from(end))
    }

    /// The backward pass round the ring to state `a` of the cut layer alone, after
    /// [`forward_from`](Self::forward_from) found a cycle. `false` when it finds none.
    fn backward_to(&mut self, a: usize) -> bool {
        let (g, s, n) = (self.grid, self.grid.states(), self.layers);
        let (planes, cut) = (g.planes, self.ring.cut);
        let at = |i: usize| (cut + i) % n;
        let live = |k: usize| &self.live[k * planes..(k + 1) * planes];
        self.beta[n * s..].fill(f32::INFINITY);
        self.beta[n * s + a] = 0.0;
        self.beta_off[n] = 0.0;
        let mut off = 0.0;
        for i in (0..n).rev() {
            let k = at(i + 1);
            let next = &self.beta[(i + 1) * s..(i + 2) * s];
            if i + 1 < n {
                // Position n is the cut layer again: its unary is position 0's.
                for ((x, &b), &u) in self
                    .acc
                    .iter_mut()
                    .zip(next)
                    .zip(&self.unary[k * s..(k + 1) * s])
                {
                    *x = b + u;
                }
            } else {
                self.acc.copy_from_slice(next);
            }
            let dst = &mut self.beta[i * s..(i + 1) * s];
            transfer(
                &self.acc,
                dst,
                g,
                &self.steps,
                &self.pen,
                &mut self.tmp,
                true,
                (live(k), live(at(i))),
            );
            let Some(m) = normalise(dst) else {
                return false;
            };
            off += m;
            self.beta_off[i] = off;
        }
        true
    }
}

/// The layer to cut the ring at: the one whose cheapest state beats its runner-up by the
/// most in unary cost, the first on a tie. A layer with one state is the best cut there
/// is.
fn cut_layer(unary: &[f32], states: usize) -> usize {
    let (mut arg, mut widest) = (0, f32::NEG_INFINITY);
    for (k, layer) in unary.chunks_exact(states).enumerate() {
        let (mut least, mut runner_up) = (f32::INFINITY, f32::INFINITY);
        for &u in layer {
            if u < least {
                (least, runner_up) = (u, least);
            } else if u < runner_up {
                runner_up = u;
            }
        }
        let gap = if least.is_finite() {
            runner_up - least
        } else {
            f32::NEG_INFINITY
        };
        if gap > widest {
            (arg, widest) = (k, gap);
        }
    }
    arg
}
