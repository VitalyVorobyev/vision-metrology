//! A robust Whittaker smoother: weighted, regularised least squares on a uniformly sampled
//! sequence, solved exactly in `O(n)` by one pass forward and one back.
//!
//! The sequence `u` minimises
//!
//! ```text
//! Σ wᵢ ρ(uᵢ − ûᵢ) + λ0 Σ uᵢ² + (ℓ1/h)² Σ (uᵢ₊₁ − uᵢ)² + (ℓ2/h)⁴ Σ (uᵢ₋₁ − 2uᵢ + uᵢ₊₁)²
//! ```
//!
//! the discretisation, at spacing `h`, of `∫ w ρ + λ0 u² + ℓ1² u′² + ℓ2⁴ u″² ds`, so the
//! answer does not depend on `h`. With `λ0 = ℓ1 = 0` it is the Whittaker smoother
//! `Σ wᵢ ρ(uᵢ − ûᵢ) + (ℓ/h)⁴ Σ (Δ²u)²`. On uniform data it passes a component of angular
//! frequency `ω` by `1 / (1 + λ0 + ℓ1²ω² + ℓ2⁴ω⁴)`.
//!
//! A weight of 0 is a gap: that sample's observation is never read, whatever it holds. A
//! heavy weight is a pin: the solution passes through that observation. Without any weight
//! the solution is 0. `ρ` is applied by iteratively reweighted least squares.
//!
//! **The solve** eliminates the samples in order and keeps what they say about the current
//! value `u` and the step `δ` that led to it as a sum of two squares,
//!
//! ```text
//! p (u − lag·δ − a)² + ν (δ − b)².
//! ```
//!
//! A new sample, the tension, the bending and the move to the next sample each update
//! `p`, `lag`, `ν` by sums, products and quotients of non-negative numbers, and `a`, `b` by
//! steps towards what is new. No update subtracts two large numbers, so no stiffness costs
//! accuracy, and a constant passes to the last bit. The normal equations, by contrast, hold
//! the data as the difference of entries `(ℓ2/h)⁴` large, and lose it from
//! `ℓ2/h ≈ 10³` on.
//!
//! **A cyclic sequence** ([`Penalty::cyclic`]) is a closed loop: the differences wrap, so
//! the last sample is the first one's neighbour and the two sums have `n` terms each. It is
//! cut at its heaviest sample and solved as the open sequence of the `n` samples from there
//! and the first two again, with those four pinned: once for the data with the pins at 0,
//! and once each for a unit first value and a unit first step without data. The first value
//! and step then minimise a quadratic in two variables. One elimination with three
//! right-hand sides, exact, and still `O(n)`.
//!
//! The module depends on nothing else in the crate, so the bench and the allocation gate
//! compile it on its own (`benches/measure_numeric.rs`, `tests/measure_numeric_alloc.rs`).

// Invariant 13: nalgebra has no structured least-squares solver; this one lives beside its
// callers in `measure`, in f64, and is tested against nalgebra's dense ones. Invariant 20:
// every sum is f64. Invariant 6: the buffers are reused.

/// A tension relative to the largest weight that settles what the data leaves open: a
/// slope seen by a single sample, or a gap without any penalty. It passes a constant.
const FAINT_TENSION: f64 = 1e-12;

/// The largest penalty coefficient. Stiffer is as stiff, over any sequence that fits in
/// memory, and the products of the solve stay finite.
const STIFFEST: f64 = 1e60;

/// The weight of a pinned sample, above any penalty.
const PIN: f64 = 1e100;

/// The penalty coefficients: `λ0`, `(ℓ1/h)²` and `(ℓ2/h)⁴`, and whether the sequence is a
/// closed loop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Penalty {
    pub damping: f64,
    pub tension: f64,
    pub bending: f64,
    /// The differences wrap from the last sample to the first.
    pub wrap: bool,
}

impl Penalty {
    /// The coefficients for damping `λ0`, tension and bending lengths `l1`, `l2` and
    /// spacing `h`, all lengths in the same unit.
    pub(crate) fn new(damping: f64, l1: f64, l2: f64, h: f64) -> Self {
        Self {
            damping: damping.min(STIFFEST),
            tension: (l1 / h).powi(2).min(STIFFEST),
            bending: (l2 / h).powi(4).min(STIFFEST),
            wrap: false,
        }
    }

    /// The same penalty on a closed loop of at least three samples: the differences wrap.
    pub(crate) fn cyclic(self) -> Self {
        Self { wrap: true, ..self }
    }
}

/// What one eliminated step leaves for the pass back, for `R` right-hand sides: the step
/// before sample `i` is `slope + value_gain·(uᵢ − value) + slope_gain·(δᵢ − slope)`.
#[derive(Debug, Clone, Copy)]
struct Link<const R: usize> {
    value_gain: f64,
    slope_gain: f64,
    value: [f64; R],
    slope: [f64; R],
}

/// Minimise `Σ wᵢ (uᵢ − oᵢ)² + tension Σ δᵢ² + bending Σ (δᵢ₊₁ − δᵢ)²` over an open
/// sequence of `n` samples, with `δᵢ = uᵢ₊₁ − uᵢ`, for `R` sets of observations at once.
///
/// `sample(i)` is `(wᵢ, oᵢ)`; an observation of weight 0 must still be finite. `out(i, uᵢ,
/// δᵢ)` is called for `i = n − 1` down to 0, with a `δ` of 0 at the last sample. `tension`
/// is positive.
#[inline(always)]
fn solve_open<const R: usize>(
    n: usize,
    sample: impl Fn(usize) -> (f64, [f64; R]),
    tension: f64,
    bending: f64,
    links: &mut Vec<Link<R>>,
    mut out: impl FnMut(usize, [f64; R], [f64; R]),
) {
    links.clear();
    if n == 0 {
        return;
    }
    // The first sample: no step leads to it.
    let (mut p, mut a) = sample(0);
    // The step after it: nothing known but the tension.
    let (mut lag, mut nu, mut b) = (1.0f64, tension, [0.0f64; R]);
    for i in 1..n {
        // Here the squares are in (uᵢ, δᵢ₋₁). The sample at `i`:
        let (w, o) = sample(i);
        if w > 0.0 {
            let total = p + w;
            let kept = p / total;
            let pull = w * kept * lag;
            nu += pull * lag;
            let (step, share) = (pull / nu, w / total);
            for r in 0..R {
                let miss = o[r] - a[r];
                // From the nearer of the two, so a value that becomes small keeps its digits.
                a[r] = if share < 0.5 {
                    a[r] + share * miss
                } else {
                    o[r] - kept * miss
                };
                b[r] += step * (miss - lag * b[r]);
            }
            p = total;
            lag *= kept;
        }
        if i + 1 == n {
            break;
        }
        // Eliminate δᵢ₋₁, which the bending ties to δᵢ.
        let stiff = bending + nu;
        let keep = bending / stiff;
        let all = 1.0 / (stiff + p * lag * lag);
        let mut link = Link {
            value_gain: p * lag * all,
            slope_gain: bending * all,
            value: a,
            slope: b,
        };
        let next_lag = lag * keep;
        for r in 0..R {
            link.value[r] += lag * b[r];
            a[r] += (lag - next_lag) * b[r];
        }
        links.push(link);
        p *= stiff * all;
        nu *= keep;
        // The tension on δᵢ, and the move to uᵢ₊₁ = uᵢ + δᵢ.
        let taut = nu + tension;
        for v in &mut b {
            *v *= nu / taut;
        }
        nu = taut;
        lag = next_lag + 1.0;
    }
    if n == 1 {
        out(0, a, [0.0; R]);
        return;
    }
    let mut u = a;
    let mut delta = b;
    for r in 0..R {
        u[r] += lag * b[r];
    }
    out(n - 1, u, [0.0; R]);
    for i in (0..n - 1).rev() {
        for r in 0..R {
            u[r] -= delta[r];
        }
        out(i, u, delta);
        if i > 0 {
            let link = &links[i - 1];
            for r in 0..R {
                delta[r] = link.slope[r]
                    + link.value_gain * (u[r] - link.value[r])
                    + link.slope_gain * (delta[r] - link.slope[r]);
            }
        }
    }
}

/// The smoother: its buffers, reused from call to call.
#[derive(Debug, Clone, Default)]
pub(crate) struct Smoother {
    /// The last solve's weights: the base weights times the robust ones, 0 at a gap.
    pub weights: Vec<f64>,
    /// The solution `u`.
    pub u: Vec<f64>,
    prev: Vec<f64>,
    links: Vec<Link<1>>,
    links_cyclic: Vec<Link<3>>,
    /// The three solutions of a cyclic problem.
    parts: Vec<[f64; 3]>,
}

impl Smoother {
    /// One weighted least-squares solve with weights `w`, into [`u`](Self::u). `false`
    /// when the solution is not finite.
    pub(crate) fn solve(&mut self, obs: &[f64], w: &[f64], p: Penalty) -> bool {
        self.weights.clear();
        self.weights.extend_from_slice(w);
        self.solve_weighted(obs, p)
    }

    /// The robust solve: a least-squares solve with the base weights `base`, then up to
    /// `max_iters` solves reweighted by `schedule`. Returns the reweighted solves run, or
    /// `None` when a solution is not finite.
    ///
    /// `schedule(k, r0)` gives the robust weight function for reweighted solve `k` (from
    /// 0), with `r0` the largest least-squares residual `|ûᵢ − uᵢ|` over the weighted
    /// samples, and whether it is the final loss. Sample `i` is then weighted
    /// `baseᵢ · ψ(ûᵢ − uᵢ)` on the last solve's residual. A loss that anneals, such as a
    /// graduated Tukey, returns a wider function first. The loop stops early once no
    /// sample moves by more than `tol` between solves under the final loss.
    pub(crate) fn solve_robust<F, W>(
        &mut self,
        obs: &[f64],
        base: &[f64],
        p: Penalty,
        max_iters: usize,
        tol: f64,
        mut schedule: F,
    ) -> Option<usize>
    where
        F: FnMut(usize, f64) -> (W, bool),
        W: Fn(f64) -> f64,
    {
        debug_assert_eq!(obs.len(), base.len());
        if !self.solve(obs, base, p) {
            return None;
        }
        let r0 = max_residual(obs, base, &self.u);
        let mut iters = 0;
        for k in 0..max_iters {
            let (psi, last) = schedule(k, r0);
            for ((w, &b), (&o, &u)) in self
                .weights
                .iter_mut()
                .zip(base)
                .zip(obs.iter().zip(&self.u))
            {
                *w = if b > 0.0 { b * psi(o - u) } else { 0.0 };
            }
            self.prev.clone_from(&self.u);
            if !self.solve_weighted(obs, p) {
                return None;
            }
            iters += 1;
            let moved = self
                .u
                .iter()
                .zip(&self.prev)
                .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
            if moved < tol && last {
                break;
            }
        }
        Some(iters)
    }

    /// One weighted solve with [`weights`](Self::weights), into [`u`](Self::u).
    fn solve_weighted(&mut self, obs: &[f64], p: Penalty) -> bool {
        let heaviest = self.weights.iter().copied().fold(0.0, f64::max);
        self.u.clear();
        self.u.resize(self.weights.len(), 0.0);
        if heaviest <= 0.0 {
            // No data: the prior.
            return true;
        }
        let tension = p.tension + FAINT_TENSION * heaviest;
        if p.wrap {
            self.solve_cyclic(obs, p, tension, heaviest);
        } else {
            let (w, u) = (&self.weights, &mut self.u);
            solve_open::<1>(
                w.len(),
                |i| {
                    let (w, o) = damped(w[i], obs[i], p.damping);
                    (w, [o])
                },
                tension,
                p.bending,
                &mut self.links,
                |i, [v], _| u[i] = v,
            );
        }
        // Every value is a sum from the last one down to the first.
        self.u.first().is_none_or(|v| v.is_finite())
    }

    /// [`solve_weighted`](Self::solve_weighted) on a closed loop. Kept out of line, so
    /// the open solve compiles as it did before there was a cyclic one.
    #[inline(never)]
    fn solve_cyclic(&mut self, obs: &[f64], p: Penalty, tension: f64, heaviest: f64) {
        let n = self.weights.len();
        assert!(n >= 3, "a cyclic system needs three samples");
        let weights = &self.weights;
        // The ring is cut at its heaviest sample. In a gap, next to no penalty would hold
        // the first value, and the data would be lost against the pins. Values are solved
        // for from that observation up, which leaves a constant exact.
        let cut = weights.iter().position(|&w| w == heaviest).unwrap_or(0);
        let origin = damped(heaviest, obs[cut], p.damping).1;
        let sample = |i: usize| {
            let i = if cut + i < n { cut + i } else { cut + i - n };
            let (w, o) = damped(weights[i], obs[i], p.damping);
            (w, o - origin)
        };
        self.parts.clear();
        self.parts.resize(n, [0.0; 3]);
        let parts = &mut self.parts;
        // The energy of a unit first value and a unit first step, `[aa, ab, bb]`, and the
        // data's pull on each. The solution with the pins at 0 is orthogonal to both.
        let (mut e, mut g) = ([0.0f64; 3], [0.0f64; 2]);
        let mut add = |k: f64, a: f64, b: f64| {
            e[0] += k * a * a;
            e[1] += k * a * b;
            e[2] += k * b * b;
        };
        let mut after = [0.0f64; 3];
        solve_open::<3>(
            n + 2,
            |i| match i % n {
                0 => (PIN, [0.0, 1.0, 0.0]),
                1 => (PIN, [0.0, 1.0, 1.0]),
                _ => {
                    let (w, o) = sample(i);
                    (w, [o, 0.0, 0.0])
                }
            },
            tension,
            p.bending,
            &mut self.links_cyclic,
            |i, u, delta| {
                if i < n {
                    let (w, o) = sample(i);
                    add(w, u[1], u[2]);
                    add(tension, delta[1], delta[2]);
                    add(p.bending, after[1] - delta[1], after[2] - delta[2]);
                    g[0] += w * o * u[1];
                    g[1] += w * o * u[2];
                    parts[i] = u;
                }
                after = delta;
            },
        );
        let across = e[1] / e[2];
        let value = (g[0] - across * g[1]) / (e[0] - across * e[1]);
        let step = (g[1] - e[1] * value) / e[2];
        let (head, tail) = self.u.split_at_mut(cut);
        for (u, part) in tail.iter_mut().chain(head).zip(&self.parts) {
            *u = origin + part[0] + value * part[1] + step * part[2];
        }
    }
}

/// A sample of weight `w` at `obs` and the damping towards 0, as one weighted sample. The
/// observation of a sample without weight is never read.
#[inline]
fn damped(w: f64, obs: f64, damping: f64) -> (f64, f64) {
    if w > 0.0 {
        let total = w + damping;
        (
            total,
            if damping > 0.0 {
                obs * (w / total)
            } else {
                obs
            },
        )
    } else {
        (damping, 0.0)
    }
}

/// The largest `|obs − u|` over the samples with a positive weight; 0 without any.
fn max_residual(obs: &[f64], w: &[f64], u: &[f64]) -> f64 {
    obs.iter()
        .zip(w)
        .zip(u)
        .filter(|((_, w), _)| **w > 0.0)
        .fold(0.0f64, |m, ((o, _), x)| m.max((o - x).abs()))
}
