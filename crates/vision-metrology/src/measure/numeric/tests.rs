//! The min-path against brute force, and the smoother against dense solves, each on an
//! open sequence and on a ring.

use std::f64::consts::TAU;

use nalgebra::{DMatrix, DVector};

use super::minpath::{Grid, LayeredPath, Steps};
use super::whittaker::{Penalty, Smoother};

/// A seeded LCG in `[0, 1)`.
pub(crate) struct Lcg(pub u64);

impl Lcg {
    pub(crate) fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn below(&mut self, n: usize) -> usize {
        ((self.next() * n as f64) as usize).min(n - 1)
    }
}

// ── the min-path ───────────────────────────────────────────────────────────

/// One step's cost in f64, `+∞` past the band.
fn step_cost(g: Grid, st: &Steps, from: usize, to: usize) -> f64 {
    let (p, a0, a1) = g.coords(from);
    let (q, b0, b1) = g.coords(to);
    let (d0, d1) = (a0.abs_diff(b0), a1.abs_diff(b1));
    if d0 > st.band[0] || d1 > st.band[1] {
        return f64::INFINITY;
    }
    f64::from(st.switch[p * g.planes + q])
        + f64::from(st.coef[0]) * (d0 * d0) as f64
        + f64::from(st.coef[1]) * (d1 * d1) as f64
}

/// A path's cost in f64: the unaries and the steps, on a ring also the last back to the first.
fn path_cost(dp: &LayeredPath, st: &Steps, path: &[usize], ring: bool) -> f64 {
    let (g, n) = (dp.grid(), dp.layers());
    let unary: f64 = (0..n).map(|k| f64::from(dp.unary(k)[path[k]])).sum();
    let steps =
        (0..if ring { n } else { n - 1 }).map(|k| step_cost(g, st, path[k], path[(k + 1) % n]));
    unary + steps.sum::<f64>()
}

/// Every path's cost, by enumeration: the best cost and path, the runner-up's cost, and
/// the max-marginals `layers × states`.
struct Brute {
    best: f64,
    second: f64,
    path: Vec<usize>,
    marginals: Vec<f64>,
}

fn brute(dp: &LayeredPath, st: &Steps, ring: bool) -> Brute {
    let (n, s) = (dp.layers(), dp.grid().states());
    let mut out = Brute {
        best: f64::INFINITY,
        second: f64::INFINITY,
        path: vec![0; n],
        marginals: vec![f64::INFINITY; n * s],
    };
    let mut path = vec![0usize; n];
    for code in 0..s.pow(n as u32) {
        let mut rest = code;
        for p in &mut path {
            (*p, rest) = (rest % s, rest / s);
        }
        let cost = path_cost(dp, st, &path, ring);
        if cost < out.best {
            out.second = out.best;
            out.best = cost;
            out.path.clone_from(&path);
        } else {
            out.second = out.second.min(cost);
        }
        for (k, &p) in path.iter().enumerate() {
            let m = &mut out.marginals[k * s + p];
            *m = m.min(cost);
        }
    }
    out
}

/// A random instance: grid, steps and unaries, with states and whole planes missing now and
/// then, and a pinned layer. `tied` draws small integers, so that paths tie exactly.
fn random_instance(rng: &mut Lcg, dp: &mut LayeredPath, ring: bool, tied: bool) -> Steps {
    let planes = 1 + rng.below(2);
    let dims = match tied {
        true => [1 + rng.below(4), 1],
        false if rng.next() < 0.5 => [2 + rng.below(2), 2 + rng.below(2)],
        false => [3 + rng.below(4), 1],
    };
    let states = planes * dims[0] * dims[1];
    let layers = 2 + rng.below(if tied { 4 } else { 3 - usize::from(states > 8) });
    let draw = |rng: &mut Lcg, lo: f64, hi: f64| {
        let v = lo + (hi - lo) * rng.next();
        if tied { v.round() as f32 } else { v as f32 }
    };
    let switch = (0..planes * planes)
        .map(|i| {
            if i % (planes + 1) == 0 {
                0.0
            } else {
                draw(rng, 0.0, 3.0)
            }
        })
        .collect();
    let steps = Steps {
        coef: [draw(rng, 0.0, 2.0), draw(rng, 0.0, 2.0)],
        band: [usize::from(!tied) + rng.below(3), 1 + rng.below(2)],
        switch,
    };
    let grid = Grid { planes, dims };
    if ring {
        dp.reset_periodic(layers, grid, &steps);
    } else {
        dp.reset(layers, grid, &steps);
    }
    // Now and then most states are missing, so some instances have no path.
    let missing = if rng.next() < 0.15 { 0.6 } else { 0.1 };
    let top = if tied && rng.next() < 0.3 { 0.0 } else { 3.0 };
    for k in 0..layers {
        for u in dp.unary_mut(k) {
            *u = if rng.next() < missing {
                f32::INFINITY
            } else {
                draw(rng, -top, top)
            };
        }
    }
    if planes > 1 && rng.next() < 0.4 {
        let (k, p, cells) = (rng.below(layers), rng.below(planes), dims[0] * dims[1]);
        dp.unary_mut(k)[p * cells..(p + 1) * cells].fill(f32::INFINITY);
    }
    if !ring && rng.next() < 0.5 {
        let at = [rng.below(dims[0]), rng.below(dims[1])];
        dp.pin(rng.below(layers), rng.below(planes), at, at, 50.0);
    }
    steps
}

/// The solver's max-marginals against brute force: never below the truth, and equal to
/// it wherever the truth is under `limit`.
fn check_marginals(dp: &LayeredPath, want: &Brute, limit: f64) {
    let s = dp.grid().states();
    for (i, &w) in want.marginals.iter().enumerate() {
        let m = dp.max_marginal(i / s, i % s);
        let tol = 1e-4 * (1.0 + w.abs());
        let equal = if w.is_infinite() {
            m == w
        } else {
            (m - w).abs() < tol
        };
        assert!(
            equal || (w >= limit - tol && m >= w - tol),
            "layer {} state {}: {m} vs {w}",
            i / s,
            i % s
        );
    }
}

/// Real and tied costs, on open paths and on rings; one solver throughout, so nothing of the
/// last instance may be left in it.
#[test]
fn the_path_and_max_marginals_equal_brute_force() {
    let mut dp = LayeredPath::default();
    for (ring, tied, seed) in [
        (false, false, 83),
        (false, true, 7),
        (true, false, 151),
        (true, true, 2024),
    ] {
        let mut rng = Lcg(seed);
        let (mut checked, mut unique, mut infeasible, mut early) = (0, 0, 0, 0);
        for _ in 0..400 {
            let steps = random_instance(&mut rng, &mut dp, ring, tied);
            let want = brute(&dp, &steps, ring);
            let alone = dp
                .solve_with(false)
                .map(|c| (c.to_bits(), dp.path().to_vec()));
            let Some(best) = dp.solve() else {
                assert_eq!((want.best, alone), (f64::INFINITY, None), "no path found");
                infeasible += 1;
                continue;
            };
            assert_eq!(
                alone,
                Some((best.to_bits(), dp.path().to_vec())),
                "the forward pass alone"
            );
            let tol = if tied { 0.0 } else { 1e-4 * (1.0 + best.abs()) };
            assert!(
                (best - want.best).abs() <= tol,
                "best {best} vs {}",
                want.best
            );
            let cost = path_cost(&dp, &steps, dp.path(), ring);
            assert!((cost - best).abs() <= tol, "path {cost} vs {best}");
            if want.second - want.best > 1e-3 {
                assert_eq!(dp.path(), &want.path[..]);
                unique += 1;
            }
            // A ring's marginals are exact up to the bound, and everywhere once refined.
            assert!(dp.bound() >= best - tol);
            early += usize::from(dp.bound().is_finite());
            check_marginals(&dp, &want, dp.bound());
            while dp.refine() {}
            assert_eq!(dp.bound(), f64::INFINITY);
            check_marginals(&dp, &want, f64::INFINITY);
            checked += 1;
        }
        let ties = checked - unique;
        assert!(
            checked > 250
                && infeasible > 5
                && ties >= if tied { 100 } else { 0 }
                && early >= if ring { 50 } else { 0 },
            "ring {ring}, tied {tied}: {checked} checked, {ties} ties, {infeasible} without a path, {early} early"
        );
    }
}

#[test]
fn ties_go_to_the_lower_index() {
    let mut dp = LayeredPath::default();
    let steps = Steps {
        coef: [1.0, 1.0],
        band: [1, 1],
        switch: vec![0.0, 1.0, 1.0, 0.0],
    };
    let grid = Grid {
        planes: 2,
        dims: [3, 2],
    };
    dp.reset(5, grid, &steps);
    assert_eq!(dp.solve(), Some(0.0));
    assert_eq!(dp.path(), &[0; 5]);
}

#[test]
fn a_hard_constraint_can_make_the_path_infeasible() {
    // Layer 0 only at cell 0, layer 1 only at cell 5, steps of at most 2 cells.
    let mut dp = LayeredPath::default();
    let steps = Steps {
        coef: [0.1, 0.0],
        band: [2, 0],
        switch: vec![0.0],
    };
    let grid = Grid {
        planes: 1,
        dims: [6, 1],
    };
    dp.reset(2, grid, &steps);
    dp.unary_mut(0)[1..].fill(f32::INFINITY);
    dp.unary_mut(1)[..5].fill(f32::INFINITY);
    assert_eq!(dp.solve(), None);
    // As soft pins it has a path, which breaks the weaker pin.
    dp.reset(2, grid, &steps);
    dp.pin(0, 0, [0, 0], [0, 0], 100.0);
    dp.pin(1, 0, [5, 0], [5, 0], 50.0);
    assert_eq!(dp.solve(), Some(50.0));
    assert_eq!(dp.path(), &[0, 0]);
}

/// A ring like the edge tracker's: a present plane with one candidate per layer near a
/// slowly varying offset, now and then a second one or none, and an absent plane.
fn edge_ring(dp: &mut LayeredPath, layers: usize, bins: usize, seed: u64) {
    let mut rng = Lcg(seed);
    let grid = Grid {
        planes: 2,
        dims: [bins, 1],
    };
    let steps = Steps {
        coef: [0.0125, 0.0],
        band: [8, 0],
        switch: vec![0.0, 2.0, 2.0, 0.0],
    };
    dp.reset_periodic(layers, grid, &steps);
    for k in 0..layers {
        let u = dp.unary_mut(k);
        u[..bins].fill(f32::INFINITY);
        u[bins..].fill(-1.0);
        let m = (bins as f64 / 2.0 + 6.0 * (TAU * k as f64 / layers as f64).sin()).round();
        let m = m as usize;
        if rng.next() > 0.08 {
            u[m] = -3.6 + 0.4 * rng.next() as f32;
        }
        if rng.next() < 0.3 {
            u[(m + 12 + rng.below(4)) % bins] = -2.5 - rng.next() as f32;
        }
    }
}

/// The search must not try every start of a ring: that is its cost.
#[test]
fn a_clear_ring_takes_few_starts() {
    let (layers, bins) = (150, 41);
    let mut dp = LayeredPath::default();
    let (mut path_only, mut with_rivals) = (Vec::new(), Vec::new());
    for seed in 0..40 {
        edge_ring(&mut dp, layers, bins, seed);
        let best = dp.solve_with(false).expect("a cycle");
        assert!(dp.bound() >= best);
        path_only.push(dp.starts_explored());

        // With max-marginals, refined until the cheapest other state of every layer with a
        // present path state is exact, as the edge tracker reads its margins.
        dp.solve().expect("a cycle");
        let rival = |dp: &LayeredPath, k: usize| {
            let others = (0..2 * bins).filter(|&s| s != dp.path()[k]);
            others
                .map(|s| dp.max_marginal(k, s))
                .fold(f64::INFINITY, f64::min)
        };
        loop {
            let present = (0..layers).filter(|&k| dp.path()[k] < bins);
            let costliest = present.map(|k| rival(&dp, k)).fold(best, f64::max);
            if costliest <= dp.bound() || !dp.refine() {
                break;
            }
        }
        with_rivals.push(dp.starts_explored());
    }
    // Measured: 42 starts over the 40 rings, at most 3.
    let (total, most) = (path_only.iter().sum::<usize>(), path_only.iter().max());
    assert!(total <= 60 && most <= Some(&5), "{path_only:?}");
    // Measured: 26 of the 40 rings take 2 or 3 starts; the rest 18 to 42. Where some
    // layer's rival costs more than leaving the edge at the cut does, every absent bin of
    // the cut layer is a start to rule out: the edge tracker caps these refinements.
    let few = with_rivals.iter().filter(|&&c| c <= 3).count();
    assert!(
        few >= 20 && with_rivals.iter().all(|&c| c <= bins + 4),
        "{with_rivals:?}"
    );
}

// ── the smoother ───────────────────────────────────────────────────────────

fn rel_diff(got: &[f64], want: &[f64]) -> f64 {
    let diff: f64 = got.iter().zip(want).map(|(a, b)| (a - b).powi(2)).sum();
    let norm: f64 = want.iter().map(|b| b * b).sum();
    (diff / norm).sqrt()
}

/// The least-squares problem itself, its rows from the largest down, by nalgebra's QR. It
/// loses half the digits the normal equations do, and so reaches stiffer problems.
fn dense(obs: &[f64], w: &[f64], p: Penalty) -> Vec<f64> {
    let n = obs.len();
    let at = |i: usize| if p.wrap { i % n } else { i };
    let mut rows: Vec<(Vec<(usize, f64)>, f64)> = Vec::new();
    let k = p.bending.sqrt();
    for i in 0..if p.wrap { n } else { n - 2 } {
        rows.push((vec![(i, k), (at(i + 1), -2.0 * k), (at(i + 2), k)], 0.0));
    }
    let k = p.tension.sqrt();
    for i in 0..if p.wrap { n } else { n - 1 } {
        rows.push((vec![(i, -k), (at(i + 1), k)], 0.0));
    }
    for i in 0..n {
        rows.push((vec![(i, p.damping.sqrt())], 0.0));
        // What a gap holds is never read.
        let y = if w[i] > 0.0 {
            w[i].sqrt() * obs[i]
        } else {
            0.0
        };
        rows.push((vec![(i, w[i].sqrt())], y));
    }
    let size = |row: &(Vec<(usize, f64)>, f64)| row.0.iter().fold(0.0f64, |m, v| m.max(v.1.abs()));
    rows.sort_by(|a, b| size(b).total_cmp(&size(a)));
    let mut a = DMatrix::zeros(rows.len(), n);
    let mut y = DVector::zeros(rows.len());
    for (r, (row, rhs)) in rows.iter().enumerate() {
        for &(c, v) in row {
            a[(r, c)] += v;
        }
        y[r] = *rhs;
    }
    let qr = a.qr();
    let x: Option<DVector<f64>> = qr.r().solve_upper_triangular(&(qr.q().transpose() * y));
    x.expect("full rank").as_slice().to_vec()
}

/// Observations and weights: about 30% of the samples after the second are gaps, which hold NaN.
fn with_gaps(rng: &mut Lcg, n: usize) -> (Vec<f64>, Vec<f64>) {
    (0..n)
        .map(|i| {
            let (y, w) = ((0.2 * i as f64).sin() * 5.0 + rng.next(), rng.next() + 0.1);
            if i > 1 && rng.next() < 0.3 {
                (f64::NAN, 0.0)
            } else {
                (y, w)
            }
        })
        .unzip()
}

#[test]
fn the_smoother_matches_a_dense_solve() {
    let mut rng = Lcg(23);
    let mut sm = Smoother::default();
    for n in [3usize, 4, 5, 7, 40, 90] {
        for bending in [0.0, 2.0, 6.0, 60.0, 300.0, 1500.0] {
            for (damping, tension) in [(0.0, 0.0), (0.02, 0.0), (0.0, 7.0), (0.1, 200.0)] {
                if bending + tension == 0.0 {
                    continue;
                }
                let (obs, w) = with_gaps(&mut rng, n);
                let open = Penalty::new(damping, tension, bending, 1.0 + rng.next());
                for p in [open, open.cyclic()] {
                    assert!(sm.solve(&obs, &w, p));
                    let err = rel_diff(&sm.u, &dense(&obs, &w, p));
                    assert!(err < 1e-8, "n {n} {p:?}: relative error {err:e}");
                }
            }
        }
    }
}

/// Next to no penalty and a gap, wherever the gap is on the ring.
#[test]
fn a_gap_at_the_seam_is_bridged_as_well_as_any_other() {
    let mut rng = Lcg(31);
    let mut sm = Smoother::default();
    let n = 40;
    for (l1, l2) in [(0.0, 0.0), (1e-3, 0.0), (0.0, 1e-2), (0.1, 0.03)] {
        for width in [2, 4, n / 2] {
            for from in [0, n - 1, n - 2, n - width / 2, n / 3] {
                let obs: Vec<f64> = (0..n).map(|_| 10.0 * rng.next() - 5.0).collect();
                let mut w: Vec<f64> = (0..n).map(|_| rng.next() + 0.1).collect();
                (from..from + width).for_each(|i| w[i % n] = 0.0);
                let p = Penalty::new(0.0, l1, l2, 1.0).cyclic();
                assert!(sm.solve(&obs, &w, p));
                // The tension that decides what the data leaves open.
                let heaviest = w.iter().copied().fold(0.0, f64::max);
                let tension = p.tension + 1e-12 * heaviest;
                let err = rel_diff(&sm.u, &dense(&obs, &w, Penalty { tension, ..p }));
                assert!(err < 1e-8, "{p:?}, {width} from {from}: {err:e}");
            }
        }
    }
}

/// Every stiffness a config can ask for, up to `f32::MAX` px at a spacing of `1e-3`.
const LENGTHS: [f64; 9] = [0.0, 1.0, 30.0, 100.0, 1e3, 1e4, 1e6, 1e12, 3e41];

/// Weights over `n` samples: all there; every third missing; a long gap; two neighbours
/// only; one alone; two far apart, one of them hardly trusted.
fn supports(n: usize) -> Vec<Vec<f64>> {
    let of = |f: &dyn Fn(usize) -> f64| (0..n).map(f).collect::<Vec<f64>>();
    let yes = |b: bool| if b { 1.0 } else { 0.0 };
    vec![
        of(&|_| 1.0),
        of(&|i| yes(i % 3 != 1)),
        of(&|i| yes(i < 4 || i > n - 3)),
        of(&|i| yes(i == n / 2 || i == n / 2 + 1)),
        of(&|i| yes(i == n / 5)),
        of(&|i| yes(i == 1) + 1e-9 * yes(i == n - 2)),
    ]
}

/// A constant passes at any stiffness, with any support; so does a ramp on an open sequence
/// without tension.
#[test]
fn a_constant_and_a_ramp_pass_at_any_stiffness() {
    let mut sm = Smoother::default();
    for n in [5usize, 361, 20_000] {
        for (s, w) in supports(n).into_iter().enumerate() {
            for (tension, bending) in [0.0, 2.0, 1e5]
                .into_iter()
                .flat_map(|t| LENGTHS.map(|b| (t, b)))
            {
                let open = Penalty::new(0.0, tension, bending, 1.0);
                let ramp = tension == 0.0 && bending > 0.0 && s < 4 && n < 1000;
                for (p, slope) in [
                    (open, 0.0),
                    (open.cyclic(), 0.0),
                    (open, if ramp { -0.03 } else { 0.0 }),
                ] {
                    let want = |i: usize| 8.1 + slope * i as f64;
                    let obs: Vec<f64> = (0..n)
                        .map(|i| if w[i] > 0.0 { want(i) } else { f64::NAN })
                        .collect();
                    assert!(sm.solve(&obs, &w, p), "{p:?}");
                    let off = (0..n).fold(0.0f64, |m, i| m.max((sm.u[i] - want(i)).abs()));
                    let line: Vec<f64> = (0..n).map(want).collect();
                    let (constant, rel) = (slope == 0.0, rel_diff(&sm.u, &line));
                    assert!(
                        rel < 1e-8 && (off < 1e-9 || !constant),
                        "n {n}, support {s}, slope {slope}, {p:?}: off by {off:e}, {rel:e} of the line"
                    );
                }
            }
        }
    }
}

#[test]
fn a_smoother_without_data_returns_the_prior() {
    let mut sm = Smoother::default();
    for p in [
        Penalty::new(0.0, 0.0, 4.0, 1.0),
        Penalty::new(0.3, 1.0, 0.0, 1.0),
    ] {
        for p in [p, p.cyclic()] {
            assert!(sm.solve(&[f64::NAN; 6], &[0.0; 6], p));
            assert_eq!(sm.u, [0.0; 6]);
        }
    }
    // One sample alone is its own answer, and none is none.
    for p in [
        Penalty::new(0.0, 2.0, 4.0, 1.0),
        Penalty::new(0.0, 0.0, 0.0, 1.0),
    ] {
        assert!(sm.solve(&[3.0], &[0.5], p) && sm.u == [3.0]);
        assert!(sm.solve(&[], &[], p) && sm.u.is_empty());
        assert!(sm.solve(&[3.0, f64::NAN], &[0.5, 0.0], p) && sm.u == [3.0, 3.0]);
    }
    // A non-finite observation with weight is refused.
    let p = Penalty::new(0.0, 0.0, 4.0, 1.0);
    assert!(!sm.solve(&[1.0, f64::NAN, 1.0], &[1.0; 3], p));
}

/// A Huber weight of scale `k`.
fn huber(k: f64) -> impl Fn(f64) -> f64 {
    move |r: f64| if r.abs() <= k { 1.0 } else { k / r.abs() }
}

#[test]
fn the_robust_smoother_matches_a_dense_irls() {
    let n = 80;
    let mut rng = Lcg(3);
    let mut obs: Vec<f64> = (0..n)
        .map(|i| (TAU * i as f64 / n as f64).cos() + 0.1 * rng.next())
        .collect();
    // Outliers in the middle and on both sides of the seam.
    let outliers = [0, 17, 60, 61, n - 2];
    for i in outliers {
        obs[i] += 8.0;
    }
    let mut base = vec![1.0; n];
    (base[41], base[n - 1]) = (0.5, 0.0);
    let open = Penalty::new(0.0, 0.0, 5.0, 1.0);
    let mut sm = Smoother::default();
    for p in [open, open.cyclic()] {
        let iters = sm.solve_robust(&obs, &base, p, 6, 0.0, |_, _| (huber(0.3), true));
        assert_eq!(iters, Some(6));
        let mut u = dense(&obs, &base, p);
        for _ in 0..6 {
            let w: Vec<f64> = (0..n)
                .map(|i| base[i] * huber(0.3)(obs[i] - u[i]))
                .collect();
            u = dense(&obs, &w, p);
        }
        let err = rel_diff(&sm.u, &u);
        assert!(err < 1e-8, "{p:?}: {err:e} off the dense IRLS");
        assert!(outliers.iter().all(|&i| sm.weights[i] < 0.1) && sm.weights[n - 1] == 0.0);
    }
}

#[test]
fn the_robust_smoother_stops_once_the_final_loss_settles() {
    let n = 60;
    let obs: Vec<f64> = (0..n).map(|i| 0.01 * i as f64).collect();
    let base = vec![1.0; n];
    let mut sm = Smoother::default();
    let p = Penalty::new(0.0, 0.0, 3.0, 1.0);
    // A schedule that is final only from its third solve on.
    let mut seen = Vec::new();
    let iters = sm
        .solve_robust(&obs, &base, p, 20, 1e-6, |k, r0| {
            seen.push(r0);
            (huber(1.0), k >= 2)
        })
        .expect("solved");
    // Linear data is smoothed exactly, so nothing moves; the loop stops at the first final solve.
    assert_eq!(iters, 3);
    assert!(seen.iter().all(|&r| r == seen[0] && r < 1e-6));
}
