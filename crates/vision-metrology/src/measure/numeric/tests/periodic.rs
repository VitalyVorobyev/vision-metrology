//! The periodic min-path against brute force, and the cyclic smoother against dense
//! solves.

use std::f64::consts::TAU;

use nalgebra::{DMatrix, DVector};

use super::{Lcg, dense_rows, huber, rel_diff, step_cost};
use crate::measure::numeric::minpath::{Grid, LayeredPath, Steps};
use crate::measure::numeric::whittaker::{Penalty, Smoother};

// ── the periodic min-path ──────────────────────────────────────────────────

/// A cycle's cost in f64: the unaries, the steps, and the step from the last layer back
/// to the first.
fn cycle_cost(dp: &LayeredPath, st: &Steps, path: &[usize]) -> f64 {
    let (g, n) = (dp.grid(), dp.layers());
    (0..n)
        .map(|k| f64::from(dp.unary(k)[path[k]]) + step_cost(g, st, path[k], path[(k + 1) % n]))
        .sum()
}

/// Every cycle's cost, by enumeration: the best, the runner-up, and the max-marginals
/// `layers × states`.
struct Brute {
    best: f64,
    second: f64,
    path: Vec<usize>,
    marginals: Vec<f64>,
}

fn brute(dp: &LayeredPath, st: &Steps) -> Brute {
    let (n, s) = (dp.layers(), dp.grid().states());
    let mut out = Brute {
        best: f64::INFINITY,
        second: f64::INFINITY,
        path: vec![0; n],
        marginals: vec![f64::INFINITY; n * s],
    };
    let mut path = vec![0usize; n];
    loop {
        let cost = cycle_cost(dp, st, &path);
        if cost.is_finite() {
            if cost < out.best {
                out.second = out.best;
                out.best = cost;
                out.path.clone_from(&path);
            } else if cost < out.second {
                out.second = cost;
            }
            for (k, &p) in path.iter().enumerate() {
                let m = &mut out.marginals[k * s + p];
                *m = m.min(cost);
            }
        }
        let mut k = 0;
        loop {
            if k == n {
                return out;
            }
            path[k] += 1;
            if path[k] < s {
                break;
            }
            path[k] = 0;
            k += 1;
        }
    }
}

/// A random periodic instance: grid, steps and unaries, some states missing, now and
/// then a whole plane of a layer.
fn random_ring(rng: &mut Lcg, dp: &mut LayeredPath) -> Steps {
    let planes = 1 + rng.below(2);
    let dims = if rng.next() < 0.5 {
        [2 + rng.below(2), 2 + rng.below(2)]
    } else {
        [3 + rng.below(4), 1]
    };
    let layers = 2 + rng.below(if planes * dims[0] * dims[1] > 8 { 2 } else { 3 });
    let grid = Grid { planes, dims };
    let mut switch = vec![0.0f32; planes * planes];
    for (i, v) in switch.iter_mut().enumerate() {
        if i % (planes + 1) != 0 {
            *v = (3.0 * rng.next()) as f32;
        }
    }
    let steps = Steps {
        coef: [(2.0 * rng.next()) as f32, (2.0 * rng.next()) as f32],
        band: [1 + rng.below(3), 1 + rng.below(2)],
        switch,
    };
    dp.reset_periodic(layers, grid, &steps);
    let missing = if rng.next() < 0.15 { 0.6 } else { 0.1 };
    for k in 0..layers {
        for u in dp.unary_mut(k) {
            *u = if rng.next() < missing {
                f32::INFINITY
            } else {
                (10.0 * rng.next() - 5.0) as f32
            };
        }
    }
    if planes > 1 && rng.next() < 0.4 {
        let (k, p) = (rng.below(layers), rng.below(planes));
        let cells = dims[0] * dims[1];
        dp.unary_mut(k)[p * cells..(p + 1) * cells].fill(f32::INFINITY);
    }
    steps
}

fn tol(x: f64) -> f64 {
    1e-4 * (1.0 + x.abs())
}

/// The solver's max-marginals against brute force: never below the truth, and equal to
/// it wherever the truth is under `limit`.
fn check_marginals(dp: &LayeredPath, want: &Brute, limit: f64) {
    let s = dp.grid().states();
    for k in 0..dp.layers() {
        for st in 0..s {
            let (m, w) = (dp.max_marginal(k, st), want.marginals[k * s + st]);
            if w.is_infinite() {
                assert!(m.is_infinite(), "layer {k} state {st}: {m}, brute force ∞");
                continue;
            }
            assert!(m >= w - tol(w), "layer {k} state {st}: {m} under {w}");
            if w < limit - tol(w) {
                assert!((m - w).abs() < tol(w), "layer {k} state {st}: {m} vs {w}");
            }
        }
    }
}

#[test]
fn the_best_cycle_and_its_max_marginals_equal_brute_force() {
    let mut rng = Lcg(151);
    let mut dp = LayeredPath::default();
    let (mut checked, mut paths, mut infeasible, mut early, mut starts) = (0, 0, 0, 0, 0);
    for _ in 0..400 {
        let steps = random_ring(&mut rng, &mut dp);
        let want = brute(&dp, &steps);
        let Some(best) = dp.solve() else {
            assert!(
                want.best.is_infinite(),
                "no cycle found, brute force {}",
                want.best
            );
            infeasible += 1;
            continue;
        };
        assert!(
            (best - want.best).abs() < tol(want.best),
            "best {best} vs {}",
            want.best
        );
        // The path is a cycle of that cost, and the brute-force one where that is unique.
        let cost = cycle_cost(&dp, &steps, dp.path());
        assert!((cost - best).abs() < tol(best), "path {cost} vs {best}");
        if want.second - want.best > 1e-3 {
            assert_eq!(dp.path(), &want.path[..]);
            paths += 1;
        }
        // Before refining: exact up to the bound, never below the truth.
        let bound = dp.bound();
        assert!(bound >= best - tol(best), "bound {bound} under best {best}");
        starts += dp.starts_explored();
        early += usize::from(bound.is_finite());
        check_marginals(&dp, &want, bound);
        // Refined to the end: exact everywhere.
        while dp.refine() {}
        assert_eq!(dp.bound(), f64::INFINITY);
        check_marginals(&dp, &want, f64::INFINITY);
        checked += 1;
    }
    eprintln!(
        "{checked} rings, {paths} unique cycles, {infeasible} infeasible, {early} solved \
         before every start, {:.2} starts each",
        starts as f64 / checked as f64
    );
    assert!(checked > 300 && paths > 250 && infeasible > 5 && early > 100);
}

/// A small ring with integer costs, so that cycles tie exactly: up to 6 layers and 8
/// states of one or two planes, a band of 0 to 2, a switch cost of 0 to 2, and unaries
/// that are flat, or small integers, with holes.
fn tied_ring(rng: &mut Lcg, dp: &mut LayeredPath) -> Steps {
    let planes = 1 + rng.below(2);
    let cells = 1 + rng.below(if planes == 2 { 4 } else { 8 });
    let states = planes * cells;
    // Brute force enumerates states^layers cycles.
    let mut layers = 2 + rng.below(5);
    while states.pow(layers as u32) > 40_000 {
        layers -= 1;
    }
    let grid = Grid {
        planes,
        dims: [cells, 1],
    };
    let mut switch = vec![0.0f32; planes * planes];
    for (i, v) in switch.iter_mut().enumerate() {
        if i % (planes + 1) != 0 {
            *v = rng.below(3) as f32;
        }
    }
    let steps = Steps {
        coef: [rng.below(3) as f32, 0.0],
        band: [rng.below(3), 0],
        switch,
    };
    dp.reset_periodic(layers, grid, &steps);
    let flat = rng.next() < 0.25;
    let holes = [0.0, 0.1, 0.4][rng.below(3)];
    let levels = 1 + rng.below(4);
    for k in 0..layers {
        for u in dp.unary_mut(k) {
            *u = if rng.next() < holes {
                f32::INFINITY
            } else if flat {
                0.0
            } else {
                rng.below(levels) as f32
            };
        }
    }
    steps
}

#[test]
fn flat_and_tied_rings_equal_brute_force() {
    let mut rng = Lcg(2024);
    let mut dp = LayeredPath::default();
    let (mut checked, mut tied, mut infeasible, mut largest) = (0, 0, 0, 0);
    for _ in 0..1500 {
        let steps = tied_ring(&mut rng, &mut dp);
        let want = brute(&dp, &steps);
        largest = largest.max(dp.grid().states().pow(dp.layers() as u32));
        for marginals in [false, true] {
            let Some(best) = dp.solve_with(marginals) else {
                assert!(
                    want.best.is_infinite(),
                    "no cycle, brute force {}",
                    want.best
                );
                infeasible += usize::from(marginals);
                continue;
            };
            // Integer costs: the best cycle's cost is exact, and the path attains it.
            assert_eq!(best, want.best);
            assert_eq!(cycle_cost(&dp, &steps, dp.path()), best);
            if !marginals {
                continue;
            }
            let bound = dp.bound();
            assert!(bound >= best);
            check_marginals(&dp, &want, bound);
            while dp.refine() {}
            check_marginals(&dp, &want, f64::INFINITY);
            checked += 1;
            tied += usize::from(want.second == want.best);
        }
    }
    eprintln!(
        "{checked} rings, {tied} with a tied best cycle, {infeasible} infeasible, up to \
         {largest} cycles"
    );
    assert!(
        checked > 1000 && tied > 500 && infeasible > 20,
        "{checked} {tied} {infeasible}"
    );
}

#[test]
fn the_forward_pass_alone_gives_the_same_cycle() {
    let mut rng = Lcg(23);
    let mut dp = LayeredPath::default();
    for _ in 0..200 {
        random_ring(&mut rng, &mut dp);
        let full = dp.solve().map(|c| (c.to_bits(), dp.path().to_vec()));
        let fwd = dp
            .solve_with(false)
            .map(|c| (c.to_bits(), dp.path().to_vec()));
        assert_eq!(full, fwd);
    }
}

/// A ring like the edge tracker's: a present plane with one candidate per layer near a
/// slowly varying offset, now and then a second one or none, and an absent plane. The
/// layers are rotated by `shift`.
fn edge_ring(dp: &mut LayeredPath, layers: usize, bins: usize, shift: usize, rng: &mut Lcg) {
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
        let u = dp.unary_mut((k + shift) % layers);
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

#[test]
fn where_the_ring_starts_does_not_change_the_cycle() {
    let (layers, bins) = (90, 41);
    let mut dp = LayeredPath::default();
    edge_ring(&mut dp, layers, bins, 0, &mut Lcg(5));
    let best = dp.solve().expect("a cycle");
    let path = dp.path().to_vec();
    for (k, &st) in path.iter().enumerate() {
        assert!((dp.max_marginal(k, st) - best).abs() < 1e-3);
    }
    for shift in [1, 7, 31, 89] {
        edge_ring(&mut dp, layers, bins, shift, &mut Lcg(5));
        let got = dp.solve().expect("a cycle");
        assert!((got - best).abs() < 1e-3, "shift {shift}: {got} vs {best}");
        for (k, &st) in path.iter().enumerate() {
            assert_eq!(dp.path()[(k + shift) % layers], st, "shift {shift}");
        }
    }
}

#[test]
fn a_clear_ring_takes_few_starts() {
    let (layers, bins) = (150, 41);
    let mut dp = LayeredPath::default();
    let (mut total, mut most) = (0, 0);
    for seed in 0..40 {
        edge_ring(&mut dp, layers, bins, 0, &mut Lcg(seed));
        let best = dp.solve_with(false).expect("a cycle");
        assert!(dp.bound() >= best);
        total += dp.starts_explored();
        most = most.max(dp.starts_explored());
    }
    eprintln!(
        "{total} starts over 40 rings of {} states, at most {most}",
        2 * bins
    );
    // Measured: 42 starts over the 40 rings, at most 3.
    assert!(total <= 60 && most <= 5, "{total} starts, at most {most}");

    // With max-marginals, refined until the cheapest other state of every layer with a
    // present path state is exact, as the edge tracker reads its margins.
    let mut counts = Vec::new();
    for seed in 0..40 {
        edge_ring(&mut dp, layers, bins, 0, &mut Lcg(seed));
        let best = dp.solve().expect("a cycle");
        loop {
            // A layer whose path state is absent has no margin.
            let costliest = (0..layers)
                .filter(|&k| dp.path()[k] < bins)
                .map(|k| {
                    (0..2 * bins)
                        .filter(|&s| s != dp.path()[k])
                        .map(|s| dp.max_marginal(k, s))
                        .fold(f64::INFINITY, f64::min)
                })
                .fold(best, f64::max);
            if costliest <= dp.bound() || !dp.refine() {
                break;
            }
        }
        counts.push(dp.starts_explored());
    }
    counts.sort_unstable();
    let (few, most) = (counts.iter().filter(|&&c| c <= 3).count(), counts[39]);
    eprintln!("with every layer's rival: {few} of 40 rings in 3 starts or fewer, at most {most}");
    // Measured: 26 of the 40 rings take 2 or 3 starts; the rest 18 to 42. Where some
    // layer's rival costs more than leaving the edge at the cut does, every absent bin of
    // the cut layer is a start to rule out: the edge tracker caps these refinements.
    assert!(few >= 20 && most <= bins + 4, "{few} rings, at most {most}");
}

#[test]
fn a_reused_solver_gives_the_same_cycle_to_the_bit() {
    let mut dp = LayeredPath::default();
    edge_ring(&mut dp, 60, 33, 0, &mut Lcg(9));
    let first = dp.solve().map(f64::to_bits);
    let path = dp.path().to_vec();
    // A larger open problem in between, then the ring again.
    let steps = Steps {
        coef: [0.5, 0.0],
        band: [3, 0],
        switch: vec![0.0],
    };
    let open = Grid {
        planes: 1,
        dims: [50, 1],
    };
    dp.reset(200, open, &steps);
    assert_eq!(dp.solve(), Some(0.0));
    assert_eq!(dp.bound(), f64::INFINITY);
    assert!(!dp.refine());
    edge_ring(&mut dp, 60, 33, 0, &mut Lcg(9));
    assert_eq!(dp.solve().map(f64::to_bits), first);
    assert_eq!(dp.path(), &path[..]);
}

// ── the cyclic smoother ────────────────────────────────────────────────────

/// The cyclic problem's normal equations, built densely from the wrap-around difference
/// matrices, and solved by nalgebra.
fn dense_cyclic(obs: &[f64], w: &[f64], p: Penalty) -> Vec<f64> {
    let n = obs.len();
    let one = |hit: bool| if hit { 1.0 } else { 0.0 };
    let d1 = DMatrix::from_fn(n, n, |r, c| one(c == (r + 1) % n) - one(c == r));
    let d2 = DMatrix::from_fn(n, n, |r, c| {
        one(c == r) - 2.0 * one(c == (r + 1) % n) + one(c == (r + 2) % n)
    });
    let a = DMatrix::from_diagonal(&DVector::from_column_slice(w))
        + DMatrix::identity(n, n) * p.damping
        + d1.transpose() * &d1 * p.tension
        + d2.transpose() * &d2 * p.bending;
    let rhs = DVector::from_iterator(
        n,
        w.iter()
            .zip(obs)
            .map(|(&w, &o)| if w > 0.0 { w * o } else { 0.0 }),
    );
    a.cholesky().expect("SPD").solve(&rhs).as_slice().to_vec()
}

#[test]
fn the_cyclic_smoother_matches_a_dense_solve_with_gaps() {
    let mut rng = Lcg(29);
    let mut sm = Smoother::default();
    let mut worst = 0.0f64;
    for &n in &[3usize, 4, 5, 6, 9, 40, 257] {
        for trial in 0..6 {
            let obs: Vec<f64> = (0..n)
                .map(|i| (TAU * i as f64 / n as f64).sin() * 5.0 + rng.next())
                .collect();
            let mut w: Vec<f64> = (0..n).map(|_| 0.2 + rng.next()).collect();
            let mut garbage = obs.clone();
            for i in 1..n {
                if rng.next() < 0.25 {
                    // A gap: its observation must never be read.
                    w[i] = 0.0;
                    garbage[i] = f64::NAN;
                }
            }
            let h = 1.0 + rng.next();
            let p = match trial % 3 {
                0 => Penalty::new(0.0, 0.0, 6.0, h),
                1 => Penalty::new(0.05, 2.0, 6.0, h),
                _ => Penalty::new(0.0, 3.0, 0.0, h),
            }
            .cyclic();
            assert!(sm.solve(&garbage, &w, p));
            assert_eq!(sm.u.len(), n);
            assert!(sm.u.iter().all(|u| u.is_finite()));
            worst = worst.max(rel_diff(&sm.u, &dense_cyclic(&obs, &w, p)));
        }
    }
    assert!(
        worst < 1e-9,
        "cyclic smoother vs dense: relative error {worst:e}"
    );
}

#[test]
fn a_rotated_sequence_gives_the_rotated_solution() {
    let n = 97;
    let mut rng = Lcg(41);
    let obs: Vec<f64> = (0..n)
        .map(|i| (TAU * 2.0 * i as f64 / n as f64).cos() + 0.3 * rng.next())
        .collect();
    let w: Vec<f64> = (0..n)
        .map(|i| if (30..41).contains(&i) { 0.0 } else { 1.0 })
        .collect();
    let p = Penalty::new(0.0, 0.0, 4.0, 1.0).cyclic();
    let mut sm = Smoother::default();
    let iters = sm
        .solve_robust(&obs, &w, p, 5, 0.0, |_, _| (huber(0.2), true))
        .expect("solved");
    assert_eq!(iters, 5);
    let base = sm.u.clone();
    for shift in [1, 13, 35, 96] {
        let turn = |v: &[f64]| -> Vec<f64> { (0..n).map(|i| v[(i + shift) % n]).collect() };
        sm.solve_robust(&turn(&obs), &turn(&w), p, 5, 0.0, |_, _| (huber(0.2), true))
            .expect("solved");
        let worst =
            sm.u.iter()
                .zip(turn(&base))
                .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            worst < 1e-10,
            "shift {shift}: the solution moved by {worst:e}"
        );
    }
}

#[test]
fn the_cyclic_robust_smoother_matches_a_dense_irls() {
    let n = 120;
    let mut rng = Lcg(3);
    let mut obs: Vec<f64> = (0..n)
        .map(|i| (TAU * i as f64 / n as f64).cos() + 0.1 * rng.next())
        .collect();
    // Outliers on both sides of the seam.
    for i in [0, 17, 60, 61, 118] {
        obs[i] += 8.0;
    }
    let mut base = vec![1.0; n];
    base[119] = 0.0;
    base[41] = 0.5;
    let p = Penalty::new(0.0, 0.0, 5.0, 1.0).cyclic();
    let mut sm = Smoother::default();
    let iters = sm
        .solve_robust(&obs, &base, p, 6, 0.0, |_, _| (huber(0.3), true))
        .expect("solved");
    assert_eq!(iters, 6);
    let mut u = dense_cyclic(&obs, &base, p);
    for _ in 0..6 {
        let w: Vec<f64> = base
            .iter()
            .zip(obs.iter().zip(&u))
            .map(|(&b, (&o, &x))| if b > 0.0 { b * huber(0.3)(o - x) } else { 0.0 })
            .collect();
        u = dense_cyclic(&obs, &w, p);
    }
    let err = rel_diff(&sm.u, &u);
    assert!(err < 1e-10, "cyclic robust smoother vs dense IRLS: {err:e}");
    assert!(sm.weights[0] < 0.1 && sm.weights[118] < 0.1 && sm.weights[119] == 0.0);
}

#[test]
fn the_cyclic_penalty_has_no_seam() {
    let n = 64;
    let open = Penalty::new(0.0, 0.0, 6.0, 1.0);
    let p = open.cyclic();
    let mut sm = Smoother::default();
    // A constant passes exactly.
    assert!(sm.solve(&vec![2.5; n], &vec![1.0; n], p));
    assert!(sm.u.iter().all(|u| (u - 2.5).abs() < 1e-12));

    // One observation gives that constant all the way round.
    let mut w = vec![0.0; n];
    w[10] = 1.0;
    assert!(sm.solve(&vec![-4.0; n], &w, p));
    assert!(sm.u.iter().all(|u| (u + 4.0).abs() < 1e-12), "{:?}", sm.u);

    // The open smoother passes a ramp, step and all; the cyclic one closes it.
    let ramp: Vec<f64> = (0..n).map(|i| 0.1 * i as f64).collect();
    assert!(sm.solve(&ramp, &vec![1.0; n], open));
    assert!((sm.u[0] - sm.u[n - 1]).abs() > 6.2);
    assert!(sm.solve(&ramp, &vec![1.0; n], p));
    let seam = (sm.u[0] - sm.u[n - 1]).abs();
    assert!(seam < 2.0, "the seam step {seam} of a 6.3 ramp");
}

/// Next to no penalty and a gap, wherever the gap is on the ring.
#[test]
fn a_gap_at_the_seam_is_bridged_as_well_as_any_other() {
    let mut rng = Lcg(31);
    let mut sm = Smoother::default();
    for n in [8usize, 40, 90] {
        for (l1, l2) in [
            (0.0, 0.0),
            (1e-3, 0.0),
            (0.0, 1e-2),
            (1e-2, 0.1),
            (0.1, 0.03),
        ] {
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
                    let err = rel_diff(&sm.u, &dense_rows(&obs, &w, Penalty { tension, ..p }));
                    assert!(err < 1e-8, "n {n} {p:?}, {width} from {from}: {err:e}");
                }
            }
        }
    }
}
