//! `fit_rigid` and `fit_similarity` on pairs with a known transform
//! (`fit_pose/fixture.rs`): 40 points scattered over a 100 × 80 box, Gaussian noise of σ
//! per axis on the destination, and a fraction of destinations replaced by uniform points.
//! Units are arbitrary; read them as millimetres.
//!
//! The rows sweep σ ∈ {0.01, 0.05, 0.2} × wrong matches ∈ {0, 20, 40}%, 100 seeded
//! trials per cell, each with its own support and rotation, under one frozen setting:
//! RANSAC (200 draws, tolerance 0.75, at least 12 pairs) and a Tukey loss of 1.0. They
//! report the worst cell's bias and σ of the rotation (degrees), of the support
//! centroid's mapped position (the worse of x and y) and of the similarity's scale
//! (relative). The worst cell is always σ = 0.2 with 40% wrong matches.
//!
//! The tests below pin what the rows cannot carry: inlier recall and outlier admission,
//! false acceptance of unrelated pairs, and the reported covariance against the Monte
//! Carlo spread, on the wide support and on a tight cluster far from the origin.
//!
//! Measured 2026-12-02:
//!
//! | Quantity | Measured | Pinned |
//! |---|---|---|
//! | inlier recall, worst cell | 1.0000 | ≥ 0.995 |
//! | wrong matches admitted, worst cell | 0.0019 | ≤ 0.003 |
//! | unrelated sets accepted, 2 × 500 sets | 0 | 0 |
//! | largest chance consensus, rigid / similarity | 3 / 3 | ≤ 5 |
//! | predicted σ over Monte Carlo σ, least squares | 0.970–0.998 | 0.9–1.1 |
//! | the same, tight cluster | 0.968–0.991 | 0.9–1.1 |
//! | the same, RANSAC and Tukey, 20% wrong matches | 0.981–1.014 | 0.9–1.1 |
//!
//! The least-squares and cluster ratios come from 2000 trials, the robust one from 400.
use std::sync::OnceLock;

use super::{Measured, mean_std};
use vision_metrology::Point2f;
use vision_metrology::fit::{FitConfig, RansacConfig, RobustLoss, fit_rigid, fit_similarity};
use vm_primitives::wrap_angle;

#[path = "../fit_pose/fixture.rs"]
mod fixture;

use fixture::Truth;

const SIGMAS: [f64; 3] = [0.01, 0.05, 0.2];
const OUTLIERS: [f64; 3] = [0.0, 0.2, 0.4];
const TRIALS: u64 = 100;
const N: usize = 40;
const BOX: (f64, f64) = (100.0, 80.0);
const ORIGIN: (f64, f64) = (20.0, 10.0);

/// The frozen robust setting of every row.
fn robust(min_inliers: usize) -> FitConfig {
    FitConfig {
        loss: RobustLoss::Tukey { c: 1.0 },
        ransac: Some(RansacConfig {
            iters: 200,
            inlier_tol: 0.75,
            min_inliers,
            seed: 42,
        }),
        ..FitConfig::default()
    }
}

fn centroid(p: &[Point2f]) -> Point2f {
    let n = p.len() as f32;
    Point2f::new(
        p.iter().map(|a| a.x).sum::<f32>() / n,
        p.iter().map(|a| a.y).sum::<f32>() / n,
    )
}

/// One cell's errors, one entry per trial.
#[derive(Default)]
struct Cell {
    rigid_rot_deg: Vec<f32>,
    rigid_x: Vec<f32>,
    rigid_y: Vec<f32>,
    sim_rot_deg: Vec<f32>,
    sim_scale: Vec<f32>,
    /// True matches used over true matches, and wrong matches used over wrong matches.
    recall: f64,
    admitted: f64,
}

fn cells() -> &'static [Cell] {
    static CELLS: OnceLock<Vec<Cell>> = OnceLock::new();
    CELLS.get_or_init(|| {
        let cfg = robust(12);
        let mut out = Vec::new();
        for (si, &sigma) in SIGMAS.iter().enumerate() {
            for (oi, &outliers) in OUTLIERS.iter().enumerate() {
                let mut cell = Cell::default();
                let (mut hit, mut truths, mut wrong_in, mut wrongs) = (0usize, 0, 0, 0);
                for trial in 0..TRIALS {
                    let seed = 1 + trial + 1000 * (si as u64 * 3 + oi as u64);
                    let src = fixture::scatter(N, BOX.0, BOX.1, ORIGIN, seed);
                    let theta = -3.0 + 6.0 * (trial as f64 + 0.5) / TRIALS as f64;
                    let c = centroid(&src);

                    let rigid = Truth::rigid(theta, 15.0, -30.0);
                    let (dst, is_inlier) = fixture::scene(&rigid, &src, sigma, outliers, seed + 7);
                    let pose = fit_rigid(&src, &dst, None, &cfg).expect("rigid consensus");
                    let m = pose.fit.model;
                    let want = rigid.apply((c.x as f64, c.y as f64));
                    let got = m * c;
                    cell.rigid_rot_deg
                        .push(wrap_angle(m.rotation.angle() - theta as f32).to_degrees());
                    cell.rigid_x.push((got.x as f64 - want.0) as f32);
                    cell.rigid_y.push((got.y as f64 - want.1) as f32);
                    for (i, &ok) in is_inlier.iter().enumerate() {
                        let used = pose.fit.inliers.contains(&(i as u32));
                        truths += ok as usize;
                        wrongs += !ok as usize;
                        hit += (ok && used) as usize;
                        wrong_in += (!ok && used) as usize;
                    }

                    let sim = Truth {
                        scale: 0.8 + 0.5 * (trial % 7) as f64 / 6.0,
                        ..rigid
                    };
                    let (dst, _) = fixture::scene(&sim, &src, sigma, outliers, seed + 13);
                    let pose =
                        fit_similarity(&src, &dst, None, &cfg).expect("similarity consensus");
                    let m = pose.fit.model;
                    cell.sim_rot_deg
                        .push(wrap_angle(m.isometry.rotation.angle() - theta as f32).to_degrees());
                    cell.sim_scale
                        .push((m.scaling() as f64 / sim.scale - 1.0) as f32);
                }
                cell.recall = hit as f64 / truths as f64;
                cell.admitted = if wrongs == 0 {
                    0.0
                } else {
                    wrong_in as f64 / wrongs as f64
                };
                out.push(cell);
            }
        }
        out
    })
}

/// Rigid rotation, degrees.
pub(super) fn rigid_rotation() -> Measured {
    Measured::worst_of(cells().iter().map(|c| mean_std(&c.rigid_rot_deg)))
}

/// The support centroid's mapped position under the rigid fit, the worse of x and y.
pub(super) fn rigid_translation() -> Measured {
    Measured::worst_of(
        cells()
            .iter()
            .flat_map(|c| [mean_std(&c.rigid_x), mean_std(&c.rigid_y)]),
    )
}

/// Similarity rotation, degrees.
pub(super) fn similarity_rotation() -> Measured {
    Measured::worst_of(cells().iter().map(|c| mean_std(&c.sim_rot_deg)))
}

/// Similarity scale, relative.
pub(super) fn similarity_scale() -> Measured {
    Measured::worst_of(cells().iter().map(|c| mean_std(&c.sim_scale)))
}

#[test]
fn pose_fit_keeps_true_matches_and_drops_wrong_ones() {
    let recall = cells().iter().map(|c| c.recall).fold(1.0f64, f64::min);
    let admitted = cells().iter().map(|c| c.admitted).fold(0.0f64, f64::max);
    eprintln!("pose fit: worst inlier recall {recall:.4}, worst outlier admission {admitted:.4}");
    assert!(recall >= 0.995, "inlier recall {recall:.4} below 0.995");
    assert!(admitted <= 0.003, "wrong matches admitted: {admitted:.4}");
}

/// Unrelated point sets are not accepted as a pose, and the consensus chance alone
/// gathers stays far below the 12 pairs the rows require.
#[test]
fn pose_fit_does_not_accept_unrelated_pairs() {
    const SETS: u64 = 500;
    let (mut accepted, mut chance_rigid, mut chance_sim) = (0usize, 0usize, 0usize);
    for k in 0..SETS {
        let src = fixture::scatter(N, BOX.0, BOX.1, ORIGIN, 5000 + k);
        let dst = fixture::scatter(N, BOX.0, BOX.1, ORIGIN, 9000 + k);
        accepted += fit_rigid(&src, &dst, None, &robust(12)).is_ok() as usize;
        accepted += fit_similarity(&src, &dst, None, &robust(12)).is_ok() as usize;
        // With the floor removed, how many pairs agree by chance.
        let floor = FitConfig {
            loss: RobustLoss::None,
            ..robust(2)
        };
        if let Ok(p) = fit_rigid(&src, &dst, None, &floor) {
            chance_rigid = chance_rigid.max(p.fit.n_used);
        }
        if let Ok(p) = fit_similarity(&src, &dst, None, &floor) {
            chance_sim = chance_sim.max(p.fit.n_used);
        }
    }
    eprintln!(
        "pose fit: {accepted} of {} unrelated sets accepted; largest chance consensus \
         rigid {chance_rigid}, similarity {chance_sim}",
        2 * SETS
    );
    assert_eq!(accepted, 0, "unrelated pairs accepted as a pose");
    assert!(chance_rigid <= 5, "rigid chance consensus {chance_rigid}");
    assert!(chance_sim <= 5, "similarity chance consensus {chance_sim}");
}

/// Ratio of the predicted standard deviation (root of the mean reported variance) to
/// the Monte Carlo one, per parameter: `(θ, tx, ty)` and, for a similarity, `ln s`. A fit
/// without a covariance is left out, and there may be 1 % of them.
fn covariance_ratios(
    src: &[Point2f],
    similarity: bool,
    outliers: f64,
    cfg: &FitConfig,
    trials: u64,
) -> Vec<f64> {
    let truth = Truth {
        theta: 0.7,
        scale: if similarity { 1.3 } else { 1.0 },
        tx: 12.0,
        ty: -5.0,
    };
    let k = if similarity { 4 } else { 3 };
    let mut est: Vec<Vec<f32>> = vec![Vec::new(); k];
    let mut var = vec![0.0f64; k];
    let mut stated = 0u64;
    for trial in 0..trials {
        let (dst, _) = fixture::scene(&truth, src, 0.05, outliers, 100 + trial);
        if similarity {
            let p = fit_similarity(src, &dst, None, cfg).expect("fits");
            let Some(cov) = p.covariance else { continue };
            let m = p.fit.model;
            let t = m.isometry.translation;
            let e = [
                m.isometry.rotation.angle() - 0.7,
                t.x - 12.0,
                t.y + 5.0,
                (m.scaling() / 1.3).ln(),
            ];
            for i in 0..4 {
                est[i].push(e[i]);
                var[i] += cov[(i, i)];
            }
        } else {
            let p = fit_rigid(src, &dst, None, cfg).expect("fits");
            let Some(cov) = p.covariance else { continue };
            let m = p.fit.model;
            let e = [
                m.rotation.angle() - 0.7,
                m.translation.x - 12.0,
                m.translation.y + 5.0,
            ];
            for i in 0..3 {
                est[i].push(e[i]);
                var[i] += cov[(i, i)];
            }
        }
        stated += 1;
    }
    assert!(100 * stated >= 99 * trials, "{stated} of {trials}");
    (0..k)
        .map(|i| (var[i] / stated as f64).sqrt() / mean_std(&est[i]).1 as f64)
        .collect()
}

fn assert_ratios(what: &str, r: &[f64], lo: f64, hi: f64) {
    eprintln!("pose covariance, {what}: predicted/observed sigma {r:.3?}");
    assert!(
        r.iter().all(|&v| v >= lo && v <= hi),
        "{what}: predicted/observed sigma {r:.3?} outside [{lo}, {hi}]"
    );
}

#[test]
fn pose_covariance_matches_the_monte_carlo_spread() {
    const TRIALS: u64 = 2000;
    let plain = FitConfig::default();
    let wide = fixture::scatter(N, BOX.0, BOX.1, ORIGIN, 77);
    // A tight cluster far from the origin: the rotation is weak and the translation
    // inherits it through the lever.
    let tight = fixture::scatter(N, 4.0, 4.0, (300.0, 200.0), 77);

    for similarity in [false, true] {
        let name = if similarity { "similarity" } else { "rigid" };
        let r = covariance_ratios(&wide, similarity, 0.0, &plain, TRIALS);
        assert_ratios(&format!("{name}, least squares"), &r, 0.9, 1.1);
        let r = covariance_ratios(&tight, similarity, 0.0, &plain, TRIALS);
        assert_ratios(&format!("{name}, tight cluster"), &r, 0.9, 1.1);
        let r = covariance_ratios(&wide, similarity, 0.2, &robust(12), TRIALS / 5);
        assert_ratios(&format!("{name}, robust with 20% wrong"), &r, 0.9, 1.1);
        // A loss that cuts into the noise of the pairs, 0.05 for each coordinate.
        for pairs in [8, 12, 40] {
            let src = &wide[..pairs];
            for (what, loss) in [
                ("Tukey 3.5", RobustLoss::Tukey { c: 0.175 }),
                ("Tukey 5", RobustLoss::Tukey { c: 0.25 }),
                ("Huber 1", RobustLoss::Huber { k: 0.05 }),
            ] {
                let cfg = FitConfig { loss, ..plain };
                let r = covariance_ratios(src, similarity, 0.0, &cfg, TRIALS);
                // Eight pairs and a tight radius: a few fits settle on a part of the pairs.
                let least = if pairs == 8 { 0.85 } else { 0.9 };
                let what = format!("{name}, {what} sigma, {pairs} pairs");
                assert_ratios(&what, &r, least, 1.1);
            }
        }
    }
}
