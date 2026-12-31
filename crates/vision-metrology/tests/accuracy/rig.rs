//! Planar rig substrate pose: per-step increment error on the three-view fixture
//! (`rig/fixture.rs`), 300 steps of known `(tx, ty, θ)` with a slow rotation, under
//! 0.05 px of Gaussian shift noise per axis, over eight seeds. Each seed is one cell; the
//! worst cell's bias and σ are reported per component. And the scale of a path.
use super::{Measured, mean_std};
use vision_metrology::fit::FitStatus;
use vision_metrology::metric::rig::{RigPoseConfig, RigPoseEstimator};
use vision_metrology::{Point2f, relate};

#[path = "../rig/fixture.rs"]
mod fixture;

const STEPS: usize = 300;
const SIGMA_PX: f64 = 0.05;

/// Per seed: the errors of tx, ty (mm) and θ (degrees).
fn cells() -> Vec<[(f32, f32); 3]> {
    let truth = fixture::increments(STEPS);
    let views = fixture::views(3);
    let mut est = RigPoseEstimator::new();
    (1..=8)
        .map(|seed| {
            let sh = fixture::shifts(3, &truth, SIGMA_PX, seed);
            let t = est
                .estimate(&views, &sh, &RigPoseConfig::default())
                .unwrap();
            let mut err = [Vec::new(), Vec::new(), Vec::new()];
            for (k, inc) in truth.iter().enumerate() {
                let f = &t.frames[k + 1].increment;
                err[0].push(f.translation.x - inc.tx as f32);
                err[1].push(f.translation.y - inc.ty as f32);
                err[2].push((f.rotation.angle() as f64 - inc.theta).to_degrees() as f32);
            }
            [mean_std(&err[0]), mean_std(&err[1]), mean_std(&err[2])]
        })
        .collect()
}

/// Translation (mm), the worse of tx and ty.
pub(super) fn translation() -> Measured {
    Measured::worst_of(cells().into_iter().flat_map(|c| [c[0], c[1]]))
}

/// Rotation (degrees).
pub(super) fn rotation() -> Measured {
    Measured::worst_of(cells().into_iter().map(|c| c[2]))
}

/// `RigTrajectory::scale_ratio` minus 1, percent: a cell is a motion, steady at 3, 10 and 100 σ of
/// a step or 0.4 mm at every 20th step, over 40 seeds of 400 steps each.
pub(super) fn scale() -> Measured {
    let views = fixture::views(3);
    let mut est = RigPoseEstimator::new();
    let steady = |mm: f64| vec![(mm, 1usize)];
    let motions = [
        steady(0.0043),
        steady(0.0144),
        steady(0.144),
        vec![(0.4, 1), (0.0, 19)],
    ];
    Measured::worst_of(motions.into_iter().map(|motion| {
        let steps = motion
            .iter()
            .flat_map(|&(tx, n)| std::iter::repeat_n(tx, n));
        let incs: Vec<_> = steps
            .cycle()
            .take(400)
            .map(|tx| fixture::Inc {
                tx,
                ty: 0.0,
                theta: 0.0,
            })
            .collect();
        let external = relate::Measured {
            value: incs.iter().map(|i| i.tx).sum(),
            sigma: Some(0.0),
            status: FitStatus::Converged,
        };
        let errors: Vec<f32> = (1..=40)
            .map(|seed| {
                let shifts = fixture::shifts(3, &incs, SIGMA_PX, seed);
                let t = est
                    .estimate(&views, &shifts, &RigPoseConfig::default())
                    .unwrap();
                let ratio = t.scale_ratio(Point2f::origin(), external).unwrap().unwrap();
                100.0 * (ratio.value - 1.0) as f32
            })
            .collect();
        mean_std(&errors)
    }))
}
