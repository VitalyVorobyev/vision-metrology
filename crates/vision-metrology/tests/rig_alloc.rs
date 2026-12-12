//! Allocation gate for `metric::rig::RigPoseEstimator::step` (invariant 6): once `begin`
//! has sized the scratch, a step allocates nothing, whether it is measured, single-view,
//! bridged or has a gross view.
#[path = "support/alloc.rs"]
mod alloc;

use vision_metrology::Vec2f;
use vision_metrology::metric::rig::{RigPoseConfig, RigPoseEstimator, RigStep, ViewUse};

#[path = "rig/fixture.rs"]
mod fixture;

#[test]
fn stepping_allocates_nothing() {
    const N: usize = 3;
    let truth = fixture::increments(40);
    let mut sh = fixture::shifts(N, &truth, 0.05, 3);
    sh[10 * N + 1].as_mut().unwrap().d_px += Vec2f::new(3.0, -1.0);
    sh[20 * N] = None;
    sh[20 * N + 1] = None;
    for s in &mut sh[30 * N..31 * N] {
        *s = None;
    }
    let mut est = RigPoseEstimator::new();
    est.begin(&fixture::views(N), &RigPoseConfig::default())
        .unwrap();
    let mut uses = [ViewUse::default(); N];
    let mut steps = Vec::with_capacity(40);
    let (count, (), _) = alloc::count(|| {
        for chunk in sh.as_chunks::<N>().0 {
            let frame = est.step(chunk, &mut uses).unwrap();
            steps.push(frame.step);
        }
    });
    assert_eq!(count, 0, "step allocated {count} times");
    assert_eq!(steps[20], RigStep::SingleView);
    assert_eq!(steps[30], RigStep::Bridged);
    assert_eq!(steps[10], RigStep::Measured);
}
