//! Allocation gate for `BeadTracker` (invariant 6): once warmed up, a `track` call allocates
//! only its result, with per-station and with coupled pairing, even when the bead leaves
//! the image and stations go one-sided or absent.
//!
//! A result holds the centreline, the samples, the passes, and each pass's and the final
//! stage's rejection counts when there are any: at most `4 + passes` allocations. With
//! measured ends (`BeadConfig::ends`), each end's rim and its evidence add two more.

#[path = "support/alloc.rs"]
mod alloc;

use vision_metrology::curve::Curve;
use vision_metrology::measure::{
    BeadCapConfig, BeadConfig, BeadCoupling, BeadPairing, BeadReject, BeadTracker, TrackedBead,
};
use vision_metrology::{Image, Point2f};

/// A light bead 40 px wide along a line that runs off the image's bottom edge, so that its
/// lower wall leaves the image before its upper one.
fn scene() -> (Image<u8>, Curve) {
    let (w, h) = (320usize, 200usize);
    let (a, t) = ((20.0f64, 150.0f64), (0.96f64, 0.28f64));
    let n = (-t.1, t.0);
    let data = (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as f64, (i / w) as f64);
            let d = (x - a.0) * n.0 + (y - a.1) * n.1;
            let cover = (d + 20.5).clamp(0.0, 1.0) - (d - 19.5).clamp(0.0, 1.0);
            (40.0 + 150.0 * cover).round() as u8
        })
        .collect();
    let prior = (0..=60)
        .map(|k| {
            let s = 5.0 * f64::from(k);
            Point2f::new(
                (a.0 + s * t.0 + 3.0 * n.0) as f32,
                (a.1 + s * t.1 + 3.0 * n.1) as f32,
            )
        })
        .collect();
    let prior = Curve::open(prior).expect("a line");
    (Image::from_vec(w, h, data).expect("sized"), prior)
}

/// The allocations of one warmed-up `track` call, and its result.
fn second_call(cfg: BeadConfig) -> (usize, TrackedBead) {
    let (img, prior) = scene();
    let mut tracker = BeadTracker::new(cfg).expect("valid");
    tracker.track(img.as_view(), &prior, None).expect("tracked");
    let (count, bead, _) =
        alloc::count(|| tracker.track(img.as_view(), &prior, None).expect("tracked"));
    (count, bead)
}

#[test]
fn a_warmed_up_tracker_allocates_only_its_result() {
    let base = BeadConfig {
        min_width: 30.0,
        max_width: 50.0,
        ..BeadConfig::default()
    };
    for pairing in [
        BeadPairing::PerStation,
        BeadPairing::Coupled(BeadCoupling::default()),
    ] {
        let (count, bead) = second_call(BeadConfig { pairing, ..base });
        let bound = 4 + bead.track.passes.len();
        let mode = if pairing == BeadPairing::PerStation {
            "per station"
        } else {
            "coupled"
        };
        eprintln!("{mode}: {count} allocations (bound {bound})");
        assert!(
            count <= bound,
            "{mode}: {count} allocations, more than {bound}"
        );
        if matches!(pairing, BeadPairing::Coupled(_)) {
            let one_sided = bead
                .samples
                .iter()
                .filter(|s| s.hit == Err(BeadReject::OneSided))
                .count();
            assert!(one_sided > 0, "the scene has one-sided stations");
        }
    }
}

#[test]
fn measured_ends_allocate_only_their_rims() {
    let cfg = BeadConfig {
        min_width: 30.0,
        max_width: 50.0,
        ends: Some(BeadCapConfig::default()),
        ..BeadConfig::default()
    };
    let (count, bead) = second_call(cfg);
    let bound = 4 + bead.track.passes.len() + 4;
    eprintln!("measured ends: {count} allocations (bound {bound})");
    assert!(count <= bound, "{count} allocations, more than {bound}");
    let ends = bead.ends.expect("ends are on");
    assert!(
        ends.start.station.is_some(),
        "the scene has a start to measure"
    );
}
