//! Allocation gate for `EdgeTracker` (invariant 6): once warmed up, a `track` call
//! allocates only its result, with independent and with coupled selection, with a mask and
//! an expected offset, even when the edge leaves the image and stations go absent.
//!
//! A result holds the refined curve (its points and their arc lengths), the stations, and
//! the rejection counts when there are any: at most 4 allocations.

#[path = "support/alloc.rs"]
mod alloc;

use vision_metrology::curve::Curve;
use vision_metrology::measure::{
    EdgeExpectation, EdgeReject, EdgeSelection, EdgeTrackConfig, EdgeTracker, PolaritySelect,
    RejectReason,
};
use vision_metrology::{Image, Point2f};

/// A step along a line that runs off the image's bottom edge, dark on its `+n` side, with
/// a masked rectangle over part of it.
fn scene() -> (Image<u8>, Image<u8>, Curve) {
    let (w, h) = (320usize, 200usize);
    let (a, t) = ((20.0f64, 150.0f64), (0.96f64, 0.28f64));
    let n = (-t.1, t.0);
    let data = (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as f64, (i / w) as f64);
            let d = (x - a.0) * n.0 + (y - a.1) * n.1;
            let cover = (0.5 - d).clamp(0.0, 1.0);
            (40.0 + 150.0 * cover).round() as u8
        })
        .collect();
    let mask = (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            if (60..90).contains(&x) && (140..190).contains(&y) {
                0
            } else {
                255
            }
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
    (
        Image::from_vec(w, h, data).expect("sized"),
        Image::from_vec(w, h, mask).expect("sized"),
        Curve::open(prior).expect("a prior"),
    )
}

/// A closed prior round a bright disc, with a masked rectangle over part of its rim.
fn closed_scene() -> (Image<u8>, Image<u8>, Curve) {
    let (w, h) = (240usize, 220usize);
    let (cx, cy, r) = (118.4f64, 109.7f64, 70.0f64);
    let data = (0..w * h)
        .map(|i| {
            let d = ((i % w) as f64 - cx).hypot((i / w) as f64 - cy) - r;
            (40.0 + 150.0 * (0.5 - d).clamp(0.0, 1.0)).round() as u8
        })
        .collect();
    let mask = (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            if (170..200).contains(&x) && (80..130).contains(&y) {
                0
            } else {
                255
            }
        })
        .collect();
    let prior = (0..90)
        .map(|k| {
            let a = std::f64::consts::TAU * f64::from(k) / 90.0;
            Point2f::new(
                (cx + (r + 3.0) * a.cos()) as f32,
                (cy + (r + 3.0) * a.sin()) as f32,
            )
        })
        .collect();
    (
        Image::from_vec(w, h, data).expect("sized"),
        Image::from_vec(w, h, mask).expect("sized"),
        Curve::closed(prior).expect("a closed prior"),
    )
}

#[test]
fn a_warmed_up_tracker_allocates_only_its_result() {
    let line = EdgeTrackConfig {
        expected: Some(EdgeExpectation::default()),
        ..EdgeTrackConfig::new(PolaritySelect::Falling)
    };
    let disc = EdgeTrackConfig::new(PolaritySelect::Rising);
    for (base, (img, mask, prior), observed) in [(line, scene(), 20), (disc, closed_scene(), 80)] {
        let mask = mask.as_view();
        for selection in [EdgeSelection::Independent, base.selection] {
            let mut tracker =
                EdgeTracker::new(EdgeTrackConfig { selection, ..base }).expect("valid");
            let mut run = || {
                tracker
                    .track(img.as_view(), &prior, Some(&mask))
                    .expect("tracked")
            };
            run();
            let (count, edge, _) = alloc::count(run);
            let name = format!("closed {}, {selection:?}", prior.is_closed());
            assert!(count <= 4, "{name}: {count} allocations, more than 4");
            // The scene exercises observed, masked and off-image stations.
            let count_of = |r: EdgeReject| {
                let found = edge.summary.rejects.iter().find(|x| x.0 == r);
                found.map_or(0, |x| x.1)
            };
            assert_eq!(edge.curve.is_closed(), prior.is_closed());
            assert!(edge.summary.n_observed > observed, "{name}");
            assert!(count_of(EdgeReject::Masked) > 0, "{name}: masked stations");
            let off = count_of(EdgeReject::Caliper(RejectReason::OffImage))
                + count_of(EdgeReject::Caliper(RejectReason::NoEdge));
            assert!(
                prior.is_closed() || off > 0,
                "{name}: stations off the image"
            );
        }
    }
}
