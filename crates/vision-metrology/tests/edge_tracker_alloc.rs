//! Allocation gate for `EdgeTracker` (invariant 6): once warmed up, a `track` call
//! allocates only its result, with independent and with coupled selection, with a mask and
//! an expected offset, even when the edge leaves the image and stations go absent.
//!
//! A result holds the refined curve (its points and their arc lengths), the stations, and
//! the rejection counts when there are any: at most 4 allocations.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use vision_metrology::curve::Curve;
use vision_metrology::measure::{
    EdgeExpectation, EdgeReject, EdgeSelection, EdgeTrackConfig, EdgeTracker, PolaritySelect,
    RejectReason, TrackedEdge,
};
use vision_metrology::{Image, Point2f};

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static COUNT: Cell<usize> = const { Cell::new(0) };
}

struct CountAllocator;
// SAFETY: every operation delegates the identical layout/pointer to System.
unsafe impl GlobalAlloc for CountAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ACTIVE.try_with(Cell::get).unwrap_or(false) {
            let _ = COUNT.try_with(|n| n.set(n.get() + 1));
        }
        // SAFETY: caller guarantees the allocation layout is valid.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: caller guarantees pointer and layout came from this allocator.
        unsafe { System.dealloc(pointer, layout) }
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if ACTIVE.try_with(Cell::get).unwrap_or(false) {
            let _ = COUNT.try_with(|n| n.set(n.get() + 1));
        }
        // SAFETY: caller guarantees the pointer, layout and requested size are valid.
        unsafe { System.realloc(pointer, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountAllocator = CountAllocator;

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

/// The allocations of one warmed-up `track` call, and its result.
fn second_call(cfg: EdgeTrackConfig) -> (usize, TrackedEdge) {
    let (img, mask, prior) = scene();
    let mask = mask.as_view();
    let mut tracker = EdgeTracker::new(cfg).expect("valid");
    tracker
        .track(img.as_view(), &prior, Some(&mask))
        .expect("tracked");
    COUNT.with(|n| n.set(0));
    ACTIVE.with(|a| a.set(true));
    let edge = tracker
        .track(img.as_view(), &prior, Some(&mask))
        .expect("tracked");
    ACTIVE.with(|a| a.set(false));
    (COUNT.with(Cell::get), edge)
}

#[test]
fn a_warmed_up_tracker_allocates_only_its_result() {
    let base = EdgeTrackConfig {
        polarity: PolaritySelect::Falling,
        expected: Some(EdgeExpectation::default()),
        ..EdgeTrackConfig::default()
    };
    for selection in [EdgeSelection::Independent, base.selection] {
        let (count, edge) = second_call(EdgeTrackConfig { selection, ..base });
        let mode = if selection == EdgeSelection::Independent {
            "independent"
        } else {
            "coupled"
        };
        eprintln!("{mode}: {count} allocations (bound 4)");
        assert!(count <= 4, "{mode}: {count} allocations, more than 4");
        // The scene exercises observed, masked and off-image stations.
        let count_of = |r: EdgeReject| {
            edge.summary
                .rejects
                .iter()
                .find(|x| x.0 == r)
                .map_or(0, |x| x.1)
        };
        assert!(edge.summary.n_observed > 20, "{mode}");
        assert!(count_of(EdgeReject::Masked) > 0, "{mode}: masked stations");
        let off = count_of(EdgeReject::Caliper(RejectReason::OffImage))
            + count_of(EdgeReject::Caliper(RejectReason::NoEdge));
        assert!(off > 0, "{mode}: stations off the image");
    }
}
