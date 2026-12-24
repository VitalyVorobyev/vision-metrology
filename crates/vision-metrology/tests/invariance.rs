//! What must not change when an input is moved, scaled, turned, relit, converted, padded,
//! cut to nothing or poisoned: one table per operator family.
//!
//! A row is an operator, a column is a relation (`support/relations.rs` defines them), and a
//! cell is a claim: `Exact`, `Ulps(n)` for `f32` rounding, `Px(t)` where the scene is
//! resampled, or `No(reason)` where the relation does not hold by design. `Defect(what)` marks
//! a fault, which an ignored test in the same file shows. A new operator adds its row.
//! `every_operator_has_a_row` fails for a public module or function without one; it does not
//! see a new method of a type.
//!
//! A relation does not see an error that moves with the input: a shift of the wrong sign, a map
//! that turns the other way, a threshold off by one level. An operator that can be wrong like
//! that also needs an anchored test: one input with a known answer.

#[path = "support/relations.rs"]
#[macro_use]
mod relations;
#[path = "support/scenes.rs"]
mod scenes;
#[path = "support/thread_counts.rs"]
mod thread_counts;

#[path = "invariance/contour.rs"]
mod contour;
#[path = "invariance/corr.rs"]
mod corr;
#[path = "invariance/curve.rs"]
mod curve;
#[path = "invariance/fit.rs"]
mod fit;
#[path = "invariance/lines.rs"]
mod lines;
#[path = "invariance/matching.rs"]
mod matching;
#[path = "invariance/measure.rs"]
mod measure;
#[path = "invariance/metric.rs"]
mod metric;
#[path = "invariance/profile.rs"]
mod profile;
#[path = "invariance/relate.rs"]
mod relate;
#[path = "invariance/segment.rs"]
mod segment;
#[path = "invariance/surface.rs"]
mod surface;
#[path = "invariance/warp.rs"]
mod warp;

#[test]
fn every_operator_has_a_row() {
    let images = [
        contour::IMAGES,
        corr::TABLE,
        lines::TABLE,
        matching::TABLE,
        measure::TABLE,
        metric::IMAGES,
        segment::TABLE,
        surface::TABLE,
        warp::TABLE,
    ];
    let points = [
        contour::TABLE,
        curve::TABLE,
        fit::TABLE,
        matching::MODELS,
        metric::TABLE,
        profile::TABLE,
        relate::TABLE,
    ];
    let mut rows: Vec<&str> = images.iter().flat_map(|t| t.iter().map(|r| r.0)).collect();
    rows.extend(points.iter().flat_map(|t| t.iter().map(|r| r.0)));
    rows.extend(metric::NOT_IN_A_TABLE.iter().map(|r| r.0));
    let src = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
    relations::assert_complete(src.as_ref(), &rows);
}
