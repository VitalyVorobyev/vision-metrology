//! What must not change when an input is moved, scaled, turned, relit, converted, padded,
//! cut to nothing or poisoned: one table per operator family.
//!
//! A row is an operator, a column is a relation (`relations.rs` defines them), and a cell is
//! a claim: `Exact`, `Ulps(n)` for `f32` rounding, or `No(reason)` where the relation does not
//! hold by design. `Defect(what)` marks a fault, which an ignored test at the end of the file
//! shows. A new operator adds its row. `every_operator_has_a_row` fails for a public module or
//! function without one; it does not see a new method of a type.
//!
//! A relation does not see an error that moves with the input: a shift of the wrong sign, a map
//! that turns the other way, a threshold off by one level. An operator that can be wrong like
//! that also needs an anchored test: one input with a known answer.

#[path = "../../vision-metrology/tests/support/relations.rs"]
#[macro_use]
mod relations;
#[path = "../../vision-metrology/tests/support/scenes.rs"]
mod scenes;

#[path = "invariance/edges.rs"]
mod edges;
#[path = "invariance/filters.rs"]
mod filters;
#[path = "invariance/geometry.rs"]
mod geometry;
#[path = "invariance/morphology.rs"]
mod morphology;
#[path = "invariance/prep.rs"]
mod prep;

#[test]
fn every_operator_has_a_row() {
    let images = [
        edges::TABLE,
        filters::TABLE,
        morphology::TABLE,
        prep::TABLE,
        geometry::SAMPLING,
    ];
    let mut rows: Vec<&str> = images.iter().flat_map(|t| t.iter().map(|r| r.0)).collect();
    rows.extend(geometry::TABLE.iter().map(|r| r.0));
    rows.extend(geometry::NOT_IN_A_TABLE.iter().map(|r| r.0));
    let src = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
    relations::assert_complete(src.as_ref(), &rows);
}
