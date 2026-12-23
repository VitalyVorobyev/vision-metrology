//! Operators on points, and the rows of a point table.

use super::*;

/// The columns of a point table, in order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PointRelation {
    /// The points move by up to 8000 px. They lie on a grid of 2⁻⁸ px, so that `f32` holds
    /// the moved ones exactly and only the operator can lose precision.
    Shift,
    /// The points and every length of the config change unit, by 2⁻¹⁰ to 2¹⁰.
    Unit,
    /// The points alone grow and shrink, by 2⁻⁴ and 2⁵: 100 px to 6 px and 3200 px.
    Size,
    /// The points are transposed, and turned by a quarter.
    Turn,
    /// The points come in the opposite order.
    Reverse,
    /// One coordinate is NaN or infinite: refused, or nothing found.
    Poison,
}
pub const POINT_RELATIONS: [PointRelation; 6] =
    [P::Shift, P::Unit, P::Size, P::Turn, P::Reverse, P::Poison];

/// One operator on points: its name, its input, how to run it with the config's lengths in
/// a given unit, and one claim per [`PointRelation`].
pub struct OnPoints(
    pub &'static str,
    pub fn() -> Vec<Point2f>,
    pub fn(&[Point2f], f32) -> Reading,
    pub [Claim; 6],
);

impl OnPoints {
    pub fn check(&self, relation: PointRelation, claim: Claim, report: &mut Report) {
        let &OnPoints(op, points, run, _) = self;
        // On the grid of 2⁻⁸: see `PointRelation::Shift`.
        let grid = |v: f32| (v * 256.0).round() / 256.0;
        let pts: Vec<Point2f> = points()
            .iter()
            .map(|p| Point2f::new(grid(p.x), grid(p.y)))
            .collect();
        let base = {
            let pts = pts.clone();
            match guarded(move || run(&pts, 1.0)) {
                Ok(r) => r,
                Err(e) => return report.note(op, "the base case", Err(e)),
            }
        };
        let mut compare = |case: String, frame: Frame, unit: f32| {
            let mut moved: Vec<Point2f> = pts.iter().map(|p| frame.at(p.x, p.y)).collect();
            if frame.reversed {
                moved.reverse();
            }
            let got = guarded(move || run(&moved, unit));
            report.note(
                op,
                &case,
                got.and_then(|g| agree(claim, &base, &g, &frame, 0)),
            );
        };
        match relation {
            P::Shift => {
                for (dx, dy) in [
                    (3.0, 0.0),
                    (1000.0, 700.0),
                    (8000.0, -8000.0),
                    (-8000.0, 8000.0),
                ] {
                    compare(
                        format!("shifted by ({dx}, {dy})"),
                        Frame {
                            shift: [dx, dy],
                            ..STILL
                        },
                        1.0,
                    );
                }
            }
            P::Unit => {
                for exponent in [-10, -4, 5, 10] {
                    let scale = 2f64.powi(exponent);
                    compare(
                        format!("in units of 2^{exponent}"),
                        Frame { scale, ..STILL },
                        scale as f32,
                    );
                }
            }
            P::Size => {
                for exponent in [-4, 5] {
                    let scale = 2f64.powi(exponent);
                    compare(
                        format!("at {scale} times the size"),
                        Frame { scale, ..STILL },
                        1.0,
                    );
                }
            }
            P::Turn => {
                compare(
                    "transposed".into(),
                    Frame {
                        turn: Turn::Transpose,
                        ..STILL
                    },
                    1.0,
                );
                compare(
                    "turned by a quarter".into(),
                    Frame {
                        turn: Turn::Quarter,
                        ..STILL
                    },
                    1.0,
                );
            }
            P::Reverse => compare(
                "reversed".into(),
                Frame {
                    reversed: true,
                    ..STILL
                },
                1.0,
            ),
            P::Poison => {
                for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    for at in [0, pts.len() / 2, pts.len() - 1] {
                        for (axis, name) in ["x", "y"].into_iter().enumerate() {
                            let mut pts = pts.clone();
                            pts[at][axis] = bad;
                            let result = guarded(move || run(&pts, 1.0)).and_then(|g| {
                                if g.is_empty() {
                                    Ok(())
                                } else {
                                    Err(format!("an answer: {:?}", g.features.first()))
                                }
                            });
                            report.note(op, &format!("{bad} as the {name} of point {at}"), result);
                        }
                    }
                }
            }
        }
    }
}

/// Check every cell of a point table that makes a claim.
pub fn point_table(rows: &[OnPoints]) {
    let mut report = Report::default();
    for row in rows {
        for (relation, claim) in POINT_RELATIONS.into_iter().zip(row.3) {
            if !matches!(claim, No(_) | Defect(_)) {
                row.check(relation, claim, &mut report);
            }
        }
    }
    report.finish();
}

/// Check a cell that the table marks as a defect, as if it claimed `claim`.
pub fn point_defect(rows: &[OnPoints], op: &str, relation: PointRelation, claim: Claim) {
    let row = rows.iter().find(|r| r.0 == op).expect("a row of that name");
    assert!(
        matches!(row.3[relation as usize], Defect(_)),
        "{op} is not marked as a defect"
    );
    let mut report = Report::default();
    row.check(relation, claim, &mut report);
    report.finish();
}
