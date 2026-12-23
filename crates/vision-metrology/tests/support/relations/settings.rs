//! Settings of an operator that are NaN, infinite or negative.

use super::*;

/// One setting of an operator: its name, the operator with that setting, and what NaN, an
/// infinity and −1 must do.
pub struct Setting(pub &'static str, pub fn(f32) -> Reading, pub [Claim; 3]);

/// `Exact`: the operator refuses the value, or finds nothing. `No`: it takes the value, for
/// the reason given, and the result must still be finite.
pub fn settings(rows: &[Setting]) {
    check_settings(rows, false);
}

/// Check the cells of a table of settings that are marked as defects, as if they claimed
/// `Exact`.
pub fn setting_defects(rows: &[Setting]) {
    check_settings(rows, true);
}

fn check_settings(rows: &[Setting], defects: bool) {
    let mut report = Report::default();
    for &Setting(name, run, claims) in rows {
        for (bad, claim) in [f32::NAN, f32::INFINITY, -1.0].into_iter().zip(claims) {
            if matches!(claim, Defect(_)) != defects {
                continue;
            }
            let refuse = !matches!(claim, No(_));
            let result = guarded(move || run(bad)).and_then(|g| {
                if let Some(f) = g.first_non_finite() {
                    return Err(format!("a value that is not finite: {f}"));
                }
                if refuse && !g.is_empty() {
                    return Err(format!("an answer: {:?}", g.features.first()));
                }
                Ok(())
            });
            report.note(name, &format!("set to {bad}"), result);
        }
    }
    report.finish();
}
