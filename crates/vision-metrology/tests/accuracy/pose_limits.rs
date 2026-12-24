//! Single-instance pose constraints, using the same renderer and mapped origin as scale_sweep_cells.
use super::{DARK, SM_SIZE, expected_position_scaled, l_shape_at, l_shape_at_scaled, l_shape_roi};
use vision_metrology::prelude::*;
use vm_primitives::wrap_angle;

use super::ShapeMatcher;
const HALF: f32 = 3f32.to_radians();

#[derive(Default, Debug)]
struct Report {
    misses: usize,
    extras: usize,
    outside: usize,
    true_pose_outside: usize,
    worst_px: f32,
    worst_deg: f32,
    worst_scale_pct: f32,
}

struct Trial {
    origin: Point2f,
    angle: f32,
    scale: f32,
    middle: f32,
    range: (f32, f32),
}

impl Trial {
    fn inside(&self, m: &ShapeMatch) -> bool {
        self.contains(m.angle(), m.scale())
    }

    fn contains(&self, angle: f32, scale: f32) -> bool {
        // Compare about the interval centre so that 181° and -179° agree.
        let eps = 1e-6;
        wrap_angle(angle - self.middle).abs() <= HALF + eps
            && scale >= self.range.0 - eps
            && scale <= self.range.1 + eps
    }

    fn record(&self, report: &mut Report, matches: &[ShapeMatch]) {
        let Some(m) = matches
            .iter()
            .find(|m| (m.position - self.origin).norm() <= 5.)
        else {
            report.misses += 1;
            report.extras += matches.len();
            return;
        };
        assert!(m.score.is_finite() && m.support > 0);
        report.extras += matches.len() - 1;
        report.true_pose_outside += usize::from(!self.contains(self.angle, self.scale));
        report.outside += usize::from(!self.inside(m));
        report.worst_px = report.worst_px.max((m.position - self.origin).norm());
        report.worst_deg = report
            .worst_deg
            .max(wrap_angle(m.angle() - self.angle).abs().to_degrees());
        report.worst_scale_pct = report
            .worst_scale_pct
            .max(100. * (m.scale() / self.scale - 1.).abs());
    }
}

#[test]
fn refinement_near_grid_limits() {
    let mut reports: [Report; 5] = std::array::from_fn(|_| Report::default());
    let mut matcher = ShapeMatcher::new();
    let mut trials = 0;
    for (middle, range) in [(0f32, (0.97, 1.03)), (std::f32::consts::PI, (1., 1.))] {
        let model = ShapeModelBuilder::new()
            .build(
                l_shape_at(160., 160., 0.),
                l_shape_roi(),
                &ShapeModelConfig {
                    angle_range: (middle - HALF, middle + HALF),
                    scale_range: range,
                    ..Default::default()
                },
            )
            .unwrap();
        for (offset, scale) in [
            (-4f32, range.0 - 0.01),
            (-3., range.0),
            (-2., range.0 + 0.01),
            (0., 1.),
            (2., range.1 - 0.01),
            (3., range.1),
            (4., range.1 + 0.01),
        ] {
            let angle = middle + offset.to_radians();
            let origin = expected_position_scaled(&model, 159.7, 160.2, angle, scale);
            let trial = Trial {
                origin,
                angle,
                scale,
                middle,
                range,
            };
            let clear = l_shape_at_scaled(159.7, 160.2, angle, scale);
            let masked = Image::from_fn(SM_SIZE, SM_SIZE, |x, y| {
                if (156..165).contains(&x) {
                    DARK as u8
                } else {
                    clear.as_view().row(y)[x]
                }
            });
            for scene in [&clear, &masked] {
                trials += 1;
                let [grid, interp, fit] = [
                    Refinement::None,
                    Refinement::SingleFit,
                    Refinement::LeastSquares,
                ]
                .map(|refinement| {
                    let result = matcher
                        .find(
                            scene,
                            &model,
                            &ShapeSearchConfig {
                                refinement,
                                max_matches: None,
                                min_score: Some(0.6),
                                ..Default::default()
                            },
                        )
                        .expect("a valid config");
                    assert!(!matcher.truncated());
                    result
                });
                // Keep whole detections, including the score and support evaluated
                // by that search. Select before consulting any truth coordinates.
                let rejected: Vec<_> = fit.iter().filter(|m| trial.inside(m)).cloned().collect();
                let fallback = if rejected.is_empty() && !fit.is_empty() {
                    interp
                        .iter()
                        .chain(&grid)
                        .filter(|m| trial.inside(m))
                        .max_by(|a, b| a.score.total_cmp(&b.score))
                        .cloned()
                } else {
                    None
                };
                let kept = if fallback.is_some() {
                    fallback.as_slice()
                } else {
                    &rejected
                };
                for (report, matches) in
                    reports
                        .iter_mut()
                        .zip([&grid[..], &interp, &fit, &rejected, kept])
                {
                    trial.record(report, matches);
                }
            }
        }
    }
    for (label, r) in ["grid", "interpolate", "fit", "reject", "fallback"]
        .iter()
        .zip(&reports)
    {
        eprintln!("{label} n={trials} {r:?}");
    }

    let [grid, interp, fit, reject, fallback] = reports;
    for r in [&grid, &interp, &fit] {
        assert_eq!((r.misses, r.extras), (0, 0), "{r:?}");
        assert_eq!(r.true_pose_outside, 12);
        assert!(
            r.worst_px < 1.0 && r.worst_deg < 1.6 && r.worst_scale_pct < 5.,
            "{r:?}"
        );
    }
    assert!(
        fit.worst_px < 0.05 && fit.worst_deg < 0.02 && fit.worst_scale_pct < 0.1,
        "{fit:?}"
    );
    assert_eq!((reject.outside, fallback.outside), (0, 0));
    assert!(reject.misses > fallback.misses && fallback.misses > 0);
}
