//! The selection on hand-built candidates, and the config's validation. The tracker end
//! to end is in `tests/edge_tracker.rs`.

use vm_primitives::{EdgePolarity, Error, Point2f};

use super::config::{EdgeCoupling, EdgeExpectation, EdgeSelection, EdgeTrackConfig, validate};
use super::path::{Cand, EdgePath, MARGIN_REFINES, Setup};
use crate::measure::strip::sat;
use crate::measure::{MeasureEdge, PolaritySelect};

const SATURATION: f32 = 10.0;

/// A candidate at `offset` px with a response of `strength` per pixel.
fn cand(offset: f64, strength: f32) -> Cand {
    Cand {
        edge: MeasureEdge {
            p: Point2f::new(offset as f32, 0.0),
            t: offset as f32,
            amplitude: strength,
            polarity: EdgePolarity::Rising,
        },
        offset,
        strength,
        cost: -sat(strength, SATURATION),
    }
}

/// Stations' candidate lists as one list and its runs.
fn flatten(stations: &[Vec<Cand>]) -> (Vec<Cand>, Vec<(usize, usize)>) {
    let mut cands = Vec::new();
    let mut runs = Vec::new();
    for st in stations {
        let a = cands.len();
        cands.extend_from_slice(st);
        runs.push((a, cands.len()));
    }
    (cands, runs)
}

const SETUP: Setup = Setup {
    reach: 10.0,
    h: 4.0,
    margin_tol: 2.0,
    closed: false,
};

/// The offsets the coupled path chooses, `None` where absent, and the path.
fn coupled(stations: &[Vec<Cand>], cfg: &EdgeCoupling) -> (Vec<Option<f64>>, EdgePath) {
    let (cands, runs) = flatten(stations);
    let windows = vec![(-SETUP.reach, SETUP.reach); runs.len()];
    let mut path = EdgePath::default();
    let absent = -sat(cfg.absent_level, SATURATION);
    path.coupled(&cands, &runs, &windows, &SETUP, cfg, absent);
    let chosen = path
        .chosen
        .iter()
        .map(|c| c.map(|i| cands[i].offset))
        .collect();
    (chosen, path)
}

#[test]
fn the_path_keeps_a_weaker_edge_that_continues_over_a_stronger_one_that_does_not() {
    // The edge at 0 px, 12 DN/px, at every station; at station 4 a 30 DN/px edge 7 px off.
    let mut stations = vec![vec![cand(0.0, 12.0)]; 9];
    stations[4].push(cand(7.0, 30.0));
    let (chosen, _) = coupled(&stations, &EdgeCoupling::default());
    assert_eq!(chosen, vec![Some(0.0); 9]);

    // Each station on its own takes the stronger.
    let (cands, runs) = flatten(&stations);
    let mut path = EdgePath::default();
    path.independent(&cands, &runs, &SETUP);
    assert_eq!(cands[path.chosen[4].expect("chosen")].offset, 7.0);
    assert_eq!(cands[path.chosen[3].expect("chosen")].offset, 0.0);
}

#[test]
fn a_station_whose_only_edge_does_not_continue_the_curve_is_absent() {
    // Station 4 has only an edge 7 px off, beyond one step's slope bound.
    let mut stations = vec![vec![cand(0.0, 12.0)]; 9];
    stations[4] = vec![cand(7.0, 12.0)];
    let (chosen, path) = coupled(&stations, &EdgeCoupling::default());
    assert_eq!(chosen[4], None);
    assert_eq!(path.margins[4], None);
    assert!(
        chosen
            .iter()
            .enumerate()
            .all(|(i, c)| i == 4 || *c == Some(0.0))
    );
}

#[test]
fn an_edge_below_the_absent_level_is_not_measured() {
    let stations = vec![vec![cand(0.0, 3.0)]; 9];
    let (chosen, mut path) = coupled(&stations, &EdgeCoupling::default());
    assert_eq!(chosen, vec![None; 9]);
    assert_eq!(path.margin(), None);

    let level = EdgeCoupling {
        absent_level: 2.0,
        ..EdgeCoupling::default()
    };
    let (chosen, _) = coupled(&stations, &level);
    assert_eq!(chosen, vec![Some(0.0); 9]);
}

#[test]
fn a_station_without_candidates_is_absent_and_the_path_goes_on() {
    let mut stations = vec![vec![cand(1.0, 12.0)]; 9];
    stations[3].clear();
    stations[4].clear();
    let (chosen, _) = coupled(&stations, &EdgeCoupling::default());
    for (i, c) in chosen.iter().enumerate() {
        assert_eq!(*c, (!(3..=4).contains(&i)).then_some(1.0), "station {i}");
    }
    // No candidates anywhere: every station absent.
    let (chosen, _) = coupled(&vec![Vec::new(); 5], &EdgeCoupling::default());
    assert_eq!(chosen, vec![None; 5]);
}

#[test]
fn a_margin_is_the_cost_of_the_best_other_answer() {
    // Alone in its window, an edge's other answer is absence.
    let alone = vec![vec![cand(0.0, 12.0)]; 9];
    let (_, mut path) = coupled(&alone, &EdgeCoupling::default());
    let clear = path.margin().expect("observed");
    assert!(clear > 0.5, "an edge alone has a clear margin, got {clear}");

    // A parallel edge as strong, 5 px away at every station: either answer costs the same.
    let twin = vec![vec![cand(0.0, 12.0), cand(5.0, 12.0)]; 9];
    let (chosen, mut path) = coupled(&twin, &EdgeCoupling::default());
    // The tie goes to the lower offset bin.
    assert_eq!(chosen, vec![Some(0.0); 9]);
    let tied = path.margin().expect("observed");
    assert!(tied.abs() < 1e-4, "a twin leaves no margin, got {tied}");

    // Independent: the margin is the station's own next-best edge, `+∞` without one.
    let (cands, runs) = flatten(&[
        vec![cand(0.0, 12.0)],
        vec![cand(0.0, 12.0), cand(5.0, 6.0)],
        vec![cand(0.0, 12.0), cand(1.0, 11.0)],
    ]);
    let mut path = EdgePath::default();
    path.independent(&cands, &runs, &SETUP);
    // No rival, no margin: never infinity.
    assert_eq!(path.margins[0], None);
    let want = SETUP.h as f32 * (sat(12.0, SATURATION) - sat(6.0, SATURATION));
    assert!((path.margins[1].expect("observed") - want).abs() < 1e-6);
    // An edge within the tolerance is the same answer, so no rival either.
    assert_eq!(path.margins[2], None);
}

#[test]
fn independent_ties_go_to_the_earlier_candidate() {
    let (cands, runs) = flatten(&[vec![cand(-3.0, 12.0), cand(3.0, 12.0)], Vec::new()]);
    let mut path = EdgePath::default();
    path.independent(&cands, &runs, &SETUP);
    assert_eq!(path.chosen, vec![Some(0), None]);
    assert_eq!(path.margins[1], None);
}

#[test]
fn the_selection_is_the_same_on_a_reused_path() {
    let mut stations = vec![vec![cand(0.0, 12.0), cand(-6.0, 9.0)]; 12];
    stations[5].clear();
    let (first, mut path) = coupled(&stations, &EdgeCoupling::default());
    let margins = path.margins.clone();
    // A different problem in between.
    let (cands, runs) = flatten(&vec![vec![cand(2.0, 20.0)]; 4]);
    path.coupled(
        &cands,
        &runs,
        &[(-10.0, 10.0); 4],
        &SETUP,
        &EdgeCoupling::default(),
        -0.2,
    );
    let (cands, runs) = flatten(&stations);
    let absent = -sat(EdgeCoupling::default().absent_level, SATURATION);
    path.coupled(
        &cands,
        &runs,
        &vec![(-10.0, 10.0); runs.len()],
        &SETUP,
        &EdgeCoupling::default(),
        absent,
    );
    let again: Vec<_> = path
        .chosen
        .iter()
        .map(|c| c.map(|i| cands[i].offset))
        .collect();
    assert_eq!(first, again);
    assert_eq!(margins, path.margins);
}

#[test]
fn out_of_range_settings_are_rejected() {
    let d = EdgeTrackConfig::new(PolaritySelect::Any);
    assert!(validate(&d).is_ok());
    let mut bad: Vec<EdgeTrackConfig> = Vec::new();
    bad.push(EdgeTrackConfig { spacing: 0.0, ..d });
    bad.push(EdgeTrackConfig {
        max_offset: f32::NAN,
        ..d
    });
    bad.push(EdgeTrackConfig {
        saturation: -1.0,
        ..d
    });
    let mut c = d;
    c.caliper.profile.sigma = 0.0;
    bad.push(c);
    c = d;
    c.caliper.half_width = -1.0;
    bad.push(c);
    c = d;
    c.caliper.max_obliquity_deg = 0.0;
    bad.push(c);
    c = d;
    c.tuning.min_support = 1.5;
    bad.push(c);
    c = d;
    c.tuning.margin_tol_px = 0.0;
    bad.push(c);
    c = d;
    c.tuning.max_gap = Some(-1.0);
    bad.push(c);
    bad.push(EdgeTrackConfig {
        expected: Some(EdgeExpectation {
            width: 0.0,
            ..EdgeExpectation::default()
        }),
        ..d
    });
    bad.push(EdgeTrackConfig {
        expected: Some(EdgeExpectation {
            offset: f32::INFINITY,
            ..EdgeExpectation::default()
        }),
        ..d
    });
    for coupling in [
        EdgeCoupling {
            bin_px: 0.0,
            ..EdgeCoupling::default()
        },
        EdgeCoupling {
            max_slope: 0.0,
            ..EdgeCoupling::default()
        },
        EdgeCoupling {
            switch_cost: -1.0,
            ..EdgeCoupling::default()
        },
        // More than 2^16 bins per station.
        EdgeCoupling {
            bin_px: 1e-4,
            ..EdgeCoupling::default()
        },
    ] {
        bad.push(EdgeTrackConfig {
            selection: EdgeSelection::Coupled(coupling),
            ..d
        });
    }
    for (i, cfg) in bad.iter().enumerate() {
        assert!(
            matches!(validate(cfg), Err(Error::InvalidConfig(_))),
            "config {i} should be rejected"
        );
    }
    // A coupling's settings are not checked when the selection is independent.
    assert!(
        validate(&EdgeTrackConfig {
            selection: EdgeSelection::Independent,
            ..d
        })
        .is_ok()
    );
}

/// A closed selection with at most `cap` refinements: the chosen candidates, the margins,
/// and the solver's starts and refinements.
type Ring = (Vec<Option<usize>>, Vec<Option<f32>>, (usize, usize));

fn ring(stations: &[Vec<Cand>], cap: Option<usize>) -> Ring {
    let (cands, runs) = flatten(stations);
    let setup = Setup {
        closed: true,
        ..SETUP
    };
    let windows = vec![(-setup.reach, setup.reach); runs.len()];
    let cfg = EdgeCoupling::default();
    let absent = -sat(cfg.absent_level, SATURATION);
    let mut path = EdgePath::default();
    match cap {
        Some(cap) => path.coupled_within(&cands, &runs, &windows, &setup, &cfg, absent, cap),
        None => path.coupled(&cands, &runs, &windows, &setup, &cfg, absent),
    }
    (path.chosen.clone(), path.margins.clone(), path.work())
}

/// Uniform in `[0, 1)`, seeded.
fn uniform(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

#[test]
fn a_ring_of_noise_stops_refining_at_the_cap_with_margins_that_never_overstate() {
    // No edge to follow: every station has three to five candidates of 8 to 48 DN/px
    // anywhere in the window.
    let mut seed = 77u64;
    let stations: Vec<Vec<Cand>> = (0..120)
        .map(|_| {
            let count = 3 + (2.99 * uniform(&mut seed)) as usize;
            (0..count)
                .map(|_| {
                    let offset = 19.0 * uniform(&mut seed) - 9.5;
                    cand(offset, 8.0 + 40.0 * uniform(&mut seed) as f32)
                })
                .collect()
        })
        .collect();
    let (chosen, margins, (starts, refines)) = ring(&stations, None);
    let (exact_chosen, exact, (all, all_refines)) = ring(&stations, Some(usize::MAX));
    eprintln!("capped: {starts} starts, {refines} refinements; exact: {all}, {all_refines}");
    // Measured: 12 starts for the path, then 8 refinements capped and 32 to the end.
    assert_eq!(refines, MARGIN_REFINES, "the cap is reached");
    assert!(all_refines > 2 * MARGIN_REFINES, "{all_refines} to the end");
    assert_eq!(starts + all_refines - refines, all, "the path's own starts");
    // The path is the exact one either way.
    assert_eq!(chosen, exact_chosen);
    let (mut same, mut lower) = (0, 0);
    for (k, (m, e)) in margins.iter().zip(&exact).enumerate() {
        match (m, e) {
            (Some(m), Some(e)) => {
                assert!(*m >= 0.0 && m <= e, "station {k}: {m} above the exact {e}");
                same += usize::from(m == e);
                lower += usize::from(m < e);
            }
            (None, None) => {}
            _ => panic!("station {k}: {m:?} vs {e:?}"),
        }
    }
    // The small margins, the ambiguous stations, are exact; the large ones are bounds.
    assert!(same > 0 && lower > 0, "{same} exact, {lower} lower bounds");
    let least = |v: &[Option<f32>]| v.iter().flatten().copied().fold(f32::INFINITY, f32::min);
    assert_eq!(least(&margins), least(&exact));
}

#[test]
fn a_clear_ring_refines_under_the_cap_and_its_margins_are_exact() {
    // One 20 DN/px edge near 0 px at every station; a weaker second one at every fifth.
    let stations: Vec<Vec<Cand>> = (0..90)
        .map(|k| {
            let mut st = vec![cand(0.4 * (k as f64 * 0.3).sin(), 20.0)];
            if k % 5 == 0 {
                st.push(cand(7.0, 9.0));
            }
            st
        })
        .collect();
    let (chosen, margins, (starts, refines)) = ring(&stations, None);
    eprintln!("{starts} starts, {refines} refinements");
    // Measured: 2 starts, 1 refinement.
    assert!(
        refines <= 2 && starts <= 3,
        "{starts} starts, {refines} refinements"
    );
    let (exact_chosen, exact, _) = ring(&stations, Some(usize::MAX));
    assert_eq!(chosen, exact_chosen);
    assert_eq!(margins, exact);
    assert!(margins.iter().all(Option::is_some));
}
