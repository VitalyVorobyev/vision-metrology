//! The selection on hand-built candidates, and the config's validation. The tracker end
//! to end is in `tests/edge_tracker.rs`.

use crate::Contrast;
use vm_primitives::{EdgePolarity, Error, Point2f};

use super::config::{EdgeCoupling, EdgeExpectation, EdgeSelection, EdgeTrackConfig, validate};
use super::path::{Cand, EdgePath, MARGIN_REFINES, Setup};
use crate::measure::numeric::tests::Lcg;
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
    let absent = -sat(cfg.absent_level.value(), SATURATION);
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

/// A station is absent when it has no edge or only one that does not continue the curve, and
/// the path goes on over it. A curve weaker than the level is absent; one weak station of a
/// clear curve is not, as leaving the curve and coming back costs more.
#[test]
fn a_station_without_a_usable_edge_is_absent() {
    let clear = vec![vec![cand(1.0, 12.0)]; 9];
    for (what, at_4) in [
        ("no edge", vec![]),
        // 7 px off: beyond one step's slope bound.
        ("off the curve", vec![cand(8.0, 12.0)]),
    ] {
        let mut stations = clear.clone();
        stations[4] = at_4;
        let (chosen, path) = coupled(&stations, &EdgeCoupling::default());
        let want: Vec<_> = (0..9).map(|i| (i != 4).then_some(1.0)).collect();
        assert_eq!(chosen, want, "{what}");
        assert_eq!(path.margins[4], None, "{what}");
    }
    let mut stations = clear;
    stations[4] = vec![cand(1.0, 3.0)];
    let (chosen, _) = coupled(&stations, &EdgeCoupling::default());
    assert_eq!(chosen, vec![Some(1.0); 9]);
    let faint = vec![vec![cand(0.0, 3.0)]; 9];
    let (chosen, mut path) = coupled(&faint, &EdgeCoupling::default());
    assert_eq!((chosen, path.margin()), (vec![None; 9], None));
    let level = EdgeCoupling {
        absent_level: Contrast::Raw(2.0),
        ..EdgeCoupling::default()
    };
    assert_eq!(coupled(&faint, &level).0, vec![Some(0.0); 9]);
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

/// The curve's margin is the lower quartile of its stations'.
#[test]
fn the_margin_is_the_lower_quartile() {
    let mut path = EdgePath::default();
    path.margins = [8.0, 1.0, 5.0, 3.0, 2.0, 7.0, 4.0, 6.0].map(Some).to_vec();
    path.margins.push(None);
    assert_eq!(path.margin(), Some(2.0));
}

#[test]
fn out_of_range_settings_are_rejected() {
    let d = EdgeTrackConfig::new(PolaritySelect::Any);
    assert!(validate(&d).is_ok());
    let expected = |offset, width| {
        Some(EdgeExpectation {
            offset,
            width,
            ..EdgeExpectation::default()
        })
    };
    let coupled = |change: fn(&mut EdgeCoupling)| {
        let mut c = EdgeCoupling::default();
        change(&mut c);
        EdgeSelection::Coupled(c)
    };
    let bad: [&dyn Fn(&mut EdgeTrackConfig); 16] = [
        &|c| c.spacing = 0.0,
        &|c| c.max_offset = f32::NAN,
        &|c| c.saturation = Contrast::Raw(-1.0),
        &|c| c.caliper.profile.sigma = 0.0,
        &|c| c.caliper.half_width = -1.0,
        &|c| c.caliper.max_obliquity = 0.0,
        &|c| c.caliper.max_obliquity = 30.0,
        &|c| c.tuning.min_support = 1.5,
        &|c| c.tuning.margin_tol_px = 0.0,
        &|c| c.tuning.max_gap = Some(-1.0),
        &|c| c.expected = expected(0.0, 0.0),
        &|c| c.expected = expected(f32::INFINITY, 1.0),
        &|c| c.selection = coupled(|c| c.bin_px = 0.0),
        &|c| c.selection = coupled(|c| c.max_slope = 0.0),
        &|c| c.selection = coupled(|c| c.switch_cost = -1.0),
        // More than 2^16 bins per station.
        &|c| c.selection = coupled(|c| c.bin_px = 1e-4),
    ];
    for (i, change) in bad.into_iter().enumerate() {
        let mut cfg = d;
        change(&mut cfg);
        let got = validate(&cfg);
        assert!(
            matches!(got, Err(Error::InvalidConfig(_))),
            "config {i}: {got:?}"
        );
    }
    let independent = EdgeTrackConfig {
        selection: EdgeSelection::Independent,
        ..d
    };
    assert!(validate(&independent).is_ok());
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
    let absent = -sat(cfg.absent_level.value(), SATURATION);
    let mut path = EdgePath::default();
    match cap {
        Some(cap) => path.coupled_within(&cands, &runs, &windows, &setup, &cfg, absent, cap),
        None => path.coupled(&cands, &runs, &windows, &setup, &cfg, absent),
    }
    (path.chosen.clone(), path.margins.clone(), path.work())
}

#[test]
fn a_ring_of_noise_stops_refining_at_the_cap_with_margins_that_never_overstate() {
    // No edge to follow: every station has three to five candidates of 8 to 48 DN/px
    // anywhere in the window.
    let mut rng = Lcg(77);
    let stations: Vec<Vec<Cand>> = (0..120)
        .map(|_| {
            let count = 3 + (2.99 * rng.next()) as usize;
            (0..count)
                .map(|_| {
                    let offset = 19.0 * rng.next() - 9.5;
                    cand(offset, 8.0 + 40.0 * rng.next() as f32)
                })
                .collect()
        })
        .collect();
    let (chosen, margins, (starts, refines)) = ring(&stations, None);
    let (exact_chosen, exact, (all, all_refines)) = ring(&stations, Some(usize::MAX));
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
