//! `measure::EdgeTracker` beside a rival: a parallel edge of the same polarity inside the
//! search window, an isolated masked pixel, and a profile step other than one pixel.
//!
//! The scenes are analytic steps rendered by pixel coverage.
//! - **The rival.** A wall of 120 DN along a horizontal prior that lies on it, missing over
//!   a gap in the middle, and a second falling step 8 px further along the scan, over
//!   the whole length. With the default expectation the wall is followed and the gap is
//!   absent. Without it the rival takes the whole curve once the wall has a gap, and
//!   nothing in the result says so: the tests pin both sides of that boundary.
//! - **Units.** The threshold, the saturation and the absent level are per pixel of scan,
//!   whatever the profile's step.
//! - **The mask.** One excluded pixel on the edge is found at any orientation.

use vision_metrology::curve::Curve;
use vision_metrology::measure::{
    Derivative, EdgeReject, EdgeSelection, EdgeTrackConfig, EdgeTracker, PolaritySelect,
    TrackedEdge,
};
use vision_metrology::{Image, Point2f};

const SIZE: (usize, usize) = (320, 120);
/// The wall's row: the step from bright to dark is centred here.
const WALL_Y: f64 = 50.3;
/// The wall's step, DN. Its response under the default caliper is 53 DN per px.
const WALL_DN: f64 = 120.0;
/// The rival's distance from the wall along the scan, px.
const RIVAL_OFFSET: f64 = 8.0;
/// The prior runs from here to `SIZE.0 - PRIOR_X0` along the wall: 71 stations.
const PRIOR_X0: f64 = 20.0;

/// How much of a pixel centred `d` px before a step lies before it.
fn cover(d: f64) -> f64 {
    (0.5 + d).clamp(0.0, 1.0)
}

/// The wall, bright above `WALL_Y`, missing over the middle `gap` px of the image, and a
/// rival step of `rival_dn` at `WALL_Y + RIVAL_OFFSET` over the whole width.
fn scene(gap: f64, rival_dn: f64) -> Image<u8> {
    let (w, h) = SIZE;
    let mid = 0.5 * w as f64;
    let data = (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as f64, (i / w) as f64);
            let wall = if (x - mid).abs() < 0.5 * gap {
                0.0
            } else {
                WALL_DN * cover(WALL_Y - y)
            };
            let rival = rival_dn * cover(WALL_Y + RIVAL_OFFSET - y);
            (20.0 + wall + rival).round() as u8
        })
        .collect();
    Image::from_vec(w, h, data).expect("sized")
}

/// A prior `offset` px before the wall along the scan, left to right: its normal is
/// `+y`, so the wall falls along each scan.
fn prior(offset: f64) -> Curve {
    let y = (WALL_Y - offset) as f32;
    Curve::open(vec![
        Point2f::new(PRIOR_X0 as f32, y),
        Point2f::new((SIZE.0 as f64 - PRIOR_X0) as f32, y),
    ])
    .expect("a prior")
}

/// What a run made of the rival scene.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Outcome {
    stations: usize,
    /// Observations off the wall by more than 1.5 px, or inside the gap.
    wrong: usize,
    /// Observations on the wall.
    right: usize,
    support: f32,
    rejected: bool,
    residual_max: f32,
}

fn outcome(edge: &TrackedEdge, gap: f64) -> Outcome {
    let mid = 0.5 * SIZE.0 as f64;
    let (mut wrong, mut right) = (0, 0);
    for st in &edge.stations {
        let Ok(hit) = st.hit else { continue };
        let in_gap = (f64::from(st.point.x) - mid).abs() < 0.5 * gap - 3.0;
        if (f64::from(hit.edge.p.y) - WALL_Y).abs() > 1.5 || in_gap {
            wrong += 1;
        } else {
            right += 1;
        }
    }
    Outcome {
        stations: edge.stations.len(),
        wrong,
        right,
        support: edge.summary.support,
        rejected: edge.summary.reject.is_some(),
        residual_max: edge.summary.residual_max,
    }
}

fn run(cfg: EdgeTrackConfig, gap: f64, rival_dn: f64) -> Outcome {
    let img = scene(gap, rival_dn);
    let mut tracker = EdgeTracker::new(cfg).expect("valid");
    let edge = tracker.track(&img, &prior(0.0), None).expect("tracked");
    outcome(&edge, gap)
}

fn falling() -> EdgeTrackConfig {
    EdgeTrackConfig::new(PolaritySelect::Falling)
}

fn without_expectation() -> EdgeTrackConfig {
    EdgeTrackConfig {
        expected: None,
        ..falling()
    }
}

/// The rivals' steps, DN: a third of the wall's, 70% of it, and nearly all of it. Their
/// responses are 18, 37 and 51 DN per px against the wall's 53.
const RIVALS: [f64; 3] = [40.0, 83.0, 115.0];

#[test]
fn the_default_expectation_keeps_the_wall_beside_a_parallel_edge() {
    for gap in [0.0, 40.0, 80.0] {
        for rival in RIVALS {
            let got = run(falling(), gap, rival);
            eprintln!("gap {gap}, rival {rival} DN: {got:?}");
            assert_eq!(got.stations, 71);
            assert_eq!(got.wrong, 0, "gap {gap}, rival {rival}");
            // Every station outside the gap observed the wall; those inside observed
            // nothing, and the support says so.
            let in_gap = (gap / 4.0) as usize;
            assert!(got.right + in_gap + 2 >= 71, "gap {gap}, rival {rival}");
            assert!(got.right + in_gap <= 72, "gap {gap}, rival {rival}");
            assert!((got.support - got.right as f32 / 71.0).abs() < 1e-6);
            assert!(!got.rejected);
        }
    }
}

/// Where the default stops holding: a gap of 160 px, 57% of the curve, beside a rival as
/// strong as the wall. The rival is followed through the gap; the wall is still followed
/// outside it.
#[test]
fn a_rival_as_strong_as_the_wall_is_followed_through_a_very_long_gap() {
    let held = run(falling(), 160.0, 83.0);
    assert_eq!((held.wrong, held.right), (0, 32), "{held:?}");
    let lost = run(falling(), 160.0, 115.0);
    eprintln!("gap 160, rival 115 DN: {lost:?}");
    assert_eq!(lost.right, 32, "{lost:?}");
    assert!(lost.wrong >= 30, "{lost:?}");
}

/// The limit of tracking without an expectation, pinned so that a change in it shows.
#[test]
fn without_an_expectation_a_parallel_edge_takes_the_whole_curve_silently() {
    // No gap: the wall is the stronger edge at every station, and it is followed.
    for rival in RIVALS {
        let got = run(without_expectation(), 0.0, rival);
        assert_eq!((got.wrong, got.right), (0, 71), "rival {rival}: {got:?}");
    }
    // A weak rival is followed only through the gap.
    let weak = run(without_expectation(), 40.0, 40.0);
    eprintln!("gap 40, rival 40 DN, no expectation: {weak:?}");
    assert_eq!(weak.right, 62, "{weak:?}");
    assert!((5..=10).contains(&weak.wrong), "{weak:?}");
    // A rival of 70% of the wall's step takes every station, on either side of a gap
    // of 40 px or 80 px: leaving the wall once is cheaper than leaving the rival twice.
    for gap in [40.0, 80.0] {
        for rival in [83.0, 115.0] {
            let got = run(without_expectation(), gap, rival);
            eprintln!("gap {gap}, rival {rival} DN, no expectation: {got:?}");
            assert_eq!((got.wrong, got.right), (71, 0), "gap {gap}, rival {rival}");
            // And nothing in the summary shows it.
            assert_eq!(got.support, 1.0);
            assert!(!got.rejected);
            assert!(got.residual_max < 0.05, "{got:?}");
        }
    }
    // Independent selection has no path to capture: it is wrong only in the gap.
    let independent = EdgeTrackConfig {
        selection: EdgeSelection::Independent,
        ..without_expectation()
    };
    let got = run(independent, 80.0, 83.0);
    assert!(got.right >= 50, "{got:?}");
    assert!((17..=22).contains(&got.wrong), "{got:?}");
}

/// The expectation narrows the search: how far off the wall a prior can be.
#[test]
fn the_default_expectation_bounds_how_far_off_the_prior_can_be() {
    let img = scene(0.0, 0.0);
    let support = |cfg: EdgeTrackConfig, offset: f64| {
        let mut tracker = EdgeTracker::new(cfg).expect("valid");
        let edge = tracker.track(&img, &prior(offset), None).expect("tracked");
        edge.summary.support
    };
    for offset in [-8.0, -6.0, 0.0, 6.0, 8.0] {
        assert_eq!(support(falling(), offset), 1.0, "offset {offset}");
    }
    // Inside the search window, but too far for the default expectation: absent.
    for offset in [-9.7, 9.7] {
        assert_eq!(support(falling(), offset), 0.0, "offset {offset}");
        assert_eq!(
            support(without_expectation(), offset),
            1.0,
            "offset {offset}"
        );
    }
}

/// The wall alone, at a step of `dn`.
fn weak_wall(dn: f64) -> Image<u8> {
    let (w, h) = SIZE;
    let data = (0..w * h)
        .map(|i| (20.0 + dn * cover(WALL_Y - (i / w) as f64)).round() as u8)
        .collect();
    Image::from_vec(w, h, data).expect("sized")
}

#[test]
fn the_threshold_and_the_strength_are_per_pixel_at_any_step() {
    let img = weak_wall(40.0);
    for derivative in [Derivative::Continuous, Derivative::DerivativeOfGaussian] {
        let config = |step: f32, threshold: f32| {
            let mut cfg = falling();
            cfg.caliper.profile.derivative = derivative;
            cfg.caliper.profile.step = step;
            cfg.caliper.threshold = threshold;
            cfg
        };
        let strength = |step: f32| {
            let mut tracker = EdgeTracker::new(config(step, 2.0)).expect("valid");
            let edge = tracker.track(&img, &prior(1.0), None).expect("tracked");
            assert_eq!(edge.summary.support, 1.0, "{derivative:?}, step {step}");
            let sum: f32 = edge
                .stations
                .iter()
                .map(|s| s.hit.expect("hit").strength)
                .sum();
            sum / edge.stations.len() as f32
        };
        // The same edge has the same strength per pixel at either step.
        let (one, half) = (strength(1.0), strength(0.5));
        eprintln!("{derivative:?}: strength {one:.3} per px at step 1, {half:.3} at step 0.5");
        assert!((12.0..22.0).contains(&one), "{one}");
        assert!((half / one - 1.0).abs() < 0.08, "{one} vs {half}");
        // So one threshold, per pixel, passes or stops it at either step.
        for step in [1.0, 0.5] {
            let s = if step == 1.0 { one } else { half };
            let observed = |threshold: f32| {
                let mut tracker = EdgeTracker::new(config(step, threshold)).expect("valid");
                let edge = tracker.track(&img, &prior(1.0), None).expect("tracked");
                edge.summary.n_observed
            };
            assert_eq!(observed(0.85 * s), 71, "{derivative:?}, step {step}");
            assert_eq!(observed(1.15 * s), 0, "{derivative:?}, step {step}");
        }
    }
}

#[test]
fn one_masked_pixel_on_an_oblique_edge_is_found() {
    // A wall through (40, 30) at 27°, bright on its −n side.
    let (w, h) = SIZE;
    let (sin, cos) = 27.0f64.to_radians().sin_cos();
    let (t, n) = ([cos, sin], [-sin, cos]);
    let origin = [40.0, 30.0];
    let data = (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as f64 - origin[0], (i / w) as f64 - origin[1]);
            (20.0 + WALL_DN * cover(-(x * n[0] + y * n[1]))).round() as u8
        })
        .collect();
    let img = Image::<u8>::from_vec(w, h, data).expect("sized");
    let at = |s: f64| [origin[0] + s * t[0], origin[1] + s * t[1]];
    let prior = Curve::open(vec![
        Point2f::new(at(0.0)[0] as f32, at(0.0)[1] as f32),
        Point2f::new(at(160.0)[0] as f32, at(160.0)[1] as f32),
    ])
    .expect("a prior");
    for selection in [EdgeSelection::Independent, EdgeSelection::default()] {
        let cfg = EdgeTrackConfig {
            selection,
            ..falling()
        };
        let mut tracker = EdgeTracker::new(cfg).expect("valid");
        let clear = tracker.track(&img, &prior, None).expect("tracked");
        assert_eq!(clear.summary.support, 1.0);
        // The pixel under the wall at 40 arc lengths along it, 0.37 px apart.
        for k in 0..40 {
            let s = 70.0 + 0.37 * f64::from(k);
            let p = at(s);
            let (px, py) = (p[0].round() as usize, p[1].round() as usize);
            let mut mask = vec![255u8; w * h];
            mask[py * w + px] = 0;
            let mask = Image::from_vec(w, h, mask).expect("sized");
            let edge = tracker
                .track(&img, &prior, Some(&mask.as_view()))
                .expect("tracked");
            let mut hidden = 0;
            for st in &edge.stations {
                let d = [
                    f64::from(st.point.x) - px as f64,
                    f64::from(st.point.y) - py as f64,
                ];
                let along = (d[0] * t[0] + d[1] * t[1]).abs();
                // The strip is 1 px to either side of its station, and the kernel reaches
                // 5 px further: a station this close has read the pixel.
                if along <= 5.0 {
                    assert_eq!(
                        st.hit.map(|h| h.offset),
                        Err(EdgeReject::Masked),
                        "{selection:?}, pixel ({px}, {py}), station {along:.2} px along"
                    );
                    hidden += 1;
                } else if along > 8.0 {
                    assert!(
                        st.hit.is_ok(),
                        "{selection:?}: a station {along:.2} px away"
                    );
                }
            }
            assert!(
                hidden >= 2,
                "{selection:?}, pixel ({px}, {py}): {hidden} hidden"
            );
        }
    }
}
