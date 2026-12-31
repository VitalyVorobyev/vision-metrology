//! Unit tests for the ribbon tracker's parts: stations, the fold guards, the regulariser of
//! the offset solve, IRLS, the pair gates, and config validation. The end-to-end
//! behaviour on rendered ribbons is in `tests/ribbon.rs`.

use std::f64::consts::TAU;

use vm_primitives::{EdgePolarity, Error, Point2f};

use super::config::validate;
use super::curve::step_scale;
use super::pairing::{Gates, choose, sort_edges};
use super::result::{RibbonHit, RibbonStats};
use super::stats::ribbon_stats;
use super::{RibbonConfig, RibbonPolarity, RibbonReject};
use crate::curve::stations::{V2, perp};
use crate::curve::uniform::{arc_lengths, chord_tangents, curvature, resample};
use crate::fit::RobustLoss;
use crate::measure::stations::{Penalty, SolveScratch, offset_window, solve_offsets};
use crate::measure::{Locate, MeasureEdge, MeasurePair, RejectReason};

fn resampled(src: &[V2], n: usize) -> Vec<V2> {
    let mut cum = Vec::new();
    arc_lengths(src, &mut cum);
    let mut out = Vec::new();
    resample(src, &cum, n, &mut out);
    out
}

fn max_dist(a: &[V2], b: &[V2]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(p, q)| (p[0] - q[0]).hypot(p[1] - q[1]))
        .fold(0.0, f64::max)
}

/// `n` points on a circle of radius `r` about the origin, `step` radians apart from
/// angle 0: a polygon with equal chords, turning clockwise on screen for `step > 0`.
fn polygon(r: f64, step: f64, n: usize) -> Vec<V2> {
    (0..n)
        .map(|i| {
            let a = i as f64 * step;
            [r * a.cos(), r * a.sin()]
        })
        .collect()
}

// ── stations ─────────────────────────────────────────────────────────────

#[test]
fn resampling_a_line_is_exact_and_skips_duplicates() {
    let want: Vec<V2> = (0..26).map(|i| [4.0 * i as f64, 0.0]).collect();
    let line = [[0.0, 0.0], [100.0, 0.0]];
    assert!(max_dist(&resampled(&line, 26), &want) < 1e-12);
    // Uneven, collinear and repeated vertices along the same line change nothing.
    let messy = [
        [0.0, 0.0],
        [0.0, 0.0],
        [13.7, 0.0],
        [30.0, 0.0],
        [30.0, 0.0],
        [30.0, 0.0],
        [99.1, 0.0],
        [100.0, 0.0],
        [100.0, 0.0],
    ];
    let got = resampled(&messy, 26);
    assert!(max_dist(&got, &want) < 1e-12, "{got:?}");
    // The ends are the input's ends exactly.
    assert_eq!(got[0], [0.0, 0.0]);
    assert_eq!(got[25], [100.0, 0.0]);
}

#[test]
fn chord_tangents_are_exact_on_a_circle() {
    let (r, step) = (100.0, 0.04);
    let pts = polygon(r, step, 61);
    let h = 2.0 * r * (0.5 * step).sin();
    let (window, mut tan) = (10.0, Vec::new());
    chord_tangents(&pts, h, window, &mut tan);
    // Near the ends the window shrinks and stays centred, so every station but the two
    // ends is exact.
    for (i, t) in tan.iter().enumerate().take(60).skip(1) {
        let a = i as f64 * step;
        let truth = [-a.sin(), a.cos()];
        let err = (t[0] - truth[0]).hypot(t[1] - truth[1]);
        assert!(err < 1e-12, "station {i}: tangent off by {err:e}");
    }
    // Clockwise on screen turns towards +n, the centre: κ = +1/R.
    let mut kappa = Vec::new();
    curvature(&tan, h, &mut kappa);
    for (i, k) in kappa.iter().enumerate() {
        let rel = (k * r - 1.0).abs();
        assert!(rel < 1e-3, "station {i}: κ·R = {}", k * r);
    }
    let n = perp(tan[30]);
    let to_centre = [-pts[30][0] / r, -pts[30][1] / r];
    assert!((n[0] - to_centre[0]).abs() + (n[1] - to_centre[1]).abs() < 1e-12);
}

#[test]
fn a_degenerate_chord_takes_its_neighbours_tangent() {
    // Three stations at one point, then a line: the leading run borrows the first chord.
    let pts = [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 1.0], [0.0, 2.0]];
    let mut tan = Vec::new();
    chord_tangents(&pts, 1.0, 0.25, &mut tan);
    for t in &tan {
        assert_eq!(*t, [0.0, 1.0]);
    }
}

#[test]
fn the_offset_window_stops_short_of_the_centre_of_curvature() {
    // Concave towards +n: the far side is clipped to 0.9·R, the near side keeps the reach.
    assert_eq!(offset_window(0.1, 15.0), (-15.0, 9.0));
    assert_eq!(offset_window(-0.1, 15.0), (-9.0, 15.0));
    assert_eq!(offset_window(0.01, 15.0), (-15.0, 15.0));
    assert_eq!(offset_window(0.0, 15.0), (-15.0, 15.0));
}

#[test]
fn the_step_scale_keeps_the_curve_from_folding() {
    // Stations on a circle of radius 20, normals towards the centre. Moving all of them
    // 30 px inwards would turn the curve inside out; the step stops at 0.9·R.
    let (r, step) = (20.0, 0.1);
    let pts = polygon(r, step, 21);
    let normals: Vec<V2> = pts.iter().map(|p| [-p[0] / r, -p[1] / r]).collect();
    let kappa = [1.0 / r; 21];
    let alpha = step_scale(&pts, &normals, &kappa, &[30.0; 21]);
    assert!((alpha * 30.0 - 0.9 * r).abs() < 1e-9, "α = {alpha}");
    // The polyline's own segments say the same without the curvature.
    let alpha = step_scale(&pts, &normals, &[0.0; 21], &[30.0; 21]);
    assert!((alpha * 30.0 - 0.9 * r).abs() < 1e-9, "α = {alpha}");
    // Outwards, or by less than the margin, the full step is taken.
    assert_eq!(step_scale(&pts, &normals, &kappa, &[-30.0; 21]), 1.0);
    assert_eq!(step_scale(&pts, &normals, &kappa, &[1.0; 21]), 1.0);

    // A sharp turn that the stations themselves straddle: on a straight row of stations a
    // uniform step changes no segment, so only the chord curvature catches it.
    let row: Vec<V2> = (0..5).map(|i| [4.0 * i as f64, 0.0]).collect();
    let up = vec![[0.0, 1.0]; 5];
    let alpha = step_scale(&row, &up, &[0.0, 0.0, 0.2, 0.0, 0.0], &[10.0; 5]);
    assert!((alpha - 0.9 / 2.0).abs() < 1e-12, "α = {alpha}");
}

// ── the offset solve ────────────────────────────────────────────────────

/// A sine observed along a long curve comes back scaled by the continuous response of the
/// penalty, whatever the spacing of the stations.
#[test]
fn the_regulariser_passes_a_frequency_whatever_the_spacing() {
    let (damping, tension, bending) = (0.2f64, 2.0f64, 4.0f64);
    let mut s = SolveScratch::default();
    for (wavelength, h) in [(25.0, 1.0), (25.0, 2.0), (50.0, 4.0), (300.0, 4.0)] {
        let omega = TAU / wavelength;
        let n = (2000.0 / h) as usize + 1;
        let obs: Vec<f64> = (0..n).map(|i| (omega * i as f64 * h).sin()).collect();
        let p = Penalty::new(damping, tension, bending, h);
        solve_offsets(&obs, &vec![true; n], p, RobustLoss::None, 1, &mut s).expect("solved");
        // The amplitude over the middle half, by least squares.
        let middle = n / 4..3 * n / 4;
        let power: f64 = middle.clone().map(|i| obs[i] * obs[i]).sum();
        let got = middle.map(|i| obs[i] * s.d()[i]).sum::<f64>() / power;
        let want = 1.0 / (1.0 + damping + (tension * omega).powi(2) + (bending * omega).powi(4));
        assert!(
            (got / want - 1.0).abs() < 0.05,
            "wavelength {wavelength}, h {h}: passed {got:.4}, continuous {want:.4}"
        );
    }
}

/// One station observed 10 px off a smooth ribbon and one that saw nothing; the rest observe
/// 0.5 px. The residuals are over the stations that saw something.
#[test]
fn irls_rejects_one_gross_outlier() {
    let n = 101;
    let (mut obs, mut valid) = (vec![0.5; n], vec![true; n]);
    obs[50] = 10.5;
    (obs[70], valid[70]) = (100.0, false);
    let p = Penalty::new(0.0, 2.0, 8.0, 4.0);
    let mut s = SolveScratch::default();
    let mut pulled = |loss: RobustLoss, iters: usize| {
        let got = solve_offsets(&obs, &valid, p, loss, iters, &mut s).expect("solved");
        assert!(got.irls_iters <= iters && (got.irls_iters > 0) == (loss != RobustLoss::None));
        let off = obs.iter().zip(s.d()).map(|(o, d)| (o - d).abs());
        let off: Vec<f64> = off.zip(&valid).filter(|v| *v.1).map(|v| v.0).collect();
        let rms = (off.iter().map(|r| r * r).sum::<f64>() / off.len() as f64).sqrt();
        assert!(
            (got.residual_rms - rms).abs() < 1e-12,
            "{} vs {rms}",
            got.residual_rms
        );
        assert_eq!(got.residual_max, off.into_iter().fold(0.0, f64::max));
        (s.d()[50] - 0.5).abs()
    };
    let plain = pulled(RobustLoss::None, 5);
    let huber = pulled(RobustLoss::Huber { k: 1.0 }, 5);
    let tukey = pulled(RobustLoss::Tukey { c: 2.0 }, 5);
    let once = pulled(RobustLoss::Huber { k: 1.0 }, 1);
    assert!(
        plain > 0.5 && huber < plain / 5.0 && tukey < 0.01 && once < plain / 2.0,
        "pulled by {plain:.3} px plain, {huber:.3} Huber ({once:.3} after one solve), {tukey:.4} Tukey"
    );
}

// ── pairing ──────────────────────────────────────────────────────────────

const R: EdgePolarity = EdgePolarity::Rising;
const F: EdgePolarity = EdgePolarity::Falling;

fn edge(t: f32, amplitude: f32, polarity: EdgePolarity) -> MeasureEdge {
    MeasureEdge {
        p: Point2f::new(t, 0.0),
        t,
        amplitude,
        polarity,
    }
}

fn gates(polarity: RibbonPolarity) -> Gates {
    Gates {
        polarity,
        min_width: 30.0,
        max_width: 80.0,
        max_offset: 15.0,
        clearance: None,
        min_margin: None,
    }
}

/// The gates run in order, and the last one that a pair failed names the station; of the pairs
/// that pass, the stronger wins, then the more central, then the earlier. The station is at
/// `t = 60`. A dark ribbon reads the mirrored edges the same, in any order.
#[test]
fn the_gates_and_the_best_pair() {
    let light = gates(RibbonPolarity::Light);
    let fenced = Gates {
        clearance: Some(5.0),
        ..light
    };
    let narrow = Gates {
        max_width: 32.0,
        ..light
    };
    let asked = Gates {
        min_margin: Some(0.2),
        ..narrow
    };
    // Each case: the edges as `(t, amplitude, polarity)`, and the pair with its confidence.
    type Case<'a> = (
        &'a [(f32, f32, EdgePolarity)],
        Gates,
        Result<(f32, f32, f64), RibbonReject>,
    );
    #[rustfmt::skip]
    let cases: [Case; 17] = [
        (&[(70.0, 9.0, F), (90.0, 9.0, R)], light, Err(RibbonReject::NoPair)),
        (&[], light, Err(RibbonReject::NoPair)),
        (&[(50.0, 9.0, R), (70.0, 9.0, F)], light, Err(RibbonReject::Width)),
        (&[(70.0, 9.0, R), (110.0, 9.0, F)], light, Err(RibbonReject::Offset)),
        // One pair fails on width, the other gets as far as the offset window.
        (&[(10.0, 9.0, R), (20.0, 9.0, F), (60.0, 9.0, F)], light, Err(RibbonReject::Offset)),
        // An edge within the clearance outside the pair, on either side; not one between.
        (&[(37.0, 9.0, F), (40.0, 9.0, R), (80.0, 9.0, F)], light, Ok((40.0, 80.0, 1.0))),
        (&[(37.0, 9.0, F), (40.0, 9.0, R), (80.0, 9.0, F)], fenced, Err(RibbonReject::Clearance)),
        (&[(40.0, 9.0, R), (80.0, 9.0, F), (85.0, 9.0, R)], fenced, Err(RibbonReject::Clearance)),
        (&[(34.0, 9.0, F), (40.0, 9.0, R), (80.0, 9.0, F), (86.0, 9.0, R)], fenced, Ok((40.0, 80.0, 1.0))),
        (&[(40.0, 9.0, R), (55.0, 3.0, F), (80.0, 9.0, F)], fenced, Ok((40.0, 80.0, 1.0))),
        // A highlight inside the ribbon: the outer pair is the only one of a valid width.
        (&[(40.0, 9.0, R), (55.0, 4.0, R), (65.0, 4.0, F), (80.0, 9.0, F)], light, Ok((40.0, 80.0, 1.0))),
        // Alone, but one wall is weaker: the confidence is the balance.
        (&[(40.0, 6.0, R), (80.0, 9.0, F)], light, Ok((40.0, 80.0, 6.0 / 9.0))),
        // A stronger pair beats a centred one: the discount, 1 + (2/15)², is small.
        (&[(40.0, 5.0, R), (44.0, 9.0, R), (80.0, 9.0, F)], light, Ok((44.0, 80.0, 1.0 - 5.0 / 9.0 * (1.0 + 4.0 / 225.0)))),
        // At equal amplitudes it picks the centred pair.
        (&[(38.0, 9.0, R), (42.0, 9.0, R), (82.0, 9.0, F)], light, Ok((38.0, 82.0, 1.0 - 225.0 / 229.0))),
        // Offsets −5 and +5: the earlier pair, with nothing to choose between them.
        (&[(40.0, 9.0, R), (50.0, 9.0, R), (70.0, 9.0, F), (80.0, 9.0, F)], narrow, Ok((40.0, 70.0, 0.0))),
        (&[(40.0, 9.0, R), (50.0, 9.0, R), (70.0, 9.0, F), (80.0, 9.0, F)], asked, Err(RibbonReject::Ambiguous)),
        // A clear winner keeps its margin.
        (&[(40.0, 9.0, R), (50.0, 2.0, R), (70.0, 9.0, F), (80.0, 9.0, F)], asked, Ok((40.0, 70.0, 1.0 - 2.0 / 9.0))),
    ];
    let flip = |p| if p == R { F } else { R };
    for (edges, g, want) in cases {
        for polarity in [RibbonPolarity::Light, RibbonPolarity::Dark] {
            let mirrored = |p| {
                if polarity == RibbonPolarity::Dark {
                    flip(p)
                } else {
                    p
                }
            };
            let mut e: Vec<_> = edges
                .iter()
                .map(|&(t, a, p)| edge(t, a, mirrored(p)))
                .collect();
            e.reverse();
            sort_edges(&mut e);
            let got = choose(&e, 60.0, (-15.0, 15.0), &Gates { polarity, ..g });
            match (got, want) {
                (Ok(h), Ok((t1, t2, confidence))) => {
                    assert_eq!((h.pair.first.t, h.pair.second.t), (t1, t2), "{edges:?}");
                    let off = f64::from(h.confidence) - confidence;
                    assert!(off.abs() < 1e-6, "{edges:?}: confidence {}", h.confidence);
                }
                (got, want) => assert_eq!(got.err(), want.err(), "{edges:?} {polarity:?}"),
            }
        }
    }
}

#[test]
fn the_statistics_are_those_of_the_hits() {
    let hit = |offset: f32, width: f32| RibbonHit {
        pair: MeasurePair {
            first: edge(0.0, 9.0, R),
            second: edge(width, 9.0, F),
            center: Point2f::new(0.5 * width, 0.0),
            width,
        },
        offset,
        confidence: 1.0,
    };
    let got = ribbon_stats([hit(3.0, 30.0), hit(-4.0, 34.0)].iter()).expect("two hits");
    let want = RibbonStats {
        n_used: 2,
        center_rms: 12.5f32.sqrt(),
        center_max_dev: 4.0,
        width_mean: 32.0,
        width_std: 2.0,
        width_min: 30.0,
        width_max: 34.0,
    };
    assert_eq!(got, want);
    assert_eq!(ribbon_stats([].iter()), None);
}

// ── config and reasons ──────────────────────────────────────────────────

#[test]
fn invalid_configs_are_rejected() {
    let d = RibbonConfig::default();
    assert!(validate(&d).is_ok());
    let one = std::num::NonZeroUsize::MIN;
    let bad: [fn(&mut RibbonConfig); 10] = [
        |c| c.min_width = 90.0,
        |c| c.spacing = 0.0,
        |c| c.spacing = f32::NAN,
        |c| c.min_margin = Some(1.0),
        |c| c.clearance = Some(-1.0),
        |c| c.track.max_offset = 0.0,
        |c| c.measure.half_width = 20_000.0,
        |c| c.measure.profile.sigma = 0.0,
        |c| c.tuning.min_support = 1.5,
        |c| c.tuning.loss = RobustLoss::Tukey { c: 0.0 },
    ];
    for (k, change) in bad.into_iter().enumerate() {
        let mut cfg = d;
        change(&mut cfg);
        let got = validate(&cfg);
        assert!(
            matches!(got, Err(Error::InvalidConfig(_))),
            "case {k}: {got:?}"
        );
    }
    // A ribbon has two edges, and a flank must end inside it.
    let mut cfg = d;
    cfg.track.locate = Locate::MidpointCrossing {
        endpoint_samples: one,
        min_contrast: 1.0,
    };
    assert!(validate(&cfg).is_err());
    let mut cfg = d;
    cfg.measure.locate = Locate::HalfContrast {
        flank_near_px: 3.0,
        flank_far_px: 30.0,
        tol_px: 0.01,
        max_iter: one,
        min_contrast: 0.0,
    };
    assert!(validate(&cfg).is_err());
    // `min_width = 0` names itself rather than failing on a half-contrast flank.
    cfg.min_width = 0.0;
    let why = Error::InvalidConfig("ribbon min_width must be finite and positive");
    assert_eq!(validate(&cfg), Err(why));
}

#[test]
fn absurd_strips_are_rejected_before_they_allocate() {
    for max_offset in [1e6f32, 1e9, 1e19, f32::MAX] {
        let mut cfg = RibbonConfig::default();
        cfg.track.max_offset = max_offset;
        assert!(
            matches!(validate(&cfg), Err(Error::InvalidConfig(m)) if m.contains("2^22")),
            "max_offset {max_offset}"
        );
    }
    // A generous but sane strip passes: 400 px wide ribbons at a 0.25 px step.
    let mut big = RibbonConfig {
        max_width: 400.0,
        ..RibbonConfig::default()
    };
    big.measure.profile.step = 0.25;
    assert!(validate(&big).is_ok());
}

#[test]
fn every_reason_has_its_own_slot_and_name() {
    let mut names = std::collections::HashSet::new();
    for (k, r) in RibbonReject::ALL.iter().enumerate() {
        assert_eq!(r.index(), k);
        assert!(names.insert(r.as_str()), "{} twice", r.as_str());
    }
    assert_eq!(
        RibbonReject::Caliper(RejectReason::OffImage).as_str(),
        "off_image"
    );
}
