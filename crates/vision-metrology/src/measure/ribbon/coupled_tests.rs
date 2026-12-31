//! Unit tests for the coupled path on profiles given directly: the occlusion and one-sided
//! case of issue #73, spacing independence, polarity, and the margins.

use crate::Contrast;
use vm_primitives::{Edge1DConfig, Edge1DDetector, EdgePolarity};

use super::config::RibbonPolarity;
use super::coupled::{ABSENT, BOTH, CoupledPath, Evidence, FIRST, SECOND, Setup, snap};
use super::coupling::RibbonCoupling;

/// The profile grid of #73: `x = −40, −39.75, …, 40`.
const STEP: f64 = 0.25;
const HALF: f64 = 40.0;

fn logistic(z: f64) -> f64 {
    1.0 / (1.0 + (-z / 0.5).exp())
}

/// #73's intensity at `x` on station `k`: a light ribbon of half-width `12 + 0.04k`, a
/// sharper internal reversal between 2 and 5, and a broad exterior bump between 23 and 35.
fn issue73(x: f64, k: usize) -> f64 {
    let w = 12.0 + 0.04 * k as f64;
    20.0 + 180.0 * logistic(x + w) * logistic(w - x)
        - 140.0 * logistic(2.0 * (x - 2.0)) * logistic(2.0 * (5.0 - x))
        + 40.0 * logistic((x - 23.0) / 4.0) * logistic((35.0 - x) / 4.0)
}

/// One station's profile as a caliper would see it: sampled on the grid, clamped past the
/// last valid sample, differentiated by a DoG of σ 1 px, with the edges above
/// `threshold` DN/px. Returns the response per px, its validity, and the edges as
/// `(offset, polarity)`.
struct Profiled {
    resp: Vec<f32>,
    valid: Vec<bool>,
    edges: Vec<(f64, EdgePolarity)>,
}

fn profile(
    f: impl Fn(f64) -> f64,
    valid: impl Fn(f64) -> bool,
    det: &mut Edge1DDetector,
) -> Profiled {
    let n = (2.0 * HALF / STEP).round() as usize + 1;
    let xs: Vec<f64> = (0..n).map(|i| -HALF + i as f64 * STEP).collect();
    let ok: Vec<bool> = xs.iter().map(|&x| valid(x)).collect();
    // Past an invalid sample the image is not there: clamp to the last valid value, as a
    // caliper's border fill does.
    let mut last = f(xs[0]);
    let signal: Vec<f32> = xs
        .iter()
        .zip(&ok)
        .map(|(&x, &v)| {
            if v {
                last = f(x);
            }
            last as f32
        })
        .collect();
    let cfg = Edge1DConfig {
        sigma: (1.0 / STEP) as f32,
        pos_thresh: (3.0 * STEP) as f32,
        neg_thresh: (3.0 * STEP) as f32,
        ..Edge1DConfig::default()
    };
    let peaks = det
        .detect_ref(&signal, &cfg)
        .expect("a valid config")
        .to_vec();
    let edges = peaks
        .iter()
        .map(|p| (-HALF + f64::from(p.x) * STEP, p.polarity))
        .filter(|&(o, _)| valid(o))
        .collect();
    let resp = det
        .response()
        .iter()
        .map(|&r| (f64::from(r) / STEP) as f32)
        .collect();
    Profiled {
        resp,
        valid: ok,
        edges,
    }
}

fn setup(h: f64) -> Setup {
    Setup {
        polarity: RibbonPolarity::Light,
        min_width: 8.0,
        max_width: 40.0,
        reach: 8.0,
        h,
        clearance: Some(4.0),
        margins: true,
    }
}

/// The path over `profiles`, and the margin of the whole call.
fn extract(profiles: &[Profiled], s: &Setup, cfg: &RibbonCoupling) -> (CoupledPath, Option<f64>) {
    let mut ev = Evidence::default();
    ev.reset(profiles[0].resp.len(), STEP, -HALF);
    for p in profiles {
        ev.resp.extend_from_slice(&p.resp);
        ev.valid.extend_from_slice(&p.valid);
    }
    let windows = vec![(-s.reach, s.reach); profiles.len()];
    let mut path = CoupledPath::default();
    let margin = path.extract(&ev, &windows, s, cfg).margin;
    (path, margin)
}

/// The walls chosen and refined at each station: `(plane, first, second)`, a wall `None`
/// where it is not measured.
fn solve(profiles: &[Profiled], s: &Setup) -> Vec<(usize, Option<f64>, Option<f64>)> {
    let (path, _) = extract(profiles, s, &RibbonCoupling::default());
    let r = path.snap_radius();
    path.choices
        .iter()
        .zip(profiles)
        .map(|(c, p)| {
            let at = |t: f64, pol| snap(p.edges.iter().copied(), t, pol, r).map(|k| p.edges[k].0);
            let l = (c.plane == BOTH || c.plane == FIRST)
                .then(|| at(c.first, EdgePolarity::Rising))
                .flatten();
            let rr = (c.plane == BOTH || c.plane == SECOND)
                .then(|| at(c.second, EdgePolarity::Falling))
                .flatten();
            (c.plane, l, rr)
        })
        .collect()
}

#[test]
fn issue73_occlusion_and_one_sided_walls() {
    let mut det = Edge1DDetector::new();
    let profiles: Vec<Profiled> = (0..60)
        .map(|k| {
            let valid = move |x: f64| !(25..=28).contains(&k) && !(k >= 45 && x > 10.0);
            profile(|x| issue73(x, k), valid, &mut det)
        })
        .collect();
    let got = solve(&profiles, &setup(1.0));
    let (mut worst, mut worst_one) = (0.0f64, 0.0f64);
    for (k, &(plane, l, r)) in got.iter().enumerate() {
        let w = 12.0 + 0.04 * k as f64;
        if (25..=28).contains(&k) {
            assert_eq!(
                plane, ABSENT,
                "station {k}: every sample is occluded, got plane {plane}"
            );
            continue;
        }
        if k >= 45 {
            assert_eq!(
                plane, FIRST,
                "station {k}: only the −n wall is visible, got plane {plane}"
            );
            assert!(r.is_none());
        } else {
            assert_eq!(
                plane, BOTH,
                "station {k}: both walls are visible, got plane {plane}"
            );
        }
        // Three stations next to each end of the curve and of each occluded run are
        // excluded from the error bound, as the issue's prototype was.
        let edge = [0, 24, 29, 45, 59]
            .iter()
            .any(|&e: &usize| k.abs_diff(e) < 3);
        let el = (l.expect("the −n wall is measured") + w).abs();
        if let Some(r) = r {
            let er = (r - w).abs();
            if !edge {
                worst = worst.max(el).max(er);
            }
        } else if !edge {
            worst_one = worst_one.max(el);
        }
    }
    assert!(
        worst <= 0.25 && worst_one <= 0.25,
        "walls off by {worst:.3} / {worst_one:.3} px"
    );
}

/// A clean light ribbon, its walls at `±w/2` about `c(k)`, on stations `h` px apart.
fn clean(k_count: usize, h: f64, det: &mut Edge1DDetector) -> Vec<Profiled> {
    (0..k_count)
        .map(|k| {
            let s = k as f64 * h;
            let c = 2.0 * (s / 40.0).sin();
            let w = 10.0 + 0.05 * s;
            let f =
                move |x: f64| 30.0 + 150.0 * logistic(x - c + 0.5 * w) * logistic(c + 0.5 * w - x);
            profile(f, |_| true, det)
        })
        .collect()
}

#[test]
fn the_walls_do_not_depend_on_the_station_spacing() {
    let mut det = Edge1DDetector::new();
    let coarse = solve(&clean(41, 2.0, &mut det), &setup(2.0));
    let fine = solve(&clean(81, 1.0, &mut det), &setup(1.0));
    // The end stations, where the path has one neighbour, are left out.
    for (k, a) in coarse.iter().enumerate().take(40).skip(1) {
        assert_eq!(a.0, BOTH, "station {k}");
        assert_eq!(*a, fine[2 * k], "station {k} at 2 px and at 1 px");
    }
}

#[test]
fn a_dark_ribbon_is_the_mirror_of_a_light_one() {
    let mut profiles = clean(30, 2.0, &mut Edge1DDetector::new());
    let cfg = RibbonCoupling::default();
    let (light, _) = extract(&profiles, &setup(2.0), &cfg);
    assert!(light.choices.iter().all(|c| c.plane == BOTH));
    for p in &mut profiles {
        p.resp.iter_mut().for_each(|r| *r = -*r);
    }
    let dark = Setup {
        polarity: RibbonPolarity::Dark,
        ..setup(2.0)
    };
    assert_eq!(extract(&profiles, &dark, &cfg).0.choices, light.choices);
}

/// The margin is a quantile of the stations' own. A parallel ribbon beside half of them, which the
/// path could follow and come back from, lowers the low quantiles only.
#[test]
fn a_parallel_line_lowers_the_margin() {
    let mut det = Edge1DDetector::new();
    let ribbon = |x: f64, c: f64| logistic(x - c + 4.0) * logistic(c + 4.0 - x);
    let mut run = |twins: usize, margin_quantile: f32| {
        let profiles: Vec<Profiled> = (0..40)
            .map(|k| {
                let twin = if k < twins { 150.0 } else { 0.0 };
                let f = move |x: f64| 30.0 + 150.0 * ribbon(x, -7.0) + twin * ribbon(x, 7.0);
                profile(f, |_| true, &mut det)
            })
            .collect();
        let s = Setup {
            min_width: 4.0,
            max_width: 12.0,
            reach: 12.0,
            ..setup(2.0)
        };
        let cfg = RibbonCoupling {
            margin_quantile,
            ..RibbonCoupling::default()
        };
        extract(&profiles, &s, &cfg).1.expect("present")
    };
    let q = RibbonCoupling::default().margin_quantile;
    let (alone, twin) = (run(0, q), run(40, q));
    assert!(
        twin < 0.1 * alone,
        "a parallel ribbon midway must lower the margin: {twin} vs {alone}"
    );
    let (low, high) = (run(20, 0.1), run(20, 0.9));
    assert!(low + 1.0 < high, "{low} at 0.1, {high} at 0.9");
}

#[test]
fn coupled_configs_are_validated() {
    use super::RibbonConfig;
    use super::config::validate;
    use super::coupling::RibbonPairing;
    let ok = RibbonConfig {
        pairing: RibbonPairing::Coupled(RibbonCoupling::default()),
        clearance: Some(3.0),
        ..RibbonConfig::default()
    };
    assert!(
        validate(&ok).is_ok(),
        "clearance is a cost with coupled pairing"
    );
    let bad = |f: fn(&mut RibbonConfig, &mut RibbonCoupling)| {
        let (mut cfg, mut c) = (ok, RibbonCoupling::default());
        f(&mut cfg, &mut c);
        cfg.pairing = RibbonPairing::Coupled(c);
        validate(&cfg).is_err()
    };
    assert!(bad(|cfg, _| cfg.min_margin = Some(0.2)));
    assert!(bad(|_, c| c.saturation = Contrast::Raw(0.0)));
    assert!(bad(|_, c| c.absent_level = Contrast::Raw(f32::NAN)));
    assert!(bad(|_, c| c.bin_px = -1.0));
    assert!(bad(|_, c| c.margin_quantile = 0.0));
    assert!(bad(|_, c| c.margin_quantile = 1.5));
    assert!(bad(|_, c| c.max_wall_slope = 0.0));
    // A grid with too many cells for its reach and width range.
    assert!(bad(|cfg, _| cfg.max_width = 10_000.0));
}
